"""Android device backends.

``AndroidDevice`` implements every primitive with ``input`` shell commands
over an abstract ``shell`` transport. ``AdbAndroidDevice`` is the plain ADB
backend: ``screencap`` for pixels and ``uiautomator dump`` for the UI tree.
Benchmarks that own a richer Android environment (for example an emulator
controller with its own accessibility channel) subclass ``AndroidDevice`` and
replace only the transport and capture, so input semantics stay identical
across benchmarks.
"""

from __future__ import annotations

import base64
import re
import shlex
import struct
import subprocess
import time
import xml.etree.ElementTree as ET
from abc import abstractmethod
from typing import Any, Mapping, Sequence

from solvebind.devices.base import Device, Screen
from solvebind.observation import make_element


ANDROID_ACTIONS = frozenset(
    {"click", "double_tap", "long_press", "type", "drag", "scroll", "key", "open_app"}
)
_KEYCODES = {
    "back": "KEYCODE_BACK",
    "home": "KEYCODE_HOME",
    "enter": "KEYCODE_ENTER",
    "recents": "KEYCODE_APP_SWITCH",
    "delete": "KEYCODE_DEL",
}
_FOCUS_RE = re.compile(r"([A-Za-z][\w.]*)/([\w.$]+)")
# Interpolation step for waypoint drags, in input pixels; bounded point count.
_PATH_STEP = 60
_PATH_MAX_POINTS = 60
# Shell commands that never change the screen (they keep a cached stable frame).
_READ_ONLY_COMMANDS = frozenset({"uiautomator", "cat", "dumpsys", "pm", "getprop", "wm"})
_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")


class DeviceError(RuntimeError):
    pass


class AndroidDevice(Device):
    """Shared Android input semantics over a shell transport."""

    platform = "android"

    def __init__(self, *, settle_seconds: float = 0.8, ui_tree: bool = True) -> None:
        super().__init__(settle_seconds=settle_seconds)
        self._ui_tree = bool(ui_tree)
        self._last_size: tuple[int, int] = (0, 0)

    # ---------------------------------------------------------------- transport

    @abstractmethod
    def shell(self, *args: str, timeout: float = 30.0) -> str:
        """Run one command in the device shell and return stdout."""

    def input_size(self) -> tuple[int, int] | None:
        """Input coordinate size when it differs from the screenshot size."""

        return None

    # ---------------------------------------------------------------- shape

    @property
    def actions(self) -> frozenset[str]:
        return ANDROID_ACTIONS

    @property
    def ui_tree(self) -> bool:
        return self._ui_tree

    # ---------------------------------------------------------------- input

    def _map(self, x: int, y: int) -> tuple[int, int]:
        width, height = self._last_size
        target = self.input_size()
        if not target or width <= 0 or height <= 0 or target == (width, height):
            return int(x), int(y)
        return (
            int(round(x * target[0] / width)),
            int(round(y * target[1] / height)),
        )

    def tap(self, x: int, y: int) -> None:
        x, y = self._map(x, y)
        self.shell("input", "tap", str(x), str(y))

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        x, y = self._map(x, y)
        self.shell("input", "swipe", str(x), str(y), str(x), str(y), str(int(duration_ms)))

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 800) -> None:
        x1, y1 = self._map(x1, y1)
        x2, y2 = self._map(x2, y2)
        self.shell(
            "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(int(duration_ms))
        )

    def drag_path(self, points, duration_ms: int = 800) -> None:
        """Continuous gesture through every point with ``input motionevent``.

        Needs Android 11+. Segments are interpolated so the pointer never
        jumps; timing follows the device's own command latency.
        """

        mapped = [self._map(int(x), int(y)) for x, y in points]
        if len(mapped) < 2:
            raise DeviceError("a path drag needs at least two points")
        dense = interpolate_path(mapped, step=_PATH_STEP, max_points=_PATH_MAX_POINTS)
        commands = [f"input motionevent DOWN {dense[0][0]} {dense[0][1]}"]
        commands += [f"input motionevent MOVE {x} {y}" for x, y in dense[1:]]
        commands.append(f"input motionevent UP {dense[-1][0]} {dense[-1][1]}")
        self.shell("sh", "-c", "; ".join(commands), timeout=60)

    def type_text(self, text: str) -> None:
        if "\n" in text or "\r" in text:
            raise DeviceError("text cannot contain newlines; use key enter")
        if text.isascii():
            # ``input text`` reads %s as a space; everything else is literal
            # once the whole argument is shell-quoted.
            self.shell("input", "text", text.replace(" ", "%s"))
            return
        # Non-ASCII text needs the ADBKeyBoard IME (com.android.adbkeyboard).
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self.shell("am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", encoded)

    def clear_text(self) -> None:
        try:
            self.shell("input", "keycombination", "KEYCODE_CTRL_LEFT", "KEYCODE_A")
            self.shell("input", "keyevent", "KEYCODE_DEL")
        except DeviceError:
            self.shell("input", "keyevent", "KEYCODE_MOVE_END", *(["KEYCODE_DEL"] * 64))

    def press_key(self, key: str) -> None:
        keycode = _KEYCODES.get(key)
        if keycode is None:
            raise DeviceError(f"unsupported key {key!r}")
        self.shell("input", "keyevent", keycode)

    def open_app(self, name: str) -> None:
        package = self.resolve_package(name)
        self.shell(
            "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"
        )

    def foreground(self) -> str:
        try:
            output = self.shell("dumpsys", "window")
        except DeviceError:
            return ""
        for line in output.splitlines():
            if "mCurrentFocus" in line or "mFocusedApp" in line:
                match = _FOCUS_RE.search(line)
                if match:
                    return f"{match.group(1)}/{match.group(2)}"
        return ""

    def resolve_package(self, name: str) -> str:
        """Best-effort app name to package resolution for plain ADB."""

        wanted = name.strip()
        if re.fullmatch(r"[A-Za-z][\w]*(\.[A-Za-z][\w]*)+", wanted):
            return wanted
        listing = self.shell("pm", "list", "packages")
        packages = [
            line.split(":", 1)[1].strip()
            for line in listing.splitlines()
            if line.startswith("package:")
        ]
        key = re.sub(r"[^a-z0-9]", "", wanted.lower())
        if not key:
            raise DeviceError(f"cannot resolve app {name!r}")
        matches = [
            package
            for package in packages
            if key in re.sub(r"[^a-z0-9]", "", package.rsplit(".", 1)[-1].lower())
        ] or [package for package in packages if key in package.replace(".", "").lower()]
        if not matches:
            raise DeviceError(f"no installed package matches app name {name!r}")
        return sorted(matches, key=len)[0]

    # ---------------------------------------------------------------- capture

    def _remember_size(self, width: int, height: int) -> None:
        self._last_size = (int(width), int(height))


class AdbAndroidDevice(AndroidDevice):
    """Android over plain ``adb``: works with any emulator or phone."""

    def __init__(
        self,
        *,
        adb_path: str = "adb",
        serial: str = "",
        ui_tree: bool = True,
        settle_seconds: float = 0.3,
        stable_timeout: float = 2.0,
        stable_interval: float = 0.25,
        ui_dump_retries: int = 1,
    ) -> None:
        super().__init__(settle_seconds=settle_seconds, ui_tree=ui_tree)
        self.adb_path = adb_path
        self.serial = serial
        self.ui_dump_retries = max(0, int(ui_dump_retries))
        # After an action, wait ``settle_seconds`` and then until two
        # consecutive frames match (at most ``stable_timeout`` seconds).
        # ``stable_timeout=0`` keeps the plain fixed wait.
        self.stable_timeout = max(0.0, float(stable_timeout))
        self.stable_interval = max(0.05, float(stable_interval))
        self._stable_frame: bytes | None = None
        self.last_settle: dict[str, Any] = {}

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "serial": self.serial,
            "settle_seconds": self.settle_seconds,
            "stable_timeout": self.stable_timeout,
        }

    # ---------------------------------------------------------------- transport

    def adb(self, *args: str, timeout: float = 30.0, binary: bool = False) -> Any:
        command = [self.adb_path]
        if self.serial:
            command += ["-s", self.serial]
        command += list(args)
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=not binary,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeviceError(f"adb failed: {exc}") from exc
        if completed.returncode != 0:
            stderr = completed.stderr
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            stdout = completed.stdout
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            raise DeviceError((stderr or stdout or "adb error").strip()[:2000])
        return completed.stdout

    def shell(self, *args: str, timeout: float = 30.0) -> str:
        if not args or str(args[0]) not in _READ_ONLY_COMMANDS:
            self._stable_frame = None  # the screen may change
        command = " ".join(shlex.quote(str(arg)) for arg in args)
        output = self.adb("shell", command, timeout=timeout)
        lowered = output.lower()
        if "exception" in lowered and "input" in command.split(" ", 1)[0]:
            raise DeviceError(output.strip()[:2000])
        if "unknown command" in lowered or "error: unknown" in lowered:
            raise DeviceError(output.strip()[:2000])
        return output

    # ---------------------------------------------------------------- capture

    def screencap(self) -> bytes:
        return self.adb("exec-out", "screencap", "-p", binary=True)

    def settle(self) -> None:
        """Wait until the screen stops changing after an action."""

        import time

        from solvebind.metrics import intentional_sleep

        if self.settle_seconds:
            intentional_sleep(self.settle_seconds, "device_settle")
        if self.stable_timeout <= 0:
            self.last_settle = {"mode": "fixed", "stable": None}
            return
        started = time.monotonic()
        previous = self.screencap()
        frames = 1
        stable = False
        while time.monotonic() - started < self.stable_timeout:
            intentional_sleep(self.stable_interval, "device_stability_poll")
            current = self.screencap()
            frames += 1
            if frames_similar(previous, current):
                stable = True
                previous = current
                break
            previous = current
        self._stable_frame = previous
        self.last_settle = {
            "mode": "stable",
            "stable": stable,
            "frames": frames,
            "seconds": round(time.monotonic() - started, 3),
        }

    def capture(self) -> Screen:
        png, self._stable_frame = self._stable_frame, None
        if png is None:
            png = self.screencap()
        width, height = png_size(png)
        self._remember_size(width, height)
        elements: list[dict[str, Any]] | None = None
        info: dict[str, Any] = {}
        if self.last_settle:
            info["settle"] = dict(self.last_settle)
            self.last_settle = {}
        if self.ui_tree:
            try:
                elements = self.ui_elements()
            except DeviceError as exc:
                info["ui_tree_error"] = str(exc)[:300]
        return Screen(png=png, width=width, height=height, ui_elements=elements, info=info)

    def ui_nodes(self) -> list[Mapping[str, str]]:
        """Raw uiautomator node attributes in document order."""

        remote = "/sdcard/solvebind_ui.xml"
        last_error = ""
        for attempt in range(self.ui_dump_retries + 1):
            output = self.shell("uiautomator", "dump", remote, timeout=20)
            if "dumped to" in output.lower():
                raw = self.shell("cat", remote, timeout=20)
                try:
                    root = ET.fromstring(raw)
                except ET.ParseError as exc:
                    last_error = f"invalid uiautomator xml: {exc}"
                else:
                    return [node.attrib for node in root.iter("node")]
            else:
                last_error = output.strip()[:300] or "uiautomator dump failed"
            if attempt < self.ui_dump_retries:
                time.sleep(0.5)
        raise DeviceError(last_error)

    def ui_elements(self) -> list[dict[str, Any]]:
        return uiautomator_elements(self.ui_nodes())

    def window_texts(self) -> list[str]:
        texts: list[str] = []
        for node in self.ui_nodes():
            for key in ("text", "content-desc"):
                value = str(node.get(key, "") or "").strip()
                if value:
                    texts.append(value)
        return texts


def uiautomator_elements(nodes: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Convert uiautomator node attributes to the common element format."""

    elements: list[dict[str, Any]] = []
    for index, node in enumerate(nodes):
        match = _BOUNDS_RE.fullmatch(str(node.get("bounds", "")))
        bbox = [int(value) for value in match.groups()] if match else None
        class_name = str(node.get("class", "") or "")
        elements.append(
            make_element(
                index,
                bbox=bbox,
                texts={
                    "text": node.get("text"),
                    "content_description": node.get("content-desc"),
                    "hint_text": node.get("hint"),
                    "resource_name": node.get("resource-id"),
                    "class_name": class_name,
                },
                flags={
                    "clickable": node.get("clickable") == "true",
                    "long_clickable": node.get("long-clickable") == "true",
                    "editable": "EditText" in class_name,
                    "scrollable": node.get("scrollable") == "true",
                    "checked": node.get("checked") == "true",
                    "selected": node.get("selected") == "true",
                },
            )
        )
    return elements


def interpolate_path(
    points: Sequence[tuple[int, int]],
    *,
    step: int,
    max_points: int,
) -> list[tuple[int, int]]:
    """Insert points so consecutive points are at most ``step`` apart."""

    dense = [tuple(points[0])]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        length = max(abs(x2 - x1), abs(y2 - y1))
        count = max(1, -(-length // step))
        for index in range(1, count + 1):
            dense.append((round(x1 + (x2 - x1) * index / count), round(y1 + (y2 - y1) * index / count)))
    if len(dense) > max_points:
        stride = (len(dense) - 1) / (max_points - 1)
        dense = [dense[round(index * stride)] for index in range(max_points)]
    return [(int(x), int(y)) for x, y in dense]


def frames_similar(first: bytes, second: bytes, *, tolerance: float = 1.5) -> bool:
    """True when two screenshots differ only by noise (status bar ignored)."""

    if first == second:
        return True
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return True
    import io

    def thumb(data: bytes):
        with Image.open(io.BytesIO(data)) as image:
            gray = image.convert("L")
            top = round(gray.height * 0.07)
            return gray.crop((0, top, gray.width, gray.height)).resize((54, 108))

    try:
        a, b = thumb(first), thumb(second)
    except Exception:
        return False
    histogram = ImageChops.difference(a, b).histogram()
    pixels = a.width * a.height
    mean = sum(level * count for level, count in enumerate(histogram)) / pixels
    changed = sum(histogram[16:]) / pixels
    return mean < tolerance and changed < 0.005


def png_size(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise DeviceError("screencap did not return a PNG image")
    return struct.unpack(">II", data[16:24])


__all__ = [
    "ANDROID_ACTIONS",
    "AdbAndroidDevice",
    "AndroidDevice",
    "DeviceError",
    "frames_similar",
    "interpolate_path",
    "png_size",
    "uiautomator_elements",
]
