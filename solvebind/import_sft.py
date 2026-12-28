"""Convert public Android demonstrations to the shared train-profile messages.

Run ``python -m solvebind.import_sft --help``. Install the androidcontrol extra
for the lightweight, CRC-checked GZIP TFRecord reader (no TensorFlow needed).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import gzip
import struct
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from solvebind.actions import ActionSpace, PRIMITIVE_ACTIONS
from solvebind.agent.prompt import build_system_prompt
from solvebind.agent.render import RenderConfig, render_prompt
from solvebind.export import canonical_response


def read_episodes(paths: list[str], source: str, assets: Path) -> Iterator[dict]:
    for name in paths:
        path = Path(name)
        files = (sorted({*path.rglob('*.tfrecord*'), *path.rglob('android_control-*')}) if source == 'androidcontrol'
                 else sorted(path.rglob('*.json'))) if path.is_dir() else [path]
        if not files:
            raise ValueError(f'{path}: no source files found')
        for file in files:
            if (source == 'androidcontrol' and file.suffix not in {'.json', '.jsonl'}) or '.tfrecord' in file.name:
                if source != 'androidcontrol':
                    raise ValueError('TFRecord input is only supported for AndroidControl')
                yield from read_androidcontrol(file, assets)
            elif file.suffix == '.jsonl':
                with file.open(encoding='utf-8') as stream:
                    for line in stream:
                        if line.strip():
                            yield json.loads(line)
            else:
                value = json.loads(file.read_text(encoding='utf-8'))
                if isinstance(value, dict) and 'steps' not in value and 'actions' not in value:
                    raise ValueError(f'{file}: expected an episode, not a split/index file; point to annotations/')
                yield from value if isinstance(value, list) else [value]


def androidcontrol_records(path: Path) -> Iterator[dict]:
    """Validate TFRecord framing/CRCs and decode Example features lazily."""
    try:
        from tfrecord import example_pb2
        import google_crc32c
    except ImportError as exc:
        raise RuntimeError('Install solvebind[androidcontrol] to read original TFRecords') from exc
    def masked_crc(data: bytes) -> int:
        crc = google_crc32c.value(data)
        return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff
    with gzip.open(path, 'rb') as stream:
        while True:
            length = stream.read(8)
            if not length:
                return
            if len(length) != 8:
                raise ValueError('truncated TFRecord length')
            length_crc = stream.read(4)
            if len(length_crc) != 4 or struct.unpack('<I', length_crc)[0] != masked_crc(length):
                raise ValueError('invalid TFRecord length CRC')
            count = struct.unpack('<Q', length)[0]
            if count > 512 * 1024 * 1024:
                raise ValueError('TFRecord exceeds 512 MiB safety limit')
            data = stream.read(count)
            crc = stream.read(4)
            if len(data) != count or len(crc) != 4:
                raise ValueError('truncated TFRecord payload')
            if struct.unpack('<I', crc)[0] != masked_crc(data):
                raise ValueError('invalid TFRecord payload CRC')
            features = example_pb2.Example.FromString(data).features.feature
            record = {}
            for key, feature in features.items():
                kind = feature.WhichOneof('kind')
                record[key] = list(getattr(feature, kind).value) if kind else []
            yield record


def read_androidcontrol(path: Path, assets: Path) -> Iterator[dict]:
    for features in androidcontrol_records(path):
        required = ('episode_id', 'goal', 'screenshots', 'actions', 'screenshot_widths', 'screenshot_heights')
        if any(key not in features for key in required):
            raise ValueError('AndroidControl missing required features')
        if len(features['episode_id']) != 1 or len(features['goal']) != 1:
            raise ValueError('AndroidControl requires one ID and goal')
        episode_id = safe_id(features['episode_id'][0])
        folder = assets / 'androidcontrol' / episode_id
        folder.mkdir(parents=True, exist_ok=True)
        screenshots = []
        for i, data in enumerate(features['screenshots']):
            image = folder / f'{i:04d}.png'
            if image.exists():
                if image.read_bytes() != data:
                    raise ValueError(f'image collision for episode {episode_id}, frame {i}')
            else:
                image.write_bytes(data)
            screenshots.append(str(image.resolve()))
        yield {'episode_id': episode_id, 'goal': features['goal'][0].decode('utf-8'),
               'screenshots': screenshots,
               'screenshot_widths': features['screenshot_widths'],
               'screenshot_heights': features['screenshot_heights'],
               'actions': [json.loads(v) for v in features['actions']],
               'source_file': path.name}


def safe_id(value: Any) -> str:
    result = str(value)
    if not result or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in result):
        raise ValueError(f'unsafe episode id: {result!r}')
    return result


def map_action(raw: dict, source: str, size: tuple[int, int], space: str,
               input_clear: bool) -> tuple[dict, list[str]]:
    width, height = size
    if source not in {'guiodyssey', 'androidcontrol'}:
        raise ValueError(f'unknown source: {source}')
    if space not in {'pixel', 'norm1000'} or width <= 0 or height <= 0:
        raise ValueError('invalid coordinate space or image size')
    assumptions: list[str] = []
    def point(x: Any, y: Any) -> tuple[int, int]:
        if isinstance(x, bool) or isinstance(y, bool):
            raise ValueError('boolean coordinates are invalid')
        x, y = float(x), float(y)
        source_w, source_h = (1000, 1000) if source == 'guiodyssey' else size
        if not all(math.isfinite(v) for v in (x, y)) or not (0 <= x <= source_w and 0 <= y <= source_h):
            raise ValueError('coordinates outside source screenshot')
        if space == 'norm1000':
            return round(x * 1000 / source_w), round(y * 1000 / source_h)
        return min(width - 1, round(x * width / source_w)), min(height - 1, round(y * height / source_h))
    args: dict[str, Any] = {}
    if source == 'guiodyssey':
        kind, info = raw['action'], raw.get('info', '')
        if kind in ('CLICK', 'LONG_PRESS'):
            keys = {'KEY_HOME': 'home', 'KEY_BACK': 'back', 'KEY_APPSELECT': 'recents'}
            if isinstance(info, str) and info in keys:
                action, args = 'key', {'key': keys[info]}
            else:
                action = 'click' if kind == 'CLICK' else 'long_press'
                args['x'], args['y'] = point(*info[0])
                if len(info) > 1 and info[0] != info[1]:
                    assumptions.append('tap/long-press uses touch point; lift point differs')
        elif kind in ('TEXT', 'TYPE'):
            action, args = 'type', {'text': info, 'clear': input_clear, 'enter': False}
            assumptions.append('input clear policy explicitly configured')
        elif kind == 'SCROLL':
            action = 'drag'
            args['x1'], args['y1'] = point(*info[0])
            args['x2'], args['y2'] = point(*info[1])
            path = raw.get('ps', '')
            if path:
                try:
                    points = ast.literal_eval(path) if isinstance(path, str) else path
                    if not isinstance(points, (list, tuple)) or len(points) < 2:
                        raise ValueError('path needs at least two points')
                    points = [list(point(*xy)) for xy in points]
                    if points[0] != [args['x1'], args['y1']] or points[-1] != [args['x2'], args['y2']]:
                        raise ValueError('path endpoints disagree with info')
                    middle = points[1:-1]
                    if len(middle) > 20:
                        middle = [middle[round(i * (len(middle) - 1) / 19)] for i in range(20)]
                        assumptions.append('gesture waypoints uniformly sampled to 20; timing unavailable')
                    if middle:
                        args['path'] = middle
                except (SyntaxError, TypeError, ValueError) as exc:
                    raise ValueError(f'invalid gesture path: {exc}') from exc
            else:
                assumptions.append('gesture path unavailable; endpoints only')
            assumptions.append('gesture duration uses executor default')
        elif kind in ('COMPLETE', 'INCOMPLETE'):
            action, args = 'finish', {'status': 'complete' if kind == 'COMPLETE' else 'infeasible'}
            if kind == 'INCOMPLETE':
                assumptions.append('human incomplete label mapped to infeasible; no verifier reward')
        else:
            raise ValueError(f'unsupported GUI-Odyssey action: {kind}')
    else:
        kind = raw['action_type']
        action = kind
        if kind in ('click', 'long_press'):
            args['x'], args['y'] = point(raw['x'], raw['y'])
        elif kind == 'input_text':
            action, args = 'type', {'text': raw['text'], 'clear': input_clear, 'enter': False}
            assumptions.append('input clear policy explicitly configured')
        elif kind in ('navigate_home', 'navigate_back'):
            action, args = 'key', {'key': kind.removeprefix('navigate_')}
        elif kind == 'open_app':
            args = {'name': raw['app_name']}
        elif kind == 'scroll':
            args = {'direction': raw['direction'], 'distance': 0.4}
            assumptions.append('scroll direction retained; distance defaults to 0.4, requires replay validation')
        elif kind == 'wait':
            args = {'seconds': raw.get('seconds', 1)}
            if 'seconds' not in raw:
                assumptions.append('missing wait duration defaults to 1 second')
        else:
            raise ValueError(f'unsupported AndroidControl action: {kind}')
    if action == 'long_press':
        assumptions.append('long press duration uses executor default')
    return {'thought': '', 'action': action, 'args': args}, assumptions


def convert_episode(episode: dict, *, source: str, image_root: Path,
                    coordinate_space: str = 'norm1000', history_limit: int = 8,
                    history_images: int = 1, only_complete: bool = True,
                    input_clear: bool = False, split: str = 'unspecified',
                    version: str = 'unspecified') -> list[dict]:
    episode_id = safe_id(episode['episode_id'])
    if source not in {'guiodyssey', 'androidcontrol'} or history_limit < 0 or not 0 <= history_images <= 8:
        raise ValueError('invalid source or history configuration')
    if source == 'guiodyssey':
        steps = episode['steps']
        if not steps or [v['step'] for v in steps] != list(range(len(steps))):
            raise ValueError('non-contiguous GUI-Odyssey steps')
        if episode.get('step_length', len(steps)) != len(steps):
            raise ValueError('step_length does not match steps')
        if steps[-1]['action'] not in {'COMPLETE', 'INCOMPLETE'}:
            raise ValueError('missing explicit terminal label')
        complete = steps[-1]['action'] == 'COMPLETE'
        if only_complete and not complete:
            return []
        instruction = episode['task_info']['instruction']
        frames = [v['screenshot'] for v in steps]
        raw_actions = steps
        terminal = steps[-1]['action']
    else:
        instruction = episode['goal']
        frames, raw_actions = episode['screenshots'], episode['actions']
        if len(frames) != len(raw_actions) + 1:
            raise ValueError('AndroidControl requires N+1 screenshots for N actions')
        complete, terminal = None, None
        if not raw_actions:
            raise ValueError('episode has no actions')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('empty task instruction')
    action_space = ActionSpace(PRIMITIVE_ACTIONS | {'wait', 'finish'},
                               ui_tree=False, coordinate_space=coordinate_space)
    system = build_system_prompt(action_space, memory=False, state=False,
                                 foreground_app=False, history_images=history_images)
    paths, sizes = [], []
    root = image_root.resolve()
    for frame in frames:
        path = Path(frame)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        # JSON inputs are local manifests; absolute paths are intentionally supported.
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            sizes.append(image.size)
        paths.append(str(path))
    for key, axis in (('screenshot_widths', 0), ('screenshot_heights', 1)):
        if key in episode and list(episode[key]) != [size[axis] for size in sizes]:
            raise ValueError(f'{key} disagree with decoded PNG dimensions')
    # Convert the whole episode first: never silently splice out bad steps.
    converted = []
    for index, raw in enumerate(raw_actions):
        value, assumptions = map_action(raw, source, sizes[index], coordinate_space, input_clear)
        validated = action_space.parse(value)
        value['args'] = validated.args
        if value['action'] == 'finish' and index != len(raw_actions) - 1:
            raise ValueError('terminal action before end of episode')
        converted.append((value, assumptions))
    history: list[dict] = []
    samples = []
    for index, (value, assumptions) in enumerate(converted):
        width, height = sizes[index]
        prompt = render_prompt({'instruction': instruction, 'step': index,
                                'width': width, 'height': height,
                                'history': history[-history_limit:] if history_limit else []},
                               RenderConfig(grounding='coordinates', coordinate_space=coordinate_space,
                                            memory=False, state=False, app=False))
        messages = [{'role': 'system', 'content': system}]
        earlier = []
        seen_images = {paths[index]}
        for previous in range(index - 1, max(-1, index - 9), -1):
            if len(earlier) >= history_images:
                break
            if paths[previous] not in seen_images:
                earlier.append(previous)
                seen_images.add(paths[previous])
        earlier.reverse()
        for previous in earlier:
            messages.append({'role': 'user', 'content': [
                {'type': 'text', 'text': f'Earlier screenshot from step {previous}, before your action #{previous}.'},
                {'type': 'image', 'image': paths[previous]}]})
        messages.append({'role': 'user', 'content': [
            {'type': 'image', 'image': paths[index]}, {'type': 'text', 'text': prompt}]})
        messages.append({'role': 'assistant', 'content': canonical_response(value)})
        images = [paths[i] for i in earlier] + [paths[index]]
        samples.append({'id': f'{source}/{episode_id}/{index}', 'benchmark': source,
                        'task_id': episode_id, 'task_type': episode.get('task_info', {}).get('category', ''),
                        'step': index, 'messages': messages, 'images': images,
                        'grounding': 'coordinates', 'coordinate_space': coordinate_space,
                        'episode_success': complete, 'episode_reward': None,
                        'episode_status': 'human_complete' if complete else ('human_incomplete' if complete is False else 'unknown'),
                        'provenance': {'source': source, 'version': version, 'split': split,
                                       'raw_action': raw_actions[index], 'terminal_label': terminal,
                                       'assumptions': assumptions, 'schema_version': 1}})
        history.append({'step': index, 'action': value['action'], 'args': value['args']})
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['androidcontrol', 'guiodyssey'])
    parser.add_argument('paths', nargs='+', help='episode JSON/JSONL or AndroidControl TFRecord files; Odyssey annotations directory')
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('--image-root', required=True, type=Path)
    parser.add_argument('--coordinate-space', choices=['pixel', 'norm1000'], default='norm1000')
    parser.add_argument('--history-limit', type=int, default=8)
    parser.add_argument('--history-images', type=int, choices=range(9), default=1)
    parser.add_argument('--include-incomplete', action='store_true', help='Odyssey: also train human INCOMPLETE termination')
    parser.add_argument('--input-clear', choices=['true', 'false'], default='false')
    parser.add_argument('--split', required=True, help='provenance label; does not perform split filtering')
    parser.add_argument('--version', required=True)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument('--episode-ids', type=Path, help='JSON list of episode IDs to include (official split allowlist)')
    split_group.add_argument('--split-file', type=Path, help='official JSON mapping split names to episode IDs; selects --split')
    parser.add_argument('--limit', type=int, help='maximum selected episodes to inspect')
    args = parser.parse_args(argv)
    if args.history_limit < 0 or (args.limit is not None and args.limit < 1):
        parser.error('history-limit must be nonnegative and limit must be positive')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error('output exists; choose a new output path')
    allowed = None
    if args.episode_ids or args.split_file:
        ids = json.loads((args.episode_ids or args.split_file).read_text(encoding='utf-8'))
        if args.split_file:
            if not isinstance(ids, dict) or args.split not in ids:
                parser.error('split-file must contain the requested --split key')
            ids = ids[args.split]
        if not isinstance(ids, list):
            parser.error('episode-ids must be a JSON list, e.g. the official split IDs')
        allowed = {str(v).removesuffix('.json') for v in ids}
    stats = {'source': args.source, 'version': args.version, 'split': args.split,
             'coordinate_space': args.coordinate_space, 'input_clear': args.input_clear,
             'split_filtered': allowed is not None, 'selected_episodes': 0,
             'exported_episodes': 0, 'filtered_episodes': 0, 'samples': 0, 'rejected': []}
    seen: set[str] = set()
    partial = output.with_suffix(output.suffix + '.partial')
    if partial.exists():
        parser.error('partial output exists; inspect or choose a new output path')
    with partial.open('x', encoding='utf-8') as stream:
        for episode in read_episodes(args.paths, args.source, output.parent / 'assets'):
            episode_id = str(episode.get('episode_id', ''))
            if allowed is not None and episode_id not in allowed:
                continue
            if args.limit is not None and stats['selected_episodes'] >= args.limit:
                break
            stats['selected_episodes'] += 1
            try:
                if episode_id in seen:
                    raise ValueError('duplicate episode ID')
                seen.add(episode_id)
                samples = convert_episode(episode, source=args.source, image_root=args.image_root,
                    coordinate_space=args.coordinate_space, history_limit=args.history_limit,
                    history_images=args.history_images, only_complete=not args.include_incomplete,
                    input_clear=args.input_clear == 'true', split=args.split, version=args.version)
                for sample in samples:
                    stream.write(json.dumps(sample, ensure_ascii=False) + '\n')
                stats['samples'] += len(samples)
                stats['exported_episodes'] += bool(samples)
                stats['filtered_episodes'] += not bool(samples)
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                stats['rejected'].append({'episode_id': episode_id, 'error': str(exc)})
    partial.rename(output)
    output.with_suffix(output.suffix + '.report.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False))
    return 1 if stats['rejected'] or not stats['samples'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
