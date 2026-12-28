"""Device backends. Concrete backends are imported lazily by their users."""

from solvebind.devices.base import Device, Screen

__all__ = ["Device", "Screen"]
