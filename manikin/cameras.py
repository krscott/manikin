"""Devices that have the page open as cameras for a two-camera recording."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

# A device that hasn't reported for this many seconds is gone.
PRESENCE_TIMEOUT = 5.0


class Role(StrEnum):
    """MAIN controls both cameras, and its video supplies the preview."""

    MAIN = "main"
    SIDE = "side"

    @property
    def other(self) -> "Role":
        return Role.SIDE if self is Role.MAIN else Role.MAIN


@dataclass(frozen=True, kw_only=True)
class Camera:
    device: str
    # What the device says it is doing; "ready" means it can start recording.
    state: str
    seen: float


class Cameras:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._cameras: dict[Role, Camera] = {}
        self._views: dict[Role, bytes] = {}

    def get(self, role: Role) -> Camera | None:
        camera = self._cameras.get(role)
        if camera is None or self._clock() - camera.seen > PRESENCE_TIMEOUT:
            return None
        return camera

    def report(self, role: Role, *, device: str, state: str) -> bool:
        """Record that a device is there; False if another device has the role."""
        current = self.get(role)
        if current is not None and current.device != device:
            return False
        if current is None:
            self._views.pop(role, None)  # From a device that has gone.
        self._cameras[role] = Camera(device=device, state=state, seen=self._clock())
        return True

    def leave(self, role: Role, *, device: str) -> None:
        current = self._cameras.get(role)
        if current is not None and current.device == device:
            del self._cameras[role]
            self._views.pop(role, None)

    def set_view(self, role: Role, jpeg: bytes, *, device: str) -> bool:
        """Keep a camera's latest picture; False if the device isn't that camera."""
        current = self.get(role)
        if current is None or current.device != device:
            return False
        self._views[role] = jpeg
        return True

    def view(self, role: Role) -> bytes | None:
        """The latest picture from a camera that is still there."""
        return self._views.get(role) if self.get(role) else None

    @property
    def ready(self) -> bool:
        cameras = [self.get(role) for role in Role]
        return all(c is not None and c.state == "ready" for c in cameras)
