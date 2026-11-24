"""T3 - critical interior doors.

Two question modes, chosen deterministically from the layout:

``label``
    Exactly one interior door is critical; the answer is that door's label.
``count``
    More than one (or zero) critical interior doors exist; the answer is the
    number of critical doors. The task never silently picks one of several.
"""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import BaseGenerator, RejectTask, critical_door_ids


class CriticalDoorGenerator(BaseGenerator):
    task_type = "critical_door"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        self._make_floors(1)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)

        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        spec = self._finish(entry.id)

        critical = critical_door_ids(spec.rooms, spec.doors, entry.id, "E1")
        mode = "label" if len(critical) == 1 else "count"

        # A single-door answer is only meaningful when there is at least one
        # interior door on the route, and when the exit room does not itself
        # hang off a single door (otherwise the task collapses to "count the
        # doors of the exit room").
        if mode == "label":
            exit_doors = [d for d in spec.doors if d.kind != "exit" and exit_room.id in (d.a_room, d.b_room)]
            if len(exit_doors) < 2 and self._attempt < self.max_attempts // 2:
                raise RejectTask("exit room has a single door, unique answer would be trivial")

        return spec, {"start_room": entry.id, "exit_label": "E1", "mode": mode}
