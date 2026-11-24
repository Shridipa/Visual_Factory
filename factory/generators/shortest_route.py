"""T1 - shortest route to the emergency exit."""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import BaseGenerator, RejectTask, exit_transitions


class ShortestRouteGenerator(BaseGenerator):
    """Minimum number of door transitions from the start room to the exit."""

    task_type = "shortest_route"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        self._make_floors(1)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)

        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))

        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        spec = self._finish(entry.id)

        distance = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")
        if distance < 0:
            raise RejectTask("exit is unreachable")
        if distance < 2:
            raise RejectTask("route is too short to be interesting")

        return spec, {"start_room": entry.id, "exit_label": "E1"}
