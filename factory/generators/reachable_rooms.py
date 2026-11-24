"""T4 - how many rooms are reachable within N door transitions?"""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import BaseGenerator, RejectTask, room_distances


class ReachableRoomsGenerator(BaseGenerator):
    task_type = "reachable_rooms"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        self._make_floors(1)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)

        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        spec = self._finish(entry.id)

        distances = room_distances(spec.rooms, spec.doors, entry.id)
        if not distances:
            raise RejectTask("start room is isolated")

        # Candidate N values: non-trivial, not the whole floor.
        candidates: list[int] = []
        for steps in range(1, min(max(distances.values()), 6) + 1):
            count = sum(1 for dist in distances.values() if 1 <= dist <= steps)
            if 1 <= count < len(distances):
                candidates.append(steps)
        if not candidates:
            raise RejectTask("no informative transition budget")
        steps = self.rng.choice(candidates)

        return spec, {"start_room": entry.id, "max_transitions": steps}
