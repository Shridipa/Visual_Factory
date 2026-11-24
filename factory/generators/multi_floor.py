"""T6 - multi-floor evacuation through staircases."""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import BaseGenerator, RejectTask, exit_transitions


class MultiFloorGenerator(BaseGenerator):
    """Cross-floor routing: the exit is on floor 0, the person starts on the top floor.

    Floors are only connected through explicit staircase doors, never through
    coordinate coincidence.
    """

    task_type = "multi_floor"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        floor_count = max(2, int(self.knobs["floors"]))
        self._make_floors(floor_count)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)
        self._add_stairs(extra=int(self.knobs["extra_stairs"]))

        exit_room = self._pick_exit_room(0)
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(floor_index=floor_count - 1, exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        self._randomize_one_way(int(self.knobs["one_way"]))
        spec = self._finish(entry.id)

        distance = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")
        if distance < 0:
            raise RejectTask("exit is unreachable from the upper floor")
        if distance < 3:
            raise RejectTask("cross-floor route is too short to test floor integration")

        stairs_on_route = self._stairs_on_shortest_route(spec, entry.id, "E1")
        if stairs_on_route < 1:
            raise RejectTask("route does not use a staircase")

        return spec, {"start_room": entry.id, "exit_label": "E1"}

    @staticmethod
    def _stairs_on_shortest_route(spec: SceneSpec, start: str, exit_label: str) -> int:
        """Count staircase transitions in any shortest route (construction check)."""

        from collections import deque

        exit_rooms = {door.a_room for door in spec.exit_doors if door.exit_label == exit_label}
        adjacency: dict[str, list[tuple[str, bool]]] = {room.id: [] for room in spec.rooms}
        for door in spec.doors:
            if door.state == "blocked" or door.kind == "exit":
                continue
            assert door.b_room is not None
            is_stair = door.kind == "stair"
            if door.direction in ("both", "a_to_b"):
                adjacency[door.a_room].append((door.b_room, is_stair))
            if door.direction in ("both", "b_to_a"):
                adjacency[door.b_room].append((door.a_room, is_stair))

        best: dict[str, int] = {start: 0}
        stairs: dict[str, int] = {start: 0}
        queue: deque[str] = deque([start])
        while queue:
            node = queue.popleft()
            for neighbour, is_stair in adjacency[node]:
                candidate = best[node] + 1
                stair_count = stairs[node] + (1 if is_stair else 0)
                if neighbour not in best or candidate < best[neighbour]:
                    best[neighbour] = candidate
                    stairs[neighbour] = stair_count
                    queue.append(neighbour)
                elif candidate == best[neighbour] and stair_count > stairs[neighbour]:
                    stairs[neighbour] = stair_count
                    queue.append(neighbour)
        return max((stairs[room] for room in exit_rooms if room in stairs), default=0)
