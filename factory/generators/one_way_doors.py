"""T5 - one-way doors and directional reasoning."""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import (
    BaseGenerator,
    RejectTask,
    exit_transitions,
    room_path,
    undirected_adjacency,
)


class OneWayDoorsGenerator(BaseGenerator):
    """Directional shortest route: arrows restrict which way a door may be used.

    A door on the undirected route is reversed, so the arrow genuinely changes
    the answer whenever the layout allows it (verified by comparing the
    undirected and directed distances).
    """

    task_type = "one_way_doors"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        self._make_floors(1)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)

        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")

        baseline = self._make_spec(entry.id)
        undirected = exit_transitions(baseline.rooms, baseline.doors, entry.id, "E1")
        if undirected < 2:
            raise RejectTask("route is too short")

        adjacency = undirected_adjacency(baseline.rooms, baseline.doors)
        path = room_path(adjacency, entry.id, exit_room.id)
        if len(path) < 2:
            raise RejectTask("no route to the exit")

        path_doors: list[tuple[Any, str]] = []
        for first, second in zip(path, path[1:]):
            for door in baseline.doors:
                if door.kind == "internal" and {door.a_room, door.b_room} == {first, second}:
                    path_doors.append((door, first))
        if not path_doors:
            raise RejectTask("no door on the discovered route")

        door, from_room = self.rng.choice(path_doors)
        # Point the arrow *against* the direction of travel on the found route.
        reverse = "b_to_a" if door.a_room == from_room else "a_to_b"
        self._set_direction(door, reverse)

        decoys = int(self.knobs["one_way"])
        candidates = [
            other
            for other in self._doors
            if other.kind == "internal" and other.state == "open" and not other.is_one_way
        ]
        self.rng.shuffle(candidates)
        for other in candidates[:decoys]:
            self._set_direction(other, self.rng.choice(["a_to_b", "b_to_a"]))

        spec = self._finish(entry.id)
        directed = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")

        if directed == 0:
            raise RejectTask("degenerate directed route")
        if directed >= 0 and directed < 2:
            raise RejectTask("directed route is too short")
        if directed == undirected and self._attempt < self.max_attempts - 6:
            raise RejectTask("one-way constraint did not change the answer")

        if directed != undirected:
            self._notes.append("arrows change the answer (directional dependency)")
        return spec, {"start_room": entry.id, "exit_label": "E1"}
