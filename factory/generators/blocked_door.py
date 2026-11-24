"""T2 - does blocking one door cut the exit off?"""

from __future__ import annotations

from typing import Any

from ..spec import SceneSpec
from .base import BaseGenerator, RejectTask, exit_transitions


class BlockedDoorGenerator(BaseGenerator):
    """Yes/No question about the effect of closing a named door.

    Both outcome classes are constructed on purpose: the generator looks for a
    door whose closure really severs the exit ("Yes") and for a redundant door
    whose closure does not ("No"), then picks one class at random.
    """

    task_type = "blocked_door"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        self._make_floors(1)
        per_floor = self._build_rooms()
        self._add_base_doors(per_floor)

        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))

        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")

        if exit_transitions(self._rooms, self._doors, entry.id, "E1") < 0:
            raise RejectTask("exit must be reachable before the hypothetical closure")

        severing: list[str] = []
        redundant: list[str] = []
        for door in self._doors:
            if door.kind != "internal" or door.state != "open":
                continue
            if exit_transitions(
                self._rooms, self._doors, entry.id, "E1", frozenset({door.id})
            ) < 0:
                severing.append(door.id)
            else:
                redundant.append(door.id)
        if not severing and not redundant:
            raise RejectTask("no candidate door for the hypothetical closure")

        prefer_yes = self.rng.random() < 0.5
        options = (severing if prefer_yes else redundant) or (redundant if prefer_yes else severing)
        door_id = self.rng.choice(options)

        spec = self._finish(entry.id)
        self._notes.append(
            "hypothetical closure severs the exit" if door_id in severing else "redundant door closure"
        )
        return spec, {"start_room": entry.id, "exit_label": "E1", "door_id": door_id}
