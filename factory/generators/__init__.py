"""Task generators, one per reasoning type (T1-T6)."""

from __future__ import annotations

from .base import BaseGenerator, Built, RejectTask
from .blocked_door import BlockedDoorGenerator
from .critical_door import CriticalDoorGenerator
from .multi_floor import MultiFloorGenerator
from .one_way_doors import OneWayDoorsGenerator
from .reachable_rooms import ReachableRoomsGenerator
from .shortest_route import ShortestRouteGenerator

GENERATORS: dict[str, type[BaseGenerator]] = {
    "shortest_route": ShortestRouteGenerator,
    "blocked_door": BlockedDoorGenerator,
    "critical_door": CriticalDoorGenerator,
    "reachable_rooms": ReachableRoomsGenerator,
    "one_way_doors": OneWayDoorsGenerator,
    "multi_floor": MultiFloorGenerator,
}

__all__ = [
    "GENERATORS",
    "BaseGenerator",
    "Built",
    "RejectTask",
    "ShortestRouteGenerator",
    "BlockedDoorGenerator",
    "CriticalDoorGenerator",
    "ReachableRoomsGenerator",
    "OneWayDoorsGenerator",
    "MultiFloorGenerator",
]
