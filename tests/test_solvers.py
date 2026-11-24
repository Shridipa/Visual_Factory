"""Ground-truth solver behaviour on hand-built scenes."""

from __future__ import annotations

import pytest

from factory.solvers import critical_doors, reachable_within, shortest_transitions
from factory.solvers import solve as primary_solve
from factory.solvers_alt import solve as alternative_solve


def test_shortest_route_counts_the_exit_door(cycle_spec) -> None:
    # A -> B -> D -> exit is three doors; A -> C -> D -> exit is also three.
    assert shortest_transitions(cycle_spec, "A", "E1") == 3


def test_unreachable_exit_returns_minus_one(directed_spec) -> None:
    # The only door is A -> B, so a person in B can never get back to the exit.
    assert shortest_transitions(directed_spec, "B", "E1") == -1


def test_one_way_door_is_honoured_in_the_permitted_direction(directed_spec) -> None:
    assert shortest_transitions(directed_spec, "A", "E1") == 1


def test_one_way_door_can_be_closed_between_solvers(directed_spec) -> None:
    assert primary_solve(
        directed_spec, "one_way_doors", {"start_room": "A", "exit_label": "E1"}
    ) == alternative_solve(
        directed_spec, "one_way_doors", {"start_room": "A", "exit_label": "E1"}
    )


def test_multiple_routes_do_not_inflate_the_answer(cycle_spec) -> None:
    # Two disjoint length-3 routes exist; the answer stays 3.
    assert shortest_transitions(cycle_spec, "A", "E1") == 3
    assert shortest_transitions(cycle_spec, "B", "E1") == 2


def test_critical_door_is_the_only_door_of_a_dead_end_room(chain_spec) -> None:
    assert critical_doors(chain_spec, "A", "E1") == ["D1"]


def test_no_critical_door_in_a_redundant_layout(cycle_spec) -> None:
    assert critical_doors(cycle_spec, "A", "E1") == []


def test_extra_blocked_door_can_sever_the_exit(chain_spec) -> None:
    assert shortest_transitions(chain_spec, "A", "E1", frozenset({"D1"})) == -1
    assert shortest_transitions(chain_spec, "A", "E1", frozenset({"D2"})) == 3


def test_reachable_within_excludes_the_start_room(cycle_spec) -> None:
    assert reachable_within(cycle_spec, "A", 1) == 2  # B and C
    assert reachable_within(cycle_spec, "A", 0) == 0
    assert reachable_within(cycle_spec, "A", 2) == 3  # B, C and D (the exit is not a room)


def test_reachable_within_large_budget_counts_all_rooms(chain_spec) -> None:
    assert reachable_within(chain_spec, "A", 10) == 3


def test_blocked_door_yes_no_classes(chain_spec) -> None:
    severing = primary_solve(
        chain_spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D1"}
    )
    redundant = primary_solve(
        chain_spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D2"}
    )
    assert (severing, redundant) == ("No", "Yes")


def test_multi_floor_route_crosses_the_staircase(multi_floor_spec) -> None:
    # A -> staircase -> C -> D -> exit
    assert shortest_transitions(multi_floor_spec, "A", "E1") == 3
    # B must travel through A; nothing connects B to the room above it.
    assert shortest_transitions(multi_floor_spec, "B", "E1") == 4


def test_blocking_the_only_staircase_disconnects_the_upper_floor(multi_floor_spec) -> None:
    assert shortest_transitions(multi_floor_spec, "A", "E1", frozenset({"D2"})) == -1


def test_identical_coordinates_do_not_connect_floors(multi_floor_spec) -> None:
    assert not any(
        {door.a_room, door.b_room} == {"B", "D"}
        for door in multi_floor_spec.doors
        if door.b_room is not None
    )
    assert shortest_transitions(multi_floor_spec, "B", "E1") > 1


def test_unknown_task_type_raises(cycle_spec) -> None:
    with pytest.raises(KeyError):
        primary_solve(cycle_spec, "teleportation", {"start_room": "A"})


def test_reachable_count_is_zero_for_unknown_start(cycle_spec) -> None:
    assert reachable_within(cycle_spec, "Z", 3) == 0
