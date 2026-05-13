from __future__ import annotations

import math
import random

from evaluator.cvrp_evaluator import distance
from solver.models import CVRPInstance, Solution
from solver.optimizer import LocalSearchOptimizer


def split_by_capacity(instance: CVRPInstance, ordered_customer_ids: list[int]) -> Solution:
    routes: list[list[int]] = []
    route_loads: list[int] = []

    for customer_id in ordered_customer_ids:
        demand = instance.get_customer(customer_id).demand
        if routes and route_loads[-1] + demand <= instance.vehicle_capacity:
            routes[-1].append(customer_id)
            route_loads[-1] += demand
            continue

        if len(routes) < instance.vehicle_count:
            routes.append([customer_id])
            route_loads.append(demand)
            continue

        target = _best_feasible_route_for_append(instance, routes, route_loads, customer_id)
        if target is not None:
            route_index, insert_index = target
            routes[route_index].insert(insert_index, customer_id)
            route_loads[route_index] += demand
            continue

        repacked = _repack_fixed_vehicle_count(instance, [*ordered_customer_ids])
        if repacked is not None:
            return repacked

        lightest_route = min(range(len(routes)), key=lambda index: route_loads[index])
        routes[lightest_route].append(customer_id)
        route_loads[lightest_route] += demand

    return Solution([route for route in routes if route], source="split_by_capacity")


def _best_feasible_route_for_append(
    instance: CVRPInstance,
    routes: list[list[int]],
    route_loads: list[int],
    customer_id: int,
) -> tuple[int, int] | None:
    demand = instance.get_customer(customer_id).demand
    best: tuple[float, int, int] | None = None
    for route_index, route in enumerate(routes):
        if route_loads[route_index] + demand > instance.vehicle_capacity:
            continue
        for insert_index in range(len(route) + 1):
            delta = _route_insertion_cost(instance, route, customer_id, insert_index)
            candidate = (delta, route_index, insert_index)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return None
    _, route_index, insert_index = best
    return route_index, insert_index


def _repack_fixed_vehicle_count(instance: CVRPInstance, customer_ids: list[int]) -> Solution | None:
    routes: list[list[int]] = [[] for _ in range(instance.vehicle_count)]
    route_loads = [0 for _ in range(instance.vehicle_count)]
    ordered = sorted(
        customer_ids,
        key=lambda customer_id: (
            -instance.get_customer(customer_id).demand,
            -distance(instance, 0, customer_id),
        ),
    )

    for customer_id in ordered:
        target = _best_feasible_route_for_append(instance, routes, route_loads, customer_id)
        if target is None:
            return None
        route_index, insert_index = target
        routes[route_index].insert(insert_index, customer_id)
        route_loads[route_index] += instance.get_customer(customer_id).demand

    return Solution([route for route in routes if route], source="fixed_vehicle_repack")


def random_baseline(instance: CVRPInstance, seed: int = 0) -> Solution:
    rng = random.Random(seed)
    customer_ids = instance.customer_ids[:]
    rng.shuffle(customer_ids)
    solution = split_by_capacity(instance, customer_ids)
    solution.source = "random_baseline"
    return solution


def random_repair_baseline(instance: CVRPInstance, seed: int = 0) -> Solution:
    rng = random.Random(seed)
    customer_ids = instance.customer_ids[:]
    rng.shuffle(customer_ids)

    routes: list[list[int]] = [[] for _ in range(instance.vehicle_count)]
    loads = [0 for _ in range(instance.vehicle_count)]

    for customer_id in customer_ids:
        demand = instance.get_customer(customer_id).demand
        feasible_indices = [
            index
            for index, load in enumerate(loads)
            if load + demand <= instance.vehicle_capacity
        ]
        if feasible_indices:
            route_index = rng.choice(feasible_indices)
        else:
            route_index = min(range(instance.vehicle_count), key=lambda index: loads[index])
        routes[route_index].append(customer_id)
        loads[route_index] += demand

    return Solution([route for route in routes if route], source="random_repair_baseline")


def greedy_baseline(instance: CVRPInstance) -> Solution:
    unvisited = set(instance.customer_ids)
    routes: list[list[int]] = []

    for _ in range(instance.vehicle_count):
        route: list[int] = []
        load = 0
        current = 0
        while True:
            feasible_next = [
                customer_id
                for customer_id in unvisited
                if load + instance.get_customer(customer_id).demand <= instance.vehicle_capacity
            ]
            if not feasible_next:
                break
            next_customer = min(
                feasible_next,
                key=lambda customer_id: distance(instance, current, customer_id),
            )
            route.append(next_customer)
            unvisited.remove(next_customer)
            load += instance.get_customer(next_customer).demand
            current = next_customer
        if route:
            routes.append(route)
        if not unvisited:
            break

    if unvisited:
        extra = split_by_capacity(instance, list(unvisited))
        routes.extend(extra.routes)

    return Solution(routes, source="greedy_baseline")


def sweep_baseline(instance: CVRPInstance) -> Solution:
    depot = instance.depot
    ordered_customer_ids = sorted(
        instance.customer_ids,
        key=lambda customer_id: (
            math.atan2(
                instance.get_customer(customer_id).y - depot.y,
                instance.get_customer(customer_id).x - depot.x,
            ),
            distance(instance, depot.id, customer_id),
        ),
    )
    solution = split_by_capacity(instance, ordered_customer_ids)
    solution.source = "sweep_baseline"
    return solution


def clarke_wright_savings_baseline(instance: CVRPInstance) -> Solution:
    depot_id = instance.depot.id
    route_of: dict[int, int] = {}
    routes: dict[int, list[int]] = {}
    route_loads: dict[int, int] = {}

    for customer_id in instance.customer_ids:
        routes[customer_id] = [customer_id]
        route_of[customer_id] = customer_id
        route_loads[customer_id] = instance.get_customer(customer_id).demand

    savings: list[tuple[float, int, int]] = []
    for i_idx, i in enumerate(instance.customer_ids):
        for j in instance.customer_ids[i_idx + 1 :]:
            saving = distance(instance, depot_id, i) + distance(instance, depot_id, j) - distance(instance, i, j)
            savings.append((saving, i, j))
    savings.sort(reverse=True)

    for _, i, j in savings:
        route_i_id = route_of.get(i)
        route_j_id = route_of.get(j)
        if route_i_id is None or route_j_id is None or route_i_id == route_j_id:
            continue

        route_i = routes[route_i_id]
        route_j = routes[route_j_id]
        if not route_i or not route_j:
            continue

        i_is_start = route_i[0] == i
        i_is_end = route_i[-1] == i
        j_is_start = route_j[0] == j
        j_is_end = route_j[-1] == j
        if not (i_is_start or i_is_end) or not (j_is_start or j_is_end):
            continue

        merged: list[int] | None = None
        if i_is_end and j_is_start:
            merged = route_i + route_j
        elif i_is_start and j_is_end:
            merged = route_j + route_i
        elif i_is_start and j_is_start:
            merged = list(reversed(route_i)) + route_j
        elif i_is_end and j_is_end:
            merged = route_i + list(reversed(route_j))

        if merged is None:
            continue

        merged_load = route_loads[route_i_id] + route_loads[route_j_id]
        if merged_load > instance.vehicle_capacity:
            continue

        new_route_id = min(route_i_id, route_j_id)
        old_route_id = max(route_i_id, route_j_id)
        routes[new_route_id] = merged
        route_loads[new_route_id] = merged_load
        for customer_id in merged:
            route_of[customer_id] = new_route_id
        routes.pop(old_route_id, None)
        route_loads.pop(old_route_id, None)

    merged_routes = [route for route in routes.values() if route]
    assigned = {customer_id for route in merged_routes for customer_id in route}
    missing = [customer_id for customer_id in instance.customer_ids if customer_id not in assigned]
    if missing:
        extra = split_by_capacity(instance, missing)
        merged_routes.extend(extra.routes)

    solution = Solution(merged_routes, source="clarke_wright_savings_baseline")
    return solution


def nearest_insertion_baseline(instance: CVRPInstance) -> Solution:
    unassigned = set(instance.customer_ids)
    routes: list[list[int]] = []

    while unassigned and len(routes) < instance.vehicle_count:
        seed_customer = min(unassigned, key=lambda customer_id: distance(instance, 0, customer_id))
        route = [seed_customer]
        load = instance.get_customer(seed_customer).demand
        unassigned.remove(seed_customer)

        while True:
            best_move: tuple[float, int, int] | None = None
            for customer_id in unassigned:
                demand = instance.get_customer(customer_id).demand
                if load + demand > instance.vehicle_capacity:
                    continue
                for insert_index in range(len(route) + 1):
                    delta = _route_insertion_cost(instance, route, customer_id, insert_index)
                    if best_move is None or delta < best_move[0]:
                        best_move = (delta, customer_id, insert_index)
            if best_move is None:
                break
            _, customer_id, insert_index = best_move
            route.insert(insert_index, customer_id)
            load += instance.get_customer(customer_id).demand
            unassigned.remove(customer_id)

        routes.append(route)

    if unassigned:
        extra = split_by_capacity(instance, sorted(unassigned))
        routes.extend(extra.routes)

    return Solution(routes, source="nearest_insertion_baseline")


def regret_insertion_baseline(instance: CVRPInstance) -> Solution:
    unassigned = set(instance.customer_ids)
    routes: list[list[int]] = []

    while unassigned and len(routes) < instance.vehicle_count:
        seed_customer = max(unassigned, key=lambda customer_id: distance(instance, 0, customer_id))
        route = [seed_customer]
        load = instance.get_customer(seed_customer).demand
        unassigned.remove(seed_customer)

        while True:
            best_choice: tuple[float, float, int, int] | None = None
            for customer_id in unassigned:
                demand = instance.get_customer(customer_id).demand
                if load + demand > instance.vehicle_capacity:
                    continue
                insertion_costs: list[tuple[float, int]] = []
                for insert_index in range(len(route) + 1):
                    insertion_costs.append(
                        (_route_insertion_cost(instance, route, customer_id, insert_index), insert_index)
                    )
                insertion_costs.sort(key=lambda item: item[0])
                best_cost, best_index = insertion_costs[0]
                second_cost = insertion_costs[1][0] if len(insertion_costs) > 1 else best_cost
                regret = second_cost - best_cost
                candidate = (regret, -best_cost, customer_id, best_index)
                if best_choice is None or candidate > best_choice:
                    best_choice = candidate
            if best_choice is None:
                break
            _, _, customer_id, insert_index = best_choice
            route.insert(insert_index, customer_id)
            load += instance.get_customer(customer_id).demand
            unassigned.remove(customer_id)

        routes.append(route)

    if unassigned:
        extra = split_by_capacity(instance, sorted(unassigned))
        routes.extend(extra.routes)

    return Solution(routes, source="regret_insertion_baseline")


def _route_insertion_cost(
    instance: CVRPInstance,
    route: list[int],
    customer_id: int,
    insert_index: int,
) -> float:
    prev_id = 0 if insert_index == 0 else route[insert_index - 1]
    next_id = 0 if insert_index == len(route) else route[insert_index]
    return (
        distance(instance, prev_id, customer_id)
        + distance(instance, customer_id, next_id)
        - distance(instance, prev_id, next_id)
    )


def adaptive_lns_baseline(instance: CVRPInstance, seed: int = 0) -> Solution:
    optimizer = LocalSearchOptimizer(seed + 1600)
    customer_count = len(instance.customers)
    rounds = 10 if customer_count <= 30 else 18 if customer_count <= 70 else 24
    intensify_attempts = 28 if customer_count <= 30 else 40 if customer_count <= 70 else 52

    seed_solutions = [
        clarke_wright_savings_baseline(instance),
        nearest_insertion_baseline(instance),
        regret_insertion_baseline(instance),
        sweep_baseline(instance),
        greedy_baseline(instance),
    ]
    best = min(
        (optimizer.improve(instance, solution, attempts=intensify_attempts) for solution in seed_solutions),
        key=lambda candidate: _solution_score(instance, candidate),
    )

    for round_index in range(rounds):
        removals = 2 if customer_count <= 30 else 3 if customer_count <= 80 else 4
        candidate = optimizer.destroy_repair(instance, best, removals=removals)
        candidate = optimizer.improve(
            instance,
            candidate,
            attempts=intensify_attempts + min(12, round_index * 2),
        )
        if _solution_score(instance, candidate) < _solution_score(instance, best):
            best = candidate

    best.source = "adaptive_lns_baseline"
    return best


def multi_start_adaptive_lns_baseline(instance: CVRPInstance, seed: int = 0) -> Solution:
    rng = random.Random(seed + 2000)
    optimizer = LocalSearchOptimizer(seed + 2100)
    customer_count = len(instance.customers)
    restart_count = 4 if customer_count <= 30 else 6 if customer_count <= 80 else 8
    intensify_attempts = 34 if customer_count <= 30 else 48 if customer_count <= 80 else 64

    constructors = [
        clarke_wright_savings_baseline,
        nearest_insertion_baseline,
        regret_insertion_baseline,
        sweep_baseline,
        greedy_baseline,
    ]
    best: Solution | None = None
    best_score = float("inf")

    for restart_index in range(restart_count):
        constructor = constructors[restart_index % len(constructors)]
        seed_solution = constructor(instance)
        if restart_index % 2 == 1:
            ordered = instance.customer_ids[:]
            rng.shuffle(ordered)
            seed_solution = split_by_capacity(instance, ordered)
            seed_solution.source = "randomized_split_seed"

        candidate = optimizer.improve(instance, seed_solution, attempts=intensify_attempts)
        rounds = 8 if customer_count <= 30 else 12 if customer_count <= 80 else 16
        for round_index in range(rounds):
            removals = 2 if customer_count <= 30 else 3 if customer_count <= 80 else 4
            repaired = optimizer.destroy_repair(instance, candidate, removals=removals)
            candidate_round = optimizer.improve(
                instance,
                repaired,
                attempts=intensify_attempts + min(16, round_index * 2),
            )
            if _solution_score(instance, candidate_round) < _solution_score(instance, candidate):
                candidate = candidate_round
        candidate_score = _solution_score(instance, candidate)
        if candidate_score < best_score:
            best = candidate
            best_score = candidate_score

    if best is None:
        best = adaptive_lns_baseline(instance, seed)
    best.source = "multi_start_adaptive_lns_baseline"
    return best


def elite_hybrid_lns_baseline(instance: CVRPInstance, seed: int = 0) -> Solution:
    optimizer = LocalSearchOptimizer(seed + 2600)
    customer_count = len(instance.customers)
    intensify_attempts = 36 if customer_count <= 30 else 52 if customer_count <= 80 else 68
    elite_width = 3 if customer_count <= 30 else 4 if customer_count <= 80 else 5
    rounds = 10 if customer_count <= 30 else 16 if customer_count <= 80 else 20

    seed_solutions = [
        clarke_wright_savings_baseline(instance),
        nearest_insertion_baseline(instance),
        regret_insertion_baseline(instance),
        sweep_baseline(instance),
        greedy_baseline(instance),
        adaptive_lns_baseline(instance, seed + 1),
    ]
    elite = sorted(
        (optimizer.improve(instance, solution, attempts=intensify_attempts) for solution in seed_solutions),
        key=lambda solution: _solution_score(instance, solution),
    )[:elite_width]

    best = elite[0]
    for round_index in range(rounds):
        base = elite[round_index % len(elite)]
        removals = 2 if customer_count <= 30 else 3 if customer_count <= 80 else 4
        candidate = optimizer.destroy_repair(instance, base, removals=removals)
        candidate = optimizer.improve(
            instance,
            candidate,
            attempts=intensify_attempts + min(20, round_index * 2),
        )
        elite.append(candidate)
        elite.sort(key=lambda solution: _solution_score(instance, solution))
        elite = elite[:elite_width]
        if _solution_score(instance, elite[0]) < _solution_score(instance, best):
            best = elite[0]

    best = best.clone(source="elite_hybrid_lns_baseline")
    return best


def _solution_score(instance: CVRPInstance, solution: Solution) -> float:
    total = 0.0
    for route in solution.normalized_routes():
        if not route:
            continue
        total += distance(instance, 0, route[0])
        for from_id, to_id in zip(route, route[1:]):
            total += distance(instance, from_id, to_id)
        total += distance(instance, route[-1], 0)
    return total
