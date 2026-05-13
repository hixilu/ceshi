from __future__ import annotations

import math
from collections import Counter

from solver.models import CVRPInstance, EvaluationResult, Solution


CAPACITY_PENALTY = 10_000.0
CUSTOMER_PENALTY = 100_000.0
VEHICLE_PENALTY = 50_000.0


def distance(instance: CVRPInstance, from_id: int, to_id: int) -> float:
    return instance.get_distance(from_id, to_id)


def route_distance(instance: CVRPInstance, route: list[int]) -> float:
    if not route:
        return 0.0
    total = distance(instance, 0, route[0])
    for from_id, to_id in zip(route, route[1:]):
        total += distance(instance, from_id, to_id)
    total += distance(instance, route[-1], 0)
    return total


def route_load(instance: CVRPInstance, route: list[int]) -> int:
    return sum(instance.get_customer(customer_id).demand for customer_id in route)


def evaluate_solution(instance: CVRPInstance, solution: Solution) -> EvaluationResult:
    routes = solution.normalized_routes()
    visited = [customer_id for route in routes for customer_id in route]
    counts = Counter(visited)
    required = set(instance.customer_ids)
    visited_set = set(visited)

    missing_customers = len(required - visited_set)
    duplicate_customers = sum(count - 1 for count in counts.values() if count > 1)
    invalid_customers = len([customer_id for customer_id in visited if customer_id not in required])

    route_loads = tuple(route_load(instance, route) for route in routes)
    capacity_violations = sum(
        max(0, load - instance.vehicle_capacity) for load in route_loads
    )
    vehicle_overuse = max(0, len(routes) - instance.vehicle_count)
    total_distance = sum(route_distance(instance, route) for route in routes)

    penalty = (
        capacity_violations * CAPACITY_PENALTY
        + (missing_customers + duplicate_customers + invalid_customers) * CUSTOMER_PENALTY
        + vehicle_overuse * VEHICLE_PENALTY
    )
    feasible = penalty == 0.0
    objective = total_distance + penalty

    return EvaluationResult(
        objective=objective,
        total_distance=total_distance,
        penalty=penalty,
        feasible=feasible,
        capacity_violations=capacity_violations,
        missing_customers=missing_customers,
        duplicate_customers=duplicate_customers + invalid_customers,
        vehicle_count_used=len(routes),
        route_loads=route_loads,
    )
