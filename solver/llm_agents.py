from __future__ import annotations

import math
from dataclasses import dataclass

from evaluator.cvrp_evaluator import distance
from solver.models import CVRPInstance, Solution


@dataclass(frozen=True)
class LLMPlan:
    strategy_hint: str
    generator_bias: dict[str, float]
    active_generators: tuple[str, ...] = ()
    priority_generators: tuple[str, ...] = ()
    exploration_level: str = "balanced"
    refinement_policy: str = "balanced"
    savings_priority: str = "medium"
    solver_order: tuple[str, ...] = ("pyvrp", "lkh", "ortools", "internal", "repair")
    solver_time_budget_seconds: dict[str, float] | None = None
    seed_selection_policy: str = "balanced_portfolio"
    elite_merge_policy: str = "route_inheritance"
    repair_schedule: tuple[str, ...] = ("route_inheritance", "segment_exchange", "shaw_removal", "focused_lns")
    acceptance_policy: str = "record_to_record"
    stop_rule: str = "elite_plateau"
    second_pass_recommended: bool = False
    second_pass_confidence: float = 0.0
    selected_agent_roles: tuple[str, ...] = ()
    agent_budget_bias: dict[str, float] | None = None
    avoid_agent_roles: tuple[str, ...] = ()
    agent_rationale: str = ""
    second_pass_role_policy: str = "none"


class LLMPlannerAgent:
    def plan(self, instance: CVRPInstance) -> LLMPlan:
        total_demand = sum(customer.demand for customer in instance.customers)
        load_ratio = total_demand / (instance.vehicle_count * instance.vehicle_capacity)
        demands = [customer.demand for customer in instance.customers]
        avg_demand = sum(demands) / len(demands)
        demand_std = math.sqrt(sum((demand - avg_demand) ** 2 for demand in demands) / max(1, len(demands)))
        demand_cv = demand_std / avg_demand if avg_demand > 1e-9 else 0.0
        depot_distances = [distance(instance, 0, customer.id) for customer in instance.customers]
        dist_mean = sum(depot_distances) / len(depot_distances)
        dist_max = max(depot_distances)
        far_customer_ratio = sum(1 for value in depot_distances if value >= dist_mean * 1.2) / len(depot_distances)
        outer_ring_ratio = sum(1 for value in depot_distances if value >= dist_max * 0.78) / len(depot_distances)
        angles = [
            math.atan2(customer.y - instance.depot.y, customer.x - instance.depot.x)
            for customer in instance.customers
        ]
        if len(angles) > 1:
            ordered_angles = sorted(angles)
            wrapped_gaps = [
                ordered_angles[index + 1] - ordered_angles[index]
                for index in range(len(ordered_angles) - 1)
            ]
            wrapped_gaps.append((ordered_angles[0] + 2 * math.pi) - ordered_angles[-1])
            angular_dispersion = max(wrapped_gaps)
        else:
            angular_dispersion = 0.0

        large_clustered = len(instance.customers) >= 70 and (
            outer_ring_ratio >= 0.30 or angular_dispersion >= 1.55 or far_customer_ratio >= 0.34
        )
        distance_spread = far_customer_ratio >= 0.38 and load_ratio < 0.82
        tight_capacity = load_ratio >= 0.86 or (load_ratio >= 0.80 and demand_cv >= 0.52)

        if large_clustered:
            return LLMPlan(
                "cluster_then_route",
                {
                    "angle_sweep": 0.28,
                    "farthest_depot": 0.16,
                    "clarke_wright_savings": 0.18,
                    "savings_local_search": 0.10,
                    "worst_arc_lns": 0.10,
                    "nearest_insertion": 0.10,
                    "nearest_depot": 0.08,
                },
                active_generators=(
                    "angle_sweep",
                    "farthest_depot",
                    "clarke_wright_savings",
                    "savings_local_search",
                    "worst_arc_lns",
                    "nearest_insertion",
                    "nearest_depot",
                ),
                priority_generators=("clarke_wright_savings", "worst_arc_lns", "savings_local_search"),
                exploration_level="aggressive",
                refinement_policy="balanced",
                savings_priority="high",
            )
        if tight_capacity:
            return LLMPlan(
                "capacity_first",
                {
                    "demand_desc": 0.22,
                    "regret_insertion": 0.16,
                    "angle_sweep": 0.18,
                    "clarke_wright_savings": 0.18,
                    "savings_local_search": 0.12,
                    "worst_arc_lns": 0.10,
                    "farthest_depot": 0.04,
                },
                active_generators=(
                    "demand_desc",
                    "regret_insertion",
                    "angle_sweep",
                    "clarke_wright_savings",
                    "savings_local_search",
                    "worst_arc_lns",
                    "farthest_depot",
                ),
                priority_generators=("regret_insertion", "worst_arc_lns", "clarke_wright_savings"),
                exploration_level="balanced",
                refinement_policy="aggressive",
                savings_priority="high",
            )
        if distance_spread:
            return LLMPlan(
                "distance_priority",
                {
                    "farthest_depot": 0.18,
                    "nearest_depot": 0.16,
                    "angle_sweep": 0.12,
                    "nearest_insertion": 0.12,
                    "regret_insertion": 0.10,
                    "clarke_wright_savings": 0.12,
                    "savings_local_search": 0.10,
                    "worst_arc_lns": 0.10,
                },
                active_generators=(
                    "farthest_depot",
                    "nearest_depot",
                    "angle_sweep",
                    "nearest_insertion",
                    "regret_insertion",
                    "clarke_wright_savings",
                    "savings_local_search",
                    "worst_arc_lns",
                ),
                priority_generators=("nearest_insertion", "clarke_wright_savings", "worst_arc_lns"),
                exploration_level="balanced",
                refinement_policy="balanced",
                savings_priority="medium",
            )
        return LLMPlan(
            "balanced_search",
            {
                "random": 0.14,
                "nearest_depot": 0.14,
                "nearest_insertion": 0.15,
                "regret_insertion": 0.14,
                "angle_sweep": 0.10,
                "clarke_wright_savings": 0.18,
                "savings_local_search": 0.10,
                "worst_arc_lns": 0.08,
            },
            active_generators=(
                "random",
                "nearest_depot",
                "nearest_insertion",
                "regret_insertion",
                "angle_sweep",
                "clarke_wright_savings",
                "savings_local_search",
                "worst_arc_lns",
            ),
            priority_generators=("nearest_insertion", "worst_arc_lns", "clarke_wright_savings"),
            exploration_level="balanced",
            refinement_policy="balanced",
            savings_priority="medium",
        )


class LLMGeneratorAgent:
    def generate(self, instance: CVRPInstance, plan: LLMPlan) -> Solution | None:
        return None
