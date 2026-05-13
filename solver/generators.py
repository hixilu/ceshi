from __future__ import annotations

import random

from evaluator.cvrp_evaluator import distance
from solver.baselines import (
    clarke_wright_savings_baseline,
    nearest_insertion_baseline,
    regret_insertion_baseline,
    split_by_capacity,
)
from solver.models import CVRPInstance, Solution
from solver.optimizer import LocalSearchOptimizer


class GeneratorAgent:
    def __init__(self, name: str, seed: int = 0) -> None:
        self.name = name
        self.rng = random.Random(seed)

    def generate(self, instance: CVRPInstance) -> Solution:
        if self.name == "random":
            ordered = instance.customer_ids[:]
            self.rng.shuffle(ordered)
        elif self.name == "demand_desc":
            ordered = sorted(
                instance.customer_ids,
                key=lambda customer_id: instance.get_customer(customer_id).demand,
                reverse=True,
            )
        elif self.name == "nearest_depot":
            ordered = sorted(
                instance.customer_ids,
                key=lambda customer_id: distance(instance, 0, customer_id),
            )
        elif self.name == "farthest_depot":
            ordered = sorted(
                instance.customer_ids,
                key=lambda customer_id: distance(instance, 0, customer_id),
                reverse=True,
            )
        elif self.name == "angle_sweep":
            ordered = self._angle_sweep_order(instance)
        elif self.name == "clarke_wright_savings":
            solution = clarke_wright_savings_baseline(instance)
            solution.source = self.name
            return solution
        elif self.name == "nearest_insertion":
            solution = nearest_insertion_baseline(instance)
            solution.source = self.name
            return solution
        elif self.name == "regret_insertion":
            solution = regret_insertion_baseline(instance)
            solution.source = self.name
            return solution
        else:
            raise ValueError(f"Unknown generator: {self.name}")

        solution = split_by_capacity(instance, ordered)
        solution.source = self.name
        return solution

    def _angle_sweep_order(self, instance: CVRPInstance) -> list[int]:
        depot = instance.depot
        return sorted(
            instance.customer_ids,
            key=lambda customer_id: self._angle(
                instance.get_customer(customer_id).x - depot.x,
                instance.get_customer(customer_id).y - depot.y,
            ),
        )

    @staticmethod
    def _angle(x: float, y: float) -> float:
        import math

        return math.atan2(y, x)


def create_default_generators(seed: int = 0) -> list[GeneratorAgent]:
    names = [
        "random",
        "demand_desc",
        "nearest_depot",
        "farthest_depot",
        "angle_sweep",
        "nearest_insertion",
        "regret_insertion",
        "clarke_wright_savings",
        "savings_local_search",
        "worst_arc_lns",
    ]
    generators: list[GeneratorAgent] = []
    for index, name in enumerate(names):
        if name == "savings_local_search":
            generators.append(SavingsLocalSearchAgent(name, seed + index * 17))
        elif name == "worst_arc_lns":
            generators.append(WorstArcLNSAgent(name, seed + index * 17))
        else:
            generators.append(GeneratorAgent(name, seed + index * 17))
    return generators


class SavingsLocalSearchAgent(GeneratorAgent):
    def __init__(self, name: str, seed: int = 0) -> None:
        super().__init__(name, seed)
        self.optimizer = LocalSearchOptimizer(seed + 901)

    def generate(self, instance: CVRPInstance) -> Solution:
        base_solution = clarke_wright_savings_baseline(instance)
        improved = self.optimizer.improve(instance, base_solution, attempts=36)
        improved.source = self.name
        return improved


class WorstArcLNSAgent(GeneratorAgent):
    def __init__(self, name: str, seed: int = 0) -> None:
        super().__init__(name, seed)
        self.optimizer = LocalSearchOptimizer(seed + 1301)

    def generate(self, instance: CVRPInstance) -> Solution:
        seed_solution = clarke_wright_savings_baseline(instance)
        removal_count = 2 if len(instance.customers) <= 30 else 3 if len(instance.customers) <= 80 else 4
        repaired = self.optimizer.destroy_repair(instance, seed_solution, removals=removal_count)
        improved = self.optimizer.improve(instance, repaired, attempts=24 if len(instance.customers) <= 60 else 32)
        improved.source = self.name
        return improved
