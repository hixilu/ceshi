from __future__ import annotations

from solver.models import Solution


class SolutionMemory:
    def __init__(self) -> None:
        self.seen_hashes: set[str] = set()
        self.best_solution: Solution | None = None
        self.best_objective = float("inf")

    def solution_hash(self, solution: Solution) -> str:
        canonical_routes = []
        for route in solution.normalized_routes():
            forward = tuple(route)
            backward = tuple(reversed(route))
            canonical = min(forward, backward)
            canonical_routes.append("-".join(map(str, canonical)))
        canonical_routes.sort()
        return "|".join(canonical_routes)

    def is_duplicate(self, solution: Solution) -> bool:
        return self.solution_hash(solution) in self.seen_hashes

    def remember(self, solution: Solution, objective: float) -> bool:
        self.seen_hashes.add(self.solution_hash(solution))
        if objective < self.best_objective:
            self.best_objective = objective
            self.best_solution = solution.clone(source=solution.source)
            return True
        return False

    def seen_count(self) -> int:
        return len(self.seen_hashes)
