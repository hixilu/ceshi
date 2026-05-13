from __future__ import annotations

import random
from dataclasses import dataclass

from evaluator.cvrp_evaluator import evaluate_solution
from solver.generators import GeneratorAgent, create_default_generators
from solver.memory import SolutionMemory
from solver.models import CVRPInstance, EvaluationResult, Solution
from solver.optimizer import LocalSearchOptimizer


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    best_objective: float
    best_distance: float
    feasible: bool
    candidate_count: int
    duplicate_count: int
    generator_weights: dict[str, float]


@dataclass(frozen=True)
class SolverResult:
    best_solution: Solution
    best_evaluation: EvaluationResult
    iteration_count: int
    history: list[IterationRecord]
    evaluated_count: int
    duplicate_count: int
    generator_weights: dict[str, float]
    generator_stats: dict[str, dict[str, float | int]]


@dataclass
class GeneratorStats:
    generated: int = 0
    top_k_hits: int = 0
    improvements: int = 0
    duplicate_count: int = 0
    objective_sum: float = 0.0
    evaluation_count: int = 0

    def average_objective(self) -> float:
        if self.evaluation_count == 0:
            return float("inf")
        return self.objective_sum / self.evaluation_count


class MultiAgentSolver:
    BEST_MUTATION_SOURCE = "best_mutation"
    LOCAL_REFINEMENT_SOURCE = "local_search_refinement"

    def __init__(
        self,
        generators: list[GeneratorAgent] | None = None,
        max_iterations: int = 30,
        top_k: int = 5,
        candidates_per_iteration: int = 20,
        patience: int = 5,
        seed: int = 0,
        use_memory: bool = True,
        use_optimizer: bool = True,
        adaptive_weights: bool = True,
        initial_generator_weights: dict[str, float] | None = None,
        warm_start_solution: Solution | None = None,
        injected_seed_solutions: tuple[Solution, ...] | None = None,
        priority_generator_names: tuple[str, ...] | None = None,
        priority_share: float | None = None,
        optimizer_attempts: int = 80,
    ) -> None:
        self.generators = generators or create_default_generators(seed)
        self.max_iterations = max_iterations
        self.top_k = top_k
        self.candidates_per_iteration = candidates_per_iteration
        self.patience = patience
        self.use_memory = use_memory
        self.use_optimizer = use_optimizer
        self.adaptive_weights = adaptive_weights
        self.optimizer = LocalSearchOptimizer(seed + 999)
        self.optimizer_attempts = optimizer_attempts
        self.memory = SolutionMemory()
        self.rng = random.Random(seed + 2024)
        self.warm_start_solution = warm_start_solution
        self.injected_seed_solutions = tuple(injected_seed_solutions or ())
        self.priority_generator_names = tuple(priority_generator_names or ())
        self.priority_share = priority_share if priority_share is not None else 0.0
        if initial_generator_weights is None:
            self.generator_weights = {
                generator.name: 1.0 / len(self.generators) for generator in self.generators
            }
        else:
            self.generator_weights = {
                generator.name: max(0.0, initial_generator_weights.get(generator.name, 0.0))
                for generator in self.generators
            }
            self._normalize_weights()

    def solve(self, instance: CVRPInstance) -> SolverResult:
        history: list[IterationRecord] = []
        evaluated_count = 0
        duplicate_count = 0
        rounds_without_improvement = 0
        aggregate_stats = {generator.name: GeneratorStats() for generator in self.generators}
        self._apply_warm_start(instance)
        self._apply_injected_seeds(instance)

        for iteration in range(1, self.max_iterations + 1):
            candidates = self._generate_candidates(instance, iteration)
            scored: list[tuple[EvaluationResult, Solution]] = []
            iteration_duplicates = 0
            improved_this_round = False
            stats = {generator.name: GeneratorStats() for generator in self.generators}

            for candidate in candidates:
                source = self._base_source(candidate.source)
                stats.setdefault(source, GeneratorStats()).generated += 1

                if self._is_duplicate(candidate):
                    duplicate_count += 1
                    iteration_duplicates += 1
                    stats[source].duplicate_count += 1
                    continue

                evaluation = evaluate_solution(instance, candidate)
                evaluated_count += 1
                stats[source].objective_sum += evaluation.objective
                stats[source].evaluation_count += 1
                improved = self._remember(candidate, evaluation.objective)
                scored.append((evaluation, candidate))
                if improved:
                    stats[source].improvements += 1
                    improved_this_round = True
                    rounds_without_improvement = 0

            scored.sort(key=lambda item: item[0].objective)
            top_scored = scored[: self.top_k]
            top_candidates = [solution for _, solution in top_scored]
            for _, solution in top_scored:
                stats[self._base_source(solution.source)].top_k_hits += 1

            if self.use_optimizer:
                for solution in top_candidates:
                    improved_solution = self.optimizer.improve(instance, solution, attempts=self.optimizer_attempts)
                    source = self._base_source(improved_solution.source)
                    if self._is_duplicate(improved_solution):
                        duplicate_count += 1
                        iteration_duplicates += 1
                        stats.setdefault(source, GeneratorStats()).duplicate_count += 1
                        continue
                    evaluation = evaluate_solution(instance, improved_solution)
                    evaluated_count += 1
                    stats.setdefault(source, GeneratorStats()).objective_sum += evaluation.objective
                    stats[source].evaluation_count += 1
                    if self._remember(improved_solution, evaluation.objective):
                        stats[source].improvements += 1
                        improved_this_round = True
                        rounds_without_improvement = 0

            if not improved_this_round:
                rounds_without_improvement += 1

            if self.adaptive_weights:
                self._update_generator_weights(stats)
            self._accumulate_stats(aggregate_stats, stats)

            best_solution = self._require_best_solution()
            best_evaluation = evaluate_solution(instance, best_solution)
            history.append(
                IterationRecord(
                    iteration=iteration,
                    best_objective=best_evaluation.objective,
                    best_distance=best_evaluation.total_distance,
                    feasible=best_evaluation.feasible,
                    candidate_count=len(candidates),
                    duplicate_count=iteration_duplicates,
                    generator_weights=dict(self.generator_weights),
                )
            )

            if rounds_without_improvement >= self.patience:
                break

        best_solution = self._require_best_solution()
        best_evaluation = evaluate_solution(instance, best_solution)
        return SolverResult(
            best_solution=best_solution,
            best_evaluation=best_evaluation,
            iteration_count=len(history),
            history=history,
            evaluated_count=evaluated_count,
            duplicate_count=duplicate_count,
            generator_weights=dict(self.generator_weights),
            generator_stats=self._serialize_stats(aggregate_stats),
        )

    def _apply_warm_start(self, instance: CVRPInstance) -> None:
        if self.warm_start_solution is None:
            return
        evaluation = evaluate_solution(instance, self.warm_start_solution)
        self._remember(self.warm_start_solution, evaluation.objective)

    def _apply_injected_seeds(self, instance: CVRPInstance) -> None:
        for solution in self.injected_seed_solutions:
            evaluation = evaluate_solution(instance, solution)
            self._remember(solution, evaluation.objective)

    def _generate_candidates(self, instance: CVRPInstance, iteration: int) -> list[Solution]:
        candidates: list[Solution] = []
        if iteration == 1 and self.warm_start_solution is not None:
            candidates.append(self.warm_start_solution.clone(source="warm_start"))
        priority_slots = self._priority_slot_count(len(candidates))
        for index in range(len(candidates), self.candidates_per_iteration):
            priority_index = index - len(candidates)
            if priority_index < priority_slots:
                generator = self._select_priority_generator(priority_index)
            else:
                generator = self._select_generator(index)
            candidate = generator.generate(instance)
            if (
                self.use_optimizer
                and iteration > 1
                and self.memory.best_solution is not None
                and self._should_inject_best_mutation(instance, iteration, index)
            ):
                candidate = self.optimizer.mutate(instance, self.memory.best_solution)
                candidate.source = self.BEST_MUTATION_SOURCE
            candidates.append(candidate)
        return candidates

    def _should_inject_best_mutation(self, instance: CVRPInstance, iteration: int, index: int) -> bool:
        customer_count = len(instance.customers)
        if customer_count <= 25:
            interval = 3
        elif customer_count <= 60:
            interval = 5
        else:
            interval = 6
        if iteration <= 2:
            interval += 1
        return index % interval == interval - 1

    def _priority_slot_count(self, existing_count: int) -> int:
        if not self.priority_generator_names or self.priority_share <= 0:
            return 0
        available = max(0, self.candidates_per_iteration - existing_count)
        return max(1, round(available * self.priority_share))

    def _select_priority_generator(self, priority_index: int) -> GeneratorAgent:
        if not self.priority_generator_names:
            return self._select_generator(priority_index)
        selected_name = self.priority_generator_names[priority_index % len(self.priority_generator_names)]
        for generator in self.generators:
            if generator.name == selected_name:
                return generator
        return self._select_generator(priority_index)

    def _select_generator(self, index: int) -> GeneratorAgent:
        if not self.adaptive_weights:
            return self.generators[index % len(self.generators)]
        names = [generator.name for generator in self.generators]
        weights = [self.generator_weights[name] for name in names]
        selected_name = self.rng.choices(names, weights=weights, k=1)[0]
        for generator in self.generators:
            if generator.name == selected_name:
                return generator
        return self.generators[0]

    def _update_generator_weights(self, stats: dict[str, GeneratorStats]) -> None:
        scores: dict[str, float] = {}
        finite_objectives = [
            stat.average_objective()
            for stat in stats.values()
            if stat.average_objective() < float("inf")
        ]
        worst_objective = max(finite_objectives) if finite_objectives else 1.0

        for generator in self.generators:
            stat = stats.get(generator.name, GeneratorStats())
            quality_score = 0.0
            if stat.evaluation_count > 0:
                quality_score = max(0.0, worst_objective - stat.average_objective()) / max(
                    worst_objective, 1.0
                )
            hit_score = stat.top_k_hits / max(1, self.top_k)
            improvement_score = stat.improvements
            duplicate_penalty = stat.duplicate_count / max(1, stat.generated)
            scores[generator.name] = max(
                0.05,
                0.4 * quality_score
                + 0.35 * hit_score
                + 0.2 * improvement_score
                + 0.05
                - 0.1 * duplicate_penalty,
            )

        total_score = sum(scores.values())
        if total_score <= 0:
            return
        smoothing = 0.35
        for name, score in scores.items():
            new_weight = score / total_score
            self.generator_weights[name] = (
                1 - smoothing
            ) * self.generator_weights[name] + smoothing * new_weight
        self._normalize_weights()

    def _normalize_weights(self) -> None:
        total = sum(self.generator_weights.values())
        if total <= 0:
            even_weight = 1.0 / len(self.generator_weights)
            for name in self.generator_weights:
                self.generator_weights[name] = even_weight
            return
        for name in self.generator_weights:
            self.generator_weights[name] /= total

    def _accumulate_stats(
        self,
        aggregate_stats: dict[str, GeneratorStats],
        iteration_stats: dict[str, GeneratorStats],
    ) -> None:
        for name, stat in iteration_stats.items():
            target = aggregate_stats.setdefault(name, GeneratorStats())
            target.generated += stat.generated
            target.top_k_hits += stat.top_k_hits
            target.improvements += stat.improvements
            target.duplicate_count += stat.duplicate_count
            target.objective_sum += stat.objective_sum
            target.evaluation_count += stat.evaluation_count

    def _serialize_stats(self, stats: dict[str, GeneratorStats]) -> dict[str, dict[str, float | int]]:
        serialized: dict[str, dict[str, float | int]] = {}
        for name, stat in stats.items():
            average_objective = stat.average_objective()
            serialized[name] = {
                "generated": stat.generated,
                "top_k_hits": stat.top_k_hits,
                "improvements": stat.improvements,
                "duplicate_count": stat.duplicate_count,
                "evaluation_count": stat.evaluation_count,
                "average_objective": 0.0 if average_objective == float("inf") else average_objective,
            }
        return serialized

    def _is_duplicate(self, solution: Solution) -> bool:
        return self.use_memory and self.memory.is_duplicate(solution)

    def _remember(self, solution: Solution, objective: float) -> bool:
        if self.use_memory:
            return self.memory.remember(solution, objective)
        if objective < self.memory.best_objective:
            self.memory.best_objective = objective
            self.memory.best_solution = solution.clone(source=solution.source)
            return True
        return False

    def _base_source(self, source: str) -> str:
        if source.startswith("optimized_") or source.startswith("destroy_repair_"):
            return self.LOCAL_REFINEMENT_SOURCE
        if source.startswith("mutated_") or source == self.BEST_MUTATION_SOURCE:
            return self.BEST_MUTATION_SOURCE
        for generator in self.generators:
            if source == generator.name:
                return generator.name
        return source

    def _require_best_solution(self) -> Solution:
        if self.memory.best_solution is None:
            raise RuntimeError("No solution has been evaluated.")
        return self.memory.best_solution
