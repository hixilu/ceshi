from __future__ import annotations

from dataclasses import dataclass

from solver.baselines import clarke_wright_savings_baseline, split_by_capacity
from solver.generators import GeneratorAgent, create_default_generators
from solver.models import CVRPInstance, Solution
from solver.multi_agent_solver import MultiAgentSolver, SolverResult


class FeatureGeneratorAgent(GeneratorAgent):
    def __init__(self, seed: int = 0) -> None:
        super().__init__("feature_policy", seed)

    def generate(self, instance: CVRPInstance) -> Solution:
        depot = instance.depot
        demands = [customer.demand for customer in instance.customers]
        avg_demand = sum(demands) / len(demands)
        demand_ratio = avg_demand / instance.vehicle_capacity

        if len(instance.customers) >= 80:
            ordered = sorted(
                instance.customer_ids,
                key=lambda cid: self._angle(
                    instance.get_customer(cid).x - depot.x,
                    instance.get_customer(cid).y - depot.y,
                ),
            )
        elif demand_ratio > 0.12:
            ordered = sorted(
                instance.customer_ids,
                key=lambda cid: (
                    -instance.get_customer(cid).demand,
                    self._distance_sq(
                        instance.get_customer(cid).x - depot.x,
                        instance.get_customer(cid).y - depot.y,
                    ),
                ),
            )
        else:
            ordered = sorted(
                instance.customer_ids,
                key=lambda cid: self._distance_sq(
                    instance.get_customer(cid).x - depot.x,
                    instance.get_customer(cid).y - depot.y,
                ),
            )
        solution = split_by_capacity(instance, ordered)
        solution.source = self.name
        return solution

    @staticmethod
    def _angle(x: float, y: float) -> float:
        import math

        return math.atan2(y, x)

    @staticmethod
    def _distance_sq(x: float, y: float) -> float:
        return x * x + y * y

@dataclass(frozen=True)
class V4BackboneConfig:
    use_feature_generator: bool = True
    active_generator_names: tuple[str, ...] | None = None
    priority_generator_names: tuple[str, ...] | None = None
    priority_share: float | None = None
    use_teacher_refinement: bool = True
    teacher_iterations_small: int = 10
    teacher_iterations_medium: int = 14
    teacher_iterations_large: int = 8
    teacher_candidates_small: int = 18
    teacher_candidates_medium: int = 24
    teacher_candidates_large: int = 20
    use_medium_second_pass: bool = True
    second_pass_iterations_medium: int = 10
    second_pass_candidates_medium: int = 20
    use_medium_v3_fallback: bool = True
    v3_fallback_iterations_medium: int = 18
    v3_fallback_candidates_medium: int = 28
    injected_seed_solutions: tuple[Solution, ...] = ()
    optimizer_attempts: int = 80


class V4BackboneSolver:
    def __init__(
        self,
        max_iterations: int = 30,
        candidates_per_iteration: int = 24,
        seed: int = 0,
        config: V4BackboneConfig | None = None,
        initial_generator_weights: dict[str, float] | None = None,
        warm_start_solution: Solution | None = None,
    ) -> None:
        self.max_iterations = max_iterations
        self.candidates_per_iteration = candidates_per_iteration
        self.seed = seed
        self.config = config or V4BackboneConfig()
        self.initial_generator_weights = initial_generator_weights
        self.warm_start_solution = warm_start_solution

    def solve(self, instance: CVRPInstance) -> SolverResult:
        generators = create_default_generators(self.seed + 5100)
        if self.config.active_generator_names:
            allowed = set(self.config.active_generator_names)
            generators = [generator for generator in generators if generator.name in allowed]
            if not generators:
                generators = create_default_generators(self.seed + 5100)
        if self.config.use_feature_generator:
            generators = [*generators, FeatureGeneratorAgent(self.seed + 5201)]
        warm_start = self.warm_start_solution or clarke_wright_savings_baseline(instance)
        injected_seeds = [seed.clone(seed.source) for seed in self.config.injected_seed_solutions]

        backbone = MultiAgentSolver(
            generators=generators,
            max_iterations=self.max_iterations,
            top_k=5,
            candidates_per_iteration=self.candidates_per_iteration,
            patience=5,
            seed=self.seed,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            initial_generator_weights=self.initial_generator_weights,
            warm_start_solution=warm_start,
            priority_generator_names=self.config.priority_generator_names,
            priority_share=self.config.priority_share,
            injected_seed_solutions=tuple(injected_seeds),
            optimizer_attempts=self.config.optimizer_attempts,
        )
        result = backbone.solve(instance)

        if self.config.use_teacher_refinement:
            result = self._teacher_refinement(instance, generators, result)

        if self.config.use_medium_second_pass and 30 < len(instance.customers) <= 60:
            result = self._medium_second_pass(instance, generators, result)

        if self.config.use_medium_v3_fallback and 30 < len(instance.customers) <= 60:
            result = self._medium_v3_fallback(instance, result)

        return result

    def _teacher_refinement(
        self,
        instance: CVRPInstance,
        generators: list[GeneratorAgent],
        result: SolverResult,
    ) -> SolverResult:
        if len(instance.customers) <= 30:
            teacher_iterations = self.config.teacher_iterations_small
            teacher_candidates = self.config.teacher_candidates_small
        elif len(instance.customers) <= 60:
            teacher_iterations = self.config.teacher_iterations_medium
            teacher_candidates = self.config.teacher_candidates_medium
        else:
            teacher_iterations = self.config.teacher_iterations_large
            teacher_candidates = self.config.teacher_candidates_large

        teacher = MultiAgentSolver(
            generators=generators,
            max_iterations=teacher_iterations,
            top_k=5,
            candidates_per_iteration=teacher_candidates,
            patience=4,
            seed=self.seed + 10000,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            initial_generator_weights=result.generator_weights,
            warm_start_solution=result.best_solution.clone("v4_backbone_warm_start"),
            optimizer_attempts=self.config.optimizer_attempts,
        )
        refined = teacher.solve(instance)
        if refined.best_evaluation.objective < result.best_evaluation.objective:
            return refined
        return result

    def _medium_second_pass(
        self,
        instance: CVRPInstance,
        generators: list[GeneratorAgent],
        result: SolverResult,
    ) -> SolverResult:
        second_pass = MultiAgentSolver(
            generators=generators,
            max_iterations=self.config.second_pass_iterations_medium,
            top_k=5,
            candidates_per_iteration=self.config.second_pass_candidates_medium,
            patience=4,
            seed=self.seed + 20000,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            initial_generator_weights=result.generator_weights,
            warm_start_solution=result.best_solution.clone("v4_medium_second_pass"),
            optimizer_attempts=self.config.optimizer_attempts,
        )
        refined = second_pass.solve(instance)
        if refined.best_evaluation.objective < result.best_evaluation.objective:
            return refined
        return result

    def _medium_v3_fallback(
        self,
        instance: CVRPInstance,
        result: SolverResult,
    ) -> SolverResult:
        v3_generators = create_default_generators(self.seed + 30000)
        v3_fallback = MultiAgentSolver(
            generators=v3_generators,
            max_iterations=self.config.v3_fallback_iterations_medium,
            top_k=5,
            candidates_per_iteration=self.config.v3_fallback_candidates_medium,
            patience=5,
            seed=self.seed + 30000,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            optimizer_attempts=self.config.optimizer_attempts,
        )
        v3_result = v3_fallback.solve(instance)
        if v3_result.best_evaluation.objective < result.best_evaluation.objective:
            return v3_result
        return result
