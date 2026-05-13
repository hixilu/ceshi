from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from statistics import mean, pstdev
from time import perf_counter

from evaluator.cvrp_evaluator import evaluate_solution, route_distance
from solver.baselines import clarke_wright_savings_baseline
from solver.agent_profiles import (
    _profile_is_reliable,
    avoid_roles_from_profile,
    budget_bias_from_profile,
    classify_agent_bucket,
    load_agent_profile,
    profile_prompt_text,
    recommended_roles_from_profile,
    role_budget_to_generator_bias,
    role_generators,
    select_bucket_profile,
)
from solver.external_baselines import lkh3_cvrp_baseline, ortools_cvrp_baseline, pyvrp_hgs_baseline
from solver.v4_backbone_solver import V4BackboneConfig, V4BackboneSolver
from solver.llm_agents import LLMPlan, LLMPlannerAgent
from solver.models import CVRPInstance, Solution
from solver.generators import create_default_generators
from solver.multi_agent_solver import IterationRecord, SolverResult
from solver.optimizer import LocalSearchOptimizer


@dataclass(frozen=True)
class LLMPlannerLog:
    call_stage: str
    instance_size: int
    vehicle_count: int
    total_demand: int
    load_ratio: float
    size_tag: str
    outer_ring_ratio: float
    angular_dispersion: float
    far_customer_ratio: float
    strategy_hint: str
    generator_bias: dict[str, float]
    active_generators: tuple[str, ...]
    priority_generators: tuple[str, ...]
    exploration_level: str
    refinement_policy: str
    savings_priority: str
    solver_order: tuple[str, ...]
    solver_time_budget_seconds: dict[str, float]
    seed_selection_policy: str
    elite_merge_policy: str
    repair_schedule: tuple[str, ...]
    acceptance_policy: str
    stop_rule: str
    selected_agent_roles: tuple[str, ...]
    agent_budget_bias: dict[str, float]
    avoid_agent_roles: tuple[str, ...]
    agent_rationale: str
    second_pass_role_policy: str
    llm_mode: str
    response_status: str
    llm_prompt: str | None = None
    llm_raw_response: str | None = None


@dataclass(frozen=True)
class V5LearningLog:
    instance_size: int
    scenario_bucket: str
    llm_mode: str
    strategy_hint: str
    objective: float
    best_so_far: float
    improvement_vs_best: float
    reward: float
    blended_bias: dict[str, float]
    memory_snapshot: dict[str, float]
    backbone_snapshot: dict[str, float | int | bool]


@dataclass(frozen=True)
class V5RunSummary:
    requested_llm_mode: str
    actual_llm_mode: str
    api_success: bool
    api_call_count: int
    api_feedback_call_count: int
    api_error_count: int
    max_api_calls: int | None
    used_feedback_coordination: bool
    allowed_api_rule_floor: bool
    allowed_api_baseline_floor: bool
    allowed_v4_warm_start: bool
    allowed_v4_floor_rescue: bool
    used_api_rule_floor: bool
    used_rule_floor_rescue: bool
    used_v4_warm_start: bool
    used_v4_rescue: bool
    used_learning_memory: bool
    used_prior_memory: bool
    raw_v5_search_evaluations: int
    v5_search_evaluations: int
    v4_baseline_evaluations: int
    api_rule_floor_evaluations: int
    total_evaluations_including_rescue: int
    wall_time_seconds: float
    baseline_objective: float
    comparable_v4_objective: float
    baseline_source: str
    used_external_baseline: bool
    coordinated_iterations: int
    coordinated_candidates: int
    priority_share: float
    planned_active_generators: tuple[str, ...]
    planned_priority_generators: tuple[str, ...]
    initial_weight_shift_l1: float
    best_solution_source: str
    external_seed_used: tuple[str, ...]
    pyvrp_seed_objective: float | None
    lkh_seed_objective: float | None
    ortools_seed_objective: float | None
    elite_pool_size: int
    final_source_mix: tuple[str, ...]
    time_split_seconds: dict[str, float]
    api_decision_count: int
    planner_api_time_seconds: float = 0.0
    feedback_api_time_seconds: float = 0.0
    total_api_time_seconds: float = 0.0
    core_search_time_seconds: float = 0.0
    postprocess_time_seconds: float = 0.0
    used_internal_elite_agent_pass: bool = False
    internal_elite_pool_size: int = 0


@dataclass(frozen=True)
class CoordinationCase:
    bucket: str
    llm_mode: str
    structure_signature: dict[str, float | int | bool]
    strategy_hint: str
    active_generators: tuple[str, ...]
    priority_generators: tuple[str, ...]
    exploration_level: str
    refinement_policy: str
    savings_priority: str
    generator_bias: dict[str, float]
    objective: float
    baseline_objective: float
    improvement_ratio: float
    evaluated_count: int
    duplicate_count: int


@dataclass(frozen=True)
class V5Config:
    use_llm_planner: bool = True
    use_deepseek_api: bool = False
    deepseek_api_key: str | None = None
    deepseek_model: str = "deepseek-chat"
    deepseek_trust_env_proxy: bool = False
    v4_backbone_config: V4BackboneConfig | None = None
    learning_rate: float = 0.35
    penalty_rate: float = 0.15
    memory_decay: float = 0.90
    use_learning_memory: bool = True
    use_prior_memory: bool = True
    share_learning_memory: bool = True
    use_feedback_coordination: bool = True
    use_v4_warm_start: bool = False
    use_v4_floor_rescue: bool = False
    use_api_rule_floor: bool = True
    use_api_baseline_floor: bool = True
    allow_baseline_signal: bool = True
    max_api_calls: int | None = None
    memory_group: str = "default"
    adaptive_backbone_strength: float = 0.20
    champion_hybrid: bool = False
    champion_total_budget_seconds: float = 12.0
    champion_solver_time_budget_seconds: dict[str, float] | None = None
    champion_elite_pool_size: int = 6
    champion_record_to_record_gap: float = 0.003
    champion_early_stop_gap: float = 0.005
    use_internal_elite_agent_pass: bool = False
    internal_elite_pool_size: int = 4
    internal_elite_acceptance_policy: str = "strict_improvement"
    internal_elite_relative_gap: float = 0.01
    internal_elite_max_extra_evaluations: int = 120
    internal_elite_max_agent_iterations: int = 3
    internal_elite_max_agent_candidates: int = 10
    internal_elite_max_wall_time_seconds: float = 18.0
    light_postprocess_only: bool = False
    use_agent_profile: bool = False
    agent_profile_path: str = "data/results/agent_profile.json"
    agent_profile_mode: str = "llm"
    agent_profile_strength: float = 0.40


class V5LearningMemory:
    def __init__(self) -> None:
        self.bias_memory_by_mode: dict[str, dict[str, dict[str, float]]] = {"deepseek_api": {}, "rule_fallback": {}}
        self.best_objective_by_mode: dict[str, dict[str, float]] = {"deepseek_api": {}, "rule_fallback": {}}
        self.backbone_adjustment_by_mode: dict[str, dict[str, dict[str, float | bool]]] = {"deepseek_api": {}, "rule_fallback": {}}
        self.case_memory_by_mode: dict[str, dict[str, list[CoordinationCase]]] = {"deepseek_api": {}, "rule_fallback": {}}

    @staticmethod
    def bucket(instance: CVRPInstance) -> str:
        n = len(instance.customers)
        if n <= 30:
            size_bucket = "small"
        elif n <= 60:
            size_bucket = "medium"
        else:
            size_bucket = "large"

        demands = [customer.demand for customer in instance.customers]
        avg_demand = mean(demands)
        demand_std = pstdev(demands) if len(demands) > 1 else 0.0
        demand_cv = demand_std / avg_demand if avg_demand > 1e-9 else 0.0
        load_ratio = sum(demands) / (instance.vehicle_count * instance.vehicle_capacity)

        if load_ratio >= 0.82:
            load_tag = "tight"
        elif load_ratio >= 0.68:
            load_tag = "balanced"
        else:
            load_tag = "loose"

        if demand_cv >= 0.55:
            demand_tag = "hetero"
        elif demand_cv >= 0.30:
            demand_tag = "mixed"
        else:
            demand_tag = "uniform"

        return f"{size_bucket}:{load_tag}:{demand_tag}"

    def get_bias(self, mode: str, bucket: str) -> dict[str, float]:
        return dict(self.bias_memory_by_mode.get(mode, {}).get(bucket, {}))

    def get_best_objective(self, mode: str, bucket: str) -> float | None:
        return self.best_objective_by_mode.get(mode, {}).get(bucket)

    def get_backbone_adjustment(self, mode: str, bucket: str) -> dict[str, float | bool]:
        values = dict(self.backbone_adjustment_by_mode.get(mode, {}).get(bucket, {}))
        if values:
            return values
        return {
            "teacher_scale": 1.0,
            "candidate_scale": 1.0,
            "second_pass_scale": 1.0,
            "use_second_pass": True,
            "use_v3_fallback": True,
            "use_teacher_refinement": True,
        }

    def get_case_examples(
        self,
        mode: str,
        bucket: str,
        structure: dict[str, float | int | bool],
        limit: int = 3,
    ) -> list[CoordinationCase]:
        cases = list(self.case_memory_by_mode.get(mode, {}).get(bucket, []))
        if not cases:
            return []
        ranked = sorted(
            cases,
            key=lambda case: (
                -case.improvement_ratio,
                self._structure_distance(case.structure_signature, structure),
                case.objective,
            ),
        )
        return ranked[:limit]

    def remember_case(
        self,
        mode: str,
        bucket: str,
        structure: dict[str, float | int | bool],
        plan: LLMPlan,
        objective: float,
        baseline_objective: float,
        evaluated_count: int,
        duplicate_count: int,
    ) -> None:
        mode_cases = self.case_memory_by_mode.setdefault(mode, {})
        bucket_cases = list(mode_cases.get(bucket, []))
        denominator = abs(baseline_objective) if abs(baseline_objective) > 1e-9 else 1.0
        improvement_ratio = (baseline_objective - objective) / denominator
        candidate = CoordinationCase(
            bucket=bucket,
            llm_mode=mode,
            structure_signature={
                "outer_ring_ratio": float(structure.get("outer_ring_ratio", 0.0)),
                "angular_dispersion": float(structure.get("angular_dispersion", 0.0)),
                "far_customer_ratio": float(structure.get("far_customer_ratio", 0.0)),
                "demand_cv": float(structure.get("demand_cv", 0.0)),
            },
            strategy_hint=plan.strategy_hint,
            active_generators=plan.active_generators,
            priority_generators=plan.priority_generators,
            exploration_level=plan.exploration_level,
            refinement_policy=plan.refinement_policy,
            savings_priority=plan.savings_priority,
            generator_bias=dict(plan.generator_bias),
            objective=objective,
            baseline_objective=baseline_objective,
            improvement_ratio=improvement_ratio,
            evaluated_count=evaluated_count,
            duplicate_count=duplicate_count,
        )
        bucket_cases.append(candidate)
        deduped: list[CoordinationCase] = []
        seen: set[tuple[str, tuple[str, ...], tuple[str, ...], str, str, str]] = set()
        for case in sorted(
            bucket_cases,
            key=lambda item: (-item.improvement_ratio, item.objective, item.duplicate_count, item.evaluated_count),
        ):
            key = (
                case.strategy_hint,
                case.active_generators,
                case.priority_generators,
                case.exploration_level,
                case.refinement_policy,
                case.savings_priority,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(case)
            if len(deduped) >= 6:
                break
        mode_cases[bucket] = deduped

    def update(
        self,
        mode: str,
        bucket: str,
        bias: dict[str, float],
        objective: float,
        baseline_objective: float,
        learning_rate: float,
        penalty_rate: float,
        decay: float,
    ) -> tuple[float, dict[str, float], dict[str, float | bool]]:
        mode_bias = self.bias_memory_by_mode.setdefault(mode, {})
        mode_best = self.best_objective_by_mode.setdefault(mode, {})
        mode_backbone = self.backbone_adjustment_by_mode.setdefault(mode, {})

        current_bias = dict(mode_bias.get(bucket, {}))
        size_tag = bucket.split(":", 1)[0]
        previous_best = mode_best.get(bucket)
        baseline = baseline_objective
        denominator = abs(baseline) if abs(baseline) > 1e-9 else 1.0
        improvement = baseline - objective
        reward = improvement / denominator
        reward = self._clip(reward, -0.20, 0.20)
        positive_step = learning_rate * max(reward, 0.0)
        negative_step = penalty_rate * 0.35 * abs(reward)

        decayed = {k: v * decay for k, v in current_bias.items()}
        for key, value in bias.items():
            if reward >= 0:
                decayed[key] = max(0.0, decayed.get(key, 0.0) + positive_step * value)
            else:
                decayed[key] = max(0.0, decayed.get(key, 0.0) * (1.0 - negative_step))
        total = sum(decayed.values())
        if total > 0:
            decayed = {k: v / total for k, v in decayed.items()}
        if current_bias and decayed:
            retention = 0.12
            merged_keys = set(current_bias.keys()) | set(decayed.keys())
            retained = {
                key: retention * current_bias.get(key, 0.0) + (1.0 - retention) * decayed.get(key, 0.0)
                for key in merged_keys
            }
            retained_total = sum(retained.values())
            if retained_total > 0:
                decayed = {key: value / retained_total for key, value in retained.items()}
        mode_bias[bucket] = decayed

        if previous_best is None or objective < previous_best:
            mode_best[bucket] = objective

        current_backbone = dict(
            mode_backbone.get(
                bucket,
                {
                    "teacher_scale": 1.0,
                    "candidate_scale": 1.0,
                    "second_pass_scale": 1.0,
                    "use_second_pass": True,
                    "use_v3_fallback": True,
                    "use_teacher_refinement": True,
                },
            )
        )
        current_backbone["teacher_scale"] = self._clip(float(current_backbone["teacher_scale"]) + 0.32 * reward, 0.75, 1.35)
        current_backbone["candidate_scale"] = self._clip(float(current_backbone["candidate_scale"]) + 0.40 * reward, 0.75, 1.40)
        current_backbone["second_pass_scale"] = self._clip(float(current_backbone["second_pass_scale"]) + 0.40 * reward, 0.70, 1.40)

        if reward < -0.08:
            current_backbone["use_second_pass"] = False
        elif reward > 0.03:
            current_backbone["use_second_pass"] = True

        if size_tag == "medium":
            if reward < -0.10:
                current_backbone["use_v3_fallback"] = True
            elif reward > 0.04:
                current_backbone["use_v3_fallback"] = False

        if reward < -0.12:
            current_backbone["use_teacher_refinement"] = False
        elif reward > 0.02:
            current_backbone["use_teacher_refinement"] = True

        mode_backbone[bucket] = current_backbone

        return reward, decayed, current_backbone

    @staticmethod
    def _clip(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))

    @staticmethod
    def _structure_distance(
        left: dict[str, float | int | bool],
        right: dict[str, float | int | bool],
    ) -> float:
        keys = ("outer_ring_ratio", "angular_dispersion", "far_customer_ratio", "demand_cv")
        return sum(abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0))) for key in keys)


class V5LLMGuidedSolver:
    shared_memories: dict[str, V5LearningMemory] = {"default": V5LearningMemory()}

    def __init__(
        self,
        max_iterations: int = 30,
        candidates_per_iteration: int = 24,
        seed: int = 0,
        config: V5Config | None = None,
    ) -> None:
        self.max_iterations = max_iterations
        self.candidates_per_iteration = candidates_per_iteration
        self.seed = seed
        self.config = config or V5Config()
        self.planner = LLMPlannerAgent()
        self.planner_logs: list[LLMPlannerLog] = []
        self.learning_logs: list[V5LearningLog] = []
        self.api_call_count = 0
        self.api_feedback_call_count = 0
        self.api_error_count = 0
        if self.config.share_learning_memory:
            self.learning_memory = self.shared_memories.setdefault(self.config.memory_group, V5LearningMemory())
        else:
            self.learning_memory = V5LearningMemory()
        self.agent_profile = load_agent_profile(self.config.agent_profile_path) if self.config.use_agent_profile else {}
        self.run_summary: V5RunSummary | None = None
        self.planner_api_time_seconds = 0.0
        self.feedback_api_time_seconds = 0.0

    def solve(
        self,
        instance: CVRPInstance,
        baseline_v4_result: SolverResult | None = None,
        baseline_objective: float | None = None,
        instance_path: str | None = None,
    ) -> SolverResult:
        if self.config.champion_hybrid:
            return self._solve_champion_hybrid(
                instance,
                baseline_v4_result=baseline_v4_result,
                baseline_objective=baseline_objective,
                instance_path=instance_path,
            )
        started_at = perf_counter()
        self.api_call_count = 0
        self.api_feedback_call_count = 0
        self.api_error_count = 0
        self.planner_api_time_seconds = 0.0
        self.feedback_api_time_seconds = 0.0
        self.planner_api_time_seconds = 0.0
        self.feedback_api_time_seconds = 0.0
        allow_baseline_signal = self.config.allow_baseline_signal
        if not allow_baseline_signal:
            baseline_v4_result = None
            baseline_objective = None
        used_external_baseline = baseline_v4_result is not None
        plan: LLMPlan | None = None
        llm_raw_response: str | None = None
        llm_prompt: str | None = None
        llm_mode = "disabled"
        used_feedback_coordination = False
        used_api_rule_floor = False
        used_rule_floor_rescue = False
        api_rule_floor_evaluations = 0
        used_v4_warm_start = False
        used_v4_rescue = False
        used_internal_elite_agent_pass = False
        internal_elite_pool_size = 0
        core_search_started_at = 0.0
        core_search_finished_at = 0.0
        postprocess_started_at = 0.0
        postprocess_finished_at = 0.0
        planned_mode = "deepseek_api" if self.config.use_deepseek_api and self.config.deepseek_api_key else "rule_fallback"
        bucket = self.learning_memory.bucket(instance)
        agent_bucket = classify_agent_bucket(instance)
        agent_bucket_profile = select_bucket_profile(self.agent_profile, agent_bucket) if self.config.use_agent_profile else {}
        agent_profile_active = self.config.use_agent_profile and bool(agent_bucket_profile) and _profile_is_reliable(agent_bucket_profile)
        size_tag = bucket.split(":", 1)[0]
        structure_features = self._instance_structure_features(instance)
        memory_bias = self.learning_memory.get_bias(planned_mode, bucket) if self.config.use_prior_memory else {}
        backbone_adjustment = self.learning_memory.get_backbone_adjustment(planned_mode, bucket) if self.config.use_prior_memory else {
            "teacher_scale": 1.0,
            "candidate_scale": 1.0,
            "second_pass_scale": 1.0,
            "use_second_pass": True,
            "use_v3_fallback": True,
            "use_teacher_refinement": True,
        }
        case_examples = (
            self.learning_memory.get_case_examples(planned_mode, bucket, structure_features)
            if self.config.use_prior_memory and size_tag in {"medium", "large"}
            else []
        )
        instance_baseline, baseline_v4_result, baseline_source = self._instance_baseline_bundle(
            instance,
            baseline_v4_result=baseline_v4_result,
            baseline_objective=baseline_objective,
            allow_baseline_signal=allow_baseline_signal,
        )

        if self.config.use_llm_planner:
            if self.config.use_deepseek_api and self.config.deepseek_api_key:
                plan, llm_raw_response, llm_prompt = self._call_deepseek_api(
                    instance,
                    memory_bias,
                    structure_features,
                    case_examples,
                    agent_bucket=agent_bucket,
                    agent_profile_active=agent_profile_active,
                )
                llm_mode = "deepseek_api" if not str(llm_raw_response).startswith("api_error:") else "rule_fallback"
            else:
                plan = self.planner.plan(instance)
                if agent_profile_active:
                    plan = self._apply_agent_profile_plan(plan, agent_bucket_profile, prefer_profile=True)
                plan = self._apply_large_structure_prior(plan, size_tag, structure_features)
                llm_raw_response = "rule_based_fallback"
                llm_prompt = None
                llm_mode = "rule_fallback"

            if llm_mode != planned_mode:
                memory_bias = self.learning_memory.get_bias(llm_mode, bucket) if self.config.use_prior_memory else {}
                backbone_adjustment = self.learning_memory.get_backbone_adjustment(llm_mode, bucket) if self.config.use_prior_memory else backbone_adjustment

            total_demand = sum(c.demand for c in instance.customers)
            total_capacity = instance.vehicle_count * instance.vehicle_capacity
            load_ratio = total_demand / total_capacity

            blend_alpha = self._planner_blend_alpha(size_tag, llm_mode)
            plan = self._apply_large_structure_prior(plan, size_tag, structure_features) if plan else None
            if plan and llm_mode == "deepseek_api":
                plan = self._blend_with_rule_prior(plan, self.planner.plan(instance), size_tag, load_ratio)
            if plan and agent_profile_active:
                plan = self._apply_agent_profile_plan(plan, agent_bucket_profile, prefer_profile=self.config.agent_profile_mode == "rule")
            plan = self._stabilize_coordination_plan(plan, size_tag) if plan else None
            blended_bias = self._blend_weights(memory_bias, plan.generator_bias, alpha=blend_alpha) if plan else memory_bias
            if plan:
                plan = LLMPlan(
                    strategy_hint=plan.strategy_hint,
                    generator_bias=blended_bias,
                    active_generators=plan.active_generators,
                    priority_generators=plan.priority_generators,
                    exploration_level=plan.exploration_level,
                    refinement_policy=plan.refinement_policy,
                    savings_priority=plan.savings_priority,
                    solver_order=plan.solver_order,
                    solver_time_budget_seconds=dict(plan.solver_time_budget_seconds or {}),
                    seed_selection_policy=plan.seed_selection_policy,
                    elite_merge_policy=plan.elite_merge_policy,
                    repair_schedule=plan.repair_schedule,
                    acceptance_policy=plan.acceptance_policy,
                    stop_rule=plan.stop_rule,
                    second_pass_recommended=plan.second_pass_recommended,
                    second_pass_confidence=plan.second_pass_confidence,
                    selected_agent_roles=plan.selected_agent_roles,
                    agent_budget_bias=dict(plan.agent_budget_bias or {}),
                    avoid_agent_roles=plan.avoid_agent_roles,
                    agent_rationale=plan.agent_rationale,
                    second_pass_role_policy=plan.second_pass_role_policy,
                )
                plan = self._stabilize_coordination_plan(plan, size_tag)

            self._record_planner_log(instance, structure_features, size_tag, plan, llm_mode, llm_raw_response, "initial", llm_prompt)

        base_config = self.config.v4_backbone_config or V4BackboneConfig()
        adaptive_config = self._adaptive_backbone_config(base_config, size_tag, llm_mode, backbone_adjustment, plan)
        initial_generator_weights = self._build_initial_generator_weights(plan, adaptive_config, size_tag) if plan else None
        initial_weight_shift_l1 = self._weight_l1_shift(plan.generator_bias, initial_generator_weights) if plan and initial_generator_weights else 0.0
        solver_iterations = self._coordinated_iteration_budget(
            self.max_iterations,
            plan.exploration_level if plan else "balanced",
        )
        solver_candidates = self._coordinated_candidate_budget(
            self.candidates_per_iteration,
            plan.exploration_level if plan else "balanced",
        )
        warm_start_solution = None
        used_v4_warm_start = False
        if baseline_v4_result is not None:
            warm_start_solution, used_v4_warm_start = self._select_initial_warm_start(
                instance=instance,
                plan=plan,
                llm_mode=llm_mode,
                size_tag=size_tag,
                baseline_solution=baseline_v4_result.best_solution,
                baseline_objective=baseline_v4_result.best_evaluation.objective,
            )
        v4_solver = V4BackboneSolver(
            max_iterations=solver_iterations,
            candidates_per_iteration=solver_candidates,
            seed=self.seed,
            config=adaptive_config,
            initial_generator_weights=initial_generator_weights,
            warm_start_solution=warm_start_solution,
        )

        core_search_started_at = perf_counter()
        result = v4_solver.solve(instance)
        if plan and agent_profile_active and llm_mode == "deepseek_api" and self.config.agent_profile_mode == "llm":
            result = self._profile_shadow_selection_pass(
                instance=instance,
                current_result=result,
                original_plan=plan,
                bucket_profile=agent_bucket_profile,
                base_config=base_config,
                size_tag=size_tag,
                backbone_adjustment=backbone_adjustment,
            )
        if (
            plan
            and self.config.use_feedback_coordination
            and llm_mode == "deepseek_api"
            and size_tag == "large"
            and self._should_trigger_feedback_coordination(result, instance_baseline, size_tag, plan, structure_features)
        ):
            feedback_plan, feedback_raw, feedback_prompt = self._call_deepseek_feedback_api(
                instance=instance,
                current_plan=plan,
                current_result=result,
                structure=structure_features,
                baseline_objective=instance_baseline,
                size_tag=size_tag,
            )
            if not str(feedback_raw).startswith("feedback_api_error:"):
                feedback_plan = self._apply_large_structure_prior(feedback_plan, size_tag, structure_features)
                feedback_plan = self._stabilize_coordination_plan(feedback_plan, size_tag)
                self._record_planner_log(instance, structure_features, size_tag, feedback_plan, llm_mode, feedback_raw, "feedback", feedback_prompt)
                result = self._feedback_guided_second_pass(
                    instance=instance,
                    result=result,
                    base_config=base_config,
                    size_tag=size_tag,
                    llm_mode=llm_mode,
                    backbone_adjustment=backbone_adjustment,
                    plan=feedback_plan,
                )
                plan = feedback_plan
                used_feedback_coordination = True
        core_search_finished_at = perf_counter()
        postprocess_started_at = core_search_finished_at
        if plan:
            result = self._decomposition_guided_repair_pass(
                instance=instance,
                result=result,
                plan=plan,
                size_tag=size_tag,
                seed_offset=45200,
            )
            if not (self.config.light_postprocess_only and agent_profile_active):
                result = self._coordination_relaxation_pass(
                    instance=instance,
                    result=result,
                    config=adaptive_config,
                    plan=plan,
                    size_tag=size_tag,
                    seed_offset=47000,
                    candidate_budget=solver_candidates,
                )
                result = self._final_llm_refinement(
                    instance=instance,
                    result=result,
                    plan=plan,
                    size_tag=size_tag,
                    seed_offset=52000,
                )
                result, used_internal_elite_agent_pass, internal_elite_pool_size = self._internal_elite_agent_pass(
                    instance=instance,
                    result=result,
                    base_config=base_config,
                    llm_mode=llm_mode,
                    backbone_adjustment=backbone_adjustment,
                    plan=plan,
                    size_tag=size_tag,
                    seed_offset=58600,
                )
                result = self._champion_agent_pass(
                    instance=instance,
                    result=result,
                    base_config=base_config,
                    size_tag=size_tag,
                    llm_mode=llm_mode,
                    backbone_adjustment=backbone_adjustment,
                    plan=plan,
                )
            if baseline_v4_result is not None and (
                self.config.use_v4_floor_rescue or (llm_mode == "deepseek_api" and self.config.use_api_baseline_floor)
            ):
                result, used_v4_rescue = self._v4_floor_rescue(
                    result=result,
                    baseline_result=baseline_v4_result,
                )
        postprocess_finished_at = perf_counter()

        api_guided_result = result
        raw_v5_search_evaluations = api_guided_result.evaluated_count
        if plan and llm_mode == "deepseek_api" and self.config.use_api_rule_floor and baseline_v4_result is not None:
            result, used_rule_floor_rescue, api_rule_floor_evaluations = self._api_rule_floor_pass(
                instance=instance,
                result=result,
                base_config=base_config,
                baseline_v4_result=baseline_v4_result,
                baseline_objective=instance_baseline,
            )
            used_api_rule_floor = True

        learning_result = api_guided_result if used_api_rule_floor else result
        if plan and self.config.use_learning_memory:
            baseline = instance_baseline
            improvement_vs_best = baseline - learning_result.best_evaluation.objective
            reward, memory_snapshot, backbone_snapshot = self.learning_memory.update(
                mode=llm_mode,
                bucket=bucket,
                bias=plan.generator_bias,
                objective=learning_result.best_evaluation.objective,
                baseline_objective=baseline,
                learning_rate=self.config.learning_rate,
                penalty_rate=self.config.penalty_rate,
                decay=self.config.memory_decay,
            )
            self.learning_logs.append(
                V5LearningLog(
                    instance_size=len(instance.customers),
                    scenario_bucket=bucket,
                    llm_mode=llm_mode,
                    strategy_hint=plan.strategy_hint,
                    objective=learning_result.best_evaluation.objective,
                    best_so_far=self.learning_memory.get_best_objective(llm_mode, bucket) or learning_result.best_evaluation.objective,
                    improvement_vs_best=improvement_vs_best,
                    reward=reward,
                    blended_bias=plan.generator_bias,
                    memory_snapshot=memory_snapshot,
                    backbone_snapshot=backbone_snapshot,
                )
            )
            self.learning_memory.remember_case(
                mode=llm_mode,
                bucket=bucket,
                structure=structure_features,
                plan=plan,
                objective=learning_result.best_evaluation.objective,
                baseline_objective=baseline,
                evaluated_count=learning_result.evaluated_count,
                duplicate_count=learning_result.duplicate_count,
            )

        v5_search_evaluations = result.evaluated_count
        used_v4_baseline_signal = (
            used_v4_warm_start
            or used_v4_rescue
            or self.config.use_learning_memory
            or (self.config.use_feedback_coordination and llm_mode == "deepseek_api" and size_tag in {"medium", "large"})
            or (self.config.use_api_baseline_floor and llm_mode == "deepseek_api")
        )
        v4_baseline_evaluations = baseline_v4_result.evaluated_count if used_v4_baseline_signal and baseline_v4_result is not None else 0
        self.run_summary = V5RunSummary(
            requested_llm_mode=planned_mode,
            actual_llm_mode=llm_mode,
            api_success=planned_mode == "deepseek_api" and llm_mode == "deepseek_api",
            api_call_count=self.api_call_count,
            api_feedback_call_count=self.api_feedback_call_count,
            api_error_count=self.api_error_count,
            max_api_calls=self.config.max_api_calls,
            used_feedback_coordination=used_feedback_coordination,
            allowed_api_rule_floor=self.config.use_api_rule_floor and llm_mode == "deepseek_api",
            allowed_api_baseline_floor=self.config.use_api_baseline_floor and llm_mode == "deepseek_api",
            allowed_v4_warm_start=self.config.use_v4_warm_start,
            allowed_v4_floor_rescue=self.config.use_v4_floor_rescue,
            used_api_rule_floor=used_api_rule_floor,
            used_rule_floor_rescue=used_rule_floor_rescue,
            used_v4_warm_start=used_v4_warm_start,
            used_v4_rescue=used_v4_rescue,
            used_learning_memory=self.config.use_learning_memory,
            used_prior_memory=self.config.use_prior_memory,
            raw_v5_search_evaluations=raw_v5_search_evaluations,
            v5_search_evaluations=v5_search_evaluations,
            v4_baseline_evaluations=v4_baseline_evaluations,
            api_rule_floor_evaluations=api_rule_floor_evaluations,
            total_evaluations_including_rescue=raw_v5_search_evaluations + api_rule_floor_evaluations + v4_baseline_evaluations,
            wall_time_seconds=perf_counter() - started_at,
            planner_api_time_seconds=round(self.planner_api_time_seconds, 6),
            feedback_api_time_seconds=round(self.feedback_api_time_seconds, 6),
            total_api_time_seconds=round(self.planner_api_time_seconds + self.feedback_api_time_seconds, 6),
            core_search_time_seconds=round(max(0.0, core_search_finished_at - core_search_started_at), 6),
            postprocess_time_seconds=round(max(0.0, postprocess_finished_at - postprocess_started_at), 6),
            baseline_objective=instance_baseline,
            comparable_v4_objective=baseline_v4_result.best_evaluation.objective if baseline_v4_result is not None else 0.0,
            baseline_source=baseline_source,
            used_external_baseline=used_external_baseline,
            coordinated_iterations=solver_iterations,
            coordinated_candidates=solver_candidates,
            priority_share=adaptive_config.priority_share or 0.0,
            planned_active_generators=tuple(adaptive_config.active_generator_names or ()),
            planned_priority_generators=tuple(adaptive_config.priority_generator_names or ()),
            initial_weight_shift_l1=round(initial_weight_shift_l1, 6),
            best_solution_source=result.best_solution.source,
            external_seed_used=(),
            pyvrp_seed_objective=None,
            lkh_seed_objective=None,
            ortools_seed_objective=None,
            elite_pool_size=0,
            final_source_mix=(result.best_solution.source,),
            time_split_seconds={},
            api_decision_count=self.api_call_count,
            used_internal_elite_agent_pass=used_internal_elite_agent_pass if plan else False,
            internal_elite_pool_size=internal_elite_pool_size if plan else 0,
        )
        return result

    def _solve_champion_hybrid(
        self,
        instance: CVRPInstance,
        baseline_v4_result: SolverResult | None = None,
        baseline_objective: float | None = None,
        instance_path: str | None = None,
    ) -> SolverResult:
        started_at = perf_counter()
        self.api_call_count = 0
        self.api_feedback_call_count = 0
        self.api_error_count = 0
        allow_baseline_signal = self.config.allow_baseline_signal
        if not allow_baseline_signal:
            baseline_v4_result = None
            baseline_objective = None

        bucket = self.learning_memory.bucket(instance)
        size_tag = bucket.split(":", 1)[0]
        structure_features = self._instance_structure_features(instance)
        rule_plan = self.planner.plan(instance)
        planned_mode = (
            "deepseek_api"
            if self.config.use_deepseek_api
            and self.config.deepseek_api_key
            and self._should_use_champion_api(rule_plan, size_tag, structure_features)
            else "rule_fallback"
        )
        memory_bias = self.learning_memory.get_bias(planned_mode, bucket) if self.config.use_prior_memory else {}
        backbone_adjustment = self.learning_memory.get_backbone_adjustment(planned_mode, bucket) if self.config.use_prior_memory else {
            "teacher_scale": 1.0,
            "candidate_scale": 1.0,
            "second_pass_scale": 1.0,
            "use_second_pass": True,
            "use_v3_fallback": True,
            "use_teacher_refinement": True,
        }
        case_examples = (
            self.learning_memory.get_case_examples(planned_mode, bucket, structure_features)
            if self.config.use_prior_memory and size_tag in {"medium", "large"}
            else []
        )
        instance_baseline, baseline_v4_result, baseline_source = self._instance_baseline_bundle(
            instance,
            baseline_v4_result=baseline_v4_result,
            baseline_objective=baseline_objective,
            allow_baseline_signal=allow_baseline_signal,
        )

        llm_mode = "rule_fallback"
        llm_raw_response: str | None = "rule_based_fallback"
        llm_prompt: str | None = None
        plan = rule_plan
        if self.config.use_llm_planner:
            if planned_mode == "deepseek_api":
                plan, llm_raw_response, llm_prompt = self._call_deepseek_api(
                    instance,
                    memory_bias,
                    structure_features,
                    case_examples,
                )
                llm_mode = "deepseek_api" if not str(llm_raw_response).startswith("api_error:") else "rule_fallback"
            else:
                llm_mode = "rule_fallback"
            if llm_mode != planned_mode:
                memory_bias = self.learning_memory.get_bias(llm_mode, bucket) if self.config.use_prior_memory else {}
                backbone_adjustment = self.learning_memory.get_backbone_adjustment(llm_mode, bucket) if self.config.use_prior_memory else backbone_adjustment

        load_ratio = sum(c.demand for c in instance.customers) / max(1, instance.vehicle_count * instance.vehicle_capacity)
        plan = self._apply_large_structure_prior(plan, size_tag, structure_features)
        if llm_mode == "deepseek_api":
            plan = self._blend_with_rule_prior(plan, self.planner.plan(instance), size_tag, load_ratio)
        plan = replace(
            self._stabilize_coordination_plan(plan, size_tag),
            generator_bias=self._blend_weights(memory_bias, plan.generator_bias, alpha=self._planner_blend_alpha(size_tag, llm_mode)),
        )
        self._record_planner_log(instance, structure_features, size_tag, plan, llm_mode, llm_raw_response, "initial", llm_prompt)

        total_budget = max(1.0, float(self.config.champion_total_budget_seconds))
        deadline = perf_counter() + total_budget
        time_split = self._champion_time_split(plan)
        elite_limit = max(3, self.config.champion_elite_pool_size)
        elite: list[tuple] = []
        seen_signatures: dict[tuple[tuple[int, ...], ...], int] = {}
        history: list[IterationRecord] = []
        evaluated_count = 0
        duplicate_count = 0
        internal_weights: dict[str, float] = {}
        internal_stats: dict[str, dict[str, float | int]] = {}
        external_seed_used: list[str] = []
        pyvrp_seed_objective: float | None = None
        lkh_seed_objective: float | None = None
        ortools_seed_objective: float | None = None

        def add_history(iteration: int, candidate_count: int) -> None:
            if not elite:
                return
            best_eval, _ = elite[0]
            history.append(
                IterationRecord(
                    iteration=iteration,
                    best_objective=best_eval.objective,
                    best_distance=best_eval.total_distance,
                    feasible=best_eval.feasible,
                    candidate_count=candidate_count,
                    duplicate_count=duplicate_count,
                    generator_weights=dict(internal_weights),
                )
            )

        if baseline_v4_result is not None:
            improved, duplicate_hit = self._champion_insert_elite(
                elite,
                seen_signatures,
                baseline_v4_result.best_solution.clone("champion_v4_seed"),
                baseline_v4_result.best_evaluation,
                elite_limit,
            )
            duplicate_count += 1 if duplicate_hit else 0

        stage_iteration = 0
        for solver_name in self._champion_solver_order(plan):
            if perf_counter() >= deadline:
                break
            if solver_name in {"internal", "repair"}:
                continue
            budget_seconds = time_split.get(solver_name, 0.0)
            if budget_seconds <= 0.0:
                continue
            stage_result = self._champion_external_seed(
                solver_name=solver_name,
                instance=instance,
                instance_path=instance_path,
                budget_seconds=budget_seconds,
            )
            if stage_result is None:
                continue
            if stage_result.method == "PyVRP HGS" and stage_result.evaluation is not None:
                pyvrp_seed_objective = stage_result.evaluation.objective
            elif stage_result.method == "LKH-3" and stage_result.evaluation is not None:
                lkh_seed_objective = stage_result.evaluation.objective
            elif stage_result.method == "OR-Tools GLS" and stage_result.evaluation is not None:
                ortools_seed_objective = stage_result.evaluation.objective

            if stage_result.solution is None or stage_result.evaluation is None:
                continue
            evaluated_count += 1
            external_seed_used.append(stage_result.method)
            _, duplicate_hit = self._champion_insert_elite(
                elite,
                seen_signatures,
                stage_result.solution.clone(stage_result.solution.source),
                stage_result.evaluation,
                elite_limit,
            )
            duplicate_count += 1 if duplicate_hit else 0
            stage_iteration += 1
            add_history(stage_iteration, 1)

        base_config = self.config.v4_backbone_config or V4BackboneConfig()
        adaptive_config = self._adaptive_backbone_config(base_config, size_tag, llm_mode, backbone_adjustment, plan)
        initial_generator_weights = self._build_initial_generator_weights(plan, adaptive_config, size_tag)
        initial_weight_shift_l1 = self._weight_l1_shift(plan.generator_bias, initial_generator_weights)

        internal_budget = time_split.get("internal", 0.0)
        internal_iterations = 0
        internal_candidates = 0
        if elite and pyvrp_seed_objective is not None and elite[0][0].objective <= pyvrp_seed_objective + 1e-9:
            strong_floor = min(
                value
                for value in [
                    pyvrp_seed_objective,
                    lkh_seed_objective if lkh_seed_objective is not None else float("inf"),
                    ortools_seed_objective if ortools_seed_objective is not None else float("inf"),
                    baseline_v4_result.best_evaluation.objective if baseline_v4_result is not None else float("inf"),
                ]
            )
            if elite[0][0].objective <= strong_floor + 1e-9:
                internal_budget = 0.0

        if perf_counter() < deadline and internal_budget > 0.0:
            champion_names = self._champion_generators(plan, size_tag)
            focused_config = replace(
                adaptive_config,
                active_generator_names=champion_names,
                priority_generator_names=champion_names[:3],
                priority_share=0.60 if size_tag == "large" else 0.56 if size_tag == "medium" else 0.50,
                use_feature_generator=False if plan.savings_priority in {"medium", "high"} else adaptive_config.use_feature_generator,
            )
            internal_weights = {
                name: value for name, value in initial_generator_weights.items()
                if name in set(champion_names)
            }
            total_internal_weight = sum(internal_weights.values())
            if total_internal_weight > 0:
                internal_weights = {
                    name: value / total_internal_weight for name, value in internal_weights.items()
                }
            internal_iterations = 3 if internal_budget < 1.0 else 4 if size_tag == "small" else 5 if size_tag == "medium" else 6
            internal_candidates = 10 if internal_budget < 1.0 else 12 if size_tag == "small" else 14 if size_tag == "medium" else 16
            warm_start_solution = elite[0][1].clone("champion_internal_warm_start") if elite else None
            internal_solver = V4BackboneSolver(
                max_iterations=internal_iterations,
                candidates_per_iteration=internal_candidates,
                seed=self.seed + 78100,
                config=focused_config,
                initial_generator_weights=internal_weights or None,
                warm_start_solution=warm_start_solution,
            )
            internal_result = internal_solver.solve(instance)
            evaluated_count += internal_result.evaluated_count
            duplicate_count += internal_result.duplicate_count
            internal_stats = internal_result.generator_stats
            _, duplicate_hit = self._champion_insert_elite(
                elite,
                seen_signatures,
                internal_result.best_solution.clone("champion_internal_seed"),
                internal_result.best_evaluation,
                elite_limit,
            )
            duplicate_count += 1 if duplicate_hit else 0
            stage_iteration += 1
            add_history(stage_iteration, internal_candidates)

        optimizer = LocalSearchOptimizer(self.seed + 84500)
        repair_round = 0
        plateau_rounds = 0
        best_reference = pyvrp_seed_objective
        repair_budget = time_split.get("repair", 0.0)
        if elite and pyvrp_seed_objective is not None and elite[0][0].objective <= pyvrp_seed_objective + 1e-9:
            repair_budget = 0.0
        while elite and perf_counter() < deadline and repair_budget > 0.0:
            remaining = deadline - perf_counter()
            if remaining <= 0.15:
                break

            incumbent_eval, incumbent_solution = elite[0]
            round_improved = False
            candidate_specs: list[tuple[Solution, int]] = []

            if "route_inheritance" in plan.repair_schedule and len(elite) >= 2:
                for _, partner_solution in elite[1:min(len(elite), 3)]:
                    inherited = optimizer.route_inheritance_crossover(instance, incumbent_solution, partner_solution)
                    inherited.source = f"champion_route_inheritance_{incumbent_solution.source}_{partner_solution.source}"
                    candidate_specs.append((inherited, 1))

            if "segment_exchange" in plan.repair_schedule:
                exchanged = optimizer.segment_exchange(
                    instance,
                    incumbent_solution,
                    attempts=6 if size_tag == "small" else 8 if size_tag == "medium" else 10,
                    max_segment_length=2 if size_tag == "small" else 3,
                )
                exchanged.source = f"champion_segment_exchange_{incumbent_solution.source}"
                candidate_specs.append((exchanged, 10))

            if "shaw_removal" in plan.repair_schedule:
                related = optimizer.related_destroy_repair(
                    instance,
                    incumbent_solution,
                    removals=2 if size_tag == "small" else 3 if size_tag == "medium" else 4,
                )
                related.source = f"champion_related_repair_{incumbent_solution.source}"
                candidate_specs.append((related, 4))

            if "focused_lns" in plan.repair_schedule:
                focus_route_indices = self._focus_route_indices(
                    instance,
                    incumbent_solution,
                    incumbent_eval,
                    plan,
                    size_tag,
                )
                if focus_route_indices:
                    removals = self._focused_repair_removals(incumbent_solution, focus_route_indices, plan, size_tag)
                    focused_seed = optimizer.focused_destroy_repair(
                        instance,
                        incumbent_solution,
                        focus_route_indices=focus_route_indices,
                        removals=removals,
                    )
                    focused_solution = optimizer.improve(
                        instance,
                        focused_seed,
                        attempts=10 if size_tag == "small" else 14 if size_tag == "medium" else 18,
                    )
                    focused_solution.source = f"champion_focused_lns_{incumbent_solution.source}"
                    candidate_specs.append((focused_solution, 19 if size_tag == "large" else 15))

            for candidate_solution, extra_evaluations in candidate_specs:
                if perf_counter() >= deadline:
                    break
                candidate_evaluation = evaluate_solution(instance, candidate_solution)
                evaluated_count += extra_evaluations
                if not candidate_evaluation.feasible:
                    continue
                if not self._champion_accept_candidate(incumbent_eval.objective, candidate_evaluation.objective, plan):
                    continue
                improved, duplicate_hit = self._champion_insert_elite(
                    elite,
                    seen_signatures,
                    candidate_solution,
                    candidate_evaluation,
                    elite_limit,
                )
                duplicate_count += 1 if duplicate_hit else 0
                round_improved = round_improved or improved

            repair_round += 1
            stage_iteration += 1
            add_history(stage_iteration, len(candidate_specs))
            plateau_rounds = 0 if round_improved else plateau_rounds + 1
            if plan.stop_rule == "budget_only":
                continue
            if plan.stop_rule == "pyvrp_near_match" and best_reference is not None and elite:
                if elite[0][0].objective <= best_reference * (1.0 + self.config.champion_early_stop_gap):
                    break
            if plateau_rounds >= 2:
                break

        if not elite:
            fallback = baseline_v4_result or V4BackboneSolver(seed=self.seed + 91000).solve(instance)
            result = fallback
        else:
            best_evaluation, best_solution = elite[0]
            result = SolverResult(
                best_solution=best_solution,
                best_evaluation=best_evaluation,
                iteration_count=len(history),
                history=history,
                evaluated_count=evaluated_count,
                duplicate_count=duplicate_count,
                generator_weights=dict(internal_weights),
                generator_stats=dict(internal_stats),
            )

        self.run_summary = V5RunSummary(
            requested_llm_mode=planned_mode,
            actual_llm_mode=llm_mode,
            api_success=planned_mode == "deepseek_api" and llm_mode == "deepseek_api",
            api_call_count=self.api_call_count,
            api_feedback_call_count=self.api_feedback_call_count,
            api_error_count=self.api_error_count,
            max_api_calls=self.config.max_api_calls,
            used_feedback_coordination=False,
            allowed_api_rule_floor=False,
            allowed_api_baseline_floor=False,
            allowed_v4_warm_start=False,
            allowed_v4_floor_rescue=False,
            used_api_rule_floor=False,
            used_rule_floor_rescue=False,
            used_v4_warm_start=False,
            used_v4_rescue=False,
            used_learning_memory=self.config.use_learning_memory,
            used_prior_memory=self.config.use_prior_memory,
            raw_v5_search_evaluations=result.evaluated_count,
            v5_search_evaluations=result.evaluated_count,
            v4_baseline_evaluations=0,
            api_rule_floor_evaluations=0,
            total_evaluations_including_rescue=result.evaluated_count,
            wall_time_seconds=perf_counter() - started_at,
            planner_api_time_seconds=round(self.planner_api_time_seconds, 6),
            feedback_api_time_seconds=round(self.feedback_api_time_seconds, 6),
            total_api_time_seconds=round(self.planner_api_time_seconds + self.feedback_api_time_seconds, 6),
            core_search_time_seconds=round(max(0.0, total_budget), 6),
            postprocess_time_seconds=0.0,
            baseline_objective=instance_baseline,
            comparable_v4_objective=baseline_v4_result.best_evaluation.objective if baseline_v4_result is not None else 0.0,
            baseline_source=baseline_source,
            used_external_baseline=bool(external_seed_used),
            coordinated_iterations=internal_iterations,
            coordinated_candidates=internal_candidates,
            priority_share=adaptive_config.priority_share or 0.0,
            planned_active_generators=tuple(adaptive_config.active_generator_names or ()),
            planned_priority_generators=tuple(adaptive_config.priority_generator_names or ()),
            initial_weight_shift_l1=round(initial_weight_shift_l1, 6),
            best_solution_source=result.best_solution.source,
            external_seed_used=tuple(external_seed_used),
            pyvrp_seed_objective=pyvrp_seed_objective,
            lkh_seed_objective=lkh_seed_objective,
            ortools_seed_objective=ortools_seed_objective,
            elite_pool_size=len(elite),
            final_source_mix=self._champion_final_source_mix(elite),
            time_split_seconds={key: round(value, 3) for key, value in time_split.items()},
            api_decision_count=self.api_call_count,
        )
        return result

    def _champion_time_split(self, plan: LLMPlan) -> dict[str, float]:
        budgets = dict(self.config.champion_solver_time_budget_seconds or {})
        if not budgets:
            budgets = dict(plan.solver_time_budget_seconds or {})
        if not budgets:
            budgets = {
                "pyvrp": 6.0,
                "lkh": 2.0,
                "ortools": 1.0,
                "internal": 0.0,
                "repair": 0.0,
            }
        total = sum(max(0.0, float(value)) for value in budgets.values())
        if total <= 0:
            return {"pyvrp": self.config.champion_total_budget_seconds}
        scale = max(1.0, float(self.config.champion_total_budget_seconds)) / total
        return {str(key): max(0.0, float(value)) * scale for key, value in budgets.items()}

    def _champion_solver_order(self, plan: LLMPlan) -> tuple[str, ...]:
        valid = ("pyvrp", "lkh", "ortools", "internal", "repair")
        ordered: list[str] = []
        for name in plan.solver_order:
            if name in valid and name not in ordered:
                ordered.append(name)
        for name in valid:
            if name not in ordered:
                ordered.append(name)
        return tuple(ordered)

    def _champion_external_seed(
        self,
        solver_name: str,
        instance: CVRPInstance,
        instance_path: str | None,
        budget_seconds: float,
    ):
        limit = max(1, round(budget_seconds))
        if solver_name == "ortools":
            return ortools_cvrp_baseline(instance, time_limit_seconds=limit)
        if solver_name == "lkh":
            return lkh3_cvrp_baseline(
                instance,
                instance_path=instance_path,
                time_limit_seconds=limit,
                seed=self.seed + 1,
                runs=1,
            )
        if solver_name == "pyvrp":
            return pyvrp_hgs_baseline(
                instance,
                instance_path=instance_path,
                time_limit_seconds=limit,
                seed=self.seed + 1,
            )
        return None

    def _champion_insert_elite(
        self,
        elite: list[tuple],
        seen_signatures: dict[tuple[tuple[int, ...], ...], int],
        solution: Solution,
        evaluation,
        elite_limit: int,
    ) -> tuple[bool, bool]:
        signature = self._solution_signature(solution)
        best_before = elite[0][0].objective if elite else float("inf")
        if signature in seen_signatures:
            existing_index = seen_signatures[signature]
            if existing_index < len(elite) and evaluation.objective + 1e-9 < elite[existing_index][0].objective:
                elite[existing_index] = (evaluation, solution.clone(solution.source))
                elite.sort(key=lambda item: item[0].objective)
                self._rebuild_elite_index(elite, seen_signatures)
                return elite[0][0].objective + 1e-9 < best_before, False
            return False, True

        elite.append((evaluation, solution.clone(solution.source)))
        elite.sort(key=lambda item: item[0].objective)
        if len(elite) > elite_limit:
            del elite[elite_limit:]
        self._rebuild_elite_index(elite, seen_signatures)
        return elite and elite[0][0].objective + 1e-9 < best_before, False

    def _champion_accept_candidate(
        self,
        incumbent_objective: float,
        candidate_objective: float,
        plan: LLMPlan,
    ) -> bool:
        if plan.acceptance_policy == "strict_improvement":
            return candidate_objective + 1e-9 < incumbent_objective
        threshold = max(0.0, self.config.champion_record_to_record_gap)
        return candidate_objective <= incumbent_objective * (1.0 + threshold)

    def _champion_final_source_mix(self, elite: list[tuple]) -> tuple[str, ...]:
        ordered: list[str] = []
        for _, solution in elite[: min(4, len(elite))]:
            if solution.source not in ordered:
                ordered.append(solution.source)
        return tuple(ordered)

    def _solution_signature(self, solution: Solution) -> tuple[tuple[int, ...], ...]:
        normalized: list[tuple[int, ...]] = []
        for route in solution.normalized_routes():
            direct = tuple(route)
            reverse = tuple(reversed(route))
            normalized.append(direct if direct <= reverse else reverse)
        normalized.sort()
        return tuple(normalized)

    def _rebuild_elite_index(
        self,
        elite: list[tuple],
        seen_signatures: dict[tuple[tuple[int, ...], ...], int],
    ) -> None:
        seen_signatures.clear()
        for index, (_, solution) in enumerate(elite):
            seen_signatures[self._solution_signature(solution)] = index

    def _record_planner_log(
        self,
        instance: CVRPInstance,
        structure_features: dict[str, float | int | bool],
        size_tag: str,
        plan: LLMPlan | None,
        llm_mode: str,
        llm_raw_response: str | None,
        call_stage: str,
        llm_prompt: str | None,
    ) -> None:
        total_demand = sum(c.demand for c in instance.customers)
        total_capacity = instance.vehicle_count * instance.vehicle_capacity
        load_ratio = total_demand / total_capacity
        response_status = "ok"
        if llm_raw_response == "rule_based_fallback":
            response_status = "rule"
        elif str(llm_raw_response).startswith(("api_error:", "feedback_api_error:")):
            response_status = "error"
        self.planner_logs.append(
            LLMPlannerLog(
                call_stage=call_stage,
                instance_size=len(instance.customers),
                vehicle_count=instance.vehicle_count,
                total_demand=total_demand,
                load_ratio=load_ratio,
                size_tag=size_tag,
                outer_ring_ratio=float(structure_features.get("outer_ring_ratio", 0.0)),
                angular_dispersion=float(structure_features.get("angular_dispersion", 0.0)),
                far_customer_ratio=float(structure_features.get("far_customer_ratio", 0.0)),
                strategy_hint=plan.strategy_hint if plan else "none",
                generator_bias=plan.generator_bias if plan else {},
                active_generators=plan.active_generators if plan else (),
                priority_generators=plan.priority_generators if plan else (),
                exploration_level=plan.exploration_level if plan else "balanced",
                refinement_policy=plan.refinement_policy if plan else "balanced",
                savings_priority=plan.savings_priority if plan else "medium",
                solver_order=plan.solver_order if plan else ("ortools", "lkh", "pyvrp", "internal", "repair"),
                solver_time_budget_seconds=dict(plan.solver_time_budget_seconds or {}) if plan else {},
                seed_selection_policy=plan.seed_selection_policy if plan else "balanced_portfolio",
                elite_merge_policy=plan.elite_merge_policy if plan else "route_inheritance",
                repair_schedule=plan.repair_schedule if plan else ("route_inheritance", "segment_exchange", "shaw_removal", "focused_lns"),
                acceptance_policy=plan.acceptance_policy if plan else "record_to_record",
                stop_rule=plan.stop_rule if plan else "elite_plateau",
                selected_agent_roles=plan.selected_agent_roles if plan else (),
                agent_budget_bias=dict(plan.agent_budget_bias or {}) if plan else {},
                avoid_agent_roles=plan.avoid_agent_roles if plan else (),
                agent_rationale=plan.agent_rationale if plan else "",
                second_pass_role_policy=plan.second_pass_role_policy if plan else "none",
                llm_mode=llm_mode,
                response_status=response_status,
                llm_prompt=llm_prompt,
                llm_raw_response=llm_raw_response,
            )
        )

    def _coordination_relaxation_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        config: V4BackboneConfig,
        plan: LLMPlan,
        size_tag: str,
        seed_offset: int,
        candidate_budget: int,
    ) -> SolverResult:
        relaxed_iterations = 4
        if size_tag == "medium":
            relaxed_iterations = 8 if plan.refinement_policy == "light" else 10 if plan.refinement_policy == "balanced" else 12
        elif size_tag == "large":
            relaxed_iterations = 10 if plan.refinement_policy == "light" else 12 if plan.refinement_policy == "balanced" else 14

        relaxed_config = replace(
            config,
            active_generator_names=self._expanded_refinement_generators(plan, size_tag),
            priority_generator_names=self._refinement_priority_generators(plan, size_tag),
            priority_share=self._refinement_priority_share(plan.exploration_level, size_tag),
        )
        relaxed_solver = V4BackboneSolver(
            max_iterations=relaxed_iterations,
            candidates_per_iteration=max(14, candidate_budget + (4 if size_tag == "small" else 6 if size_tag == "medium" else 8)),
            seed=self.seed + seed_offset,
            config=relaxed_config,
            initial_generator_weights=result.generator_weights,
            warm_start_solution=result.best_solution.clone("v5_coordination_relax"),
        )
        relaxed_result = relaxed_solver.solve(instance)
        if relaxed_result.best_evaluation.objective < result.best_evaluation.objective:
            return relaxed_result
        return result

    def _decomposition_guided_repair_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        plan: LLMPlan,
        size_tag: str,
        seed_offset: int,
    ) -> SolverResult:
        focus_route_indices = self._focus_route_indices(
            instance,
            result.best_solution,
            result.best_evaluation,
            plan,
            size_tag,
        )
        if not focus_route_indices:
            return result

        removals = self._focused_repair_removals(result.best_solution, focus_route_indices, plan, size_tag)
        attempts = 8 if size_tag == "small" else 14 if size_tag == "medium" else 18
        if plan.refinement_policy == "aggressive":
            attempts += 6 if size_tag == "large" else 4
        elif plan.refinement_policy == "light":
            attempts = max(6, attempts - 3)

        optimizer = LocalSearchOptimizer(self.seed + seed_offset)
        focused_seed = optimizer.focused_destroy_repair(
            instance,
            result.best_solution,
            focus_route_indices=focus_route_indices,
            removals=removals,
        )
        focused_improved = optimizer.improve(instance, focused_seed, attempts=attempts)
        focused_evaluation = evaluate_solution(instance, focused_improved)

        accepted = self._validated_candidate_acceptance(
            current_result=result,
            candidate_solution=focused_improved.clone("v5_decomposition_repair"),
            candidate_evaluation=focused_evaluation,
            extra_evaluations=attempts + 1,
        )

        if size_tag == "small" or plan.strategy_hint == "balanced_search":
            return accepted

        expanded_attempts = max(8, round(attempts * 0.75))
        expanded_seed = optimizer.focused_destroy_repair(
            instance,
            result.best_solution,
            focus_route_indices=focus_route_indices,
            removals=removals + 1,
        )
        expanded_improved = optimizer.improve(instance, expanded_seed, attempts=expanded_attempts)
        expanded_evaluation = evaluate_solution(instance, expanded_improved)
        return self._validated_candidate_acceptance(
            current_result=accepted,
            candidate_solution=expanded_improved.clone("v5_decomposition_repair_expanded"),
            candidate_evaluation=expanded_evaluation,
            extra_evaluations=expanded_attempts + 1,
        )

    def _instance_baseline_bundle(
        self,
        instance: CVRPInstance,
        baseline_v4_result: SolverResult | None = None,
        baseline_objective: float | None = None,
        allow_baseline_signal: bool = True,
    ) -> tuple[float, SolverResult | None, str]:
        if not allow_baseline_signal:
            return 0.0, None, "none"
        if baseline_v4_result is not None:
            cw_result = evaluate_solution(instance, clarke_wright_savings_baseline(instance))
            comparable = baseline_objective if baseline_objective is not None else min(
                baseline_v4_result.best_evaluation.objective,
                cw_result.objective,
            )
            return comparable, baseline_v4_result, "external_v4_or_cw_floor"
        comparable_seed = max(0, self.seed - 1000)
        v4_solver = V4BackboneSolver(
            max_iterations=self.max_iterations,
            candidates_per_iteration=self.candidates_per_iteration,
            seed=comparable_seed,
        )
        v4_result = v4_solver.solve(instance)
        cw_result = evaluate_solution(instance, clarke_wright_savings_baseline(instance))
        return min(v4_result.best_evaluation.objective, cw_result.objective), v4_result, "internal_v4_or_cw_floor"

    def _select_initial_warm_start(
        self,
        instance: CVRPInstance,
        plan: LLMPlan | None,
        llm_mode: str,
        size_tag: str,
        baseline_solution: Solution,
        baseline_objective: float,
    ) -> tuple[Solution | None, bool]:
        if not self.config.use_v4_warm_start or llm_mode != "deepseek_api":
            return None, False

        baseline_clone = baseline_solution.clone("v5_external_v4_warm_start")
        if plan is None or size_tag != "large":
            return baseline_clone, True

        generator_map = {generator.name: generator for generator in create_default_generators(self.seed + 8700)}
        ranked_bias = [
            name
            for name, value in sorted(plan.generator_bias.items(), key=lambda item: item[1], reverse=True)
            if value > 0
        ]
        ordered_names: list[str] = []
        for name in [*plan.priority_generators, *plan.active_generators, *ranked_bias]:
            if name == "random" or name not in generator_map or name in ordered_names:
                continue
            ordered_names.append(name)

        if not ordered_names:
            return baseline_clone, True

        tolerance = 1.08
        best_candidate: tuple[float, Solution] | None = None
        for name in ordered_names[:2]:
            candidate = generator_map[name].generate(instance)
            candidate.source = f"v5_plan_warm_start_{name}"
            evaluation = evaluate_solution(instance, candidate)
            if best_candidate is None or evaluation.objective < best_candidate[0]:
                best_candidate = (evaluation.objective, candidate)

        if best_candidate is None:
            return baseline_clone, True

        candidate_objective, candidate_solution = best_candidate
        if candidate_objective <= baseline_objective * tolerance:
            return candidate_solution, False
        return baseline_clone, True

    def _weight_l1_shift(self, planner_bias: dict[str, float], initial_weights: dict[str, float]) -> float:
        keys = set(planner_bias.keys()) | set(initial_weights.keys())
        return sum(abs(planner_bias.get(key, 0.0) - initial_weights.get(key, 0.0)) for key in keys)

    def _focus_route_indices(
        self,
        instance: CVRPInstance,
        solution: Solution,
        evaluation,
        plan: LLMPlan,
        size_tag: str,
    ) -> tuple[int, ...]:
        routes = solution.normalized_routes()
        if not routes:
            return ()

        route_scores: list[tuple[float, int]] = []
        for route_index, route in enumerate(routes):
            route_load = evaluation.route_loads[route_index] if route_index < len(evaluation.route_loads) else 0
            load_ratio = route_load / instance.vehicle_capacity if instance.vehicle_capacity > 0 else 0.0
            depot_distances = [
                math.hypot(
                    instance.get_customer(customer_id).x - instance.depot.x,
                    instance.get_customer(customer_id).y - instance.depot.y,
                )
                for customer_id in route
            ]
            mean_depot_distance = mean(depot_distances) if depot_distances else 0.0
            score = route_distance(instance, route)
            score += len(route) * (1.2 if size_tag == "large" else 0.8)
            if plan.strategy_hint == "capacity_first":
                score += load_ratio * 18.0
            elif plan.strategy_hint == "cluster_then_route":
                score += mean_depot_distance * 0.35
            elif plan.savings_priority == "high":
                score += load_ratio * 10.0 + mean_depot_distance * 0.20
            route_scores.append((score, route_index))

        focus_limit = 1 if size_tag == "small" else 2 if size_tag == "medium" else 3
        ranked = [route_index for _, route_index in sorted(route_scores, reverse=True)]
        return tuple(ranked[:focus_limit])

    def _focused_repair_removals(
        self,
        solution: Solution,
        focus_route_indices: tuple[int, ...],
        plan: LLMPlan,
        size_tag: str,
    ) -> int:
        focused_customer_count = sum(
            len(solution.routes[index])
            for index in focus_route_indices
            if 0 <= index < len(solution.routes)
        )
        removals = 2 if focused_customer_count <= 14 else 3 if focused_customer_count <= 28 else 4
        if size_tag == "large":
            removals += 1
        if plan.refinement_policy == "aggressive":
            removals += 1
        return max(1, removals)

    def _final_llm_refinement(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        plan: LLMPlan,
        size_tag: str,
        seed_offset: int,
    ) -> SolverResult:
        attempts = 0
        if size_tag == "small":
            if plan.refinement_policy == "aggressive":
                attempts = 18
        elif size_tag == "medium":
            attempts = 20 if plan.refinement_policy == "light" else 34 if plan.refinement_policy == "balanced" else 46
        else:
            attempts = 28 if plan.refinement_policy == "light" else 44 if plan.refinement_policy == "balanced" else 60

        if plan.savings_priority == "high":
            attempts += 8 if size_tag == "large" else 4
        if attempts <= 0:
            return result

        optimizer = LocalSearchOptimizer(self.seed + seed_offset)
        refined_solution = optimizer.improve(instance, result.best_solution, attempts=attempts)
        refined_evaluation = evaluate_solution(instance, refined_solution)
        best_solution = result.best_solution
        best_evaluation = result.best_evaluation
        extra_evals = attempts

        if refined_evaluation.objective < best_evaluation.objective:
            best_solution = refined_solution
            best_evaluation = refined_evaluation

        if size_tag in {"medium", "large"} and plan.savings_priority in {"medium", "high"}:
            savings_seed = clarke_wright_savings_baseline(instance)
            savings_refined = LocalSearchOptimizer(self.seed + seed_offset + 137).improve(instance, savings_seed, attempts=attempts)
            savings_evaluation = evaluate_solution(instance, savings_refined)
            extra_evals += attempts + 1
            if savings_evaluation.objective < best_evaluation.objective:
                best_solution = savings_refined
                best_evaluation = savings_evaluation

        planner_seed_name = self._planner_seed_generator_name(plan)
        if planner_seed_name:
            planner_seed = self._generator_seed_solution(instance, planner_seed_name, self.seed + seed_offset + 251)
            if planner_seed is not None:
                planner_attempts = max(14, round(attempts * (0.72 if size_tag == "large" else 0.65)))
                planner_refined = LocalSearchOptimizer(self.seed + seed_offset + 307).improve(instance, planner_seed, attempts=planner_attempts)
                planner_evaluation = evaluate_solution(instance, planner_refined)
                extra_evals += planner_attempts + 1
                if planner_evaluation.objective < best_evaluation.objective:
                    best_solution = planner_refined
                    best_evaluation = planner_evaluation

        return replace(
            result,
            best_solution=best_solution,
            best_evaluation=best_evaluation,
            evaluated_count=result.evaluated_count + extra_evals,
        )

    def _validated_candidate_acceptance(
        self,
        current_result: SolverResult,
        candidate_solution: Solution,
        candidate_evaluation,
        extra_evaluations: int,
    ) -> SolverResult:
        updated = replace(
            current_result,
            evaluated_count=current_result.evaluated_count + extra_evaluations,
        )
        if candidate_evaluation.objective < current_result.best_evaluation.objective:
            return replace(
                updated,
                best_solution=candidate_solution,
                best_evaluation=candidate_evaluation,
            )
        return updated

    def _feedback_guided_second_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        base_config: V4BackboneConfig,
        size_tag: str,
        llm_mode: str,
        backbone_adjustment: dict[str, float | bool],
        plan: LLMPlan,
    ) -> SolverResult:
        adaptive_config = self._adaptive_backbone_config(base_config, size_tag, llm_mode, backbone_adjustment, plan)
        injected_seeds = self._build_feedback_role_seeds(
            instance=instance,
            result=result,
            plan=plan,
            size_tag=size_tag,
            seed_offset=42800,
        )
        light_config = replace(
            adaptive_config,
            use_teacher_refinement=size_tag == "small",
            teacher_iterations_small=min(6, adaptive_config.teacher_iterations_small),
            teacher_iterations_medium=min(6, adaptive_config.teacher_iterations_medium),
            teacher_iterations_large=min(4, adaptive_config.teacher_iterations_large),
            teacher_candidates_small=min(12, adaptive_config.teacher_candidates_small),
            teacher_candidates_medium=min(14, adaptive_config.teacher_candidates_medium),
            teacher_candidates_large=min(12, adaptive_config.teacher_candidates_large),
            use_medium_second_pass=False,
            use_medium_v3_fallback=False,
            optimizer_attempts=18 if size_tag == "large" else 22 if size_tag == "medium" else 28,
        )
        revised_weights = self._build_initial_generator_weights(plan, adaptive_config, size_tag)
        initial_weights = self._blend_weights(result.generator_weights, revised_weights, alpha=0.55 if size_tag == "large" else 0.45)
        duplicate_pressure = self._feedback_duplicate_pressure(result.generator_stats)
        if (
            (size_tag == "large" and duplicate_pressure >= 0.55)
            or (size_tag == "medium" and duplicate_pressure >= 0.48)
        ):
            initial_weights = self._apply_feedback_stats_to_weights(initial_weights, result.generator_stats, size_tag)
        iterations = max(
            2,
            round(
                self._coordinated_iteration_budget(self.max_iterations, plan.exploration_level)
                * (0.28 if size_tag == "large" else 0.34 if size_tag == "medium" else 0.36)
            ),
        )
        candidates = max(
            8,
            round(
                self._coordinated_candidate_budget(self.candidates_per_iteration, plan.exploration_level)
                * (0.42 if size_tag == "large" else 0.50 if size_tag == "medium" else 0.58)
            ),
        )
        second_solver = V4BackboneSolver(
            max_iterations=iterations,
            candidates_per_iteration=candidates,
            seed=self.seed + 43100,
            config=replace(light_config, injected_seed_solutions=injected_seeds),
            initial_generator_weights=initial_weights,
            warm_start_solution=result.best_solution.clone("v5_feedback_warm_start"),
        )
        second_result = second_solver.solve(instance)
        if second_result.best_evaluation.objective < result.best_evaluation.objective:
            return second_result
        return result

    def _profile_shadow_selection_pass(
        self,
        instance: CVRPInstance,
        current_result: SolverResult,
        original_plan: LLMPlan,
        bucket_profile: dict[str, object],
        base_config: V4BackboneConfig,
        size_tag: str,
        backbone_adjustment: dict[str, float | bool],
    ) -> SolverResult:
        if not bucket_profile:
            return current_result
        profile_plan = self._apply_agent_profile_plan(self.planner.plan(instance), bucket_profile, prefer_profile=True)
        profile_config = self._adaptive_backbone_config(base_config, size_tag, "rule_fallback", backbone_adjustment, profile_plan)
        profile_weights = self._build_initial_generator_weights(profile_plan, profile_config, size_tag)
        shadow_solver = V4BackboneSolver(
            max_iterations=self.max_iterations,
            candidates_per_iteration=self.candidates_per_iteration,
            seed=self.seed,
            config=replace(
                profile_config,
                use_teacher_refinement=profile_config.use_teacher_refinement,
                use_medium_second_pass=False,
                use_medium_v3_fallback=False,
                optimizer_attempts=profile_config.optimizer_attempts,
            ),
            initial_generator_weights=profile_weights,
        )
        shadow_result = shadow_solver.solve(instance)
        total_evaluations = current_result.evaluated_count + shadow_result.evaluated_count
        total_duplicates = current_result.duplicate_count + shadow_result.duplicate_count
        if shadow_result.best_evaluation.objective < current_result.best_evaluation.objective:
            selected = shadow_result
        else:
            selected = current_result
        return replace(
            selected,
            evaluated_count=total_evaluations,
            duplicate_count=total_duplicates,
            generator_stats=self._merge_generator_stats(current_result.generator_stats, shadow_result.generator_stats),
        )

    def _build_feedback_role_seeds(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        plan: LLMPlan,
        size_tag: str,
        seed_offset: int,
    ) -> tuple[Solution, ...]:
        optimizer = LocalSearchOptimizer(self.seed + seed_offset)
        seeds: list[Solution] = []
        seen_signatures: set[tuple[tuple[int, ...], ...]] = set()

        def remember_seed(solution: Solution) -> None:
            signature = self._solution_signature(solution)
            if signature in seen_signatures:
                return
            seen_signatures.add(signature)
            seeds.append(solution.clone(solution.source))

        remember_seed(result.best_solution.clone("feedback_seed_incumbent"))
        generator_names = self._champion_generators(plan, size_tag)
        for offset, generator_name in enumerate(generator_names[:3], start=1):
            seed_solution = self._generator_seed_solution(instance, generator_name, self.seed + seed_offset + offset * 29)
            if seed_solution is None:
                continue
            seed_solution.source = f"feedback_seed_{generator_name}"
            refined = optimizer.improve(instance, seed_solution, attempts=6 if size_tag == "small" else 8 if size_tag == "medium" else 10)
            refined.source = f"feedback_seed_refined_{generator_name}"
            remember_seed(refined)

        focus_route_indices = self._focus_route_indices(
            instance=instance,
            solution=result.best_solution,
            evaluation=result.best_evaluation,
            plan=plan,
            size_tag=size_tag,
        )
        if focus_route_indices:
            removals = self._focused_repair_removals(result.best_solution, focus_route_indices, plan, size_tag)
            focused = optimizer.focused_destroy_repair(
                instance,
                result.best_solution,
                focus_route_indices=focus_route_indices,
                removals=removals,
            )
            focused.source = "feedback_seed_focused"
            remember_seed(focused)

        related = optimizer.related_destroy_repair(instance, result.best_solution, removals=2 if size_tag == "small" else 3 if size_tag == "medium" else 4)
        related.source = "feedback_seed_related"
        remember_seed(related)
        return tuple(seeds[:4])

    def _apply_feedback_stats_to_weights(
        self,
        weights: dict[str, float],
        generator_stats: dict[str, dict[str, float | int]],
        size_tag: str,
    ) -> dict[str, float]:
        adjusted = dict(weights)
        for name, stat in generator_stats.items():
            if name not in adjusted:
                continue
            generated = max(0, int(stat.get("generated", 0)))
            if generated <= 0:
                continue

            top_k_hits = max(0, int(stat.get("top_k_hits", 0)))
            improvements = max(0, int(stat.get("improvements", 0)))
            duplicate_count = max(0, int(stat.get("duplicate_count", 0)))
            duplicate_ratio = duplicate_count / generated

            boost = 1.0 + min(0.45, 0.08 * top_k_hits + 0.12 * improvements)
            penalty = 1.0 - min(0.55, duplicate_ratio * (0.50 if size_tag == "large" else 0.45))
            adjusted[name] *= max(0.15, boost * penalty)

            if duplicate_ratio > 0.65 and top_k_hits == 0:
                adjusted[name] = min(adjusted[name], 0.05)
            elif duplicate_ratio > 0.55 and top_k_hits == 0 and improvements == 0:
                adjusted[name] = min(adjusted[name], 0.07)

        total = sum(adjusted.values())
        if total <= 0:
            return weights
        return {name: value / total for name, value in adjusted.items()}

    def _feedback_duplicate_pressure(self, generator_stats: dict[str, dict[str, float | int]]) -> float:
        total_generated = 0
        total_duplicates = 0
        for stat in generator_stats.values():
            generated = max(0, int(stat.get("generated", 0)))
            duplicates = max(0, int(stat.get("duplicate_count", 0)))
            total_generated += generated
            total_duplicates += duplicates
        if total_generated <= 0:
            return 0.0
        return total_duplicates / total_generated

    def _internal_elite_agent_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        base_config: V4BackboneConfig,
        llm_mode: str,
        backbone_adjustment: dict[str, float | bool],
        plan: LLMPlan,
        size_tag: str,
        seed_offset: int,
    ) -> tuple[SolverResult, bool, int]:
        if not self.config.use_internal_elite_agent_pass:
            return result, False, 0
        if size_tag == "small" and result.evaluated_count <= 60:
            return result, False, 0

        stage_started_at = perf_counter()
        optimizer = LocalSearchOptimizer(self.seed + seed_offset)
        elite_limit = max(2, self.config.internal_elite_pool_size)
        elite: list[tuple] = [(result.best_evaluation, result.best_solution.clone("internal_elite_seed"))]
        seen = {self._solution_signature(result.best_solution)}
        candidate_evals = result.evaluated_count
        stage_used = True
        adaptive_config = self._adaptive_backbone_config(base_config, size_tag, llm_mode, backbone_adjustment, plan)
        initial_weights = self._build_initial_generator_weights(plan, adaptive_config, size_tag)
        max_extra_evaluations = max(24, self.config.internal_elite_max_extra_evaluations)
        allowed_gap = max(0.0, self.config.internal_elite_relative_gap)
        max_wall_time_seconds = max(1.0, self.config.internal_elite_max_wall_time_seconds)
        focus_route_indices = self._focus_route_indices(
            instance=instance,
            solution=result.best_solution,
            evaluation=result.best_evaluation,
            plan=plan,
            size_tag=size_tag,
        )
        decomposition_profile = self._internal_decomposition_profile(
            instance=instance,
            solution=result.best_solution,
            evaluation=result.best_evaluation,
            focus_route_indices=focus_route_indices,
            size_tag=size_tag,
        )

        def add_elite(candidate_solution: Solution, candidate_evaluation, allow_equal: bool = False) -> bool:
            nonlocal elite
            signature = self._solution_signature(candidate_solution)
            if signature in seen or not candidate_evaluation.feasible:
                return False
            seen.add(signature)
            threshold_ok = candidate_evaluation.objective + 1e-9 < elite[0][0].objective
            if self.config.internal_elite_acceptance_policy != "strict_improvement":
                threshold_ok = candidate_evaluation.objective <= elite[0][0].objective * (1.0 + self.config.champion_record_to_record_gap)
            if not threshold_ok and allow_equal:
                threshold_ok = candidate_evaluation.objective <= result.best_evaluation.objective * (1.0 + allowed_gap)
            if not threshold_ok and not allow_equal:
                return False
            if not threshold_ok:
                return False
            elite.append((candidate_evaluation, candidate_solution.clone(candidate_solution.source)))
            elite.sort(key=lambda item: item[0].objective)
            if len(elite) > elite_limit:
                elite = elite[:elite_limit]
            return True

        for offset, (label, active_names, priority_names, warm_start) in enumerate(
            self._internal_agent_specs(plan, size_tag, decomposition_profile),
            start=1,
        ):
            if perf_counter() - stage_started_at >= max_wall_time_seconds:
                break
            if candidate_evals - result.evaluated_count >= max_extra_evaluations:
                break
            if len(active_names) < 2:
                continue
            focused_config = replace(
                adaptive_config,
                active_generator_names=active_names,
                priority_generator_names=priority_names,
                priority_share=0.62 if size_tag == "large" else 0.58 if size_tag == "medium" else 0.54,
                use_feature_generator=False if plan.savings_priority in {"medium", "high"} else adaptive_config.use_feature_generator,
            )
            focused_weights = {
                name: value
                for name, value in initial_weights.items()
                if name in set(active_names)
            }
            total_weight = sum(focused_weights.values())
            if total_weight > 0:
                focused_weights = {name: value / total_weight for name, value in focused_weights.items()}
            agent_solver = V4BackboneSolver(
                max_iterations=3 if size_tag == "small" else 4 if size_tag == "medium" else 5,
                candidates_per_iteration=10 if size_tag == "small" else 12 if size_tag == "medium" else 14,
                seed=self.seed + seed_offset + offset * 41,
                config=focused_config,
                initial_generator_weights=focused_weights or None,
                warm_start_solution=result.best_solution.clone(f"internal_agent_warm_{label}") if warm_start else None,
            )
            agent_result = agent_solver.solve(instance)
            candidate_evals += agent_result.evaluated_count
            add_elite(
                agent_result.best_solution.clone(f"internal_agent_{label}"),
                agent_result.best_evaluation,
                allow_equal=True,
            )

        focus_route_indices = self._focus_route_indices(
            instance=instance,
            solution=elite[0][1],
            evaluation=elite[0][0],
            plan=plan,
            size_tag=size_tag,
        )
        removals = self._focused_repair_removals(elite[0][1], focus_route_indices, plan, size_tag) if focus_route_indices else 2

        candidates: list[tuple[Solution, int]] = []
        focused = optimizer.focused_destroy_repair(
            instance,
            elite[0][1],
            focus_route_indices=focus_route_indices or (),
            removals=removals,
        )
        focused.source = "internal_elite_focused"
        focused_refined = optimizer.improve(instance, focused, attempts=10 if size_tag == "small" else 14 if size_tag == "medium" else 18)
        focused_refined.source = "internal_elite_focused_refined"
        candidates.append((focused_refined, 11 if size_tag == "small" else 15 if size_tag == "medium" else 19))

        related = optimizer.related_destroy_repair(
            instance,
            elite[0][1],
            removals=removals,
        )
        related.source = "internal_elite_related"
        related_refined = optimizer.improve(instance, related, attempts=8 if size_tag == "small" else 12 if size_tag == "medium" else 16)
        related_refined.source = "internal_elite_related_refined"
        candidates.append((related_refined, 9 if size_tag == "small" else 13 if size_tag == "medium" else 17))

        exchanged = optimizer.segment_exchange(
            instance,
            elite[0][1],
            attempts=6 if size_tag == "small" else 8 if size_tag == "medium" else 10,
            max_segment_length=2 if size_tag == "small" else 3,
        )
        exchanged.source = "internal_elite_segment_exchange"
        candidates.append((exchanged, 6 if size_tag == "small" else 8 if size_tag == "medium" else 10))

        improved = elite[0][0].objective + 1e-9 < result.best_evaluation.objective
        for candidate, extra_evaluations in candidates:
            if perf_counter() - stage_started_at >= max_wall_time_seconds:
                break
            if candidate_evals - result.evaluated_count >= max_extra_evaluations:
                break
            candidate_eval = evaluate_solution(instance, candidate)
            candidate_evals += extra_evaluations
            if add_elite(candidate, candidate_eval, allow_equal=True):
                improved = improved or candidate_eval.objective + 1e-9 < result.best_evaluation.objective

        if len(elite) >= 2 and plan.elite_merge_policy != "seed_select_only":
            pair_count = 1
            for partner_index in range(1, pair_count + 1):
                if perf_counter() - stage_started_at >= max_wall_time_seconds:
                    break
                if candidate_evals - result.evaluated_count >= max_extra_evaluations:
                    break
                merged = optimizer.route_inheritance_crossover(instance, elite[0][1], elite[partner_index][1])
                merged.source = f"internal_elite_route_inheritance_{partner_index}"
                merged_eval = evaluate_solution(instance, merged)
                candidate_evals += 1
                if add_elite(merged, merged_eval, allow_equal=True):
                    improved = improved or merged_eval.objective + 1e-9 < result.best_evaluation.objective

        best_eval, best_solution = self._select_internal_elite_solution(
            result=result,
            elite=elite,
            allowed_gap=allowed_gap,
        )
        updated = replace(result, evaluated_count=candidate_evals)
        if best_eval.objective + 1e-9 < result.best_evaluation.objective:
            updated = replace(
                updated,
                best_solution=best_solution.clone(best_solution.source),
                best_evaluation=best_eval,
            )
        return updated, stage_used, len(elite)

    def _internal_agent_specs(
        self,
        plan: LLMPlan,
        size_tag: str,
        decomposition_profile: dict[str, float | int | tuple[int, ...]],
    ) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...], bool], ...]:
        ranked = self._champion_generators(plan, size_tag)
        route_names = tuple(
            name
            for name in ranked
            if name in {"nearest_insertion", "regret_insertion", "angle_sweep", "nearest_depot", "farthest_depot", "demand_desc"}
        )
        savings_names = tuple(
            name
            for name in ranked
            if name in {"clarke_wright_savings", "savings_local_search", "worst_arc_lns"}
        )
        repair_names = tuple(
            dict.fromkeys((*plan.priority_generators, "worst_arc_lns", "savings_local_search", "regret_insertion"))
        )

        specs: list[tuple[str, tuple[str, ...], tuple[str, ...], bool]] = []
        if route_names:
            specs.append(("route_builder", route_names[:4], route_names[:3], False))
        if savings_names:
            specs.append(("savings_merger", savings_names[:4], savings_names[:3], False))
        shared_names = tuple(dict.fromkeys((*repair_names, *ranked)))[:5]
        if len(shared_names) >= 2:
            specs.append(("repair_agent", shared_names, shared_names[:3], True))
        if int(decomposition_profile.get("focus_count", 0)) >= 2:
            cross_names = tuple(
                dict.fromkeys(
                    (
                        "worst_arc_lns",
                        "savings_local_search",
                        "clarke_wright_savings",
                        "regret_insertion",
                        *ranked,
                    )
                )
            )[:5]
            if len(cross_names) >= 2:
                specs.append(("cross_route_agent", cross_names, cross_names[:3], True))
        return tuple(specs)

    def _internal_decomposition_profile(
        self,
        instance: CVRPInstance,
        solution: Solution,
        evaluation,
        focus_route_indices: tuple[int, ...],
        size_tag: str,
    ) -> dict[str, float | int | tuple[int, ...]]:
        routes = solution.normalized_routes()
        focus_count = len(focus_route_indices)
        focused_customer_count = sum(
            len(routes[index])
            for index in focus_route_indices
            if 0 <= index < len(routes)
        )
        focus_load_ratio = 0.0
        if focus_route_indices:
            focus_loads = [
                evaluation.route_loads[index]
                for index in focus_route_indices
                if index < len(evaluation.route_loads)
            ]
            if focus_loads:
                focus_load_ratio = mean(load / instance.vehicle_capacity for load in focus_loads)
        return {
            "focus_route_indices": focus_route_indices,
            "focus_count": focus_count,
            "focused_customer_count": focused_customer_count,
            "focus_load_ratio": round(focus_load_ratio, 6),
            "size_tag": size_tag,
        }

    def _select_internal_elite_solution(
        self,
        result: SolverResult,
        elite: list[tuple],
        allowed_gap: float,
    ) -> tuple:
        best_eval, best_solution = elite[0]
        if len(elite) == 1:
            return best_eval, best_solution

        selected_eval, selected_solution = best_eval, best_solution
        base_objective = best_eval.objective
        best_signature = self._solution_signature(best_solution)
        for candidate_eval, candidate_solution in elite[1:]:
            if candidate_eval.objective > base_objective * (1.0 + allowed_gap):
                continue
            candidate_signature = self._solution_signature(candidate_solution)
            if candidate_signature != best_signature and len(candidate_signature) >= len(best_signature):
                selected_eval, selected_solution = candidate_eval, candidate_solution
                break
        return selected_eval, selected_solution

    def _champion_agent_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        base_config: V4BackboneConfig,
        size_tag: str,
        llm_mode: str,
        backbone_adjustment: dict[str, float | bool],
        plan: LLMPlan,
    ) -> SolverResult:
        if size_tag == "small" and result.evaluated_count <= 70:
            return result
        champion_names = self._champion_generators(plan, size_tag)
        if len(champion_names) < 2:
            return result

        adaptive_config = self._adaptive_backbone_config(base_config, size_tag, llm_mode, backbone_adjustment, plan)
        focused_config = replace(
            adaptive_config,
            active_generator_names=champion_names,
            priority_generator_names=champion_names[:3],
            priority_share=0.62 if size_tag == "large" else 0.58 if size_tag == "medium" else 0.54,
            use_feature_generator=False if plan.savings_priority in {"medium", "high"} else adaptive_config.use_feature_generator,
        )
        focused_weights = {
            name: value for name, value in self._build_initial_generator_weights(plan, focused_config, size_tag).items()
            if name in set(champion_names)
        }
        total = sum(focused_weights.values())
        if total > 0:
            focused_weights = {name: value / total for name, value in focused_weights.items()}
        iterations = 5 if size_tag == "small" else 6 if size_tag == "medium" else 7
        candidates = 12 if size_tag == "small" else 14 if size_tag == "medium" else 16
        champion_solver = V4BackboneSolver(
            max_iterations=iterations,
            candidates_per_iteration=candidates,
            seed=self.seed + 63800,
            config=focused_config,
            initial_generator_weights=focused_weights or None,
            warm_start_solution=result.best_solution.clone("v5_champion_warm_start"),
        )
        champion_result = champion_solver.solve(instance)
        if champion_result.best_evaluation.objective < result.best_evaluation.objective:
            return champion_result
        return result

    def _api_rule_floor_pass(
        self,
        instance: CVRPInstance,
        result: SolverResult,
        base_config: V4BackboneConfig,
        baseline_v4_result: SolverResult,
        baseline_objective: float,
    ) -> tuple[SolverResult, bool, int]:
        rule_solver = V5LLMGuidedSolver(
            max_iterations=self.max_iterations,
            candidates_per_iteration=self.candidates_per_iteration,
            seed=self.seed,
            config=V5Config(
                use_deepseek_api=False,
                v4_backbone_config=base_config,
                use_learning_memory=False,
                use_prior_memory=False,
                share_learning_memory=False,
                use_feedback_coordination=False,
                use_v4_warm_start=False,
                use_v4_floor_rescue=False,
                use_api_rule_floor=False,
                use_api_baseline_floor=False,
                memory_group=f"{self.config.memory_group}_api_rule_floor",
            ),
        )
        rule_result = rule_solver.solve(
            instance,
            baseline_v4_result=baseline_v4_result,
            baseline_objective=baseline_objective,
        )

        combined_evaluations = result.evaluated_count + rule_result.evaluated_count
        combined_duplicates = result.duplicate_count + rule_result.duplicate_count
        if rule_result.best_evaluation.objective < result.best_evaluation.objective:
            return (
                replace(
                    rule_result,
                    best_solution=rule_result.best_solution.clone("api_rule_floor_rescue"),
                    evaluated_count=combined_evaluations,
                    duplicate_count=combined_duplicates,
                ),
                True,
                rule_result.evaluated_count,
            )
        return (
            replace(
                result,
                evaluated_count=combined_evaluations,
                duplicate_count=combined_duplicates,
            ),
            False,
            rule_result.evaluated_count,
        )

    def _v4_floor_rescue(
        self,
        result: SolverResult,
        baseline_result: SolverResult,
    ) -> tuple[SolverResult, bool]:
        if baseline_result.best_evaluation.objective < result.best_evaluation.objective:
            return replace(
                result,
                best_solution=baseline_result.best_solution.clone("v4_floor_rescue"),
                best_evaluation=baseline_result.best_evaluation,
            ), True
        return result, False

    def _should_trigger_feedback_coordination(
        self,
        result: SolverResult,
        baseline_objective: float,
        size_tag: str,
        plan: LLMPlan,
        structure_features: dict[str, float | int | bool],
    ) -> bool:
        denominator = abs(baseline_objective) if abs(baseline_objective) > 1e-9 else 1.0
        improvement_ratio = (baseline_objective - result.best_evaluation.objective) / denominator
        total_attempts = result.evaluated_count + result.duplicate_count
        duplicate_ratio = result.duplicate_count / max(1, total_attempts)
        stats = result.generator_stats
        total_generated = sum(int(stat.get("generated", 0)) for stat in stats.values())
        if not result.best_evaluation.feasible:
            return True
        if total_generated <= 0:
            return size_tag == "large"

        structure_gate = self._feedback_structure_gate(
            size_tag=size_tag,
            plan=plan,
            improvement_ratio=improvement_ratio,
            duplicate_ratio=duplicate_ratio,
            structure_features=structure_features,
        )
        if structure_gate is False:
            return False
        if not plan.second_pass_recommended and plan.second_pass_confidence >= 0.55:
            return False

        concentrated = False
        duplicate_heavy = False
        for stat in stats.values():
            generated = int(stat.get("generated", 0))
            if generated <= 0:
                continue
            share = generated / total_generated
            agent_duplicate_ratio = int(stat.get("duplicate_count", 0)) / generated
            if share >= (0.58 if size_tag == "large" else 0.52):
                concentrated = True
            if agent_duplicate_ratio >= (0.72 if size_tag == "large" else 0.66):
                duplicate_heavy = True

        target_gain = 0.006 if size_tag == "large" else 0.010
        needs_help = improvement_ratio < target_gain
        if size_tag == "large":
            if plan.second_pass_recommended and plan.second_pass_confidence >= 0.70:
                return True
            if duplicate_ratio >= 0.42:
                return True
            if duplicate_heavy or concentrated:
                return True
            if needs_help and (plan.exploration_level == "aggressive" or duplicate_ratio >= 0.30):
                return True
            return False

        if size_tag == "medium":
            if duplicate_ratio >= 0.50 and needs_help:
                return True
            if (duplicate_heavy or concentrated) and needs_help:
                return True
            return False

        return False

    def _feedback_structure_gate(
        self,
        size_tag: str,
        plan: LLMPlan,
        improvement_ratio: float,
        duplicate_ratio: float,
        structure_features: dict[str, float | int | bool],
    ) -> bool | None:
        if size_tag != "large":
            return None
        angular_dispersion = float(structure_features.get("angular_dispersion", 0.0))
        outer_ring_ratio = float(structure_features.get("outer_ring_ratio", 0.0))
        demand_cv = float(structure_features.get("demand_cv", 0.0))
        if angular_dispersion >= 0.78 and outer_ring_ratio <= 0.22:
            return True
        if plan.strategy_hint == "cluster_then_route":
            if improvement_ratio >= 0.012 and duplicate_ratio <= 0.50:
                return False
            if demand_cv >= 0.58 and angular_dispersion <= 0.35:
                return False
            return None
        if plan.strategy_hint == "capacity_first":
            return True
        return None

    def _champion_generators(self, plan: LLMPlan, size_tag: str) -> tuple[str, ...]:
        ranked = [name for name, _ in sorted(plan.generator_bias.items(), key=lambda item: item[1], reverse=True)]
        ordered: list[str] = []
        for name in [*plan.priority_generators, *plan.active_generators, *ranked]:
            if name not in ordered and name in {g.name for g in create_default_generators(self.seed + 5100)}:
                ordered.append(name)
        limit = 4 if size_tag == "small" else 4 if size_tag == "medium" else 5
        champions = ordered[:limit]
        if "clarke_wright_savings" in ordered and "clarke_wright_savings" not in champions:
            champions[-1] = "clarke_wright_savings"
        return tuple(dict.fromkeys(champions))

    def _should_use_champion_api(
        self,
        rule_plan: LLMPlan,
        size_tag: str,
        structure: dict[str, float | int | bool],
    ) -> bool:
        if size_tag == "small":
            return False
        if rule_plan.strategy_hint in {"capacity_first", "cluster_then_route"}:
            outer_ring_ratio = float(structure.get("outer_ring_ratio", 0.0))
            far_customer_ratio = float(structure.get("far_customer_ratio", 0.0))
            angular_dispersion = float(structure.get("angular_dispersion", 0.0))
            if rule_plan.strategy_hint == "capacity_first" and far_customer_ratio < 0.22:
                return False
            if rule_plan.strategy_hint == "cluster_then_route" and outer_ring_ratio >= 0.28:
                return False
            if angular_dispersion >= 1.70:
                return False
        return True

    def _planner_seed_generator_name(self, plan: LLMPlan) -> str | None:
        if plan.strategy_hint == "cluster_then_route":
            return "angle_sweep"
        if plan.strategy_hint == "capacity_first":
            return "demand_desc"
        if plan.strategy_hint == "distance_priority":
            return "angle_sweep"
        if plan.savings_priority in {"medium", "high"}:
            return "clarke_wright_savings"
        return "nearest_insertion"

    def _generator_seed_solution(self, instance: CVRPInstance, generator_name: str, seed: int) -> Solution | None:
        generator_map = {generator.name: generator for generator in create_default_generators(seed)}
        generator = generator_map.get(generator_name)
        if generator is None:
            return None
        solution = generator.generate(instance)
        solution.source = f"planner_seed_{generator_name}"
        return solution

    def _call_deepseek_api(
        self,
        instance: CVRPInstance,
        memory_bias: dict[str, float],
        structure: dict[str, float | int | bool],
        case_examples: list[CoordinationCase],
        agent_bucket: str | None = None,
        agent_profile_active: bool = False,
    ) -> tuple[LLMPlan, str, str | None]:
        prompt: str | None = None
        call_started_at = perf_counter()
        try:
            total_demand = sum(c.demand for c in instance.customers)
            total_capacity = instance.vehicle_count * instance.vehicle_capacity
            load_ratio = total_demand / total_capacity
            memory_text = json.dumps(memory_bias, ensure_ascii=False)
            structure_text = json.dumps(structure, ensure_ascii=False)
            case_text = self._case_examples_text(case_examples)
            agent_bucket = agent_bucket or classify_agent_bucket(instance)
            large_prior_text = self._large_structure_prompt_hint(len(instance.customers), structure)
            fallback_plan = self.planner.plan(instance)
            if agent_profile_active:
                agent_profile_text = profile_prompt_text(self.agent_profile, agent_bucket)
                fallback_plan = self._apply_agent_profile_plan(
                    fallback_plan,
                    select_bucket_profile(self.agent_profile, agent_bucket),
                    prefer_profile=True,
                )
            else:
                agent_profile_text = None
            profile_section = ""
            profile_extra_items = ""
            profile_json_fields = ""
            if agent_profile_active and agent_profile_text:
                profile_section = (
                    f"Internal role-agent audit profile for bucket `{agent_bucket}`:\n"
                    f"{agent_profile_text}\n\n"
                    "If an agent audit profile is available, first choose role agents from that profile, "
                    "then map them to generators. Avoid roles listed as weak unless the instance structure gives a clear reason.\n"
                )
                profile_extra_items = (
                    "16. Selected role agents from the audit profile\n"
                    "17. Role-level budget bias weights, if an audit profile is available\n"
                    "18. Role agents to avoid\n"
                    "19. A short rationale for the role selection\n"
                    "20. Second-pass role policy (one of: \"none\", \"same_roles\", \"repair_only\", \"switch_roles\")\n"
                    "21. Generator bias weights (sum to 1.0) for these generators:\n"
                )
                profile_json_fields = (
                    '  "selected_agent_roles": ["insertion_builder", "repair_agent"],\n'
                    '  "agent_budget_bias": {"insertion_builder": 0.5, "repair_agent": 0.5},\n'
                    '  "avoid_agent_roles": ["cluster_builder"],\n'
                    '  "agent_rationale": "short reason based on audit profile and instance structure",\n'
                    '  "second_pass_role_policy": "none",\n'
                )
            else:
                profile_extra_items = "16. Generator bias weights (sum to 1.0) for these generators:\n"

            prompt = f"""You are a world-class expert in CVRP, LLM-guided combinatorial optimization, and multi-agent search coordination. Analyze this CVRP instance and suggest a search strategy.

Instance characteristics:
- Number of customers: {len(instance.customers)}
- Number of vehicles: {instance.vehicle_count}
- Vehicle capacity: {instance.vehicle_capacity}
- Total demand: {total_demand}
- Total capacity: {total_capacity}
- Load ratio: {load_ratio:.2f}

Instance structure statistics:
{structure_text}

Historical winning bias for similar instances in API mode:
{memory_text}

Representative successful coordination cases for similar instances:
{case_text}

Please exploit historically successful decisions, but still adapt if the instance structure suggests a better strategy.
{profile_section}\
Pay special attention to large-scale routing structure, including customer spread, outer-ring customers, angular dispersion, depot distance distribution, and demand heterogeneity.
{large_prior_text}

Please suggest:
1. A strategy hint (one of: \"capacity_first\", \"cluster_then_route\", \"balanced_search\", \"distance_priority\")
2. Active generators to emphasize during multi-agent coordination
3. Priority generators that should receive early candidate budget in order of importance
4. Exploration level (one of: \"conservative\", \"balanced\", \"aggressive\")
5. Refinement policy (one of: \"light\", \"balanced\", \"aggressive\")
6. Savings priority (one of: \"low\", \"medium\", \"high\")
7. Solver order chosen from: ortools, lkh, pyvrp, internal, repair
8. Time split in seconds across: ortools, lkh, pyvrp, internal, repair
9. Seed selection policy (one of: \"balanced_portfolio\", \"external_first\", \"internal_first\")
10. Elite merge policy (one of: \"route_inheritance\", \"elite_repair\", \"seed_select_only\")
11. Repair schedule chosen from: route_inheritance, segment_exchange, shaw_removal, focused_lns
12. Acceptance policy (one of: \"strict_improvement\", \"record_to_record\")
13. Stop rule (one of: \"elite_plateau\", \"pyvrp_near_match\", \"budget_only\")
14. Whether a second search pass is recommended after the first pass (`true` or `false`)
15. A confidence score from 0.0 to 1.0 for that second-pass recommendation
{profile_extra_items}\
   - random: random construction
   - demand_desc: prioritize high-demand customers
   - nearest_depot: nearest to depot first
   - farthest_depot: farthest from depot first
   - angle_sweep: angular sweep from depot
   - nearest_insertion: insertion-based constructor from nearest seed
   - regret_insertion: regret-based insertion constructor
   - clarke_wright_savings: route merge by Clarke-Wright savings
   - savings_local_search: Clarke-Wright seed followed by local improvement
   - worst_arc_lns: destroy-repair with worst-arc removal and regret reinsertion

Respond in JSON format:
{{
  \"strategy_hint\": \"...\",
  \"active_generators\": [\"...\"],
  \"priority_generators\": [\"...\"],
  \"exploration_level\": \"balanced\",
  \"refinement_policy\": \"balanced\",
  \"savings_priority\": \"medium\",
  \"solver_order\": [\"ortools\", \"lkh\", \"pyvrp\", \"internal\", \"repair\"],
  \"solver_time_budget_seconds\": {{
    \"ortools\": 1.0,
    \"lkh\": 2.0,
    \"pyvrp\": 8.0,
    \"internal\": 0.5,
    \"repair\": 0.5
  }},
  \"seed_selection_policy\": \"balanced_portfolio\",
  \"elite_merge_policy\": \"route_inheritance\",
  \"repair_schedule\": [\"route_inheritance\", \"segment_exchange\", \"shaw_removal\", \"focused_lns\"],
  \"acceptance_policy\": \"record_to_record\",
  \"stop_rule\": \"elite_plateau\",
  \"second_pass_recommended\": false,
  \"second_pass_confidence\": 0.0,
{profile_json_fields}\
  \"generator_bias\": {{
    \"random\": 0.0-1.0,
    \"demand_desc\": 0.0-1.0,
    \"nearest_depot\": 0.0-1.0,
    \"farthest_depot\": 0.0-1.0,
    \"angle_sweep\": 0.0-1.0,
    \"nearest_insertion\": 0.0-1.0,
    \"regret_insertion\": 0.0-1.0,
    \"clarke_wright_savings\": 0.0-1.0,
    \"savings_local_search\": 0.0-1.0,
    \"worst_arc_lns\": 0.0-1.0
  }}
}}"""

            if self.config.max_api_calls is not None and self.api_call_count >= self.config.max_api_calls:
                self.api_error_count += 1
                return fallback_plan, "api_error: max_api_calls_exceeded", prompt
            self.api_call_count += 1
            plan, content = self._request_deepseek_plan(prompt, fallback_plan, temperature=0.35)
            plan = self._apply_large_structure_prior(plan, "large" if len(instance.customers) > 60 else "medium" if len(instance.customers) > 30 else "small", structure)
            self.planner_api_time_seconds += perf_counter() - call_started_at
            return plan, content, prompt
        except Exception as e:
            self.api_error_count += 1
            self.planner_api_time_seconds += perf_counter() - call_started_at
            print(f"DeepSeek API call failed: {e}, falling back to rule-based planner")
            return self.planner.plan(instance), f"api_error: {str(e)}", prompt

    def _call_deepseek_feedback_api(
        self,
        instance: CVRPInstance,
        current_plan: LLMPlan,
        current_result: SolverResult,
        structure: dict[str, float | int | bool],
        baseline_objective: float,
        size_tag: str,
    ) -> tuple[LLMPlan, str, str | None]:
        prompt: str | None = None
        call_started_at = perf_counter()
        try:
            total_demand = sum(c.demand for c in instance.customers)
            total_capacity = instance.vehicle_count * instance.vehicle_capacity
            load_ratio = total_demand / total_capacity
            stats_text = json.dumps(current_result.generator_stats, ensure_ascii=False)
            structure_text = json.dumps(structure, ensure_ascii=False)
            case_text = self._case_examples_text(
                self.learning_memory.get_case_examples("deepseek_api", self.learning_memory.bucket(instance), structure)
                if self.config.use_prior_memory
                else []
            )
            plan_text = json.dumps(
                {
                    "strategy_hint": current_plan.strategy_hint,
                    "selected_agent_roles": current_plan.selected_agent_roles,
                    "agent_budget_bias": current_plan.agent_budget_bias or {},
                    "avoid_agent_roles": current_plan.avoid_agent_roles,
                    "active_generators": current_plan.active_generators,
                    "priority_generators": current_plan.priority_generators,
                    "exploration_level": current_plan.exploration_level,
                    "refinement_policy": current_plan.refinement_policy,
                    "savings_priority": current_plan.savings_priority,
                    "generator_bias": current_plan.generator_bias,
                },
                ensure_ascii=False,
            )
            agent_bucket = classify_agent_bucket(instance)
            agent_profile_text = profile_prompt_text(self.agent_profile, agent_bucket) if self.config.use_agent_profile else "Agent profile is disabled for this run."
            route_focus_text = self._route_focus_text(
                instance=instance,
                solution=current_result.best_solution,
                evaluation=current_result.best_evaluation,
                plan=current_plan,
                size_tag=size_tag,
                label="current_best",
            )

            prompt = f"""You are a world-class expert in CVRP, LLM-guided combinatorial optimization, and multi-agent search coordination. You are coordinating a multi-agent CVRP search after the first search stage has already completed.

Instance summary:
- customers: {len(instance.customers)}
- vehicles: {instance.vehicle_count}
- capacity: {instance.vehicle_capacity}
- load ratio: {load_ratio:.2f}
- current best objective: {current_result.best_evaluation.objective:.4f}
- baseline objective to beat: {baseline_objective:.4f}

Instance structure:
{structure_text}

Current LLM coordination plan:
{plan_text}

Observed agent performance from the first search stage:
{stats_text}

Worst-route summary from the current best solution:
{route_focus_text}

Representative successful coordination cases for similar instances:
{case_text}

Internal role-agent audit profile for bucket `{agent_bucket}`:
{agent_profile_text}

            Revise the coordination plan for a second-stage multi-agent search. Prefer generators with strong improvements and top-k hits, penalize generators with high duplicate rate or poor average objective, and decide whether the second stage is worth its extra search cost at all.
            If role-agent profile data is available, prefer changing roles only when observed first-stage stats contradict the profile.
            Use the route summary to decide which route structures should be repaired first in the second pass.
            If a generator has duplicate_ratio > 0.65 and top_k_hits == 0, its final weight must not exceed 0.05 unless there is explicit evidence it is still useful.
            Prefer keeping or boosting generators with clear improvements or repeated top-k hits.
            If expected gain is low relative to extra search cost, set second_pass_recommended to false.

Respond in JSON format:
{{
  "strategy_hint": "...",
  "active_generators": ["..."],
  "priority_generators": ["..."],
  "exploration_level": "balanced",
  "refinement_policy": "balanced",
  "savings_priority": "medium",
  "second_pass_recommended": false,
  "second_pass_confidence": 0.0,
  {"\"selected_agent_roles\": [\"insertion_builder\", \"repair_agent\"]," if agent_profile_active else ""}
  {"\"agent_budget_bias\": {\"insertion_builder\": 0.5, \"repair_agent\": 0.5}," if agent_profile_active else ""}
  {"\"avoid_agent_roles\": [\"cluster_builder\"]," if agent_profile_active else ""}
  {"\"agent_rationale\": \"short reason based on audit profile and instance structure\"," if agent_profile_active else ""}
  {"\"second_pass_role_policy\": \"none\"," if agent_profile_active else ""}
  "generator_bias": {{
    "random": 0.0-1.0,
    "demand_desc": 0.0-1.0,
    "nearest_depot": 0.0-1.0,
    "farthest_depot": 0.0-1.0,
    "angle_sweep": 0.0-1.0,
    "nearest_insertion": 0.0-1.0,
    "regret_insertion": 0.0-1.0,
    "clarke_wright_savings": 0.0-1.0,
    "savings_local_search": 0.0-1.0,
    "worst_arc_lns": 0.0-1.0
  }}
}}"""

            if self.config.max_api_calls is not None and self.api_call_count >= self.config.max_api_calls:
                self.api_error_count += 1
                return current_plan, "feedback_api_error: max_api_calls_exceeded", prompt
            self.api_call_count += 1
            self.api_feedback_call_count += 1
            feedback_plan, content = self._request_deepseek_plan(prompt, current_plan, temperature=0.15)
            self.feedback_api_time_seconds += perf_counter() - call_started_at
            return feedback_plan, content, prompt
        except Exception as e:
            self.api_error_count += 1
            self.feedback_api_time_seconds += perf_counter() - call_started_at
            return current_plan, f"feedback_api_error: {str(e)}", prompt

    def _request_deepseek_plan(
        self,
        prompt: str,
        fallback_plan: LLMPlan,
        temperature: float,
    ) -> tuple[LLMPlan, str]:
        import requests

        session = requests.Session()
        session.trust_env = self.config.deepseek_trust_env_proxy
        headers = {
            "Authorization": f"Bearer {self.config.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for timeout in (20, 30):
            try:
                payload = {
                    "model": self.config.deepseek_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                }
                response = session.post(
                    "https://api.deepseek.com/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                parsed = self._parse_llm_json_payload(content)
                return self._coerce_llm_plan(parsed, fallback_plan), content
            except Exception as exc:
                last_error = exc
        raise RuntimeError(str(last_error) if last_error else "unknown_deepseek_error")

    def _coerce_llm_plan(self, parsed: dict[str, object], fallback_plan: LLMPlan) -> LLMPlan:
        raw_bias = parsed.get("generator_bias", fallback_plan.generator_bias)
        if not isinstance(raw_bias, dict):
            raw_bias = fallback_plan.generator_bias
        valid_strategy = {"capacity_first", "cluster_then_route", "balanced_search", "distance_priority"}
        valid_exploration = {"conservative", "balanced", "aggressive"}
        valid_refinement = {"light", "balanced", "aggressive"}
        valid_savings = {"low", "medium", "high"}
        valid_seed_policy = {"balanced_portfolio", "external_first", "internal_first"}
        valid_merge_policy = {"route_inheritance", "elite_repair", "seed_select_only"}
        valid_acceptance = {"strict_improvement", "record_to_record"}
        valid_stop_rule = {"elite_plateau", "pyvrp_near_match", "budget_only"}
        valid_roles = {
            "cluster_builder",
            "savings_builder",
            "insertion_builder",
            "repair_agent",
            "exchange_agent",
            "route_partition_builder",
            "capacity_repair_agent",
            "route_recombination_agent",
        }
        valid_role_policy = {"none", "same_roles", "repair_only", "switch_roles"}
        strategy_hint = str(parsed.get("strategy_hint", fallback_plan.strategy_hint))
        exploration_level = str(parsed.get("exploration_level", fallback_plan.exploration_level))
        refinement_policy = str(parsed.get("refinement_policy", fallback_plan.refinement_policy))
        savings_priority = str(parsed.get("savings_priority", fallback_plan.savings_priority))
        seed_selection_policy = str(parsed.get("seed_selection_policy", fallback_plan.seed_selection_policy))
        elite_merge_policy = str(parsed.get("elite_merge_policy", fallback_plan.elite_merge_policy))
        acceptance_policy = str(parsed.get("acceptance_policy", fallback_plan.acceptance_policy))
        stop_rule = str(parsed.get("stop_rule", fallback_plan.stop_rule))
        second_pass_recommended = bool(parsed.get("second_pass_recommended", fallback_plan.second_pass_recommended))
        try:
            second_pass_confidence = max(0.0, min(1.0, float(parsed.get("second_pass_confidence", fallback_plan.second_pass_confidence))))
        except (TypeError, ValueError):
            second_pass_confidence = fallback_plan.second_pass_confidence
        if strategy_hint not in valid_strategy:
            strategy_hint = fallback_plan.strategy_hint
        if exploration_level not in valid_exploration:
            exploration_level = fallback_plan.exploration_level
        if refinement_policy not in valid_refinement:
            refinement_policy = fallback_plan.refinement_policy
        if savings_priority not in valid_savings:
            savings_priority = fallback_plan.savings_priority
        if seed_selection_policy not in valid_seed_policy:
            seed_selection_policy = fallback_plan.seed_selection_policy
        if elite_merge_policy not in valid_merge_policy:
            elite_merge_policy = fallback_plan.elite_merge_policy
        if acceptance_policy not in valid_acceptance:
            acceptance_policy = fallback_plan.acceptance_policy
        if stop_rule not in valid_stop_rule:
            stop_rule = fallback_plan.stop_rule

        raw_solver_order = parsed.get("solver_order", fallback_plan.solver_order)
        solver_order: tuple[str, ...]
        if isinstance(raw_solver_order, (list, tuple)):
            solver_order = tuple(str(item) for item in raw_solver_order if str(item))
        else:
            solver_order = fallback_plan.solver_order

        raw_time_split = parsed.get("solver_time_budget_seconds", fallback_plan.solver_time_budget_seconds or {})
        time_split: dict[str, float] = {}
        if isinstance(raw_time_split, dict):
            for key, value in raw_time_split.items():
                try:
                    time_split[str(key)] = max(0.0, float(value))
                except (TypeError, ValueError):
                    continue
        else:
            time_split = dict(fallback_plan.solver_time_budget_seconds or {})

        raw_repair_schedule = parsed.get("repair_schedule", fallback_plan.repair_schedule)
        if isinstance(raw_repair_schedule, (list, tuple)):
            repair_schedule = tuple(str(item) for item in raw_repair_schedule if str(item))
        else:
            repair_schedule = fallback_plan.repair_schedule
        raw_selected_roles = parsed.get("selected_agent_roles", fallback_plan.selected_agent_roles)
        selected_roles = self._coerce_role_tuple(raw_selected_roles, valid_roles, fallback_plan.selected_agent_roles)
        raw_avoid_roles = parsed.get("avoid_agent_roles", fallback_plan.avoid_agent_roles)
        avoid_roles = self._coerce_role_tuple(raw_avoid_roles, valid_roles, fallback_plan.avoid_agent_roles)
        raw_role_bias = parsed.get("agent_budget_bias", fallback_plan.agent_budget_bias or {})
        role_bias: dict[str, float] = {}
        if isinstance(raw_role_bias, dict):
            for key, value in raw_role_bias.items():
                role = str(key)
                if role not in valid_roles:
                    continue
                try:
                    role_bias[role] = max(0.0, float(value))
                except (TypeError, ValueError):
                    continue
        role_total = sum(role_bias.values())
        if role_total > 0:
            role_bias = {role: value / role_total for role, value in role_bias.items()}
        else:
            role_bias = dict(fallback_plan.agent_budget_bias or {})
        agent_rationale = str(parsed.get("agent_rationale", fallback_plan.agent_rationale))[:600]
        second_pass_role_policy = str(parsed.get("second_pass_role_policy", fallback_plan.second_pass_role_policy))
        if second_pass_role_policy not in valid_role_policy:
            second_pass_role_policy = fallback_plan.second_pass_role_policy
        return LLMPlan(
            strategy_hint=strategy_hint,
            generator_bias={str(key): float(value) for key, value in raw_bias.items()},
            active_generators=tuple(parsed.get("active_generators", ()) or fallback_plan.active_generators),
            priority_generators=tuple(parsed.get("priority_generators", ()) or fallback_plan.priority_generators),
            exploration_level=exploration_level,
            refinement_policy=refinement_policy,
            savings_priority=savings_priority,
            solver_order=solver_order or fallback_plan.solver_order,
            solver_time_budget_seconds=time_split or dict(fallback_plan.solver_time_budget_seconds or {}),
            seed_selection_policy=seed_selection_policy,
            elite_merge_policy=elite_merge_policy,
            repair_schedule=repair_schedule or fallback_plan.repair_schedule,
            acceptance_policy=acceptance_policy,
            stop_rule=stop_rule,
            second_pass_recommended=second_pass_recommended,
            second_pass_confidence=second_pass_confidence,
            selected_agent_roles=selected_roles,
            agent_budget_bias=role_bias,
            avoid_agent_roles=avoid_roles,
            agent_rationale=agent_rationale,
            second_pass_role_policy=second_pass_role_policy,
        )

    @staticmethod
    def _coerce_role_tuple(raw_value: object, valid_roles: set[str], fallback: tuple[str, ...]) -> tuple[str, ...]:
        if not isinstance(raw_value, (list, tuple)):
            return fallback
        roles: list[str] = []
        for item in raw_value:
            role = str(item)
            if role in valid_roles and role not in roles:
                roles.append(role)
        return tuple(roles) or fallback

    @staticmethod
    def _merge_generator_stats(
        first: dict[str, dict[str, float | int]],
        second: dict[str, dict[str, float | int]],
    ) -> dict[str, dict[str, float | int]]:
        merged: dict[str, dict[str, float | int]] = {}
        keys = set(first) | set(second)
        for key in keys:
            left = first.get(key, {})
            right = second.get(key, {})
            generated = int(left.get("generated", 0)) + int(right.get("generated", 0))
            top_k_hits = int(left.get("top_k_hits", 0)) + int(right.get("top_k_hits", 0))
            improvements = int(left.get("improvements", 0)) + int(right.get("improvements", 0))
            duplicate_count = int(left.get("duplicate_count", 0)) + int(right.get("duplicate_count", 0))
            left_eval_count = int(left.get("evaluation_count", 0))
            right_eval_count = int(right.get("evaluation_count", 0))
            evaluation_count = left_eval_count + right_eval_count
            left_avg = float(left.get("average_objective", 0.0) or 0.0)
            right_avg = float(right.get("average_objective", 0.0) or 0.0)
            if evaluation_count > 0:
                average_objective = (
                    left_avg * left_eval_count + right_avg * right_eval_count
                ) / evaluation_count
            else:
                average_objective = float("inf")
            merged[key] = {
                "generated": generated,
                "top_k_hits": top_k_hits,
                "improvements": improvements,
                "duplicate_count": duplicate_count,
                "average_objective": average_objective,
                "evaluation_count": evaluation_count,
            }
        return merged

    def _large_structure_prompt_hint(self, instance_size: int, structure: dict[str, float | int | bool]) -> str:
        if instance_size <= 60:
            return ""
        outer_ring_ratio = float(structure.get("outer_ring_ratio", 0.0))
        angular_dispersion = float(structure.get("angular_dispersion", 0.0))
        far_customer_ratio = float(structure.get("far_customer_ratio", 0.0))
        if outer_ring_ratio >= 0.24 or angular_dispersion >= 0.68 or far_customer_ratio >= 0.28:
            return (
                "For large instances with high outer-ring ratio, high angular dispersion, or many far customers, "
                "prefer cluster_then_route unless strong evidence suggests otherwise. "
                "In such cases, keep angle_sweep and farthest_depot relatively high and avoid overusing balanced_search."
            )
        return "For large instances, use balanced_search only when structure is not strongly radial or dispersed."

    def _apply_agent_profile_plan(
        self,
        plan: LLMPlan,
        bucket_profile: dict[str, object],
        prefer_profile: bool,
    ) -> LLMPlan:
        if not bucket_profile:
            return plan
        profile_roles = recommended_roles_from_profile(bucket_profile)
        avoid_roles = avoid_roles_from_profile(bucket_profile)
        profile_budget = budget_bias_from_profile(bucket_profile)
        if prefer_profile:
            selected_roles = profile_roles
        elif plan.selected_agent_roles:
            selected_roles = tuple(dict.fromkeys((*profile_roles[:2], *plan.selected_agent_roles)))
        else:
            selected_roles = profile_roles
        if not selected_roles:
            return plan
        if prefer_profile or not plan.agent_budget_bias:
            role_bias = profile_budget
        else:
            role_bias = self._blend_role_budget(profile_budget, dict(plan.agent_budget_bias), self.config.agent_profile_strength)
        role_generator_bias = role_budget_to_generator_bias(role_bias)
        generator_bias = dict(plan.generator_bias)
        if role_generator_bias:
            strength = 0.70 if prefer_profile else max(0.0, min(0.85, self.config.agent_profile_strength))
            for name, value in role_generator_bias.items():
                generator_bias[name] = (1.0 - strength) * generator_bias.get(name, 0.0) + strength * value
            if prefer_profile:
                for name in list(generator_bias):
                    if name not in role_generator_bias:
                        generator_bias[name] *= 0.35
        active_generators = role_generators(selected_roles)
        priority_generators = tuple(
            name for name in role_generators(tuple(role_bias.keys()) or selected_roles) if name in active_generators
        )[:4]
        if plan.active_generators and not prefer_profile:
            active_generators = tuple(dict.fromkeys((*plan.active_generators, *active_generators)))
        if plan.priority_generators and not prefer_profile:
            priority_generators = tuple(dict.fromkeys((*plan.priority_generators, *priority_generators)))[:4]
        total = sum(max(0.0, value) for value in generator_bias.values())
        if total > 0:
            generator_bias = {name: max(0.0, value) / total for name, value in generator_bias.items()}
        return LLMPlan(
            strategy_hint=plan.strategy_hint,
            generator_bias=generator_bias,
            active_generators=active_generators or plan.active_generators,
            priority_generators=priority_generators or plan.priority_generators,
            exploration_level=plan.exploration_level,
            refinement_policy=plan.refinement_policy,
            savings_priority=plan.savings_priority,
            solver_order=plan.solver_order,
            solver_time_budget_seconds=dict(plan.solver_time_budget_seconds or {}),
            seed_selection_policy=plan.seed_selection_policy,
            elite_merge_policy=plan.elite_merge_policy,
            repair_schedule=plan.repair_schedule,
            acceptance_policy=plan.acceptance_policy,
            stop_rule=plan.stop_rule,
            second_pass_recommended=plan.second_pass_recommended,
            second_pass_confidence=plan.second_pass_confidence,
            selected_agent_roles=selected_roles,
            agent_budget_bias=role_bias,
            avoid_agent_roles=avoid_roles,
            agent_rationale=plan.agent_rationale or "selected from internal role-agent audit profile",
            second_pass_role_policy=plan.second_pass_role_policy,
        )

    @staticmethod
    def _blend_role_budget(profile_budget: dict[str, float], llm_budget: dict[str, float], profile_strength: float) -> dict[str, float]:
        strength = max(0.0, min(1.0, profile_strength))
        keys = set(profile_budget) | set(llm_budget)
        blended = {
            key: strength * profile_budget.get(key, 0.0) + (1.0 - strength) * llm_budget.get(key, 0.0)
            for key in keys
        }
        total = sum(blended.values())
        if total <= 0:
            return {}
        return {key: value / total for key, value in blended.items() if value > 0}

    def _apply_large_structure_prior(
        self,
        plan: LLMPlan,
        size_tag: str,
        structure: dict[str, float | int | bool],
    ) -> LLMPlan:
        if size_tag != "large":
            return plan

        outer_ring_ratio = float(structure.get("outer_ring_ratio", 0.0))
        angular_dispersion = float(structure.get("angular_dispersion", 0.0))
        far_customer_ratio = float(structure.get("far_customer_ratio", 0.0))
        triggered = outer_ring_ratio >= 0.24 or angular_dispersion >= 0.68 or far_customer_ratio >= 0.28
        if not triggered:
            return plan

        adjusted_bias = dict(plan.generator_bias)
        adjusted_bias["angle_sweep"] = adjusted_bias.get("angle_sweep", 0.0) + 0.08
        adjusted_bias["farthest_depot"] = adjusted_bias.get("farthest_depot", 0.0) + 0.06
        adjusted_bias["random"] = max(0.0, adjusted_bias.get("random", 0.0) - 0.05)
        adjusted_bias["nearest_depot"] = max(0.0, adjusted_bias.get("nearest_depot", 0.0) - 0.03)
        adjusted_bias["clarke_wright_savings"] = adjusted_bias.get("clarke_wright_savings", 0.0) + 0.04
        adjusted_bias["savings_local_search"] = adjusted_bias.get("savings_local_search", 0.0) + 0.05
        adjusted_bias["nearest_insertion"] = max(0.0, adjusted_bias.get("nearest_insertion", 0.0) - 0.02)
        total = sum(adjusted_bias.values())
        if total > 0:
            adjusted_bias = {key: value / total for key, value in adjusted_bias.items()}

        strategy_hint = plan.strategy_hint
        if strategy_hint == "balanced_search" and (outer_ring_ratio >= 0.28 or angular_dispersion >= 0.72):
            strategy_hint = "cluster_then_route"

        return LLMPlan(
            strategy_hint=strategy_hint,
            generator_bias=adjusted_bias,
            active_generators=plan.active_generators,
            priority_generators=plan.priority_generators,
            exploration_level=plan.exploration_level,
            refinement_policy=plan.refinement_policy,
            savings_priority=plan.savings_priority,
        )

    def _stabilize_coordination_plan(self, plan: LLMPlan, size_tag: str) -> LLMPlan:
        ranked = [
            name
            for name, value in sorted(plan.generator_bias.items(), key=lambda item: item[1], reverse=True)
            if value > 0
        ]
        if not ranked:
            return plan

        max_active = 6
        if size_tag == "medium":
            max_active = 6
        elif size_tag == "large":
            max_active = 5

        active_order = list(plan.active_generators) if plan.active_generators else ranked
        active_filtered = [name for name in active_order if name in ranked]
        if not active_filtered:
            active_filtered = ranked[:max_active]

        priority_order = list(plan.priority_generators) if plan.priority_generators else ranked[:3]
        priority_filtered = [name for name in priority_order if name in active_filtered]

        if plan.savings_priority in {"medium", "high"}:
            for name in ("clarke_wright_savings", "savings_local_search"):
                if plan.generator_bias.get(name, 0.0) > 0 and name not in priority_filtered:
                    priority_filtered.append(name)

        for name in ranked:
            if len(priority_filtered) >= 3:
                break
            if name in active_filtered and name not in priority_filtered:
                priority_filtered.append(name)

        trimmed_active: list[str] = []
        for name in [*priority_filtered, *active_filtered, *ranked]:
            if name not in trimmed_active:
                trimmed_active.append(name)
            if len(trimmed_active) >= max_active:
                break

        if size_tag in {"medium", "large"}:
            trimmed_active = [name for name in trimmed_active if not (name == "random" and name not in priority_filtered)]
            if not trimmed_active:
                trimmed_active = ranked[:max_active]

        return LLMPlan(
            strategy_hint=plan.strategy_hint,
            generator_bias=plan.generator_bias,
            active_generators=tuple(trimmed_active),
            priority_generators=tuple(priority_filtered[:3]),
            exploration_level=plan.exploration_level,
            refinement_policy=plan.refinement_policy,
            savings_priority=plan.savings_priority,
        )

    def _blend_with_rule_prior(self, plan: LLMPlan, rule_plan: LLMPlan, size_tag: str, load_ratio: float) -> LLMPlan:
        if size_tag == "large":
            return plan

        tight_capacity = rule_plan.strategy_hint == "capacity_first" and load_ratio >= 0.99
        api_alpha = 0.35 if tight_capacity else 0.60 if size_tag == "medium" else 0.45
        blended_bias = self._blend_weights(rule_plan.generator_bias, plan.generator_bias, alpha=api_alpha)

        active_names: list[str] = []
        active_order = (
            [*rule_plan.priority_generators, *plan.priority_generators, *rule_plan.active_generators, *plan.active_generators]
            if tight_capacity
            else [*plan.active_generators, *rule_plan.active_generators]
        )
        for name in active_order:
            if name not in active_names:
                active_names.append(name)

        priority_names: list[str] = []
        priority_order = (
            [*rule_plan.priority_generators, *plan.priority_generators]
            if tight_capacity
            else [*plan.priority_generators, *rule_plan.priority_generators]
        )
        for name in priority_order:
            if name in blended_bias and name not in priority_names:
                priority_names.append(name)

        return LLMPlan(
            strategy_hint=rule_plan.strategy_hint if tight_capacity else plan.strategy_hint if size_tag == "medium" else rule_plan.strategy_hint,
            generator_bias=blended_bias,
            active_generators=tuple(active_names),
            priority_generators=tuple(priority_names[:4]),
            exploration_level=plan.exploration_level,
            refinement_policy=rule_plan.refinement_policy if tight_capacity else plan.refinement_policy,
            savings_priority=rule_plan.savings_priority if tight_capacity else plan.savings_priority,
        )

    def _expanded_refinement_generators(self, plan: LLMPlan, size_tag: str) -> tuple[str, ...] | None:
        ordered: list[str] = []
        for name in [*plan.priority_generators, *plan.active_generators, *plan.generator_bias.keys()]:
            if name not in ordered and name in {g.name for g in create_default_generators(self.seed + 5100)}:
                ordered.append(name)

        if size_tag == "large":
            extras = ("clarke_wright_savings", "savings_local_search", "worst_arc_lns", "angle_sweep", "farthest_depot", "regret_insertion")
        elif size_tag == "medium":
            extras = ("clarke_wright_savings", "savings_local_search", "worst_arc_lns", "regret_insertion", "nearest_insertion", "angle_sweep")
        else:
            extras = ("clarke_wright_savings", "worst_arc_lns", "nearest_insertion", "regret_insertion", "angle_sweep")

        for name in extras:
            if name not in ordered:
                ordered.append(name)

        limit = 6 if size_tag == "small" else 7 if size_tag == "medium" else 6
        return tuple(ordered[:limit]) or None

    def _refinement_priority_generators(self, plan: LLMPlan, size_tag: str) -> tuple[str, ...] | None:
        expanded = list(self._expanded_refinement_generators(plan, size_tag) or ())
        preferred = list(plan.priority_generators)
        if size_tag == "large":
            preferred.extend(["clarke_wright_savings", "worst_arc_lns", "savings_local_search", "angle_sweep"])
        elif size_tag == "medium":
            preferred.extend(["clarke_wright_savings", "worst_arc_lns", "regret_insertion", "savings_local_search"])
        else:
            preferred.extend(["clarke_wright_savings", "worst_arc_lns", "nearest_insertion", "regret_insertion"])

        ordered: list[str] = []
        for name in preferred:
            if name in expanded and name not in ordered:
                ordered.append(name)
        return tuple(ordered[:3]) or None

    def _refinement_priority_share(self, exploration_level: str, size_tag: str) -> float | None:
        if size_tag == "large":
            return 0.26 if exploration_level == "aggressive" else 0.32
        if size_tag == "medium":
            return 0.24 if exploration_level == "aggressive" else 0.30
        return 0.22

    def _parse_llm_json_payload(self, content: str) -> dict[str, object]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        fenced_start = content.find("```json")
        if fenced_start != -1:
            fenced_start += len("```json")
            fenced_end = content.find("```", fenced_start)
            if fenced_end != -1:
                fenced_payload = content[fenced_start:fenced_end].strip()
                try:
                    return json.loads(fenced_payload)
                except json.JSONDecodeError:
                    pass

        start = content.find("{")
        while start != -1:
            depth = 0
            for idx in range(start, len(content)):
                char = content[idx]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = content[start:idx + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            break
            start = content.find("{", start + 1)

        raise json.JSONDecodeError("No valid JSON object found", content, 0)

    def _case_examples_text(self, case_examples: list[CoordinationCase]) -> str:
        if not case_examples:
            return "No prior successful coordination cases stored yet."
        strong_cases = [case for case in case_examples if case.improvement_ratio > 0.003]
        if not strong_cases:
            return "No strongly positive prior coordination cases stored yet."

        strategy_counts: dict[str, int] = {}
        active_counts: dict[str, int] = {}
        priority_counts: dict[str, int] = {}
        bias_sum: dict[str, float] = {}
        for case in strong_cases:
            strategy_counts[case.strategy_hint] = strategy_counts.get(case.strategy_hint, 0) + 1
            for name in case.active_generators:
                active_counts[name] = active_counts.get(name, 0) + 1
            for name in case.priority_generators:
                priority_counts[name] = priority_counts.get(name, 0) + 1
            for name, value in case.generator_bias.items():
                bias_sum[name] = bias_sum.get(name, 0.0) + value

        strategy = max(strategy_counts.items(), key=lambda item: item[1])[0]
        top_active = [name for name, _ in sorted(active_counts.items(), key=lambda item: (-item[1], item[0]))[:5]]
        top_priority = [name for name, _ in sorted(priority_counts.items(), key=lambda item: (-item[1], item[0]))[:3]]
        avg_bias = {
            name: round(value / len(strong_cases), 4)
            for name, value in sorted(bias_sum.items(), key=lambda item: item[1], reverse=True)[:5]
        }
        avg_improvement = sum(case.improvement_ratio for case in strong_cases) / len(strong_cases)
        return json.dumps(
            {
                "case_count": len(strong_cases),
                "recommended_strategy": strategy,
                "frequent_active_generators": top_active,
                "frequent_priority_generators": top_priority,
                "average_top_bias": avg_bias,
                "average_improvement_ratio": round(avg_improvement, 4),
            },
            ensure_ascii=False,
        )

    def _route_focus_text(
        self,
        instance: CVRPInstance,
        solution: Solution,
        evaluation,
        plan: LLMPlan,
        size_tag: str,
        label: str,
    ) -> str:
        routes = solution.normalized_routes()
        if not routes:
            return json.dumps({"label": label, "focus_routes": []}, ensure_ascii=False)

        focus_route_indices = self._focus_route_indices(
            instance=instance,
            solution=solution,
            evaluation=evaluation,
            plan=plan,
            size_tag=size_tag,
        )
        if not focus_route_indices:
            focus_route_indices = tuple(range(min(1 if size_tag == "small" else 2, len(routes))))

        route_items: list[dict[str, float | int | list[int]]] = []
        for route_index in focus_route_indices:
            if not (0 <= route_index < len(routes)):
                continue
            route = routes[route_index]
            route_load = evaluation.route_loads[route_index] if route_index < len(evaluation.route_loads) else 0
            depot_distances = [
                math.hypot(
                    instance.get_customer(customer_id).x - instance.depot.x,
                    instance.get_customer(customer_id).y - instance.depot.y,
                )
                for customer_id in route
            ]
            mean_depot_distance = mean(depot_distances) if depot_distances else 0.0
            far_customer_count = 0
            if depot_distances:
                distance_mean = mean(depot_distances)
                distance_std = pstdev(depot_distances) if len(depot_distances) > 1 else 0.0
                threshold = distance_mean + distance_std
                far_customer_count = sum(1 for value in depot_distances if value >= threshold)
            route_items.append(
                {
                    "route_index": route_index,
                    "customer_count": len(route),
                    "route_load": route_load,
                    "load_ratio": round(route_load / instance.vehicle_capacity, 4) if instance.vehicle_capacity > 0 else 0.0,
                    "route_distance": round(route_distance(instance, route), 4),
                    "mean_depot_distance": round(mean_depot_distance, 4),
                    "far_customer_count": far_customer_count,
                    "head_customers": route[: min(6, len(route))],
                }
            )

        return json.dumps(
            {
                "label": label,
                "focus_route_count": len(route_items),
                "focus_routes": route_items,
            },
            ensure_ascii=False,
        )

    def _instance_structure_features(self, instance: CVRPInstance) -> dict[str, float | int | bool]:
        customers = instance.customers
        depot = instance.depot
        demands = [customer.demand for customer in customers]
        distances = [math.hypot(customer.x - depot.x, customer.y - depot.y) for customer in customers]
        angles = [math.atan2(customer.y - depot.y, customer.x - depot.x) for customer in customers]

        demand_mean = mean(demands)
        demand_std = pstdev(demands) if len(demands) > 1 else 0.0
        demand_cv = demand_std / demand_mean if demand_mean > 1e-9 else 0.0

        dist_mean = mean(distances)
        dist_std = pstdev(distances) if len(distances) > 1 else 0.0
        dist_max = max(distances) if distances else 0.0
        dist_min = min(distances) if distances else 0.0
        far_threshold = dist_mean + dist_std
        far_ratio = sum(1 for d in distances if d >= far_threshold) / len(distances) if distances else 0.0
        outer_ring_ratio = sum(1 for d in distances if d >= 0.8 * dist_max) / len(distances) if dist_max > 1e-9 else 0.0

        sin_mean = mean(math.sin(angle) for angle in angles) if angles else 0.0
        cos_mean = mean(math.cos(angle) for angle in angles) if angles else 0.0
        angular_dispersion = 1.0 - math.sqrt(sin_mean * sin_mean + cos_mean * cos_mean)
        has_outer_ring = outer_ring_ratio >= 0.25

        return {
            "demand_mean": round(demand_mean, 4),
            "demand_std": round(demand_std, 4),
            "demand_cv": round(demand_cv, 4),
            "depot_distance_mean": round(dist_mean, 4),
            "depot_distance_std": round(dist_std, 4),
            "depot_distance_min": round(dist_min, 4),
            "depot_distance_max": round(dist_max, 4),
            "far_customer_ratio": round(far_ratio, 4),
            "outer_ring_ratio": round(outer_ring_ratio, 4),
            "angular_dispersion": round(angular_dispersion, 4),
            "has_outer_ring": has_outer_ring,
        }

    def _build_initial_generator_weights(
        self,
        plan: LLMPlan,
        config: V4BackboneConfig,
        size_tag: str,
    ) -> dict[str, float]:
        base_names = [generator.name for generator in create_default_generators(self.seed + 5100)]
        weights = {name: max(0.0, plan.generator_bias.get(name, 0.0)) for name in base_names}

        if plan.active_generators:
            active = set(plan.active_generators)
            suppress_factor = 0.45 if size_tag == "small" else 0.55
            for name in list(weights.keys()):
                if name not in active:
                    weights[name] *= suppress_factor
        if plan.priority_generators:
            for rank, name in enumerate(plan.priority_generators):
                if name in weights:
                    weights[name] = weights.get(name, 0.0) + max(0.02, 0.10 - rank * 0.025)

        if plan.savings_priority == "high":
            weights["clarke_wright_savings"] = weights.get("clarke_wright_savings", 0.0) + 0.12
            weights["savings_local_search"] = weights.get("savings_local_search", 0.0) + 0.08
            weights["worst_arc_lns"] = weights.get("worst_arc_lns", 0.0) + 0.10
        elif plan.savings_priority == "medium":
            weights["clarke_wright_savings"] = weights.get("clarke_wright_savings", 0.0) + 0.05
            weights["savings_local_search"] = weights.get("savings_local_search", 0.0) + 0.03
            weights["worst_arc_lns"] = weights.get("worst_arc_lns", 0.0) + 0.05

        weights = self._apply_strategy_hint(weights, plan.strategy_hint, size_tag)
        weights = self._apply_weight_guardrails(weights, size_tag)

        if config.use_feature_generator:
            feature_weight = self._feature_policy_weight(plan.strategy_hint, size_tag)
            shrink = 1.0 - feature_weight
            weights = {name: value * shrink for name, value in weights.items()}
            weights["feature_policy"] = feature_weight

        weights = self._apply_weight_guardrails(weights, size_tag, include_feature=config.use_feature_generator)

        total = sum(weights.values())
        if total <= 0:
            even = 1.0 / len(weights)
            return {name: even for name in weights}
        return {name: value / total for name, value in weights.items()}

    def _coordinated_iteration_budget(self, base_iterations: int, exploration_level: str) -> int:
        if exploration_level == "conservative":
            return max(5, round(base_iterations * 0.80))
        if exploration_level == "aggressive":
            return max(6, round(base_iterations * 1.20))
        return base_iterations

    def _coordinated_candidate_budget(self, base_candidates: int, exploration_level: str) -> int:
        if exploration_level == "conservative":
            return max(8, round(base_candidates * 0.85))
        if exploration_level == "aggressive":
            return max(10, round(base_candidates * 1.25))
        return base_candidates

    def _apply_strategy_hint(self, weights: dict[str, float], strategy_hint: str, size_tag: str) -> dict[str, float]:
        adjusted = dict(weights)
        if strategy_hint == "cluster_then_route":
            boost = 0.10 if size_tag == "medium" else 0.14
            if size_tag == "large":
                boost = 0.18
            adjusted["angle_sweep"] = adjusted.get("angle_sweep", 0.0) + boost
            adjusted["farthest_depot"] = adjusted.get("farthest_depot", 0.0) + boost * 0.60
            adjusted["savings_local_search"] = adjusted.get("savings_local_search", 0.0) + boost * 0.30
            adjusted["worst_arc_lns"] = adjusted.get("worst_arc_lns", 0.0) + boost * 0.55
            adjusted["random"] = max(0.0, adjusted.get("random", 0.0) - boost * 0.65)
            adjusted["clarke_wright_savings"] = adjusted.get("clarke_wright_savings", 0.0) + boost * 0.25
        elif strategy_hint == "capacity_first":
            boost = 0.12 if size_tag == "medium" else 0.16
            adjusted["demand_desc"] = adjusted.get("demand_desc", 0.0) + boost
            adjusted["regret_insertion"] = adjusted.get("regret_insertion", 0.0) + boost * 0.45
            adjusted["worst_arc_lns"] = adjusted.get("worst_arc_lns", 0.0) + boost * 0.65
            adjusted["nearest_depot"] = adjusted.get("nearest_depot", 0.0) + boost * 0.35
            adjusted["random"] = max(0.0, adjusted.get("random", 0.0) - boost * 0.40)
            adjusted["clarke_wright_savings"] = adjusted.get("clarke_wright_savings", 0.0) + boost * 0.20
        elif strategy_hint == "balanced_search":
            adjusted["random"] = adjusted.get("random", 0.0) + 0.03
            adjusted["nearest_depot"] = adjusted.get("nearest_depot", 0.0) + 0.03
            adjusted["nearest_insertion"] = adjusted.get("nearest_insertion", 0.0) + 0.04
            adjusted["regret_insertion"] = adjusted.get("regret_insertion", 0.0) + 0.04
            adjusted["clarke_wright_savings"] = adjusted.get("clarke_wright_savings", 0.0) + 0.05
            adjusted["worst_arc_lns"] = adjusted.get("worst_arc_lns", 0.0) + 0.08
        elif strategy_hint == "distance_priority":
            adjusted["nearest_depot"] = adjusted.get("nearest_depot", 0.0) + 0.08
            adjusted["farthest_depot"] = adjusted.get("farthest_depot", 0.0) + 0.08
            adjusted["nearest_insertion"] = adjusted.get("nearest_insertion", 0.0) + 0.05
            adjusted["worst_arc_lns"] = adjusted.get("worst_arc_lns", 0.0) + 0.06
            adjusted["random"] = max(0.0, adjusted.get("random", 0.0) - 0.04)
            adjusted["clarke_wright_savings"] = adjusted.get("clarke_wright_savings", 0.0) + 0.06
        return adjusted

    def _planner_blend_alpha(self, size_tag: str, llm_mode: str) -> float:
        if llm_mode == "deepseek_api":
            if size_tag == "large":
                return 0.45
            if size_tag == "medium":
                return 0.30
        return 0.25

    def _apply_weight_guardrails(
        self,
        weights: dict[str, float],
        size_tag: str,
        include_feature: bool = False,
    ) -> dict[str, float]:
        guarded = dict(weights)
        minimums = {
            "random": 0.03,
            "demand_desc": 0.03,
            "nearest_depot": 0.03,
            "farthest_depot": 0.03,
            "angle_sweep": 0.03,
            "nearest_insertion": 0.04,
            "regret_insertion": 0.04,
            "clarke_wright_savings": 0.06,
            "savings_local_search": 0.05,
            "worst_arc_lns": 0.05,
        }
        if size_tag == "medium":
            minimums["random"] = 0.04
            minimums["demand_desc"] = 0.05
            minimums["angle_sweep"] = max(minimums["angle_sweep"], 0.06)
            minimums["nearest_insertion"] = max(minimums["nearest_insertion"], 0.06)
            minimums["regret_insertion"] = max(minimums["regret_insertion"], 0.06)
            minimums["clarke_wright_savings"] = max(minimums["clarke_wright_savings"], 0.08)
            minimums["savings_local_search"] = max(minimums["savings_local_search"], 0.07)
            minimums["worst_arc_lns"] = max(minimums["worst_arc_lns"], 0.08)
        for name, floor in minimums.items():
            if name in guarded:
                guarded[name] = max(floor, guarded[name])
        if include_feature and "feature_policy" in guarded:
            feature_cap = 0.14 if size_tag == "medium" else 0.18
            guarded["feature_policy"] = min(feature_cap, max(0.06, guarded["feature_policy"]))
        total = sum(guarded.values())
        if total > 0:
            guarded = {name: value / total for name, value in guarded.items()}
        return guarded

    def _feature_policy_weight(self, strategy_hint: str, size_tag: str) -> float:
        if strategy_hint == "cluster_then_route":
            return 0.12 if size_tag == "medium" else 0.16
        if strategy_hint == "capacity_first":
            return 0.10 if size_tag == "medium" else 0.12
        if strategy_hint == "distance_priority":
            return 0.08
        return 0.06 if size_tag == "medium" else 0.08

    def _adaptive_backbone_config(
        self,
        base_config: V4BackboneConfig,
        size_tag: str,
        llm_mode: str,
        adjustment: dict[str, float | bool],
        plan: LLMPlan | None = None,
    ) -> V4BackboneConfig:
        if llm_mode == "disabled":
            return base_config

        strength = self.config.adaptive_backbone_strength
        teacher_scale = 1.0 + (adjustment.get("teacher_scale", 1.0) - 1.0) * strength
        candidate_scale = 1.0 + (adjustment.get("candidate_scale", 1.0) - 1.0) * strength
        second_pass_scale = 1.0 + (adjustment.get("second_pass_scale", 1.0) - 1.0) * strength

        if size_tag == "large" and plan and plan.strategy_hint == "cluster_then_route":
            angle_bias = float(plan.generator_bias.get("angle_sweep", 0.0))
            farthest_bias = float(plan.generator_bias.get("farthest_depot", 0.0))
            strong_structural_bias = angle_bias + farthest_bias >= 0.72
            if strong_structural_bias:
                teacher_scale *= 0.94
                candidate_scale *= 0.90

        use_feature_generator = base_config.use_feature_generator
        if plan and plan.refinement_policy == "light":
            teacher_scale *= 0.85
            second_pass_scale *= 0.90
        elif plan and plan.refinement_policy == "aggressive":
            teacher_scale *= 1.10
            candidate_scale *= 1.10
            second_pass_scale *= 1.10

        if plan and plan.savings_priority == "high":
            use_feature_generator = False

        active_generator_names = base_config.active_generator_names
        if plan and plan.active_generators:
            active_generator_names = tuple(
                name for name in plan.active_generators if name in {g.name for g in create_default_generators(self.seed + 5100)}
            ) or None
        priority_generator_names = base_config.priority_generator_names
        if plan and plan.priority_generators:
            priority_generator_names = tuple(
                name for name in plan.priority_generators if name in {g.name for g in create_default_generators(self.seed + 5100)}
            ) or None
        priority_share = base_config.priority_share
        if plan:
            if plan.exploration_level == "conservative":
                priority_share = 0.55
            elif plan.exploration_level == "aggressive":
                priority_share = 0.32
            else:
                priority_share = 0.42

        return replace(
            base_config,
            use_feature_generator=use_feature_generator,
            active_generator_names=active_generator_names,
            priority_generator_names=priority_generator_names,
            priority_share=priority_share,
            use_teacher_refinement=bool(adjustment.get("use_teacher_refinement", base_config.use_teacher_refinement)),
            use_medium_second_pass=bool(adjustment.get("use_second_pass", base_config.use_medium_second_pass)),
            use_medium_v3_fallback=bool(adjustment.get("use_v3_fallback", base_config.use_medium_v3_fallback)),
            teacher_iterations_small=max(6, round(base_config.teacher_iterations_small * teacher_scale)),
            teacher_iterations_medium=max(8, round(base_config.teacher_iterations_medium * teacher_scale)),
            teacher_iterations_large=max(5, round(base_config.teacher_iterations_large * teacher_scale)),
            teacher_candidates_small=max(12, round(base_config.teacher_candidates_small * candidate_scale)),
            teacher_candidates_medium=max(16, round(base_config.teacher_candidates_medium * candidate_scale)),
            teacher_candidates_large=max(14, round(base_config.teacher_candidates_large * candidate_scale)),
            second_pass_iterations_medium=max(6, round(base_config.second_pass_iterations_medium * second_pass_scale)),
            second_pass_candidates_medium=max(12, round(base_config.second_pass_candidates_medium * second_pass_scale)),
            v3_fallback_iterations_medium=max(10, round(base_config.v3_fallback_iterations_medium * second_pass_scale)),
            v3_fallback_candidates_medium=max(18, round(base_config.v3_fallback_candidates_medium * candidate_scale)),
        )

    def _blend_weights(self, current_weights: dict[str, float], llm_bias: dict[str, float], alpha: float = 0.3) -> dict[str, float]:
        blended = {}
        all_keys = set(current_weights.keys()) | set(llm_bias.keys())
        for key in all_keys:
            current = current_weights.get(key, 0.0)
            bias = llm_bias.get(key, 0.0)
            blended[key] = (1 - alpha) * current + alpha * bias
        total = sum(blended.values())
        if total > 0:
            blended = {k: v / total for k, v in blended.items()}
        return blended

    def get_planner_logs(self) -> list[LLMPlannerLog]:
        return self.planner_logs

    def get_learning_logs(self) -> list[V5LearningLog]:
        return self.learning_logs

    def get_run_summary(self) -> V5RunSummary | None:
        return self.run_summary

    @classmethod
    def reset_shared_memory(cls, group: str | None = None) -> None:
        if group is None:
            cls.shared_memories = {"default": V5LearningMemory()}
            return
        cls.shared_memories[group] = V5LearningMemory()
