from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from statistics import mean, median, pstdev

from data.instance_generator import generate_random_instance, load_cvrplib_instance
from evaluator.cvrp_evaluator import evaluate_solution
from solver.baselines import (
    adaptive_lns_baseline,
    clarke_wright_savings_baseline,
    elite_hybrid_lns_baseline,
    greedy_baseline,
    multi_start_adaptive_lns_baseline,
    nearest_insertion_baseline,
    random_baseline,
    random_repair_baseline,
    regret_insertion_baseline,
    sweep_baseline,
)
from solver.external_baselines import ExternalBaselineResult, lkh3_cvrp_baseline, ortools_cvrp_baseline, pyvrp_hgs_baseline
from solver.multi_agent_solver import MultiAgentSolver, SolverResult
from solver.models import CVRPInstance, EvaluationResult, Solution
from solver.optimizer import LocalSearchOptimizer
from solver.v4_backbone_solver import V4BackboneConfig, V4BackboneSolver
from solver.v5_llm_guided_solver import LLMPlannerLog, V5Config, V5LearningLog, V5LLMGuidedSolver, V5RunSummary


@dataclass(frozen=True)
class Scenario:
    name: str
    n: int
    vehicles: int
    capacity: int
    max_iter: int
    candidates: int
    seeds: list[int]


@dataclass(frozen=True)
class ExperimentProtocol:
    name: str
    max_api_calls: int | None = None


@dataclass(frozen=True)
class ResultRow:
    scenario: str
    method: str
    method_role: str
    seed: int
    customers: int
    objective: float
    distance: float
    feasible: bool
    iterations: int
    evaluations: int
    duplicates: int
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
    best_solution: list[list[int]]


@dataclass(frozen=True)
class ExperimentCaseBundle:
    results: list[ResultRow]
    curves: list[CurveRow]
    planner_logs: list[PlannerAuditRow]
    learning_logs: list[V5LearningLog]


@dataclass(frozen=True)
class PlannerAuditRow:
    scenario: str
    method: str
    method_role: str
    seed: int
    log_index: int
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
    selected_agent_roles: tuple[str, ...]
    agent_budget_bias: dict[str, float]
    avoid_agent_roles: tuple[str, ...]
    agent_rationale: str
    second_pass_role_policy: str
    llm_mode: str
    response_status: str
    llm_prompt: str | None
    llm_raw_response: str | None


@dataclass(frozen=True)
class CurveRow:
    scenario: str
    method: str
    seed: int
    iteration: int
    best_objective: float
    best_distance: float
    feasible: bool
    duplicates: int
    weights: dict[str, float]


@dataclass(frozen=True)
class LearnRow:
    round: int
    objective: float
    distance: float
    improvement: float
    evaluations: int
    duplicates: int
    weights: dict[str, float]


@dataclass(frozen=True)
class TransferRow:
    train_scenario: str
    test_scenario: str
    train_seed: int
    test_seed: int
    scratch_objective: float
    transfer_objective: float
    improvement: float
    scratch_evaluations: int
    transfer_evaluations: int
    learned_weights: dict[str, float]


@dataclass(frozen=True)
class BenchmarkComparisonRow:
    benchmark_group: str
    benchmark_name: str
    scenario: str
    objective: float
    gap_vs_v5: float
    reference: str


@dataclass(frozen=True)
class BenchmarkRunRow:
    benchmark_name: str
    method: str
    method_role: str
    objective: float
    feasible: bool
    evaluations: int
    total_evaluations_including_rescue: int
    iterations: int
    customers: int
    vehicle_capacity: int
    vehicle_count: int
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
    wall_time_seconds: float
    baseline_objective: float
    comparable_v4_objective: float
    baseline_source: str
    used_external_baseline: bool
    coordinated_iterations: int
    coordinated_candidates: int
    priority_share: float
    best_solution_source: str


@dataclass(frozen=True)
class BenchmarkGapRow:
    benchmark_name: str
    method: str
    objective: float
    reference_objective: float
    gap_percent: float
    reference: str


@dataclass(frozen=True)
class ExternalBaselineStatusRow:
    benchmark_name: str
    method: str
    available: bool
    status: str
    objective: float | None
    feasible: bool | None
    wall_time_seconds: float
    note: str


@dataclass(frozen=True)
class AblationSummaryRow:
    scenario: str
    method: str
    method_role: str
    runs: int
    mean_objective: float
    median_objective: float
    std_objective: float
    best_objective: float
    mean_total_evaluations: float
    mean_api_calls: float
    api_success_rate: float
    rule_floor_rescue_rate: float
    v4_rescue_rate: float


@dataclass(frozen=True)
class PairedImprovementRow:
    scenario: str
    seed: int
    reference_method: str
    compared_method: str
    reference_objective: float
    compared_objective: float
    improvement: float
    improvement_percent: float
    compared_api_calls: int
    compared_rule_floor_rescue: bool
    compared_v4_rescue: bool


@dataclass(frozen=True)
class BenchmarkMethodSummaryRow:
    method: str
    method_role: str
    benchmark_count: int
    feasible_count: int
    infeasible_count: int
    mean_feasible_objective: float | None
    median_feasible_objective: float | None
    std_feasible_objective: float | None
    mean_gap_percent: float | None
    median_gap_percent: float | None
    best_gap_percent: float | None
    worst_gap_percent: float | None
    mean_total_evaluations: float
    mean_wall_time_seconds: float


@dataclass(frozen=True)
class PerformanceProfileRow:
    method: str
    method_role: str
    tau: float
    solved_fraction: float
    benchmark_count: int


@dataclass(frozen=True)
class BenchmarkPairedSignTestRow:
    reference_method: str
    compared_method: str
    pairs: int
    wins: int
    losses: int
    ties: int
    mean_improvement: float
    median_improvement: float
    sign_test_p_value: float | None


@dataclass(frozen=True)
class LiteratureComparisonRow:
    benchmark_name: str
    benchmark_group: str
    compared_method: str
    category: str
    objective: float
    reference_objective: float
    gap_percent: float
    source: str
    note: str


@dataclass(frozen=True)
class ExternalComparisonRow:
    benchmark_name: str
    compared_method: str
    compared_category: str
    reference_type: str
    reference_name: str
    objective: float
    reference_objective: float
    gap_percent: float
    source: str
    note: str


def load_deepseek_api_key() -> str | None:
    env_key = os.environ.get("DEEPSEEK_API_KEY")
    if env_key:
        return _normalize_api_key(env_key)
    return None


def _normalize_api_key(value: str) -> str | None:
    normalized = value.strip().strip("\"'")
    return normalized or None


def scenarios() -> list[Scenario]:
    return [
        Scenario("small_n20", 20, 4, 30, 30, 20, [42, 43, 44, 45, 46]),
        Scenario("medium_n50", 50, 8, 45, 35, 28, [42, 43, 44, 45, 46]),
        Scenario("large_n100", 100, 15, 45, 25, 32, [42, 43, 44]),
    ]


def configured_scenarios() -> list[Scenario]:
    base = scenarios()
    mode = os.environ.get("CVRP_EXPERIMENT_MODE", "full").strip().lower()
    if mode != "quick":
        return base
    quick_overrides = {
        "small_n20": [42, 45],
        "medium_n50": [42, 44],
        "large_n100": [42],
    }
    return [
        Scenario(s.name, s.n, s.vehicles, s.capacity, s.max_iter, s.candidates, quick_overrides.get(s.name, s.seeds[:1]))
        for s in base
    ]


def experiment_workers() -> int:
    raw = os.environ.get("CVRP_EXPERIMENT_WORKERS", "").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def active_experiment_protocol() -> ExperimentProtocol:
    name = os.environ.get("CVRP_EXPERIMENT_PROTOCOL", "paper_ablation").strip() or "paper_ablation"
    raw_max_api_calls = os.environ.get("CVRP_MAX_API_CALLS", "").strip()
    if not raw_max_api_calls:
        return ExperimentProtocol(name=name, max_api_calls=None)
    try:
        return ExperimentProtocol(name=name, max_api_calls=max(0, int(raw_max_api_calls)))
    except ValueError:
        return ExperimentProtocol(name=name, max_api_calls=None)


def enabled_v5_methods() -> set[str]:
    mode = os.environ.get("CVRP_V5_METHOD_SET", "").strip()
    mode_key = mode.lower()
    if mode and mode_key not in {"all", "ablation", "core"}:
        aliases = {
            "no_api": "V5 no-API (rule raw)",
            "rule_raw": "V5 no-API (rule raw)",
            "v5_rule_raw": "V5 no-API (rule raw)",
            "no_api_strict": "V5 no-API (strict no-baseline)",
            "rule_raw_strict": "V5 no-API (strict no-baseline)",
            "v5_rule_raw_strict": "V5 no-API (strict no-baseline)",
            "api_raw": "V5 API raw",
            "v5_api_raw": "V5 API raw",
            "api_raw_strict": "V5 API raw (strict no-baseline)",
            "v5_api_raw_strict": "V5 API raw (strict no-baseline)",
            "feedback": "V5 API + feedback",
            "api_feedback": "V5 API + feedback",
            "v5_api_feedback": "V5 API + feedback",
            "api_agent_profile": "V5 API + agent profile",
            "v5_api_agent_profile": "V5 API + agent profile",
            "role_agent_only": "V5 role-agent only",
            "v5_role_agent_only": "V5 role-agent only",
            "role_agent_llm": "V5 role-agent + LLM",
            "v5_role_agent_llm": "V5 role-agent + LLM",
            "memory": "V5 API + memory",
            "api_memory": "V5 API + memory",
            "v5_api_memory": "V5 API + memory",
            "rule_floor": "V5 API + rule floor",
            "api_rule_floor": "V5 API + rule floor",
            "v5_api_rule_floor": "V5 API + rule floor",
            "guarded": "V5 guarded (API)",
            "api_guarded": "V5 guarded (API)",
            "v5_api_guarded": "V5 guarded (API)",
            "internal_elite": "V5 internal elite (API)",
            "api_internal_elite": "V5 internal elite (API)",
            "v5_internal_elite": "V5 internal elite (API)",
            "feedback_internal_elite": "V5 feedback + internal elite",
            "api_feedback_internal_elite": "V5 feedback + internal elite",
            "v5_feedback_internal_elite": "V5 feedback + internal elite",
            "champion": "V6 champion (hybrid)",
            "hybrid": "V6 champion (hybrid)",
            "v6_champion": "V6 champion (hybrid)",
            "champion_hybrid": "V6 champion (hybrid)",
        }
        selected: set[str] = set()
        for item in mode.replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            selected.add(aliases.get(item.lower(), item))
        return selected
    if mode_key == "all":
        return {
            "V5 no-API (rule raw)",
            "V5 API raw",
            "V5 API + feedback",
            "V5 API + agent profile",
            "V5 role-agent only",
            "V5 role-agent + LLM",
            "V5 API + memory",
            "V5 API + rule floor",
            "V5 guarded (API)",
            "V5 internal elite (API)",
            "V5 feedback + internal elite",
            "V6 champion (hybrid)",
        }
    if mode_key == "ablation":
        return {"V5 no-API (rule raw)", "V5 API raw", "V5 API + feedback", "V5 API + memory", "V5 API + rule floor"}
    if mode_key == "core":
        return {"V5 no-API (rule raw)", "V5 API raw"}
    return {"V5 no-API (rule raw)", "V5 API raw", "V5 guarded (API)"}


def include_learning_experiment() -> bool:
    return _env_flag("CVRP_INCLUDE_LEARNING", False)


def include_transfer_experiment() -> bool:
    return _env_flag("CVRP_INCLUDE_TRANSFER", False)


def include_benchmark_experiment() -> bool:
    return _env_flag("CVRP_INCLUDE_BENCHMARK", False)


def ortools_time_limit_seconds() -> int:
    raw = os.environ.get("CVRP_OR_TOOLS_TIME_LIMIT_SECONDS", "").strip()
    if not raw:
        return 10
    try:
        return max(1, int(raw))
    except ValueError:
        return 10


def pyvrp_time_limit_seconds() -> int:
    raw = os.environ.get("CVRP_PYVRP_TIME_LIMIT_SECONDS", "").strip()
    if not raw:
        return 10
    try:
        return max(1, int(raw))
    except ValueError:
        return 10


def lkh_time_limit_seconds() -> int:
    raw = os.environ.get("CVRP_LKH_TIME_LIMIT_SECONDS", "").strip()
    if not raw:
        return 10
    try:
        return max(1, int(raw))
    except ValueError:
        return 10


def print_instance(s: Scenario, instance: CVRPInstance) -> None:
    total_demand = sum(c.demand for c in instance.customers)
    print(f"=== Scenario {s.name} ===")
    print(f"Customers: {s.n}, vehicles: {s.vehicles}, capacity: {s.capacity}")
    print(f"Total demand: {total_demand}, total capacity: {s.vehicles * s.capacity}")
    print()


def print_solution(title: str, solution: Solution, evaluation: EvaluationResult) -> None:
    print(f"=== {title} ===")
    print(f"Best solution: {solution.routes}")
    print(f"Objective value: {evaluation.objective:.2f}")
    print(f"Total distance: {evaluation.total_distance:.2f}")
    print(f"Feasible: {evaluation.feasible}")
    print(f"Route loads: {list(evaluation.route_loads)}")
    print()


def greedy_local_search(instance: CVRPInstance, seed: int) -> tuple[Solution, EvaluationResult]:
    solution = greedy_baseline(instance)
    improved = LocalSearchOptimizer(seed + 700).improve(instance, solution, attempts=180)
    improved.source = "greedy_local_search"
    return improved, evaluate_solution(instance, improved)


def savings_local_search(instance: CVRPInstance, seed: int) -> tuple[Solution, EvaluationResult]:
    solution = clarke_wright_savings_baseline(instance)
    improved = LocalSearchOptimizer(seed + 900).improve(instance, solution, attempts=220)
    improved.source = "savings_local_search"
    return improved, evaluate_solution(instance, improved)


def run_solver(instance: CVRPInstance, s: Scenario, seed: int, method: str, memory: bool, optimizer: bool, adaptive: bool) -> SolverResult:
    solver = MultiAgentSolver(
        max_iterations=s.max_iter,
        top_k=5,
        candidates_per_iteration=s.candidates,
        patience=5,
        seed=seed + 100,
        use_memory=memory,
        use_optimizer=optimizer,
        adaptive_weights=adaptive,
    )
    result = solver.solve(instance)
    print_line(method, seed, result.best_evaluation, result.iteration_count, result.evaluated_count, result.duplicate_count)
    return result


def run_v4_solver(instance: CVRPInstance, s: Scenario, seed: int, method: str = "V4 hybrid learning", config: V4BackboneConfig | None = None) -> SolverResult:
    solver = V4BackboneSolver(
        max_iterations=s.max_iter,
        candidates_per_iteration=s.candidates,
        seed=seed + 4000,
        config=config,
    )
    result = solver.solve(instance)
    print_line(method, seed, result.best_evaluation, result.iteration_count, result.evaluated_count, result.duplicate_count)
    return result


def run_v5_solver(
    instance: CVRPInstance,
    s: Scenario,
    seed: int,
    method: str = "V5 guarded (API)",
    config: V5Config | None = None,
    baseline_result: SolverResult | None = None,
    baseline_objective: float | None = None,
    instance_path: str | Path | None = None,
) -> tuple[SolverResult, V5LLMGuidedSolver]:
    solver = V5LLMGuidedSolver(
        max_iterations=s.max_iter,
        candidates_per_iteration=s.candidates,
        seed=seed + 5000,
        config=config,
    )
    result = solver.solve(
        instance,
        baseline_v4_result=baseline_result,
        baseline_objective=baseline_objective,
        instance_path=str(instance_path) if instance_path is not None else None,
    )
    planner_logs = solver.get_planner_logs()
    if planner_logs:
        latest_log = planner_logs[-1]
        mode_text = "API" if latest_log.llm_mode == "deepseek_api" else "RULE"
        print(f"[V5 Planner] mode={mode_text} | strategy={latest_log.strategy_hint} | bias={latest_log.generator_bias}")
    learning_logs = solver.get_learning_logs()
    if learning_logs:
        latest_learning = learning_logs[-1]
        print(f"[V5 Learning] bucket={latest_learning.scenario_bucket} | best={latest_learning.best_so_far:.2f} | delta={latest_learning.improvement_vs_best:.2f} | reward={latest_learning.reward:.4f} | memory={latest_learning.memory_snapshot} | backbone={latest_learning.backbone_snapshot}")
    run_summary = solver.get_run_summary()
    if run_summary:
        print(
            "[V5 Run] "
            f"requested={run_summary.requested_llm_mode} | actual={run_summary.actual_llm_mode} | "
            f"api_success={run_summary.api_success} | feedback={run_summary.used_feedback_coordination} | "
            f"rule_floor={run_summary.used_api_rule_floor}/{run_summary.used_rule_floor_rescue} | "
            f"warm_start={run_summary.used_v4_warm_start} | rescue={run_summary.used_v4_rescue} | "
            f"prior_memory={run_summary.used_prior_memory} | "
            f"iters={run_summary.coordinated_iterations} | cand={run_summary.coordinated_candidates} | "
            f"shift={run_summary.initial_weight_shift_l1:.3f} | best_source={run_summary.best_solution_source} | "
            f"raw_eval={run_summary.raw_v5_search_evaluations} | v5_eval={run_summary.v5_search_evaluations} | "
            f"rule_eval={run_summary.api_rule_floor_evaluations} | "
            f"v4_eval={run_summary.v4_baseline_evaluations} | "
            f"total_eval={run_summary.total_evaluations_including_rescue} | wall={run_summary.wall_time_seconds:.3f}s"
        )
        if run_summary.external_seed_used:
            print(
                "[V5 Champion] "
                f"seeds={run_summary.external_seed_used} | "
                f"elite={run_summary.elite_pool_size} | "
                f"mix={run_summary.final_source_mix} | "
                f"time_split={run_summary.time_split_seconds}"
            )
    print_line(method, seed, result.best_evaluation, result.iteration_count, result.evaluated_count, result.duplicate_count)
    return result, solver


def print_line(method: str, seed: int, ev: EvaluationResult, iters: int, evals: int, dups: int) -> None:
    print(f"{method:<28} | seed={seed:<3} | objective={ev.objective:9.2f} | distance={ev.total_distance:9.2f} | iters={iters:2d} | eval={evals:4d} | dup={dups:4d}")


def row(
    s: Scenario,
    method: str,
    seed: int,
    sol: Solution,
    ev: EvaluationResult,
    iters: int = 0,
    evals: int = 1,
    dups: int = 0,
    run_summary: V5RunSummary | None = None,
) -> ResultRow:
    return ResultRow(
        s.name,
        method,
        _method_role(method),
        seed,
        s.n,
        ev.objective,
        ev.total_distance,
        ev.feasible,
        iters,
        evals,
        dups,
        run_summary.requested_llm_mode if run_summary else "n/a",
        run_summary.actual_llm_mode if run_summary else "n/a",
        run_summary.api_success if run_summary else False,
        run_summary.api_call_count if run_summary else 0,
        run_summary.api_feedback_call_count if run_summary else 0,
        run_summary.api_error_count if run_summary else 0,
        run_summary.max_api_calls if run_summary else None,
        run_summary.used_feedback_coordination if run_summary else False,
        run_summary.allowed_api_rule_floor if run_summary else False,
        run_summary.allowed_api_baseline_floor if run_summary else False,
        run_summary.allowed_v4_warm_start if run_summary else False,
        run_summary.allowed_v4_floor_rescue if run_summary else False,
        run_summary.used_api_rule_floor if run_summary else False,
        run_summary.used_rule_floor_rescue if run_summary else False,
        run_summary.used_v4_warm_start if run_summary else False,
        run_summary.used_v4_rescue if run_summary else False,
        run_summary.used_learning_memory if run_summary else False,
        run_summary.used_prior_memory if run_summary else False,
        run_summary.raw_v5_search_evaluations if run_summary else evals,
        run_summary.v5_search_evaluations if run_summary else evals,
        run_summary.v4_baseline_evaluations if run_summary else 0,
        run_summary.api_rule_floor_evaluations if run_summary else 0,
        run_summary.total_evaluations_including_rescue if run_summary else evals,
        round(run_summary.wall_time_seconds, 6) if run_summary else 0.0,
        run_summary.baseline_objective if run_summary else 0.0,
        run_summary.comparable_v4_objective if run_summary else 0.0,
        run_summary.baseline_source if run_summary else "none",
        run_summary.used_external_baseline if run_summary else False,
        run_summary.coordinated_iterations if run_summary else iters,
        run_summary.coordinated_candidates if run_summary else 0,
        run_summary.priority_share if run_summary else 0.0,
        run_summary.planned_active_generators if run_summary else (),
        run_summary.planned_priority_generators if run_summary else (),
        run_summary.initial_weight_shift_l1 if run_summary else 0.0,
        run_summary.best_solution_source if run_summary else sol.source,
        sol.routes,
    )


def curve_rows(s: Scenario, method: str, seed: int, result: SolverResult) -> list[CurveRow]:
    return [CurveRow(s.name, method, seed, r.iteration, r.best_objective, r.best_distance, r.feasible, r.duplicate_count, getattr(r, "generator_weights", {"temperature": getattr(r, "temperature", 0.0)})) for r in result.history]


def planner_audit_rows(s: Scenario, method: str, seed: int, logs: list[LLMPlannerLog]) -> list[PlannerAuditRow]:
    rows: list[PlannerAuditRow] = []
    for index, log in enumerate(logs):
        rows.append(
            PlannerAuditRow(
                scenario=s.name,
                method=method,
                method_role=_method_role(method),
                seed=seed,
                log_index=index,
                call_stage=log.call_stage,
                instance_size=log.instance_size,
                vehicle_count=log.vehicle_count,
                total_demand=log.total_demand,
                load_ratio=log.load_ratio,
                size_tag=log.size_tag,
                outer_ring_ratio=log.outer_ring_ratio,
                angular_dispersion=log.angular_dispersion,
                far_customer_ratio=log.far_customer_ratio,
                strategy_hint=log.strategy_hint,
                generator_bias=log.generator_bias,
                active_generators=log.active_generators,
                priority_generators=log.priority_generators,
                exploration_level=log.exploration_level,
                refinement_policy=log.refinement_policy,
                savings_priority=log.savings_priority,
                selected_agent_roles=log.selected_agent_roles,
                agent_budget_bias=log.agent_budget_bias,
                avoid_agent_roles=log.avoid_agent_roles,
                agent_rationale=log.agent_rationale,
                second_pass_role_policy=log.second_pass_role_policy,
                llm_mode=log.llm_mode,
                response_status=log.response_status,
                llm_prompt=log.llm_prompt,
                llm_raw_response=log.llm_raw_response,
            )
        )
    return rows


def save_dataclass_rows(path: Path, rows: list[object], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            writer.writerow({name: getattr(item, name) for name in fields})


def save_jsonl_rows(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def benchmark_instance_files() -> list[Path]:
    benchmark_dir = Path("data/benchmarks")
    if not benchmark_dir.exists():
        return []
    files = sorted(benchmark_dir.rglob("*.vrp"))
    if not _env_flag("CVRP_INCLUDE_SAMPLE_BENCHMARK", False):
        files = [path for path in files if path.stem != "sample"]
    if not _env_flag("CVRP_INCLUDE_X_BENCHMARK", False):
        files = [path for path in files if not path.stem.startswith("X-")]

    raw_names = os.environ.get("CVRP_BENCHMARK_NAMES", "").strip()
    if raw_names:
        selected_names = {item.strip() for item in raw_names.replace(";", ",").split(",") if item.strip()}
        files = [path for path in files if path.stem in selected_names]

    raw_limit = os.environ.get("CVRP_BENCHMARK_LIMIT", "").strip()
    if raw_limit:
        try:
            files = files[: max(0, int(raw_limit))]
        except ValueError:
            pass
    return files


def load_benchmark_reference() -> dict[str, tuple[float, str]]:
    reference_path = Path("data/benchmarks/best_known.csv")
    if not reference_path.exists():
        return {}

    references: dict[str, tuple[float, str]] = {}
    with reference_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            name = raw.get("benchmark_name", "").strip()
            if not name:
                continue
            objective = float(raw["objective"])
            reference = raw.get("reference", "").strip()
            references[name] = (objective, reference)
    return references


def load_literature_baselines() -> list[dict[str, str]]:
    literature_path = Path("data/benchmarks/literature_baselines.csv")
    if not literature_path.exists():
        return []

    with literature_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_v5_variants(deepseek_key: str | None, protocol: ExperimentProtocol | None = None) -> list[tuple[str, V5Config]]:
    protocol = protocol or active_experiment_protocol()
    api_enabled = bool(deepseek_key)
    variants = [
        (
            "V5 no-API (rule raw)",
            V5Config(
                use_deepseek_api=False,
                deepseek_api_key=None,
                use_learning_memory=False,
                use_prior_memory=False,
                share_learning_memory=False,
                use_feedback_coordination=False,
                use_v4_warm_start=False,
                use_v4_floor_rescue=False,
                use_api_rule_floor=False,
                use_api_baseline_floor=False,
                max_api_calls=protocol.max_api_calls,
                memory_group="v5_rule_raw",
            ),
        ),
        (
            "V5 no-API (strict no-baseline)",
            V5Config(
                use_deepseek_api=False,
                deepseek_api_key=None,
                use_learning_memory=False,
                use_prior_memory=False,
                share_learning_memory=False,
                use_feedback_coordination=False,
                use_v4_warm_start=False,
                use_v4_floor_rescue=False,
                use_api_rule_floor=False,
                use_api_baseline_floor=False,
                allow_baseline_signal=False,
                max_api_calls=protocol.max_api_calls,
                memory_group="v5_rule_raw_strict",
            ),
        ),
        (
            "V5 role-agent only",
            V5Config(
                use_deepseek_api=False,
                deepseek_api_key=None,
                use_learning_memory=False,
                use_prior_memory=False,
                share_learning_memory=False,
                use_feedback_coordination=False,
                use_v4_warm_start=False,
                use_v4_floor_rescue=False,
                use_api_rule_floor=False,
                use_api_baseline_floor=False,
                max_api_calls=protocol.max_api_calls,
                memory_group="v5_role_agent_only",
                use_agent_profile=True,
                agent_profile_mode="rule",
                agent_profile_strength=0.80,
                light_postprocess_only=True,
            ),
        ),
    ]
    if not api_enabled:
        return variants
    variants.extend(
        [
            (
                "V5 API raw",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_raw",
                ),
            ),
            (
                "V5 API raw (strict no-baseline)",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    allow_baseline_signal=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_raw_strict",
                ),
            ),
            (
                "V5 API + feedback",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=True,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_feedback",
                    light_postprocess_only=True,
                ),
            ),
            (
                "V5 API + agent profile",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_agent_profile",
                    use_agent_profile=True,
                    agent_profile_mode="llm",
                    agent_profile_strength=0.65,
                    light_postprocess_only=True,
                ),
            ),
            (
                "V5 role-agent + LLM",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_role_agent_llm",
                    use_agent_profile=True,
                    agent_profile_mode="llm",
                    agent_profile_strength=0.70,
                    light_postprocess_only=True,
                ),
            ),
            (
                "V5 API + memory",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=True,
                    use_prior_memory=True,
                    share_learning_memory=True,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_memory",
                ),
            ),
            (
                "V5 API + rule floor",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=True,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_api_rule_floor",
                ),
            ),
            (
                "V5 guarded (API)",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=True,
                    use_prior_memory=True,
                    share_learning_memory=True,
                    use_feedback_coordination=True,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=True,
                    use_api_rule_floor=True,
                    use_api_baseline_floor=True,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_guarded_api",
                ),
            ),
            (
                "V5 internal elite (API)",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=True,
                    use_prior_memory=True,
                    share_learning_memory=True,
                    use_feedback_coordination=True,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_internal_elite_api",
                    use_internal_elite_agent_pass=True,
                    internal_elite_pool_size=4,
                    internal_elite_acceptance_policy="record_to_record",
                    internal_elite_relative_gap=0.008,
                    internal_elite_max_extra_evaluations=96,
                    light_postprocess_only=True,
                ),
            ),
            (
                "V5 feedback + internal elite",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=True,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v5_feedback_internal_elite",
                    use_internal_elite_agent_pass=True,
                    internal_elite_pool_size=4,
                    internal_elite_acceptance_policy="record_to_record",
                    internal_elite_relative_gap=0.008,
                    internal_elite_max_extra_evaluations=96,
                ),
            ),
            (
                "V6 champion (hybrid)",
                V5Config(
                    use_deepseek_api=True,
                    deepseek_api_key=deepseek_key,
                    use_learning_memory=False,
                    use_prior_memory=False,
                    share_learning_memory=False,
                    use_feedback_coordination=False,
                    use_v4_warm_start=False,
                    use_v4_floor_rescue=False,
                    use_api_rule_floor=False,
                    use_api_baseline_floor=False,
                    max_api_calls=protocol.max_api_calls,
                    memory_group="v6_champion_hybrid",
                    champion_hybrid=True,
                    champion_total_budget_seconds=12.0,
                    champion_solver_time_budget_seconds={
                        "pyvrp": 6.0,
                        "lkh": 2.0,
                        "ortools": 1.0,
                        "internal": 0.0,
                        "repair": 0.0,
                    },
                ),
            ),
        ]
    )
    return variants


def run_single_case_experiment(s: Scenario, seed: int, deepseek_key: str | None) -> ExperimentCaseBundle:
    results: list[ResultRow] = []
    curves: list[CurveRow] = []
    v5_planner_logs: list[PlannerAuditRow] = []
    v5_learning_logs: list[V5LearningLog] = []
    enabled_methods = enabled_v5_methods()
    v5_variants = [(name, config) for name, config in build_v5_variants(deepseek_key) if name in enabled_methods]
    instance = generate_random_instance(s.n, s.vehicles, s.capacity, seed=seed)

    baselines = [
        ("Random baseline", random_baseline(instance, seed), None),
        ("Random + Repair", random_repair_baseline(instance, seed), None),
        ("Greedy baseline", greedy_baseline(instance), None),
        ("Nearest insertion", nearest_insertion_baseline(instance), None),
        ("Regret insertion", regret_insertion_baseline(instance), None),
        ("Sweep heuristic", sweep_baseline(instance), None),
        ("Clarke-Wright savings", clarke_wright_savings_baseline(instance), None),
    ]
    gls_sol, gls_ev = greedy_local_search(instance, seed)
    baselines.append(("Greedy + Local Search", gls_sol, gls_ev))
    sls_sol, sls_ev = savings_local_search(instance, seed)
    baselines.append(("Savings + Local Search", sls_sol, sls_ev))
    alns_sol = adaptive_lns_baseline(instance, seed)
    baselines.append(("Adaptive LNS baseline", alns_sol, None))
    ms_alns_sol = multi_start_adaptive_lns_baseline(instance, seed)
    baselines.append(("Multi-start Adaptive LNS", ms_alns_sol, None))
    elite_lns_sol = elite_hybrid_lns_baseline(instance, seed)
    baselines.append(("Elite Hybrid LNS", elite_lns_sol, None))

    for name, sol, ev in baselines:
        ev = ev or evaluate_solution(instance, sol)
        results.append(row(s, name, seed, sol, ev))

    cw_baseline_solution = clarke_wright_savings_baseline(instance)
    cw_baseline_eval = evaluate_solution(instance, cw_baseline_solution)
    v4_res = run_v4_solver(instance, s, seed, method="V4 hybrid learning", config=V4BackboneConfig())
    results.append(row(s, "V4 hybrid learning", seed, v4_res.best_solution, v4_res.best_evaluation, v4_res.iteration_count, v4_res.evaluated_count, v4_res.duplicate_count))
    curves.extend(curve_rows(s, "V4 hybrid learning", seed, v4_res))
    v5_baseline_objective = min(v4_res.best_evaluation.objective, cw_baseline_eval.objective)

    for method_name, v5_config in v5_variants:
        v5_res, v5_solver = run_v5_solver(
            instance,
            s,
            seed,
            method=method_name,
            config=v5_config,
            baseline_result=v4_res,
            baseline_objective=v5_baseline_objective,
        )
        results.append(
            row(
                s,
                method_name,
                seed,
                v5_res.best_solution,
                v5_res.best_evaluation,
                v5_res.iteration_count,
                v5_res.evaluated_count,
                v5_res.duplicate_count,
                v5_solver.get_run_summary(),
            )
        )
        curves.extend(curve_rows(s, method_name, seed, v5_res))
        v5_planner_logs.extend(planner_audit_rows(s, method_name, seed, v5_solver.get_planner_logs()))
        v5_learning_logs.extend(v5_solver.get_learning_logs())

    methods = [
        ("MA without Memory", False, True, False),
        ("MA without Optimizer", True, False, False),
        ("MA fixed weights", True, True, False),
        ("Full MA adaptive", True, True, True),
    ]
    for name, mem, opt, adaptive in methods:
        res = run_solver(instance, s, seed, name, mem, opt, adaptive)
        results.append(row(s, name, seed, res.best_solution, res.best_evaluation, res.iteration_count, res.evaluated_count, res.duplicate_count))
        curves.extend(curve_rows(s, name, seed, res))

    return ExperimentCaseBundle(results, curves, v5_planner_logs, v5_learning_logs)


def run_scenario_experiment(s: Scenario, deepseek_key: str | None) -> ExperimentCaseBundle:
    results: list[ResultRow] = []
    curves: list[CurveRow] = []
    planner_logs: list[PlannerAuditRow] = []
    learning_logs: list[V5LearningLog] = []
    for _, config in [(name, cfg) for name, cfg in build_v5_variants(deepseek_key) if name in enabled_v5_methods()]:
        V5LLMGuidedSolver.reset_shared_memory(config.memory_group)

    for seed_i, seed in enumerate(s.seeds):
        instance = generate_random_instance(s.n, s.vehicles, s.capacity, seed=seed)
        if seed_i == 0:
            print_instance(s, instance)
        print(f"=== {s.name} | seed {seed} ===")
        bundle = run_single_case_experiment(s, seed, deepseek_key)
        results.extend(bundle.results)
        curves.extend(bundle.curves)
        planner_logs.extend(bundle.planner_logs)
        learning_logs.extend(bundle.learning_logs)
        print()
    return ExperimentCaseBundle(results, curves, planner_logs, learning_logs)


def summary(rows: list[ResultRow]) -> None:
    grouped: dict[tuple[str, str], list[ResultRow]] = {}
    for r in rows:
        grouped.setdefault((r.scenario, r.method), []).append(r)
    print("=== V5 comparison summary ===")
    print("Scenario     | Method                       | Runs | Avg Obj   | Best Obj  | Avg Iter | Avg Eval | Feasible")
    print("-" * 111)
    for (sc, method), items in grouped.items():
        avg_obj = sum(x.objective for x in items) / len(items)
        best_obj = min(x.objective for x in items)
        avg_iter = sum(x.iterations for x in items) / len(items)
        avg_eval = sum(x.evaluations for x in items) / len(items)
        feasible = sum(1 for x in items if x.feasible)
        print(f"{sc:<12} | {method:<28} | {len(items):>4d} | {avg_obj:9.2f} | {best_obj:9.2f} | {avg_iter:8.2f} | {avg_eval:8.2f} | {feasible}/{len(items)}")
    print()
    print("=== Feasible-only summary ===")
    print("Scenario     | Method                       | Feasible Runs | Avg Feas Obj")
    print("-" * 78)
    for (sc, method), items in grouped.items():
        feasible_items = [x for x in items if x.feasible]
        if not feasible_items:
            avg_feas = float("inf")
            feas_text = "0/{}".format(len(items))
            avg_text = "N/A"
        else:
            avg_feas = sum(x.objective for x in feasible_items) / len(feasible_items)
            feas_text = "{}/{}".format(len(feasible_items), len(items))
            avg_text = f"{avg_feas:12.2f}"
        print(f"{sc:<12} | {method:<28} | {feas_text:>13} | {avg_text}")
    print()


def export_v5_ablation_analysis(rows: list[ResultRow]) -> None:
    summary_rows: list[AblationSummaryRow] = []
    grouped: dict[tuple[str, str], list[ResultRow]] = {}
    for row_item in rows:
        if row_item.method_role.startswith("v5_"):
            grouped.setdefault((row_item.scenario, row_item.method), []).append(row_item)

    for (scenario, method), items in sorted(grouped.items()):
        objectives = [item.objective for item in items]
        total_evals = [item.total_evaluations_including_rescue for item in items]
        summary_rows.append(
            AblationSummaryRow(
                scenario=scenario,
                method=method,
                method_role=items[0].method_role,
                runs=len(items),
                mean_objective=round(mean(objectives), 6),
                median_objective=round(median(objectives), 6),
                std_objective=round(pstdev(objectives), 6) if len(objectives) > 1 else 0.0,
                best_objective=round(min(objectives), 6),
                mean_total_evaluations=round(mean(total_evals), 6),
                mean_api_calls=round(mean(item.api_call_count for item in items), 6),
                api_success_rate=round(sum(1 for item in items if item.api_success) / len(items), 6),
                rule_floor_rescue_rate=round(sum(1 for item in items if item.used_rule_floor_rescue) / len(items), 6),
                v4_rescue_rate=round(sum(1 for item in items if item.used_v4_rescue) / len(items), 6),
            )
        )

    paired_rows: list[PairedImprovementRow] = []
    by_case_method = {(item.scenario, item.seed, item.method): item for item in rows}
    compared_methods = ("V5 API raw", "V5 API + feedback", "V5 API + memory", "V5 API + rule floor", "V5 guarded (API)")
    for reference in rows:
        if reference.method != "V5 no-API (rule raw)":
            continue
        for compared_method in compared_methods:
            compared = by_case_method.get((reference.scenario, reference.seed, compared_method))
            if compared is None:
                continue
            denominator = reference.objective if abs(reference.objective) > 1e-9 else 1.0
            improvement = reference.objective - compared.objective
            paired_rows.append(
                PairedImprovementRow(
                    scenario=reference.scenario,
                    seed=reference.seed,
                    reference_method=reference.method,
                    compared_method=compared_method,
                    reference_objective=reference.objective,
                    compared_objective=compared.objective,
                    improvement=improvement,
                    improvement_percent=improvement / denominator * 100.0,
                    compared_api_calls=compared.api_call_count,
                    compared_rule_floor_rescue=compared.used_rule_floor_rescue,
                    compared_v4_rescue=compared.used_v4_rescue,
                )
            )

    if summary_rows:
        save_dataclass_rows(Path("data/results/v5_ablation_summary.csv"), summary_rows, list(AblationSummaryRow.__dataclass_fields__))
        print("Saved V5 ablation summary to: data\\results\\v5_ablation_summary.csv")
    if paired_rows:
        save_dataclass_rows(Path("data/results/v5_paired_improvements.csv"), paired_rows, list(PairedImprovementRow.__dataclass_fields__))
        print("Saved V5 paired improvements to: data\\results\\v5_paired_improvements.csv")


def learning_experiment(instance: CVRPInstance, baseline_obj: float) -> tuple[list[LearnRow], SolverResult]:
    print("=== V3 multi-round learning memory experiment ===")
    best: Solution | None = None
    weights: dict[str, float] | None = None
    previous = baseline_obj
    rows: list[LearnRow] = []
    final: SolverResult | None = None
    for i in range(1, 9):
        solver = MultiAgentSolver(
            max_iterations=15,
            top_k=5,
            candidates_per_iteration=24,
            patience=4,
            seed=900 + i,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            initial_generator_weights=weights,
            warm_start_solution=best,
        )
        result = solver.solve(instance)
        improvement = max(0.0, previous - result.best_evaluation.objective)
        previous = min(previous, result.best_evaluation.objective)
        best = result.best_solution.clone("experience_memory_best")
        weights = result.generator_weights
        final = result
        rows.append(LearnRow(i, result.best_evaluation.objective, result.best_evaluation.total_distance, improvement, result.evaluated_count, result.duplicate_count, result.generator_weights))
        w = ", ".join(f"{k}={v:.2f}" for k, v in result.generator_weights.items())
        print(f"Round {i:02d} | objective={result.best_evaluation.objective:.2f} | improvement={improvement:.2f} | eval={result.evaluated_count:3d} | dup={result.duplicate_count:3d} | weights: {w}")
    print()
    if final is None:
        raise RuntimeError("No learning result produced.")
    return rows, final


def transfer_experiment() -> list[TransferRow]:
    print("=== V3 cross-instance experience transfer experiment ===")
    train = Scenario("transfer_train_n50", 50, 8, 45, 20, 24, [101])
    test = Scenario("transfer_test_n50", 50, 8, 45, 20, 24, [102, 103, 104])
    train_instance = generate_random_instance(train.n, train.vehicles, train.capacity, seed=101)
    trainer = MultiAgentSolver(
        max_iterations=train.max_iter,
        top_k=5,
        candidates_per_iteration=train.candidates,
        patience=5,
        seed=1010,
        use_memory=True,
        use_optimizer=True,
        adaptive_weights=True,
    )
    trained = trainer.solve(train_instance)
    learned_weights = trained.generator_weights
    rows: list[TransferRow] = []
    w = ", ".join(f"{k}={v:.2f}" for k, v in learned_weights.items())
    print(f"Learned source weights from seed 101: {w}")

    for seed in test.seeds:
        instance = generate_random_instance(test.n, test.vehicles, test.capacity, seed=seed)
        scratch_solver = MultiAgentSolver(
            max_iterations=test.max_iter,
            top_k=5,
            candidates_per_iteration=test.candidates,
            patience=5,
            seed=seed + 2000,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
        )
        transfer_solver = MultiAgentSolver(
            max_iterations=test.max_iter,
            top_k=5,
            candidates_per_iteration=test.candidates,
            patience=5,
            seed=seed + 2000,
            use_memory=True,
            use_optimizer=True,
            adaptive_weights=True,
            initial_generator_weights=learned_weights,
        )
        scratch = scratch_solver.solve(instance)
        transfer = transfer_solver.solve(instance)
        improvement = scratch.best_evaluation.objective - transfer.best_evaluation.objective
        rows.append(
            TransferRow(
                train.name,
                test.name,
                101,
                seed,
                scratch.best_evaluation.objective,
                transfer.best_evaluation.objective,
                improvement,
                scratch.evaluated_count,
                transfer.evaluated_count,
                learned_weights,
            )
        )
        print(
            f"test seed {seed} | scratch={scratch.best_evaluation.objective:.2f} | "
            f"transfer={transfer.best_evaluation.objective:.2f} | improvement={improvement:.2f}"
        )
    print()
    return rows


def export_benchmark_comparison(results: list[ResultRow]) -> None:
    benchmark_path = Path("data/results/benchmark_inputs.csv")
    if not benchmark_path.exists():
        return

    v5_avg_by_scenario: dict[str, float] = {}
    grouped: dict[str, list[ResultRow]] = {}
    available_methods = {row.method for row in results}
    target_method = next(
        (
            name
            for name in ("V5 guarded (API)", "V5 API raw", "V5 no-API (rule raw)")
            if name in available_methods
        ),
        "V5 no-API (rule raw)",
    )
    for row in results:
        if row.method == target_method:
            grouped.setdefault(row.scenario, []).append(row)
    for scenario, items in grouped.items():
        v5_avg_by_scenario[scenario] = sum(item.objective for item in items) / len(items)

    comparison_rows: list[BenchmarkComparisonRow] = []
    with benchmark_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            scenario = raw["scenario"]
            benchmark_obj = float(raw["objective"])
            v5_obj = v5_avg_by_scenario.get(scenario)
            if v5_obj is None:
                continue
            comparison_rows.append(
                BenchmarkComparisonRow(
                    benchmark_group=raw["benchmark_group"],
                    benchmark_name=raw["benchmark_name"],
                    scenario=scenario,
                    objective=benchmark_obj,
                    gap_vs_v5=benchmark_obj - v5_obj,
                    reference=raw.get("reference", ""),
                )
            )

    if comparison_rows:
        save_dataclass_rows(Path("data/results/benchmark_comparison.csv"), comparison_rows, list(BenchmarkComparisonRow.__dataclass_fields__))
        print("Saved benchmark comparison to: data\\results\\benchmark_comparison.csv")


def run_benchmark_experiment() -> None:
    benchmark_files = benchmark_instance_files()
    if not benchmark_files:
        print("No benchmark .vrp files found under data\\benchmarks, skipping benchmark experiment.")
        return

    print("=== Benchmark experiment ===")
    benchmark_rows: list[BenchmarkRunRow] = []
    benchmark_gap_rows: list[BenchmarkGapRow] = []
    benchmark_planner_logs: list[PlannerAuditRow] = []
    external_status_rows: list[ExternalBaselineStatusRow] = []
    benchmark_references = load_benchmark_reference()
    for benchmark_file in benchmark_files:
        instance = load_cvrplib_instance(benchmark_file)
        scenario_name = benchmark_file.stem
        print(f"=== Benchmark {scenario_name} ===")

        cw_solution = clarke_wright_savings_baseline(instance)
        cw_eval = evaluate_solution(instance, cw_solution)
        print_line("Clarke-Wright savings", 0, cw_eval, 0, 1, 0)
        benchmark_rows.append(
            BenchmarkRunRow(
                benchmark_name=scenario_name,
                method="Clarke-Wright savings",
                method_role=_method_role("Clarke-Wright savings"),
                objective=cw_eval.objective,
                feasible=cw_eval.feasible,
                evaluations=1,
                total_evaluations_including_rescue=1,
                iterations=0,
                customers=len(instance.customers),
                vehicle_capacity=instance.vehicle_capacity,
                vehicle_count=instance.vehicle_count,
                requested_llm_mode="n/a",
                actual_llm_mode="n/a",
                api_success=False,
                api_call_count=0,
                api_feedback_call_count=0,
                api_error_count=0,
                max_api_calls=None,
                used_feedback_coordination=False,
                allowed_api_rule_floor=False,
                allowed_api_baseline_floor=False,
                allowed_v4_warm_start=False,
                allowed_v4_floor_rescue=False,
                used_api_rule_floor=False,
                used_rule_floor_rescue=False,
                used_v4_warm_start=False,
                used_v4_rescue=False,
                used_learning_memory=False,
                used_prior_memory=False,
                raw_v5_search_evaluations=1,
                v5_search_evaluations=1,
                v4_baseline_evaluations=0,
                api_rule_floor_evaluations=0,
                wall_time_seconds=0.0,
                baseline_objective=0.0,
                comparable_v4_objective=0.0,
                baseline_source="none",
                used_external_baseline=False,
                coordinated_iterations=0,
                coordinated_candidates=0,
                priority_share=0.0,
                best_solution_source="clarke_wright_savings",
            )
        )
        _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, "Clarke-Wright savings", cw_eval.objective)

        alns_solution = adaptive_lns_baseline(instance, seed=7000)
        alns_eval = evaluate_solution(instance, alns_solution)
        print_line("Adaptive LNS baseline", 0, alns_eval, 0, 1, 0)
        benchmark_rows.append(
            BenchmarkRunRow(
                benchmark_name=scenario_name,
                method="Adaptive LNS baseline",
                method_role=_method_role("Adaptive LNS baseline"),
                objective=alns_eval.objective,
                feasible=alns_eval.feasible,
                evaluations=1,
                total_evaluations_including_rescue=1,
                iterations=0,
                customers=len(instance.customers),
                vehicle_capacity=instance.vehicle_capacity,
                vehicle_count=instance.vehicle_count,
                requested_llm_mode="n/a",
                actual_llm_mode="n/a",
                api_success=False,
                api_call_count=0,
                api_feedback_call_count=0,
                api_error_count=0,
                max_api_calls=None,
                used_feedback_coordination=False,
                allowed_api_rule_floor=False,
                allowed_api_baseline_floor=False,
                allowed_v4_warm_start=False,
                allowed_v4_floor_rescue=False,
                used_api_rule_floor=False,
                used_rule_floor_rescue=False,
                used_v4_warm_start=False,
                used_v4_rescue=False,
                used_learning_memory=False,
                used_prior_memory=False,
                raw_v5_search_evaluations=1,
                v5_search_evaluations=1,
                v4_baseline_evaluations=0,
                api_rule_floor_evaluations=0,
                wall_time_seconds=0.0,
                baseline_objective=0.0,
                comparable_v4_objective=0.0,
                baseline_source="none",
                used_external_baseline=False,
                coordinated_iterations=0,
                coordinated_candidates=0,
                priority_share=0.0,
                best_solution_source=alns_solution.source,
            )
        )
        _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, "Adaptive LNS baseline", alns_eval.objective)

        ms_alns_solution = multi_start_adaptive_lns_baseline(instance, seed=7100)
        ms_alns_eval = evaluate_solution(instance, ms_alns_solution)
        print_line("Multi-start Adaptive LNS", 0, ms_alns_eval, 0, 1, 0)
        benchmark_rows.append(
            BenchmarkRunRow(
                benchmark_name=scenario_name,
                method="Multi-start Adaptive LNS",
                method_role=_method_role("Multi-start Adaptive LNS"),
                objective=ms_alns_eval.objective,
                feasible=ms_alns_eval.feasible,
                evaluations=1,
                total_evaluations_including_rescue=1,
                iterations=0,
                customers=len(instance.customers),
                vehicle_capacity=instance.vehicle_capacity,
                vehicle_count=instance.vehicle_count,
                requested_llm_mode="n/a",
                actual_llm_mode="n/a",
                api_success=False,
                api_call_count=0,
                api_feedback_call_count=0,
                api_error_count=0,
                max_api_calls=None,
                used_feedback_coordination=False,
                allowed_api_rule_floor=False,
                allowed_api_baseline_floor=False,
                allowed_v4_warm_start=False,
                allowed_v4_floor_rescue=False,
                used_api_rule_floor=False,
                used_rule_floor_rescue=False,
                used_v4_warm_start=False,
                used_v4_rescue=False,
                used_learning_memory=False,
                used_prior_memory=False,
                raw_v5_search_evaluations=1,
                v5_search_evaluations=1,
                v4_baseline_evaluations=0,
                api_rule_floor_evaluations=0,
                wall_time_seconds=0.0,
                baseline_objective=0.0,
                comparable_v4_objective=0.0,
                baseline_source="none",
                used_external_baseline=False,
                coordinated_iterations=0,
                coordinated_candidates=0,
                priority_share=0.0,
                best_solution_source=ms_alns_solution.source,
            )
        )
        _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, "Multi-start Adaptive LNS", ms_alns_eval.objective)

        elite_lns_solution = elite_hybrid_lns_baseline(instance, seed=7200)
        elite_lns_eval = evaluate_solution(instance, elite_lns_solution)
        print_line("Elite Hybrid LNS", 0, elite_lns_eval, 0, 1, 0)
        benchmark_rows.append(
            BenchmarkRunRow(
                benchmark_name=scenario_name,
                method="Elite Hybrid LNS",
                method_role=_method_role("Elite Hybrid LNS"),
                objective=elite_lns_eval.objective,
                feasible=elite_lns_eval.feasible,
                evaluations=1,
                total_evaluations_including_rescue=1,
                iterations=0,
                customers=len(instance.customers),
                vehicle_capacity=instance.vehicle_capacity,
                vehicle_count=instance.vehicle_count,
                requested_llm_mode="n/a",
                actual_llm_mode="n/a",
                api_success=False,
                api_call_count=0,
                api_feedback_call_count=0,
                api_error_count=0,
                max_api_calls=None,
                used_feedback_coordination=False,
                allowed_api_rule_floor=False,
                allowed_api_baseline_floor=False,
                allowed_v4_warm_start=False,
                allowed_v4_floor_rescue=False,
                used_api_rule_floor=False,
                used_rule_floor_rescue=False,
                used_v4_warm_start=False,
                used_v4_rescue=False,
                used_learning_memory=False,
                used_prior_memory=False,
                raw_v5_search_evaluations=1,
                v5_search_evaluations=1,
                v4_baseline_evaluations=0,
                api_rule_floor_evaluations=0,
                wall_time_seconds=0.0,
                baseline_objective=0.0,
                comparable_v4_objective=0.0,
                baseline_source="none",
                used_external_baseline=False,
                coordinated_iterations=0,
                coordinated_candidates=0,
                priority_share=0.0,
                best_solution_source=elite_lns_solution.source,
            )
        )
        _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, "Elite Hybrid LNS", elite_lns_eval.objective)

        ortools_result = ortools_cvrp_baseline(instance, time_limit_seconds=ortools_time_limit_seconds())
        external_status_rows.append(_external_status_row(scenario_name, ortools_result))
        if ortools_result.solution is not None and ortools_result.evaluation is not None:
            print_line(ortools_result.method, 0, ortools_result.evaluation, 0, 1, 0)
            benchmark_rows.append(
                BenchmarkRunRow(
                    benchmark_name=scenario_name,
                    method=ortools_result.method,
                    method_role=_method_role(ortools_result.method),
                    objective=ortools_result.evaluation.objective,
                    feasible=ortools_result.evaluation.feasible,
                    evaluations=1,
                    total_evaluations_including_rescue=1,
                    iterations=0,
                    customers=len(instance.customers),
                    vehicle_capacity=instance.vehicle_capacity,
                    vehicle_count=instance.vehicle_count,
                    requested_llm_mode="n/a",
                    actual_llm_mode="n/a",
                    api_success=False,
                    api_call_count=0,
                    api_feedback_call_count=0,
                    api_error_count=0,
                    max_api_calls=None,
                    used_feedback_coordination=False,
                    allowed_api_rule_floor=False,
                    allowed_api_baseline_floor=False,
                    allowed_v4_warm_start=False,
                    allowed_v4_floor_rescue=False,
                    used_api_rule_floor=False,
                    used_rule_floor_rescue=False,
                    used_v4_warm_start=False,
                    used_v4_rescue=False,
                    used_learning_memory=False,
                    used_prior_memory=False,
                    raw_v5_search_evaluations=1,
                    v5_search_evaluations=1,
                    v4_baseline_evaluations=0,
                    api_rule_floor_evaluations=0,
                    wall_time_seconds=round(ortools_result.wall_time_seconds, 6),
                    baseline_objective=0.0,
                    comparable_v4_objective=0.0,
                    baseline_source="external_solver",
                    used_external_baseline=True,
                    coordinated_iterations=0,
                    coordinated_candidates=0,
                    priority_share=0.0,
                    best_solution_source=ortools_result.solution.source,
                )
            )
            _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, ortools_result.method, ortools_result.evaluation.objective)

        pyvrp_result = pyvrp_hgs_baseline(
            instance,
            instance_path=benchmark_file,
            time_limit_seconds=pyvrp_time_limit_seconds(),
            seed=0,
        )
        external_status_rows.append(_external_status_row(scenario_name, pyvrp_result))
        if pyvrp_result.solution is not None and pyvrp_result.evaluation is not None:
            print_line(pyvrp_result.method, 0, pyvrp_result.evaluation, 0, 1, 0)
            benchmark_rows.append(
                BenchmarkRunRow(
                    benchmark_name=scenario_name,
                    method=pyvrp_result.method,
                    method_role=_method_role(pyvrp_result.method),
                    objective=pyvrp_result.evaluation.objective,
                    feasible=pyvrp_result.evaluation.feasible,
                    evaluations=1,
                    total_evaluations_including_rescue=1,
                    iterations=0,
                    customers=len(instance.customers),
                    vehicle_capacity=instance.vehicle_capacity,
                    vehicle_count=instance.vehicle_count,
                    requested_llm_mode="n/a",
                    actual_llm_mode="n/a",
                    api_success=False,
                    api_call_count=0,
                    api_feedback_call_count=0,
                    api_error_count=0,
                    max_api_calls=None,
                    used_feedback_coordination=False,
                    allowed_api_rule_floor=False,
                    allowed_api_baseline_floor=False,
                    allowed_v4_warm_start=False,
                    allowed_v4_floor_rescue=False,
                    used_api_rule_floor=False,
                    used_rule_floor_rescue=False,
                    used_v4_warm_start=False,
                    used_v4_rescue=False,
                    used_learning_memory=False,
                    used_prior_memory=False,
                    raw_v5_search_evaluations=1,
                    v5_search_evaluations=1,
                    v4_baseline_evaluations=0,
                    api_rule_floor_evaluations=0,
                    wall_time_seconds=round(pyvrp_result.wall_time_seconds, 6),
                    baseline_objective=0.0,
                    comparable_v4_objective=0.0,
                    baseline_source="external_solver",
                    used_external_baseline=True,
                    coordinated_iterations=0,
                    coordinated_candidates=0,
                    priority_share=0.0,
                    best_solution_source=pyvrp_result.solution.source,
                )
            )
            _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, pyvrp_result.method, pyvrp_result.evaluation.objective)
        else:
            print(f"{pyvrp_result.method:<28} | skipped | status={pyvrp_result.status} | note={pyvrp_result.note}")

        lkh_result = lkh3_cvrp_baseline(
            instance,
            instance_path=benchmark_file,
            time_limit_seconds=lkh_time_limit_seconds(),
            seed=0,
        )
        external_status_rows.append(_external_status_row(scenario_name, lkh_result))
        if lkh_result.solution is not None and lkh_result.evaluation is not None:
            print_line(lkh_result.method, 0, lkh_result.evaluation, 0, 1, 0)
            benchmark_rows.append(
                BenchmarkRunRow(
                    benchmark_name=scenario_name,
                    method=lkh_result.method,
                    method_role=_method_role(lkh_result.method),
                    objective=lkh_result.evaluation.objective,
                    feasible=lkh_result.evaluation.feasible,
                    evaluations=1,
                    total_evaluations_including_rescue=1,
                    iterations=0,
                    customers=len(instance.customers),
                    vehicle_capacity=instance.vehicle_capacity,
                    vehicle_count=instance.vehicle_count,
                    requested_llm_mode="n/a",
                    actual_llm_mode="n/a",
                    api_success=False,
                    api_call_count=0,
                    api_feedback_call_count=0,
                    api_error_count=0,
                    max_api_calls=None,
                    used_feedback_coordination=False,
                    allowed_api_rule_floor=False,
                    allowed_api_baseline_floor=False,
                    allowed_v4_warm_start=False,
                    allowed_v4_floor_rescue=False,
                    used_api_rule_floor=False,
                    used_rule_floor_rescue=False,
                    used_v4_warm_start=False,
                    used_v4_rescue=False,
                    used_learning_memory=False,
                    used_prior_memory=False,
                    raw_v5_search_evaluations=1,
                    v5_search_evaluations=1,
                    v4_baseline_evaluations=0,
                    api_rule_floor_evaluations=0,
                    wall_time_seconds=round(lkh_result.wall_time_seconds, 6),
                    baseline_objective=0.0,
                    comparable_v4_objective=0.0,
                    baseline_source="external_solver",
                    used_external_baseline=True,
                    coordinated_iterations=0,
                    coordinated_candidates=0,
                    priority_share=0.0,
                    best_solution_source=lkh_result.solution.source,
                )
            )
            _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, lkh_result.method, lkh_result.evaluation.objective)
        else:
            print(f"{lkh_result.method:<28} | skipped | status={lkh_result.status} | note={lkh_result.note}")

        v4_result = V4BackboneSolver(seed=4000).solve(instance)
        print_line("V4 hybrid learning", 0, v4_result.best_evaluation, v4_result.iteration_count, v4_result.evaluated_count, v4_result.duplicate_count)
        benchmark_rows.append(
            BenchmarkRunRow(
                benchmark_name=scenario_name,
                method="V4 hybrid learning",
                method_role=_method_role("V4 hybrid learning"),
                objective=v4_result.best_evaluation.objective,
                feasible=v4_result.best_evaluation.feasible,
                evaluations=v4_result.evaluated_count,
                total_evaluations_including_rescue=v4_result.evaluated_count,
                iterations=v4_result.iteration_count,
                customers=len(instance.customers),
                vehicle_capacity=instance.vehicle_capacity,
                vehicle_count=instance.vehicle_count,
                requested_llm_mode="n/a",
                actual_llm_mode="n/a",
                api_success=False,
                api_call_count=0,
                api_feedback_call_count=0,
                api_error_count=0,
                max_api_calls=None,
                used_feedback_coordination=False,
                allowed_api_rule_floor=False,
                allowed_api_baseline_floor=False,
                allowed_v4_warm_start=False,
                allowed_v4_floor_rescue=False,
                used_api_rule_floor=False,
                used_rule_floor_rescue=False,
                used_v4_warm_start=False,
                used_v4_rescue=False,
                used_learning_memory=False,
                used_prior_memory=False,
                raw_v5_search_evaluations=v4_result.evaluated_count,
                v5_search_evaluations=v4_result.evaluated_count,
                v4_baseline_evaluations=0,
                api_rule_floor_evaluations=0,
                wall_time_seconds=0.0,
                baseline_objective=0.0,
                comparable_v4_objective=v4_result.best_evaluation.objective,
                baseline_source="self_v4",
                used_external_baseline=False,
                coordinated_iterations=v4_result.iteration_count,
                coordinated_candidates=24,
                priority_share=0.0,
                best_solution_source=v4_result.best_solution.source,
            )
        )
        _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, "V4 hybrid learning", v4_result.best_evaluation.objective)

        benchmark_scenario = Scenario(scenario_name, len(instance.customers), instance.vehicle_count, instance.vehicle_capacity, 25, 24, [0])
        benchmark_variants = [
            (name, config)
            for name, config in build_v5_variants(load_deepseek_api_key())
            if name in enabled_v5_methods()
        ]
        for _, config in benchmark_variants:
            V5LLMGuidedSolver.reset_shared_memory(config.memory_group)
        for method_name, v5_config in benchmark_variants:
            v5_result, v5_solver = run_v5_solver(
                instance,
                benchmark_scenario,
                0,
                method=method_name,
                config=v5_config,
                baseline_result=v4_result,
                baseline_objective=min(v4_result.best_evaluation.objective, cw_eval.objective),
                instance_path=benchmark_file,
            )
            run_summary = v5_solver.get_run_summary()
            benchmark_rows.append(
                BenchmarkRunRow(
                    benchmark_name=scenario_name,
                    method=method_name,
                    method_role=_method_role(method_name),
                    objective=v5_result.best_evaluation.objective,
                    feasible=v5_result.best_evaluation.feasible,
                    evaluations=v5_result.evaluated_count,
                    total_evaluations_including_rescue=run_summary.total_evaluations_including_rescue if run_summary else v5_result.evaluated_count,
                    iterations=v5_result.iteration_count,
                    customers=len(instance.customers),
                    vehicle_capacity=instance.vehicle_capacity,
                    vehicle_count=instance.vehicle_count,
                    requested_llm_mode=run_summary.requested_llm_mode if run_summary else "n/a",
                    actual_llm_mode=run_summary.actual_llm_mode if run_summary else "n/a",
                    api_success=run_summary.api_success if run_summary else False,
                    api_call_count=run_summary.api_call_count if run_summary else 0,
                    api_feedback_call_count=run_summary.api_feedback_call_count if run_summary else 0,
                    api_error_count=run_summary.api_error_count if run_summary else 0,
                    max_api_calls=run_summary.max_api_calls if run_summary else None,
                    used_feedback_coordination=run_summary.used_feedback_coordination if run_summary else False,
                    allowed_api_rule_floor=run_summary.allowed_api_rule_floor if run_summary else False,
                    allowed_api_baseline_floor=run_summary.allowed_api_baseline_floor if run_summary else False,
                    allowed_v4_warm_start=run_summary.allowed_v4_warm_start if run_summary else False,
                    allowed_v4_floor_rescue=run_summary.allowed_v4_floor_rescue if run_summary else False,
                    used_api_rule_floor=run_summary.used_api_rule_floor if run_summary else False,
                    used_rule_floor_rescue=run_summary.used_rule_floor_rescue if run_summary else False,
                    used_v4_warm_start=run_summary.used_v4_warm_start if run_summary else False,
                    used_v4_rescue=run_summary.used_v4_rescue if run_summary else False,
                    used_learning_memory=run_summary.used_learning_memory if run_summary else False,
                    used_prior_memory=run_summary.used_prior_memory if run_summary else False,
                    raw_v5_search_evaluations=run_summary.raw_v5_search_evaluations if run_summary else v5_result.evaluated_count,
                    v5_search_evaluations=run_summary.v5_search_evaluations if run_summary else v5_result.evaluated_count,
                    v4_baseline_evaluations=run_summary.v4_baseline_evaluations if run_summary else 0,
                    api_rule_floor_evaluations=run_summary.api_rule_floor_evaluations if run_summary else 0,
                    wall_time_seconds=round(run_summary.wall_time_seconds, 6) if run_summary else 0.0,
                    baseline_objective=run_summary.baseline_objective if run_summary else 0.0,
                    comparable_v4_objective=run_summary.comparable_v4_objective if run_summary else 0.0,
                    baseline_source=run_summary.baseline_source if run_summary else "none",
                    used_external_baseline=run_summary.used_external_baseline if run_summary else False,
                    coordinated_iterations=run_summary.coordinated_iterations if run_summary else 0,
                    coordinated_candidates=run_summary.coordinated_candidates if run_summary else 0,
                    priority_share=run_summary.priority_share if run_summary else 0.0,
                    best_solution_source=run_summary.best_solution_source if run_summary else v5_result.best_solution.source,
                )
            )
            benchmark_planner_logs.extend(planner_audit_rows(benchmark_scenario, method_name, 0, v5_solver.get_planner_logs()))
            _append_benchmark_gap_row(benchmark_gap_rows, benchmark_references, scenario_name, method_name, v5_result.best_evaluation.objective)
        print()

    save_dataclass_rows(
        Path("data/results/benchmark_runs.csv"),
        benchmark_rows,
        list(BenchmarkRunRow.__dataclass_fields__),
    )
    print("Saved benchmark runs to: data\\results\\benchmark_runs.csv")
    if benchmark_planner_logs:
        save_dataclass_rows(
            Path("data/results/benchmark_planner_logs.csv"),
            benchmark_planner_logs,
            list(PlannerAuditRow.__dataclass_fields__),
        )
        save_jsonl_rows(Path("data/results/benchmark_planner_logs.jsonl"), benchmark_planner_logs)
        print("Saved benchmark planner logs to: data\\results\\benchmark_planner_logs.csv")
    if external_status_rows:
        save_dataclass_rows(
            Path("data/results/external_baseline_status.csv"),
            external_status_rows,
            list(ExternalBaselineStatusRow.__dataclass_fields__),
        )
        print("Saved external baseline status to: data\\results\\external_baseline_status.csv")
    if benchmark_gap_rows:
        save_dataclass_rows(
            Path("data/results/benchmark_gap_comparison.csv"),
            benchmark_gap_rows,
            list(BenchmarkGapRow.__dataclass_fields__),
        )
        print("Saved benchmark gap comparison to: data\\results\\benchmark_gap_comparison.csv")
    export_literature_comparison(benchmark_gap_rows)
    export_external_comparison(benchmark_rows, benchmark_references)
    export_benchmark_analysis(benchmark_rows, benchmark_gap_rows)


def _append_benchmark_gap_row(
    rows: list[BenchmarkGapRow],
    references: dict[str, tuple[float, str]],
    benchmark_name: str,
    method: str,
    objective: float,
) -> None:
    reference_item = references.get(benchmark_name)
    if reference_item is None:
        return
    reference_objective, reference = reference_item
    denominator = reference_objective if abs(reference_objective) > 1e-9 else 1.0
    gap_percent = (objective - reference_objective) / denominator * 100.0
    rows.append(
        BenchmarkGapRow(
            benchmark_name=benchmark_name,
            method=method,
            objective=objective,
            reference_objective=reference_objective,
            gap_percent=gap_percent,
            reference=reference,
        )
    )


def _external_status_row(benchmark_name: str, result: ExternalBaselineResult) -> ExternalBaselineStatusRow:
    return ExternalBaselineStatusRow(
        benchmark_name=benchmark_name,
        method=result.method,
        available=result.available,
        status=result.status,
        objective=result.evaluation.objective if result.evaluation else None,
        feasible=result.evaluation.feasible if result.evaluation else None,
        wall_time_seconds=round(result.wall_time_seconds, 6),
        note=result.note,
    )


def export_benchmark_analysis(
    benchmark_rows: list[BenchmarkRunRow],
    benchmark_gap_rows: list[BenchmarkGapRow],
) -> None:
    if not benchmark_rows:
        return

    gap_by_key = {(row.benchmark_name, row.method): row.gap_percent for row in benchmark_gap_rows}
    grouped: dict[str, list[BenchmarkRunRow]] = {}
    for row_item in benchmark_rows:
        grouped.setdefault(row_item.method, []).append(row_item)

    summary_rows: list[BenchmarkMethodSummaryRow] = []
    for method, items in sorted(grouped.items()):
        feasible_items = [item for item in items if item.feasible]
        feasible_objectives = [item.objective for item in feasible_items]
        gaps = [
            gap_by_key[(item.benchmark_name, item.method)]
            for item in feasible_items
            if (item.benchmark_name, item.method) in gap_by_key
        ]
        summary_rows.append(
            BenchmarkMethodSummaryRow(
                method=method,
                method_role=items[0].method_role,
                benchmark_count=len(items),
                feasible_count=len(feasible_items),
                infeasible_count=len(items) - len(feasible_items),
                mean_feasible_objective=round(mean(feasible_objectives), 6) if feasible_objectives else None,
                median_feasible_objective=round(median(feasible_objectives), 6) if feasible_objectives else None,
                std_feasible_objective=round(pstdev(feasible_objectives), 6) if len(feasible_objectives) > 1 else 0.0 if feasible_objectives else None,
                mean_gap_percent=round(mean(gaps), 6) if gaps else None,
                median_gap_percent=round(median(gaps), 6) if gaps else None,
                best_gap_percent=round(min(gaps), 6) if gaps else None,
                worst_gap_percent=round(max(gaps), 6) if gaps else None,
                mean_total_evaluations=round(mean(item.total_evaluations_including_rescue for item in items), 6),
                mean_wall_time_seconds=round(mean(item.wall_time_seconds for item in items), 6),
            )
        )

    best_by_benchmark: dict[str, float] = {}
    for row_item in benchmark_rows:
        if not row_item.feasible:
            continue
        current = best_by_benchmark.get(row_item.benchmark_name)
        if current is None or row_item.objective < current:
            best_by_benchmark[row_item.benchmark_name] = row_item.objective

    tau_values = (1.0, 1.01, 1.02, 1.05, 1.10, 1.20)
    profile_rows: list[PerformanceProfileRow] = []
    for method, items in sorted(grouped.items()):
        ratios: list[float] = []
        for item in items:
            best = best_by_benchmark.get(item.benchmark_name)
            if best is None or best <= 0 or not item.feasible:
                continue
            ratios.append(item.objective / best)
        for tau in tau_values:
            solved = sum(1 for ratio in ratios if ratio <= tau)
            profile_rows.append(
                PerformanceProfileRow(
                    method=method,
                    method_role=items[0].method_role,
                    tau=tau,
                    solved_fraction=round(solved / len(ratios), 6) if ratios else 0.0,
                    benchmark_count=len(ratios),
                )
            )

    paired_rows: list[BenchmarkPairedSignTestRow] = []
    by_method_benchmark = {(item.method, item.benchmark_name): item for item in benchmark_rows}
    reference_candidates = ("V5 no-API (rule raw)", "V5 no-API (strict no-baseline)", "V4 hybrid learning", "OR-Tools GLS", "PyVRP HGS", "LKH-3")
    for reference_method in reference_candidates:
        if reference_method not in grouped:
            continue
        for compared_method in sorted(grouped):
            if compared_method == reference_method:
                continue
            reference_improvements: list[float] = []
            wins = losses = ties = 0
            for reference_item in grouped[reference_method]:
                compared_item = by_method_benchmark.get((compared_method, reference_item.benchmark_name))
                if compared_item is None:
                    continue
                if not reference_item.feasible or not compared_item.feasible:
                    continue
                improvement = compared_item.objective - reference_item.objective
                reference_improvements.append(improvement)
                if improvement > 1e-9:
                    wins += 1
                elif improvement < -1e-9:
                    losses += 1
                else:
                    ties += 1
            if not reference_improvements:
                continue
            paired_rows.append(
                BenchmarkPairedSignTestRow(
                    reference_method=reference_method,
                    compared_method=compared_method,
                    pairs=len(reference_improvements),
                    wins=wins,
                    losses=losses,
                    ties=ties,
                    mean_improvement=round(mean(reference_improvements), 6),
                    median_improvement=round(median(reference_improvements), 6),
                    sign_test_p_value=_two_sided_sign_test_p_value(wins, losses),
                )
            )

    save_dataclass_rows(
        Path("data/results/benchmark_method_summary.csv"),
        summary_rows,
        list(BenchmarkMethodSummaryRow.__dataclass_fields__),
    )
    save_dataclass_rows(
        Path("data/results/benchmark_performance_profile.csv"),
        profile_rows,
        list(PerformanceProfileRow.__dataclass_fields__),
    )
    save_dataclass_rows(
        Path("data/results/benchmark_paired_sign_tests.csv"),
        paired_rows,
        list(BenchmarkPairedSignTestRow.__dataclass_fields__),
    )
    print("Saved benchmark method summary to: data\\results\\benchmark_method_summary.csv")
    print("Saved benchmark performance profile to: data\\results\\benchmark_performance_profile.csv")
    print("Saved benchmark paired sign tests to: data\\results\\benchmark_paired_sign_tests.csv")


def _two_sided_sign_test_p_value(wins: int, losses: int) -> float | None:
    trials = wins + losses
    if trials == 0:
        return None
    lower_tail = sum(comb(trials, i) for i in range(0, min(wins, losses) + 1)) / (2**trials)
    return round(min(1.0, 2.0 * lower_tail), 6)


def export_literature_comparison(benchmark_gap_rows: list[BenchmarkGapRow]) -> None:
    literature_rows = load_literature_baselines()
    if not literature_rows:
        print("No literature baseline rows found under data\\benchmarks\\literature_baselines.csv, skipping literature comparison export.")
        return

    reference_map: dict[tuple[str, str], BenchmarkGapRow] = {
        (row.benchmark_name, row.method): row for row in benchmark_gap_rows
    }
    comparison_rows: list[LiteratureComparisonRow] = []
    for raw in literature_rows:
        benchmark_name = raw.get("benchmark_name", "").strip()
        compared_method = raw.get("compared_method", "V5 guarded (API)").strip() or "V5 guarded (API)"
        objective_text = raw.get("objective", "").strip()
        if not benchmark_name or not objective_text:
            continue
        reference_row = reference_map.get((benchmark_name, compared_method))
        if reference_row is None:
            continue
        objective = float(objective_text)
        denominator = abs(objective) if abs(objective) > 1e-9 else 1.0
        gap_percent = (reference_row.objective - objective) / denominator * 100.0
        comparison_rows.append(
            LiteratureComparisonRow(
                benchmark_name=benchmark_name,
                benchmark_group=raw.get("benchmark_group", "").strip(),
                compared_method=compared_method,
                category=raw.get("category", "").strip() or "literature",
                objective=reference_row.objective,
                reference_objective=objective,
                gap_percent=gap_percent,
                source=raw.get("source", "").strip(),
                note=raw.get("note", "").strip(),
            )
        )

    if comparison_rows:
        save_dataclass_rows(
            Path("data/results/literature_comparison.csv"),
            comparison_rows,
            list(LiteratureComparisonRow.__dataclass_fields__),
        )
        print("Saved literature comparison to: data\\results\\literature_comparison.csv")


def export_external_comparison(
    benchmark_rows: list[BenchmarkRunRow],
    benchmark_references: dict[str, tuple[float, str]],
) -> None:
    literature_rows = load_literature_baselines()
    comparison_rows: list[ExternalComparisonRow] = []

    for row in benchmark_rows:
        benchmark_reference = benchmark_references.get(row.benchmark_name)
        if benchmark_reference is not None:
            reference_objective, reference = benchmark_reference
            denominator = reference_objective if abs(reference_objective) > 1e-9 else 1.0
            comparison_rows.append(
                ExternalComparisonRow(
                    benchmark_name=row.benchmark_name,
                    compared_method=row.method,
                    compared_category=_method_category(row.method),
                    reference_type="best_known",
                    reference_name="best_known",
                    objective=row.objective,
                    reference_objective=reference_objective,
                    gap_percent=(row.objective - reference_objective) / denominator * 100.0,
                    source=reference,
                    note="",
                )
            )

    benchmark_map = {(row.benchmark_name, row.method): row for row in benchmark_rows}
    for raw in literature_rows:
        benchmark_name = raw.get("benchmark_name", "").strip()
        compared_method = raw.get("compared_method", "").strip()
        objective_text = raw.get("objective", "").strip()
        if not benchmark_name or not compared_method or not objective_text:
            continue
        benchmark_row = benchmark_map.get((benchmark_name, compared_method))
        if benchmark_row is None:
            continue
        reference_objective = float(objective_text)
        denominator = reference_objective if abs(reference_objective) > 1e-9 else 1.0
        comparison_rows.append(
            ExternalComparisonRow(
                benchmark_name=benchmark_name,
                compared_method=compared_method,
                compared_category=_method_category(compared_method),
                reference_type=raw.get("category", "").strip() or "literature",
                reference_name=raw.get("method_name", "").strip() or raw.get("source", "").strip() or "literature",
                objective=benchmark_row.objective,
                reference_objective=reference_objective,
                gap_percent=(benchmark_row.objective - reference_objective) / denominator * 100.0,
                source=raw.get("source", "").strip(),
                note=raw.get("note", "").strip(),
            )
        )

    if comparison_rows:
        save_dataclass_rows(
            Path("data/results/external_comparison.csv"),
            comparison_rows,
            list(ExternalComparisonRow.__dataclass_fields__),
        )
        print("Saved external comparison to: data\\results\\external_comparison.csv")


def _method_category(method: str) -> str:
    if method.startswith("V6"):
        return "v6"
    if method.startswith("V5"):
        return "v5"
    if method.startswith("V4"):
        return "v4"
    if method in {"Clarke-Wright savings", "Adaptive LNS baseline", "Multi-start Adaptive LNS", "Elite Hybrid LNS", "OR-Tools GLS", "PyVRP HGS", "LKH-3"}:
        return "classical_strong"
    if "baseline" in method or "heuristic" in method:
        return "classical_basic"
    return "other"


def _method_role(method: str) -> str:
    if method == "V6 champion (hybrid)":
        return "v6_champion_hybrid"
    if method == "V5 no-API (rule raw)":
        return "v5_rule_raw"
    if method == "V5 no-API (strict no-baseline)":
        return "v5_rule_raw_strict"
    if method == "V5 API raw":
        return "v5_api_raw"
    if method == "V5 API raw (strict no-baseline)":
        return "v5_api_raw_strict"
    if method == "V5 API + feedback":
        return "v5_api_feedback"
    if method == "V5 API + agent profile":
        return "v5_api_agent_profile"
    if method == "V5 role-agent only":
        return "v5_role_agent_only"
    if method == "V5 role-agent + LLM":
        return "v5_role_agent_llm"
    if method == "V5 API + memory":
        return "v5_api_memory"
    if method == "V5 API + rule floor":
        return "v5_api_rule_floor"
    if method == "V5 guarded (API)":
        return "v5_api_guarded"
    if method == "V5 internal elite (API)":
        return "v5_internal_elite_api"
    if method == "V5 feedback + internal elite":
        return "v5_feedback_internal_elite"
    if method.startswith("V5"):
        return "v5_other"
    if method.startswith("V4"):
        return "v4_baseline"
    if method in {"Clarke-Wright savings", "Adaptive LNS baseline", "Multi-start Adaptive LNS", "Elite Hybrid LNS", "OR-Tools GLS", "PyVRP HGS", "LKH-3"}:
        return "external_or_strong_baseline"
    if method.startswith("MA ") or method == "Full MA adaptive":
        return "multi_agent_ablation"
    return "classical_baseline"


def run_experiment() -> None:
    results: list[ResultRow] = []
    curves: list[CurveRow] = []
    v5_planner_logs: list[PlannerAuditRow] = []
    v5_learning_logs: list[V5LearningLog] = []
    deepseek_key = load_deepseek_api_key()
    protocol = active_experiment_protocol()
    selected_scenarios = configured_scenarios()
    workers = min(experiment_workers(), len(selected_scenarios))
    print(f"=== Experiment protocol: {protocol.name} | max_api_calls={protocol.max_api_calls} | api_enabled={bool(deepseek_key)} ===")

    if workers <= 1:
        for s in selected_scenarios:
            bundle = run_scenario_experiment(s, deepseek_key)
            results.extend(bundle.results)
            curves.extend(bundle.curves)
            v5_planner_logs.extend(bundle.planner_logs)
            v5_learning_logs.extend(bundle.learning_logs)
    else:
        print(f"=== Parallel experiment mode | workers={workers} | scenarios={len(selected_scenarios)} ===")
        try:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(run_scenario_experiment, s, deepseek_key): s.name
                    for s in selected_scenarios
                }
                for future in as_completed(future_map):
                    scenario_name = future_map[future]
                    bundle = future.result()
                    print(f"[Parallel] collected scenario={scenario_name} | results={len(bundle.results)} | curves={len(bundle.curves)}")
                    results.extend(bundle.results)
                    curves.extend(bundle.curves)
                    v5_planner_logs.extend(bundle.planner_logs)
                    v5_learning_logs.extend(bundle.learning_logs)
        except (PermissionError, OSError) as exc:
            print(f"[Parallel] unavailable in current environment: {exc}. Falling back to serial execution.")
            for s in selected_scenarios:
                bundle = run_scenario_experiment(s, deepseek_key)
                results.extend(bundle.results)
                curves.extend(bundle.curves)
                v5_planner_logs.extend(bundle.planner_logs)
                v5_learning_logs.extend(bundle.learning_logs)

    summary(results)
    export_v5_ablation_analysis(results)
    representative_scenario = next((s for s in selected_scenarios if s.name == "medium_n50"), None)
    if include_learning_experiment() and representative_scenario and representative_scenario.seeds:
        representative_seed = representative_scenario.seeds[0]
        representative_instance = generate_random_instance(
            representative_scenario.n,
            representative_scenario.vehicles,
            representative_scenario.capacity,
            seed=representative_seed,
        )
        representative_result = run_solver(
            representative_instance,
            representative_scenario,
            representative_seed,
            "Full MA adaptive representative",
            True,
            True,
            True,
        )
        greedy_obj = evaluate_solution(representative_instance, greedy_baseline(representative_instance)).objective
        print_solution("Representative Full MA adaptive best result", representative_result.best_solution, representative_result.best_evaluation)
        learn_rows, learn_result = learning_experiment(representative_instance, greedy_obj)
        print_solution("Experience-memory final best result", learn_result.best_solution, learn_result.best_evaluation)
        save_dataclass_rows(Path("data/results/v5_learning_memory.csv"), learn_rows, list(LearnRow.__dataclass_fields__))

    if include_transfer_experiment():
        transfer_rows = transfer_experiment()
        save_dataclass_rows(Path("data/results/v5_transfer_results.csv"), transfer_rows, list(TransferRow.__dataclass_fields__))

    save_dataclass_rows(Path("data/results/v5_experiment_results.csv"), results, list(ResultRow.__dataclass_fields__))
    save_dataclass_rows(Path("data/results/v5_convergence.csv"), curves, list(CurveRow.__dataclass_fields__))
    save_dataclass_rows(Path("data/results/v5_planner_logs.csv"), v5_planner_logs, list(PlannerAuditRow.__dataclass_fields__))
    save_jsonl_rows(Path("data/results/v5_planner_logs.jsonl"), v5_planner_logs)
    save_dataclass_rows(Path("data/results/v5_learning_trace.csv"), v5_learning_logs, list(V5LearningLog.__dataclass_fields__))
    export_benchmark_comparison(results)
    print("Saved V5 experiment results to: data\\results\\v5_experiment_results.csv")
    print("Saved V5 convergence results to: data\\results\\v5_convergence.csv")
    if include_learning_experiment():
        print("Saved V5 learning memory results to: data\\results\\v5_learning_memory.csv")
    if include_transfer_experiment():
        print("Saved V5 transfer results to: data\\results\\v5_transfer_results.csv")
    print("Saved V5 planner logs to: data\\results\\v5_planner_logs.csv")
    print("Saved V5 planner audit JSONL to: data\\results\\v5_planner_logs.jsonl")
    print("Saved V5 learning trace to: data\\results\\v5_learning_trace.csv")
    return

    for s in scenarios():
        for seed_i, seed in enumerate(s.seeds):
            instance = generate_random_instance(s.n, s.vehicles, s.capacity, seed=seed)
            if seed_i == 0:
                print_instance(s, instance)
            print(f"=== {s.name} | seed {seed} ===")

            baselines = [
                ("Random baseline", random_baseline(instance, seed), None),
                ("Random + Repair", random_repair_baseline(instance, seed), None),
                ("Greedy baseline", greedy_baseline(instance), None),
                ("Nearest insertion", nearest_insertion_baseline(instance), None),
                ("Regret insertion", regret_insertion_baseline(instance), None),
                ("Sweep heuristic", sweep_baseline(instance), None),
                ("Clarke-Wright savings", clarke_wright_savings_baseline(instance), None),
            ]
            gls_sol, gls_ev = greedy_local_search(instance, seed)
            baselines.append(("Greedy + Local Search", gls_sol, gls_ev))
            sls_sol, sls_ev = savings_local_search(instance, seed)
            baselines.append(("Savings + Local Search", sls_sol, sls_ev))
            greedy_ev = evaluate_solution(instance, greedy_baseline(instance))

            for name, sol, ev in baselines:
                ev = ev or evaluate_solution(instance, sol)
                print_line(name, seed, ev, 0, 1, 0)
                results.append(row(s, name, seed, sol, ev))

            v4_res = run_v4_solver(instance, s, seed, method="V4 hybrid learning", config=V4BackboneConfig())
            results.append(row(s, "V4 hybrid learning", seed, v4_res.best_solution, v4_res.best_evaluation, v4_res.iteration_count, v4_res.evaluated_count, v4_res.duplicate_count))
            curves.extend(curve_rows(s, "V4 hybrid learning", seed, v4_res))

            # V5: 自动检测 DeepSeek API key
            for method_name, v5_config in v5_variants:
                v5_res, v5_solver = run_v5_solver(instance, s, seed, method=method_name, config=v5_config)
                results.append(
                    row(
                        s,
                        method_name,
                        seed,
                        v5_res.best_solution,
                        v5_res.best_evaluation,
                        v5_res.iteration_count,
                        v5_res.evaluated_count,
                        v5_res.duplicate_count,
                        v5_solver.get_run_summary(),
                    )
                )
                curves.extend(curve_rows(s, method_name, seed, v5_res))
                v5_planner_logs.extend(v5_solver.get_planner_logs())
                v5_learning_logs.extend(v5_solver.get_learning_logs())

            for name, mem, opt, adaptive in methods:
                res = run_solver(instance, s, seed, name, mem, opt, adaptive)
                results.append(row(s, name, seed, res.best_solution, res.best_evaluation, res.iteration_count, res.evaluated_count, res.duplicate_count))
                curves.extend(curve_rows(s, name, seed, res))
                if representative is None and s.name == "medium_n50" and name == "Full MA adaptive":
                    representative = (instance, res, greedy_ev.objective)
            print()

    summary(results)
    if representative:
        inst, res, greedy_obj = representative
        print_solution("Representative Full MA adaptive best result", res.best_solution, res.best_evaluation)
        learn_rows, learn_result = learning_experiment(inst, greedy_obj)
        print_solution("Experience-memory final best result", learn_result.best_solution, learn_result.best_evaluation)
        save_dataclass_rows(Path("data/results/v5_learning_memory.csv"), learn_rows, list(LearnRow.__dataclass_fields__))

    transfer_rows = transfer_experiment()
    save_dataclass_rows(Path("data/results/v5_transfer_results.csv"), transfer_rows, list(TransferRow.__dataclass_fields__))

    save_dataclass_rows(Path("data/results/v5_experiment_results.csv"), results, list(ResultRow.__dataclass_fields__))
    save_dataclass_rows(Path("data/results/v5_convergence.csv"), curves, list(CurveRow.__dataclass_fields__))
    save_dataclass_rows(Path("data/results/v5_planner_logs.csv"), v5_planner_logs, list(LLMPlannerLog.__dataclass_fields__))
    save_dataclass_rows(Path("data/results/v5_learning_trace.csv"), v5_learning_logs, list(V5LearningLog.__dataclass_fields__))
    export_benchmark_comparison(results)
    print("Saved V5 experiment results to: data\\results\\v5_experiment_results.csv")
    print("Saved V5 convergence results to: data\\results\\v5_convergence.csv")
    print("Saved V5 learning memory results to: data\\results\\v5_learning_memory.csv")
    print("Saved V5 transfer results to: data\\results\\v5_transfer_results.csv")
    print("Saved V5 planner logs to: data\\results\\v5_planner_logs.csv")
    print("Saved V5 learning trace to: data\\results\\v5_learning_trace.csv")


if __name__ == "__main__":
    run_experiment()
    if include_benchmark_experiment():
        run_benchmark_experiment()
