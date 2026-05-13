from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.instance_generator import load_cvrplib_instance
from evaluator.cvrp_evaluator import evaluate_solution
from main import (
    Scenario,
    _method_role,
    benchmark_instance_files,
    build_v5_variants,
    clarke_wright_savings_baseline,
    load_benchmark_reference,
    load_deepseek_api_key,
    print_line,
    run_v4_solver,
    run_v5_solver,
    save_dataclass_rows,
)
from solver.v5_llm_guided_solver import V5LLMGuidedSolver


DEFAULT_METHODS = ("V5 no-API (rule raw)", "V5 API raw")
DEFAULT_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class BenchmarkRepeatRunRow:
    benchmark_name: str
    seed: int
    method: str
    method_role: str
    objective: float
    feasible: bool
    v4_objective: float
    baseline_floor_objective: float
    baseline_source: str
    reference_objective: float | None
    gap_percent: float | None
    evaluations: int
    total_evaluations_including_rescue: int
    wall_time_seconds: float
    api_success: bool
    api_call_count: int
    api_feedback_call_count: int
    api_error_count: int
    used_api_rule_floor: bool
    used_rule_floor_rescue: bool
    used_v4_warm_start: bool
    used_v4_rescue: bool
    used_prior_memory: bool
    raw_v5_search_evaluations: int
    v5_search_evaluations: int
    v4_baseline_evaluations: int
    api_rule_floor_evaluations: int
    best_solution_source: str


@dataclass(frozen=True)
class BenchmarkRepeatMethodSummaryRow:
    method: str
    method_role: str
    run_count: int
    feasible_count: int
    mean_objective: float | None
    median_objective: float | None
    std_objective: float | None
    mean_gap_percent: float | None
    median_gap_percent: float | None
    std_gap_percent: float | None
    best_gap_percent: float | None
    worst_gap_percent: float | None
    mean_total_evaluations: float
    mean_wall_time_seconds: float
    api_success_rate: float
    rule_floor_rescue_rate: float
    v4_rescue_rate: float


@dataclass(frozen=True)
class BenchmarkRepeatInstanceSummaryRow:
    benchmark_name: str
    method: str
    method_role: str
    run_count: int
    mean_objective: float
    std_objective: float
    best_objective: float
    worst_objective: float
    mean_gap_percent: float | None
    std_gap_percent: float | None
    best_gap_percent: float | None
    worst_gap_percent: float | None


@dataclass(frozen=True)
class BenchmarkRepeatPairedRow:
    reference_method: str
    compared_method: str
    pairs: int
    wins: int
    losses: int
    ties: int
    mean_improvement: float
    median_improvement: float
    sign_test_p_value: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated CVRPLIB benchmarks for selected V5 variants.")
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated seeds to run, default: 0,1,2",
    )
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated method names or aliases from main.enabled_v5_methods aliases.",
    )
    parser.add_argument(
        "--tag",
        default="core_seed_repeats",
        help="Output file tag under data/results.",
    )
    parser.add_argument(
        "--benchmarks",
        default="",
        help="Optional comma-separated benchmark stems to run, e.g. A-n80-k10,B-n57-k7.",
    )
    return parser.parse_args()


def normalize_method_name(raw: str) -> str:
    item = raw.strip()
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
        "api_agent_profile": "V5 API + agent profile",
        "v5_api_agent_profile": "V5 API + agent profile",
        "role_agent_only": "V5 role-agent only",
        "v5_role_agent_only": "V5 role-agent only",
        "role_agent_llm": "V5 role-agent + LLM",
        "v5_role_agent_llm": "V5 role-agent + LLM",
        "memory": "V5 API + memory",
        "api_memory": "V5 API + memory",
        "rule_floor": "V5 API + rule floor",
        "api_rule_floor": "V5 API + rule floor",
        "guarded": "V5 guarded (API)",
        "api_guarded": "V5 guarded (API)",
        "internal_elite": "V5 internal elite (API)",
        "api_internal_elite": "V5 internal elite (API)",
        "v5_internal_elite": "V5 internal elite (API)",
        "feedback_internal_elite": "V5 feedback + internal elite",
        "api_feedback_internal_elite": "V5 feedback + internal elite",
        "v5_feedback_internal_elite": "V5 feedback + internal elite",
    }
    return aliases.get(item.lower(), item)


def parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        seeds.append(int(item))
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def parse_methods(raw: str) -> list[str]:
    methods = [normalize_method_name(item) for item in raw.replace(";", ",").split(",") if item.strip()]
    if not methods:
        raise ValueError("At least one method is required.")
    deduped: list[str] = []
    for method in methods:
        if method not in deduped:
            deduped.append(method)
    return deduped


def parse_benchmarks(raw: str) -> list[str]:
    items = [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]
    deduped: list[str] = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped


def sign_test_p_value(wins: int, losses: int) -> float | None:
    trials = wins + losses
    if trials == 0:
        return None
    lower_tail = sum(comb(trials, i) for i in range(0, min(wins, losses) + 1)) / (2**trials)
    return round(min(1.0, 2.0 * lower_tail), 6)


def gap_percent(objective: float, reference_objective: float | None) -> float | None:
    if reference_objective is None:
        return None
    denominator = reference_objective if abs(reference_objective) > 1e-9 else 1.0
    return (objective - reference_objective) / denominator * 100.0


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _load_existing_rows(path: Path) -> list[BenchmarkRepeatRunRow]:
    if not path.exists():
        return []

    rows: list[BenchmarkRepeatRunRow] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            reference_text = (raw.get("reference_objective") or "").strip()
            gap_text = (raw.get("gap_percent") or "").strip()
            rows.append(
                BenchmarkRepeatRunRow(
                    benchmark_name=raw["benchmark_name"],
                    seed=int(raw["seed"]),
                    method=raw["method"],
                    method_role=raw["method_role"],
                    objective=float(raw["objective"]),
                    feasible=_parse_bool(raw["feasible"]),
                    v4_objective=float(raw["v4_objective"]),
                    baseline_floor_objective=float(raw["baseline_floor_objective"]),
                    baseline_source=raw.get("baseline_source", "none"),
                    reference_objective=float(reference_text) if reference_text else None,
                    gap_percent=float(gap_text) if gap_text else None,
                    evaluations=int(raw["evaluations"]),
                    total_evaluations_including_rescue=int(raw["total_evaluations_including_rescue"]),
                    wall_time_seconds=float(raw["wall_time_seconds"]),
                    api_success=_parse_bool(raw["api_success"]),
                    api_call_count=int(raw["api_call_count"]),
                    api_feedback_call_count=int(raw["api_feedback_call_count"]),
                    api_error_count=int(raw["api_error_count"]),
                    used_api_rule_floor=_parse_bool(raw["used_api_rule_floor"]),
                    used_rule_floor_rescue=_parse_bool(raw["used_rule_floor_rescue"]),
                    used_v4_warm_start=_parse_bool(raw["used_v4_warm_start"]),
                    used_v4_rescue=_parse_bool(raw["used_v4_rescue"]),
                    used_prior_memory=_parse_bool(raw["used_prior_memory"]),
                    raw_v5_search_evaluations=int(raw["raw_v5_search_evaluations"]),
                    v5_search_evaluations=int(raw["v5_search_evaluations"]),
                    v4_baseline_evaluations=int(raw["v4_baseline_evaluations"]),
                    api_rule_floor_evaluations=int(raw["api_rule_floor_evaluations"]),
                    best_solution_source=raw["best_solution_source"],
                )
            )
    return rows


def _save_partial_runs(path: Path, rows: list[BenchmarkRepeatRunRow]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    save_dataclass_rows(tmp_path, rows, list(BenchmarkRepeatRunRow.__dataclass_fields__))
    tmp_path.replace(path)


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    methods = parse_methods(args.methods)
    benchmark_subset = parse_benchmarks(args.benchmarks)
    benchmark_files = benchmark_instance_files()
    if not benchmark_files:
        raise RuntimeError("No benchmark .vrp files found under data/benchmarks.")
    if benchmark_subset:
        benchmark_files = [path for path in benchmark_files if path.stem in set(benchmark_subset)]
        if not benchmark_files:
            raise RuntimeError(f"No benchmark files matched subset: {benchmark_subset}")

    deepseek_key = load_deepseek_api_key()
    variant_map = {name: config for name, config in build_v5_variants(deepseek_key)}
    missing_methods = [method for method in methods if method not in variant_map]
    if missing_methods:
        raise RuntimeError(f"Requested methods are not available with current API settings: {missing_methods}")

    references = load_benchmark_reference()
    results_dir = ROOT / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_path = results_dir / f"{args.tag}_runs.csv"
    rows = _load_existing_rows(run_path)
    completed = {(row.benchmark_name, row.seed, row.method) for row in rows}

    if completed:
        print(f"=== resume from {run_path} | completed={len(completed)} ===")

    print(f"=== benchmark repeats | seeds={seeds} | methods={methods} ===")
    for benchmark_file in benchmark_files:
        instance = load_cvrplib_instance(benchmark_file)
        benchmark_name = benchmark_file.stem
        reference_item = references.get(benchmark_name)
        reference_objective = reference_item[0] if reference_item else None
        cw_solution = clarke_wright_savings_baseline(instance)
        cw_eval = evaluate_solution(instance, cw_solution)
        benchmark_scenario = Scenario(benchmark_name, len(instance.customers), instance.vehicle_count, instance.vehicle_capacity, 25, 24, [0])

        for seed in seeds:
            pending_methods = [method for method in methods if (benchmark_name, seed, method) not in completed]
            if not pending_methods:
                print(f"=== Repeat benchmark {benchmark_name} | seed={seed} | skipped (all methods completed) ===")
                continue
            print(f"=== Repeat benchmark {benchmark_name} | seed={seed} ===")
            v4_result = run_v4_solver(instance, benchmark_scenario, seed, method="V4 hybrid learning")
            v5_baseline_objective = min(v4_result.best_evaluation.objective, cw_eval.objective)
            for method in pending_methods:
                config = variant_map[method]
                V5LLMGuidedSolver.reset_shared_memory(config.memory_group)
                result, solver = run_v5_solver(
                    instance,
                    benchmark_scenario,
                    seed,
                    method=method,
                    config=config,
                    baseline_result=v4_result,
                    baseline_objective=v5_baseline_objective,
                    instance_path=benchmark_file,
                )
                run_summary = solver.get_run_summary()
                rows.append(
                    BenchmarkRepeatRunRow(
                        benchmark_name=benchmark_name,
                        seed=seed,
                        method=method,
                        method_role=_method_role(method),
                        objective=result.best_evaluation.objective,
                        feasible=result.best_evaluation.feasible,
                        v4_objective=v4_result.best_evaluation.objective,
                        baseline_floor_objective=v5_baseline_objective,
                        baseline_source=run_summary.baseline_source if run_summary else "none",
                        reference_objective=reference_objective,
                        gap_percent=gap_percent(result.best_evaluation.objective, reference_objective),
                        evaluations=result.evaluated_count,
                        total_evaluations_including_rescue=run_summary.total_evaluations_including_rescue if run_summary else result.evaluated_count,
                        wall_time_seconds=round(run_summary.wall_time_seconds, 6) if run_summary else 0.0,
                        api_success=run_summary.api_success if run_summary else False,
                        api_call_count=run_summary.api_call_count if run_summary else 0,
                        api_feedback_call_count=run_summary.api_feedback_call_count if run_summary else 0,
                        api_error_count=run_summary.api_error_count if run_summary else 0,
                        used_api_rule_floor=run_summary.used_api_rule_floor if run_summary else False,
                        used_rule_floor_rescue=run_summary.used_rule_floor_rescue if run_summary else False,
                        used_v4_warm_start=run_summary.used_v4_warm_start if run_summary else False,
                        used_v4_rescue=run_summary.used_v4_rescue if run_summary else False,
                        used_prior_memory=run_summary.used_prior_memory if run_summary else False,
                        raw_v5_search_evaluations=run_summary.raw_v5_search_evaluations if run_summary else result.evaluated_count,
                        v5_search_evaluations=run_summary.v5_search_evaluations if run_summary else result.evaluated_count,
                        v4_baseline_evaluations=run_summary.v4_baseline_evaluations if run_summary else 0,
                        api_rule_floor_evaluations=run_summary.api_rule_floor_evaluations if run_summary else 0,
                        best_solution_source=run_summary.best_solution_source if run_summary else result.best_solution.source,
                    )
                )
                completed.add((benchmark_name, seed, method))
                _save_partial_runs(run_path, rows)
            print()

    export_repeated_analysis(rows, args.tag)


def export_repeated_analysis(rows: list[BenchmarkRepeatRunRow], tag: str) -> None:
    results_dir = ROOT / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    run_path = results_dir / f"{tag}_runs.csv"
    save_dataclass_rows(run_path, rows, list(BenchmarkRepeatRunRow.__dataclass_fields__))

    grouped: dict[str, list[BenchmarkRepeatRunRow]] = {}
    by_method_seed_benchmark: dict[tuple[str, int, str], BenchmarkRepeatRunRow] = {}
    by_method_benchmark: dict[tuple[str, str], list[BenchmarkRepeatRunRow]] = {}
    for row in rows:
        grouped.setdefault(row.method, []).append(row)
        by_method_seed_benchmark[(row.method, row.seed, row.benchmark_name)] = row
        by_method_benchmark.setdefault((row.method, row.benchmark_name), []).append(row)

    summary_rows: list[BenchmarkRepeatMethodSummaryRow] = []
    for method, items in sorted(grouped.items()):
        feasible_items = [item for item in items if item.feasible]
        objectives = [item.objective for item in feasible_items]
        gaps = [item.gap_percent for item in feasible_items if item.gap_percent is not None]
        summary_rows.append(
            BenchmarkRepeatMethodSummaryRow(
                method=method,
                method_role=items[0].method_role,
                run_count=len(items),
                feasible_count=len(feasible_items),
                mean_objective=round(mean(objectives), 6) if objectives else None,
                median_objective=round(median(objectives), 6) if objectives else None,
                std_objective=round(pstdev(objectives), 6) if len(objectives) > 1 else 0.0 if objectives else None,
                mean_gap_percent=round(mean(gaps), 6) if gaps else None,
                median_gap_percent=round(median(gaps), 6) if gaps else None,
                std_gap_percent=round(pstdev(gaps), 6) if len(gaps) > 1 else 0.0 if gaps else None,
                best_gap_percent=round(min(gaps), 6) if gaps else None,
                worst_gap_percent=round(max(gaps), 6) if gaps else None,
                mean_total_evaluations=round(mean(item.total_evaluations_including_rescue for item in items), 6),
                mean_wall_time_seconds=round(mean(item.wall_time_seconds for item in items), 6),
                api_success_rate=round(mean(1.0 if item.api_success else 0.0 for item in items), 6),
                rule_floor_rescue_rate=round(mean(1.0 if item.used_rule_floor_rescue else 0.0 for item in items), 6),
                v4_rescue_rate=round(mean(1.0 if item.used_v4_rescue else 0.0 for item in items), 6),
            )
        )

    summary_path = results_dir / f"{tag}_method_summary.csv"
    save_dataclass_rows(summary_path, summary_rows, list(BenchmarkRepeatMethodSummaryRow.__dataclass_fields__))

    instance_rows: list[BenchmarkRepeatInstanceSummaryRow] = []
    for (method, benchmark_name), items in sorted(by_method_benchmark.items()):
        objectives = [item.objective for item in items]
        gaps = [item.gap_percent for item in items if item.gap_percent is not None]
        instance_rows.append(
            BenchmarkRepeatInstanceSummaryRow(
                benchmark_name=benchmark_name,
                method=method,
                method_role=items[0].method_role,
                run_count=len(items),
                mean_objective=round(mean(objectives), 6),
                std_objective=round(pstdev(objectives), 6) if len(objectives) > 1 else 0.0,
                best_objective=round(min(objectives), 6),
                worst_objective=round(max(objectives), 6),
                mean_gap_percent=round(mean(gaps), 6) if gaps else None,
                std_gap_percent=round(pstdev(gaps), 6) if len(gaps) > 1 else 0.0 if gaps else None,
                best_gap_percent=round(min(gaps), 6) if gaps else None,
                worst_gap_percent=round(max(gaps), 6) if gaps else None,
            )
        )

    instance_path = results_dir / f"{tag}_instance_summary.csv"
    save_dataclass_rows(instance_path, instance_rows, list(BenchmarkRepeatInstanceSummaryRow.__dataclass_fields__))

    paired_rows: list[BenchmarkRepeatPairedRow] = []
    methods = sorted(grouped)
    for reference_method in methods:
        for compared_method in methods:
            if compared_method == reference_method:
                continue
            improvements: list[float] = []
            wins = losses = ties = 0
            for reference_item in grouped[reference_method]:
                compared_item = by_method_seed_benchmark.get((compared_method, reference_item.seed, reference_item.benchmark_name))
                if compared_item is None:
                    continue
                if not reference_item.feasible or not compared_item.feasible:
                    continue
                improvement = compared_item.objective - reference_item.objective
                improvements.append(improvement)
                if improvement > 1e-9:
                    wins += 1
                elif improvement < -1e-9:
                    losses += 1
                else:
                    ties += 1
            if not improvements:
                continue
            paired_rows.append(
                BenchmarkRepeatPairedRow(
                    reference_method=reference_method,
                    compared_method=compared_method,
                    pairs=len(improvements),
                    wins=wins,
                    losses=losses,
                    ties=ties,
                    mean_improvement=round(mean(improvements), 6),
                    median_improvement=round(median(improvements), 6),
                    sign_test_p_value=sign_test_p_value(wins, losses),
                )
            )

    paired_path = results_dir / f"{tag}_paired_sign_tests.csv"
    save_dataclass_rows(paired_path, paired_rows, list(BenchmarkRepeatPairedRow.__dataclass_fields__))

    print(f"saved repeat runs to: {run_path}")
    print(f"saved repeat method summary to: {summary_path}")
    print(f"saved repeat instance summary to: {instance_path}")
    print(f"saved repeat paired sign tests to: {paired_path}")


if __name__ == "__main__":
    main()
