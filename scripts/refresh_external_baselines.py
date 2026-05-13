from __future__ import annotations

import csv
import sys
import types
from dataclasses import fields, replace
from pathlib import Path
from typing import get_args, get_origin, get_type_hints


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from data.instance_generator import load_cvrplib_instance
from main import (
    BenchmarkGapRow,
    BenchmarkRunRow,
    ExternalBaselineStatusRow,
    _append_benchmark_gap_row,
    _external_status_row,
    benchmark_instance_files,
    export_benchmark_analysis,
    export_external_comparison,
    lkh_time_limit_seconds,
    load_benchmark_reference,
    pyvrp_time_limit_seconds,
    save_dataclass_rows,
)
from solver.external_baselines import lkh3_cvrp_baseline, pyvrp_hgs_baseline


def _convert_value(raw: str, annotation: object) -> object:
    if raw == "":
        args = get_args(annotation)
        if type(None) in args:
            return None

    origin = get_origin(annotation)
    if origin in {types.UnionType, getattr(__import__("typing"), "Union", object())}:
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return _convert_value(raw, args[0])

    if annotation is bool:
        return raw.strip().lower() == "true"
    if annotation is int:
        return int(raw)
    if annotation is float:
        return float(raw)
    return raw


def _load_dataclass_rows(path: Path, cls: type) -> list[object]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        result: list[object] = []
        annotations = get_type_hints(cls)
        for raw in reader:
            values = {
                field.name: _convert_value(raw.get(field.name, ""), annotations[field.name])
                for field in fields(cls)
            }
            result.append(cls(**values))
        return result


def main() -> None:
    runs_path = ROOT / "data/results/benchmark_runs.csv"
    status_path = ROOT / "data/results/external_baseline_status.csv"
    if not runs_path.exists():
        raise FileNotFoundError(f"Missing benchmark runs file: {runs_path}")
    if not status_path.exists():
        raise FileNotFoundError(f"Missing external baseline status file: {status_path}")

    benchmark_rows = _load_dataclass_rows(runs_path, BenchmarkRunRow)
    external_status_rows = _load_dataclass_rows(status_path, ExternalBaselineStatusRow)

    row_index = {
        (row.benchmark_name, row.method): idx for idx, row in enumerate(benchmark_rows)
    }
    status_index = {
        (row.benchmark_name, row.method): idx for idx, row in enumerate(external_status_rows)
    }
    active_benchmarks = {row.benchmark_name for row in benchmark_rows}

    for benchmark_file in benchmark_instance_files():
        instance = load_cvrplib_instance(benchmark_file)
        benchmark_name = benchmark_file.stem
        if benchmark_name not in active_benchmarks:
            continue
        for result in (
            pyvrp_hgs_baseline(
                instance,
                instance_path=benchmark_file,
                time_limit_seconds=pyvrp_time_limit_seconds(),
                seed=0,
            ),
            lkh3_cvrp_baseline(
                instance,
                instance_path=benchmark_file,
                time_limit_seconds=lkh_time_limit_seconds(),
                seed=0,
            ),
        ):
            status_row = _external_status_row(benchmark_name, result)
            status_key = (benchmark_name, result.method)
            if status_key in status_index:
                external_status_rows[status_index[status_key]] = status_row
            else:
                external_status_rows.append(status_row)
                status_index[status_key] = len(external_status_rows) - 1

            run_key = (benchmark_name, result.method)
            run_pos = row_index.get(run_key)
            if result.solution is None or result.evaluation is None:
                if run_pos is not None:
                    benchmark_rows.pop(run_pos)
                    row_index = {
                        (row.benchmark_name, row.method): idx for idx, row in enumerate(benchmark_rows)
                    }
                continue

            if run_pos is None:
                benchmark_rows.append(
                    BenchmarkRunRow(
                        benchmark_name=benchmark_name,
                        method=result.method,
                        method_role="external_or_strong_baseline",
                        objective=result.evaluation.objective,
                        feasible=result.evaluation.feasible,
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
                        wall_time_seconds=round(result.wall_time_seconds, 6),
                        baseline_objective=0.0,
                        comparable_v4_objective=0.0,
                        baseline_source="external_solver",
                        used_external_baseline=True,
                        coordinated_iterations=0,
                        coordinated_candidates=0,
                        priority_share=0.0,
                        best_solution_source=result.solution.source,
                    )
                )
                row_index = {
                    (row.benchmark_name, row.method): idx for idx, row in enumerate(benchmark_rows)
                }
                continue

            benchmark_rows[run_pos] = replace(
                benchmark_rows[run_pos],
                objective=result.evaluation.objective,
                feasible=result.evaluation.feasible,
                wall_time_seconds=round(result.wall_time_seconds, 6),
                best_solution_source=result.solution.source,
                baseline_source="external_solver",
                used_external_baseline=True,
            )

    benchmark_references = load_benchmark_reference()
    gap_rows: list[BenchmarkGapRow] = []
    for row in benchmark_rows:
        _append_benchmark_gap_row(
            gap_rows,
            benchmark_references,
            row.benchmark_name,
            row.method,
            row.objective,
        )

    save_dataclass_rows(
        runs_path,
        benchmark_rows,
        list(BenchmarkRunRow.__dataclass_fields__),
    )
    save_dataclass_rows(
        status_path,
        external_status_rows,
        list(ExternalBaselineStatusRow.__dataclass_fields__),
    )
    save_dataclass_rows(
        ROOT / "data/results/benchmark_gap_comparison.csv",
        gap_rows,
        list(BenchmarkGapRow.__dataclass_fields__),
    )
    export_external_comparison(benchmark_rows, benchmark_references)
    export_benchmark_analysis(benchmark_rows, gap_rows)
    print("Refreshed external baseline rows and rebuilt benchmark summaries.")


if __name__ == "__main__":
    main()
