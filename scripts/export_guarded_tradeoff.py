from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import save_dataclass_rows


RAW_BENCHMARK_RUNS = ROOT / "data" / "results" / "benchmark_runs.csv"
RAW_BENCHMARK_GAPS = ROOT / "data" / "results" / "benchmark_gap_comparison.csv"
GUARDED_RUNS = ROOT / "data" / "results" / "v5_guarded_full_26_runs.csv"
GUARDED_COMPARISON = ROOT / "data" / "results" / "v5_guarded_full_26_comparison.csv"


@dataclass(frozen=True)
class GuardedTradeoffInstanceRow:
    benchmark_name: str
    best_known: float | None
    no_api_objective: float
    api_raw_objective: float
    guarded_objective: float
    no_api_gap_percent: float | None
    api_raw_gap_percent: float | None
    guarded_gap_percent: float | None
    guarded_minus_no_api: float
    guarded_minus_api_raw: float
    no_api_total_evaluations: int
    api_raw_total_evaluations: int
    guarded_total_evaluations: int
    no_api_wall_time_seconds: float
    api_raw_wall_time_seconds: float
    guarded_wall_time_seconds: float
    guarded_used_rule_floor_rescue: bool
    guarded_used_v4_rescue: bool
    guarded_best_solution_source: str


@dataclass(frozen=True)
class GuardedTradeoffSummaryRow:
    method: str
    benchmark_count: int
    mean_gap_percent: float
    mean_total_evaluations: float
    mean_wall_time_seconds: float
    rule_floor_rescue_rate: float
    v4_rescue_rate: float


@dataclass(frozen=True)
class GuardedDeltaSummaryRow:
    comparison: str
    wins: int
    losses: int
    ties: int
    mean_objective_delta: float
    mean_gap_delta: float
    mean_eval_ratio: float
    mean_wall_ratio: float


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return float(text)


def to_int(raw: str | None) -> int:
    if raw is None:
        return 0
    text = raw.strip()
    if not text:
        return 0
    return int(float(text))


def to_bool(raw: str | None) -> bool:
    return str(raw).strip().lower() == "true"


def main() -> None:
    if not RAW_BENCHMARK_RUNS.exists():
        raise RuntimeError(f"Missing benchmark runs file: {RAW_BENCHMARK_RUNS}")
    if not RAW_BENCHMARK_GAPS.exists():
        raise RuntimeError(f"Missing benchmark gap file: {RAW_BENCHMARK_GAPS}")
    if not GUARDED_RUNS.exists():
        raise RuntimeError(f"Missing guarded runs file: {GUARDED_RUNS}")
    if not GUARDED_COMPARISON.exists():
        raise RuntimeError(f"Missing guarded comparison file: {GUARDED_COMPARISON}")

    base_rows = read_csv_rows(RAW_BENCHMARK_RUNS)
    base_gap_rows = read_csv_rows(RAW_BENCHMARK_GAPS)
    guarded_rows = read_csv_rows(GUARDED_RUNS)
    guarded_comparison_rows = read_csv_rows(GUARDED_COMPARISON)

    by_key = {(row["benchmark_name"].strip(), row["method"].strip()): row for row in base_rows}
    gap_by_key = {(row["benchmark_name"].strip(), row["method"].strip()): row for row in base_gap_rows}
    guarded_by_benchmark = {row["benchmark_name"].strip(): row for row in guarded_rows}
    guarded_comparison_by_benchmark = {row["benchmark_name"].strip(): row for row in guarded_comparison_rows}

    instance_rows: list[GuardedTradeoffInstanceRow] = []
    for benchmark_name in sorted(guarded_by_benchmark):
        no_api_row = by_key.get((benchmark_name, "V5 no-API (rule raw)"))
        api_raw_row = by_key.get((benchmark_name, "V5 API raw"))
        guarded_row = guarded_by_benchmark[benchmark_name]
        no_api_gap_row = gap_by_key.get((benchmark_name, "V5 no-API (rule raw)"))
        api_raw_gap_row = gap_by_key.get((benchmark_name, "V5 API raw"))
        guarded_comparison_row = guarded_comparison_by_benchmark.get(benchmark_name)
        if no_api_row is None or api_raw_row is None:
            continue

        instance_rows.append(
            GuardedTradeoffInstanceRow(
                benchmark_name=benchmark_name,
                best_known=to_float(no_api_gap_row.get("reference_objective") if no_api_gap_row else None),
                no_api_objective=float(no_api_row["objective"]),
                api_raw_objective=float(api_raw_row["objective"]),
                guarded_objective=float(guarded_row["objective"]),
                no_api_gap_percent=to_float(no_api_gap_row.get("gap_percent") if no_api_gap_row else None),
                api_raw_gap_percent=to_float(api_raw_gap_row.get("gap_percent") if api_raw_gap_row else None),
                guarded_gap_percent=to_float(guarded_comparison_row.get("guarded_gap_percent") if guarded_comparison_row else None),
                guarded_minus_no_api=float(guarded_row["objective"]) - float(no_api_row["objective"]),
                guarded_minus_api_raw=float(guarded_row["objective"]) - float(api_raw_row["objective"]),
                no_api_total_evaluations=to_int(no_api_row.get("total_evaluations_including_rescue")),
                api_raw_total_evaluations=to_int(api_raw_row.get("total_evaluations_including_rescue")),
                guarded_total_evaluations=to_int(guarded_row.get("total_evaluations_including_rescue")),
                no_api_wall_time_seconds=float(no_api_row["wall_time_seconds"]),
                api_raw_wall_time_seconds=float(api_raw_row["wall_time_seconds"]),
                guarded_wall_time_seconds=float(guarded_row["wall_time_seconds"]),
                guarded_used_rule_floor_rescue=to_bool(guarded_row.get("used_rule_floor_rescue")),
                guarded_used_v4_rescue=to_bool(guarded_row.get("used_v4_rescue")),
                guarded_best_solution_source=guarded_row.get("best_solution_source", ""),
            )
        )

    instance_path = ROOT / "data" / "results" / "guarded_tradeoff_instances.csv"
    save_dataclass_rows(instance_path, instance_rows, list(GuardedTradeoffInstanceRow.__dataclass_fields__))

    summary_rows = build_method_summaries(instance_rows)
    summary_path = ROOT / "data" / "results" / "guarded_tradeoff_summary.csv"
    save_dataclass_rows(summary_path, summary_rows, list(GuardedTradeoffSummaryRow.__dataclass_fields__))

    delta_rows = [
        build_delta_summary("guarded_vs_no_api", instance_rows, "no_api"),
        build_delta_summary("guarded_vs_api_raw", instance_rows, "api_raw"),
    ]
    delta_path = ROOT / "data" / "results" / "guarded_tradeoff_deltas.csv"
    save_dataclass_rows(delta_path, delta_rows, list(GuardedDeltaSummaryRow.__dataclass_fields__))

    print(f"saved guarded tradeoff instances to: {instance_path}")
    print(f"saved guarded tradeoff summary to: {summary_path}")
    print(f"saved guarded tradeoff deltas to: {delta_path}")


def build_method_summaries(rows: list[GuardedTradeoffInstanceRow]) -> list[GuardedTradeoffSummaryRow]:
    no_api_gaps = [row.no_api_gap_percent for row in rows if row.no_api_gap_percent is not None]
    api_raw_gaps = [row.api_raw_gap_percent for row in rows if row.api_raw_gap_percent is not None]
    guarded_gaps = [row.guarded_gap_percent for row in rows if row.guarded_gap_percent is not None]
    return [
        GuardedTradeoffSummaryRow(
            method="V5 no-API (rule raw)",
            benchmark_count=len(rows),
            mean_gap_percent=round(mean(no_api_gaps), 6),
            mean_total_evaluations=round(mean(row.no_api_total_evaluations for row in rows), 6),
            mean_wall_time_seconds=round(mean(row.no_api_wall_time_seconds for row in rows), 6),
            rule_floor_rescue_rate=0.0,
            v4_rescue_rate=0.0,
        ),
        GuardedTradeoffSummaryRow(
            method="V5 API raw",
            benchmark_count=len(rows),
            mean_gap_percent=round(mean(api_raw_gaps), 6),
            mean_total_evaluations=round(mean(row.api_raw_total_evaluations for row in rows), 6),
            mean_wall_time_seconds=round(mean(row.api_raw_wall_time_seconds for row in rows), 6),
            rule_floor_rescue_rate=0.0,
            v4_rescue_rate=0.0,
        ),
        GuardedTradeoffSummaryRow(
            method="V5 guarded (API)",
            benchmark_count=len(rows),
            mean_gap_percent=round(mean(guarded_gaps), 6),
            mean_total_evaluations=round(mean(row.guarded_total_evaluations for row in rows), 6),
            mean_wall_time_seconds=round(mean(row.guarded_wall_time_seconds for row in rows), 6),
            rule_floor_rescue_rate=round(mean(1.0 if row.guarded_used_rule_floor_rescue else 0.0 for row in rows), 6),
            v4_rescue_rate=round(mean(1.0 if row.guarded_used_v4_rescue else 0.0 for row in rows), 6),
        ),
    ]


def build_delta_summary(
    comparison: str,
    rows: list[GuardedTradeoffInstanceRow],
    baseline_kind: str,
) -> GuardedDeltaSummaryRow:
    objective_deltas: list[float] = []
    gap_deltas: list[float] = []
    eval_ratios: list[float] = []
    wall_ratios: list[float] = []
    wins = losses = ties = 0

    for row in rows:
        if baseline_kind == "no_api":
            baseline_objective = row.no_api_objective
            baseline_gap = row.no_api_gap_percent
            baseline_eval = row.no_api_total_evaluations
            baseline_wall = row.no_api_wall_time_seconds
        else:
            baseline_objective = row.api_raw_objective
            baseline_gap = row.api_raw_gap_percent
            baseline_eval = row.api_raw_total_evaluations
            baseline_wall = row.api_raw_wall_time_seconds

        delta = row.guarded_objective - baseline_objective
        objective_deltas.append(delta)
        if delta < -1e-9:
            wins += 1
        elif delta > 1e-9:
            losses += 1
        else:
            ties += 1

        if row.guarded_gap_percent is not None and baseline_gap is not None:
            gap_deltas.append(row.guarded_gap_percent - baseline_gap)
        if baseline_eval > 0:
            eval_ratios.append(row.guarded_total_evaluations / baseline_eval)
        if baseline_wall > 1e-9:
            wall_ratios.append(row.guarded_wall_time_seconds / baseline_wall)

    return GuardedDeltaSummaryRow(
        comparison=comparison,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_objective_delta=round(mean(objective_deltas), 6),
        mean_gap_delta=round(mean(gap_deltas), 6) if gap_deltas else 0.0,
        mean_eval_ratio=round(mean(eval_ratios), 6) if eval_ratios else 0.0,
        mean_wall_ratio=round(mean(wall_ratios), 6) if wall_ratios else 0.0,
    )


if __name__ == "__main__":
    main()
