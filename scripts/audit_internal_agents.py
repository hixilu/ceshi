from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.instance_generator import load_cvrplib_instance
from main import Scenario, benchmark_instance_files, load_benchmark_reference, save_dataclass_rows
from solver.agent_profiles import (
    CORE_AGENT_ROLES,
    ENHANCED_AGENT_ROLES,
    ROLE_GENERATORS,
    build_profile_from_rows,
    classify_agent_bucket,
)
from solver.v4_backbone_solver import V4BackboneConfig, V4BackboneSolver


DEFAULT_HARD_BENCHMARKS = (
    "A-n45-k6",
    "A-n60-k9",
    "A-n80-k10",
    "B-n57-k7",
    "B-n78-k10",
    "E-n76-k7",
    "P-n76-k4",
)


@dataclass(frozen=True)
class AgentAuditRunRow:
    benchmark_name: str
    seed: int
    bucket: str
    agent_role: str
    active_generators: tuple[str, ...]
    objective: float
    feasible: bool
    reference_objective: float | None
    gap_percent: float | None
    evaluations: int
    wall_time_seconds: float
    duplicate_ratio: float
    improvement_count: int
    top_k_hit_rate: float
    best_solution_source: str


@dataclass(frozen=True)
class AgentAuditSummaryRow:
    agent_role: str
    run_count: int
    feasible_count: int
    mean_gap_percent: float | None
    median_gap_percent: float | None
    std_gap_percent: float | None
    mean_wall_time_seconds: float
    mean_evaluations: float
    mean_duplicate_ratio: float
    mean_improvement_count: float
    mean_top_k_hit_rate: float
    win_count: int


@dataclass(frozen=True)
class AgentAuditBucketRow:
    bucket: str
    agent_role: str
    run_count: int
    mean_gap_percent: float | None
    mean_wall_time_seconds: float
    win_rate: float
    recommended_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit internal role agents on CVRPLIB benchmarks.")
    parser.add_argument("--seeds", default="0", help="Comma-separated seeds. Default: 0")
    parser.add_argument("--tag", default="agent_audit", help="Output tag under data/results.")
    parser.add_argument(
        "--benchmarks",
        default=",".join(DEFAULT_HARD_BENCHMARKS),
        help="Comma-separated benchmark stems. Default: hardest subset.",
    )
    parser.add_argument(
        "--roles",
        default=",".join((*CORE_AGENT_ROLES, *ENHANCED_AGENT_ROLES)),
        help="Comma-separated role names to audit.",
    )
    parser.add_argument("--iterations", type=int, default=8, help="Iterations per role run.")
    parser.add_argument("--candidates", type=int, default=12, help="Candidates per role run.")
    parser.add_argument("--optimizer-attempts", type=int, default=36, help="Local optimizer attempts.")
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]


def parse_seeds(raw: str) -> list[int]:
    return [int(item) for item in parse_csv(raw)]


def gap_percent(objective: float, reference_objective: float | None) -> float | None:
    if reference_objective is None:
        return None
    return (objective - reference_objective) / (reference_objective if abs(reference_objective) > 1e-9 else 1.0) * 100.0


def run_role_agent(
    benchmark_name: str,
    instance,
    seed: int,
    role: str,
    reference_objective: float | None,
    iterations: int,
    candidates: int,
    optimizer_attempts: int,
) -> AgentAuditRunRow:
    active_generators = ROLE_GENERATORS[role]
    config = V4BackboneConfig(
        use_feature_generator="feature_policy" in active_generators,
        active_generator_names=tuple(name for name in active_generators if name != "feature_policy"),
        priority_generator_names=tuple(name for name in active_generators if name != "feature_policy")[:3],
        priority_share=0.70,
        use_teacher_refinement=False,
        use_medium_second_pass=False,
        use_medium_v3_fallback=False,
        optimizer_attempts=optimizer_attempts,
    )
    solver = V4BackboneSolver(
        max_iterations=iterations,
        candidates_per_iteration=candidates,
        seed=seed + 7100,
        config=config,
    )
    started_at = perf_counter()
    result = solver.solve(instance)
    elapsed = perf_counter() - started_at
    generated = sum(int(stat.get("generated", 0)) for stat in result.generator_stats.values())
    duplicate_count = sum(int(stat.get("duplicate_count", 0)) for stat in result.generator_stats.values())
    improvement_count = sum(int(stat.get("improvements", 0)) for stat in result.generator_stats.values())
    top_k_hits = sum(int(stat.get("top_k_hits", 0)) for stat in result.generator_stats.values())
    return AgentAuditRunRow(
        benchmark_name=benchmark_name,
        seed=seed,
        bucket=classify_agent_bucket(instance),
        agent_role=role,
        active_generators=active_generators,
        objective=result.best_evaluation.objective,
        feasible=result.best_evaluation.feasible,
        reference_objective=reference_objective,
        gap_percent=gap_percent(result.best_evaluation.objective, reference_objective),
        evaluations=result.evaluated_count,
        wall_time_seconds=round(elapsed, 6),
        duplicate_ratio=round(duplicate_count / max(1, generated), 6),
        improvement_count=improvement_count,
        top_k_hit_rate=round(top_k_hits / max(1, generated), 6),
        best_solution_source=result.best_solution.source,
    )


def export_analysis(rows: list[AgentAuditRunRow], tag: str) -> None:
    results_dir = ROOT / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_path = results_dir / f"{tag}_runs.csv"
    save_dataclass_rows(run_path, rows, list(AgentAuditRunRow.__dataclass_fields__))

    by_role: dict[str, list[AgentAuditRunRow]] = {}
    by_bucket_role: dict[tuple[str, str], list[AgentAuditRunRow]] = {}
    best_by_case: dict[tuple[str, int], float] = {}
    for row in rows:
        by_role.setdefault(row.agent_role, []).append(row)
        by_bucket_role.setdefault((row.bucket, row.agent_role), []).append(row)
        key = (row.benchmark_name, row.seed)
        best_by_case[key] = min(best_by_case.get(key, row.objective), row.objective)

    summary_rows: list[AgentAuditSummaryRow] = []
    for role, items in sorted(by_role.items()):
        gaps = [item.gap_percent for item in items if item.gap_percent is not None]
        summary_rows.append(
            AgentAuditSummaryRow(
                agent_role=role,
                run_count=len(items),
                feasible_count=sum(1 for item in items if item.feasible),
                mean_gap_percent=round(mean(gaps), 6) if gaps else None,
                median_gap_percent=round(median(gaps), 6) if gaps else None,
                std_gap_percent=round(pstdev(gaps), 6) if len(gaps) > 1 else 0.0 if gaps else None,
                mean_wall_time_seconds=round(mean(item.wall_time_seconds for item in items), 6),
                mean_evaluations=round(mean(item.evaluations for item in items), 6),
                mean_duplicate_ratio=round(mean(item.duplicate_ratio for item in items), 6),
                mean_improvement_count=round(mean(item.improvement_count for item in items), 6),
                mean_top_k_hit_rate=round(mean(item.top_k_hit_rate for item in items), 6),
                win_count=sum(1 for item in items if abs(item.objective - best_by_case[(item.benchmark_name, item.seed)]) <= 1e-9),
            )
        )
    save_dataclass_rows(results_dir / f"{tag}_summary.csv", summary_rows, list(AgentAuditSummaryRow.__dataclass_fields__))

    profile = build_profile_from_rows([row.__dict__ for row in rows])
    bucket_rows: list[AgentAuditBucketRow] = []
    buckets = profile.get("buckets", {})
    for bucket, bucket_profile in sorted(buckets.items()):
        if bucket == "global":
            continue
        roles = bucket_profile.get("roles", {})
        for role, values in sorted(roles.items()):
            bucket_rows.append(
                AgentAuditBucketRow(
                    bucket=bucket,
                    agent_role=role,
                    run_count=int(values.get("run_count", 0)),
                    mean_gap_percent=values.get("mean_gap_percent"),
                    mean_wall_time_seconds=float(values.get("mean_wall_time_seconds", 0.0)),
                    win_rate=float(values.get("win_rate", 0.0)),
                    recommended_weight=float(values.get("recommended_weight", 0.0)),
                )
            )
    save_dataclass_rows(results_dir / f"{tag}_by_bucket.csv", bucket_rows, list(AgentAuditBucketRow.__dataclass_fields__))
    with (results_dir / "agent_profile.json").open("w", encoding="utf-8") as f:
        import json

        json.dump(profile, f, ensure_ascii=False, indent=2)
    with (results_dir / f"{tag}_profile.json").open("w", encoding="utf-8") as f:
        import json

        json.dump(profile, f, ensure_ascii=False, indent=2)

    print(f"saved audit runs to: {run_path}")
    print(f"saved agent profile to: {results_dir / 'agent_profile.json'}")


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    roles = parse_csv(args.roles)
    unknown_roles = [role for role in roles if role not in ROLE_GENERATORS]
    if unknown_roles:
        raise RuntimeError(f"Unknown roles: {unknown_roles}")

    selected = set(parse_csv(args.benchmarks))
    benchmark_files = [path for path in benchmark_instance_files() if not selected or path.stem in selected]
    if not benchmark_files:
        raise RuntimeError("No benchmark files matched the requested subset.")
    references = load_benchmark_reference()

    rows: list[AgentAuditRunRow] = []
    print(f"=== internal agent audit | benchmarks={len(benchmark_files)} | roles={roles} | seeds={seeds} ===")
    for benchmark_file in benchmark_files:
        instance = load_cvrplib_instance(benchmark_file)
        benchmark_name = benchmark_file.stem
        reference = references.get(benchmark_name)
        reference_objective = reference[0] if reference else None
        _ = Scenario(benchmark_name, len(instance.customers), instance.vehicle_count, instance.vehicle_capacity, args.iterations, args.candidates, seeds)
        for seed in seeds:
            print(f"=== {benchmark_name} | seed={seed} ===")
            for role in roles:
                row = run_role_agent(
                    benchmark_name=benchmark_name,
                    instance=instance,
                    seed=seed,
                    role=role,
                    reference_objective=reference_objective,
                    iterations=args.iterations,
                    candidates=args.candidates,
                    optimizer_attempts=args.optimizer_attempts,
                )
                rows.append(row)
                gap = "" if row.gap_percent is None else f" | gap={row.gap_percent:.3f}%"
                print(f"{role:<28} | obj={row.objective:8.2f}{gap} | eval={row.evaluations:4d} | wall={row.wall_time_seconds:7.3f}s")
    export_analysis(rows, args.tag)


if __name__ == "__main__":
    main()
