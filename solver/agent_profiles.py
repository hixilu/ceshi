from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from solver.models import CVRPInstance


ROLE_GENERATORS: dict[str, tuple[str, ...]] = {
    "cluster_builder": ("angle_sweep", "feature_policy", "farthest_depot"),
    "savings_builder": ("clarke_wright_savings", "savings_local_search"),
    "insertion_builder": ("nearest_insertion", "regret_insertion"),
    "repair_agent": ("worst_arc_lns", "regret_insertion", "savings_local_search"),
    "exchange_agent": ("worst_arc_lns", "savings_local_search", "clarke_wright_savings"),
    "route_partition_builder": ("angle_sweep", "farthest_depot", "feature_policy", "nearest_depot"),
    "capacity_repair_agent": ("demand_desc", "regret_insertion", "worst_arc_lns"),
    "route_recombination_agent": ("clarke_wright_savings", "savings_local_search", "worst_arc_lns", "regret_insertion"),
}

CORE_AGENT_ROLES: tuple[str, ...] = (
    "cluster_builder",
    "savings_builder",
    "insertion_builder",
    "repair_agent",
    "exchange_agent",
)

ENHANCED_AGENT_ROLES: tuple[str, ...] = (
    "route_partition_builder",
    "capacity_repair_agent",
    "route_recombination_agent",
)

PROFILE_MAX_BEST_GAP = 12.0


@dataclass(frozen=True)
class AgentRoleProfile:
    role: str
    run_count: int
    mean_gap_percent: float | None
    mean_wall_time_seconds: float
    win_rate: float
    stability: float
    recommended_weight: float


@dataclass(frozen=True)
class AgentBucketProfile:
    bucket: str
    recommended_agents: tuple[str, ...]
    avoid_agents: tuple[str, ...]
    budget_bias: dict[str, float]
    roles: dict[str, AgentRoleProfile]


def classify_agent_bucket(instance: CVRPInstance) -> str:
    size = _size_tag(len(instance.customers))
    load = _load_tag(instance)
    structure = _structure_tag(instance)
    return f"{size}:{load}:{structure}"


def load_agent_profile(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    profile_path = Path(path)
    if not profile_path.exists():
        return {}
    with profile_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    return loaded if isinstance(loaded, dict) else {}


def select_bucket_profile(profile: dict[str, Any], bucket: str) -> dict[str, Any]:
    buckets = profile.get("buckets", {}) if isinstance(profile, dict) else {}
    if isinstance(buckets, dict):
        exact = buckets.get(bucket)
        if isinstance(exact, dict) and _profile_is_reliable(exact):
            return exact
        size_prefix = bucket.split(":", 1)[0] + ":"
        size_matches = [
            value
            for key, value in buckets.items()
            if str(key).startswith(size_prefix) and isinstance(value, dict) and _profile_is_reliable(value)
        ]
        if size_matches:
            return _merge_bucket_profiles(size_matches)
        global_profile = buckets.get("global")
        if isinstance(global_profile, dict) and _profile_is_reliable(global_profile):
            return global_profile
    return {}


def profile_prompt_text(profile: dict[str, Any], bucket: str, max_roles: int = 6) -> str:
    bucket_profile = select_bucket_profile(profile, bucket)
    if not bucket_profile:
        return "No agent audit profile is available for this bucket yet."

    roles = bucket_profile.get("roles", {})
    role_items = []
    if isinstance(roles, dict):
        for role, values in roles.items():
            if not isinstance(values, dict):
                continue
            role_items.append(
                {
                    "role": role,
                    "mean_gap_percent": values.get("mean_gap_percent"),
                    "mean_wall_time_seconds": values.get("mean_wall_time_seconds"),
                    "win_rate": values.get("win_rate"),
                    "stability": values.get("stability"),
                    "recommended_weight": values.get("recommended_weight"),
                }
            )
    role_items.sort(key=lambda item: (-(float(item.get("recommended_weight") or 0.0)), str(item["role"])))

    summary = {
        "bucket": bucket,
        "recommended_agents": bucket_profile.get("recommended_agents", []),
        "avoid_agents": bucket_profile.get("avoid_agents", []),
        "budget_bias": bucket_profile.get("budget_bias", {}),
        "roles": role_items[:max_roles],
    }
    return json.dumps(summary, ensure_ascii=False)


def role_generators(roles: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    names: list[str] = []
    for role in roles:
        for generator in ROLE_GENERATORS.get(str(role), ()):
            if generator not in names:
                names.append(generator)
    return tuple(names)


def role_budget_to_generator_bias(role_budget: dict[str, float]) -> dict[str, float]:
    generator_scores: dict[str, float] = {}
    for role, weight in role_budget.items():
        try:
            role_weight = max(0.0, float(weight))
        except (TypeError, ValueError):
            continue
        generators = ROLE_GENERATORS.get(str(role), ())
        if not generators:
            continue
        share = role_weight / len(generators)
        for generator in generators:
            generator_scores[generator] = generator_scores.get(generator, 0.0) + share
    total = sum(generator_scores.values())
    if total <= 0:
        return {}
    return {name: value / total for name, value in generator_scores.items()}


def recommended_roles_from_profile(bucket_profile: dict[str, Any]) -> tuple[str, ...]:
    raw = bucket_profile.get("recommended_agents", ())
    if isinstance(raw, (list, tuple)):
        roles = tuple(str(item) for item in raw if str(item) in ROLE_GENERATORS)
        if roles:
            return roles
    role_bias = budget_bias_from_profile(bucket_profile)
    return tuple(name for name, _ in sorted(role_bias.items(), key=lambda item: (-item[1], item[0]))[:3])


def avoid_roles_from_profile(bucket_profile: dict[str, Any]) -> tuple[str, ...]:
    raw = bucket_profile.get("avoid_agents", ())
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item) for item in raw if str(item) in ROLE_GENERATORS)


def budget_bias_from_profile(bucket_profile: dict[str, Any]) -> dict[str, float]:
    raw = bucket_profile.get("budget_bias", {})
    if not isinstance(raw, dict):
        return {}
    values: dict[str, float] = {}
    for role, value in raw.items():
        if str(role) not in ROLE_GENERATORS:
            continue
        try:
            values[str(role)] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    total = sum(values.values())
    if total <= 0:
        return {}
    return {role: value / total for role, value in values.items()}


def build_profile_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_bucket_role: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        bucket = str(row.get("bucket", "unknown"))
        role = str(row.get("agent_role", "unknown"))
        by_bucket_role.setdefault((bucket, role), []).append(row)
        by_bucket.setdefault(bucket, []).append(row)
        by_bucket_role.setdefault(("global", role), []).append(row)
        by_bucket.setdefault("global", []).append(row)

    buckets: dict[str, Any] = {}
    for bucket, bucket_rows in by_bucket.items():
        roles: dict[str, Any] = {}
        best_by_case = _best_role_by_case(bucket_rows)
        for (bucket_key, role), role_rows in by_bucket_role.items():
            if bucket_key != bucket:
                continue
            gaps = [_as_float(row.get("gap_percent")) for row in role_rows if _as_float(row.get("gap_percent")) is not None]
            times = [_as_float(row.get("wall_time_seconds")) or 0.0 for row in role_rows]
            wins = sum(1 for row in role_rows if best_by_case.get((str(row.get("benchmark_name")), int(row.get("seed", 0)))) == role)
            win_rate = wins / len(role_rows) if role_rows else 0.0
            mean_gap = mean(gaps) if gaps else None
            stability = _pstdev(gaps) if len(gaps) > 1 else 0.0
            mean_time = mean(times) if times else 0.0
            score = _role_score(mean_gap, mean_time, win_rate, stability)
            roles[role] = {
                "run_count": len(role_rows),
                "mean_gap_percent": round(mean_gap, 6) if mean_gap is not None else None,
                "mean_wall_time_seconds": round(mean_time, 6),
                "win_rate": round(win_rate, 6),
                "stability": round(stability, 6),
                "recommended_weight": score,
            }

        weighted_roles = sorted(roles.items(), key=lambda item: (-float(item[1]["recommended_weight"]), item[0]))
        best_gap = min(
            (float(values["mean_gap_percent"]) for _, values in weighted_roles if values.get("mean_gap_percent") is not None),
            default=None,
        )
        reliable = best_gap is not None and best_gap <= PROFILE_MAX_BEST_GAP
        recommended = [role for role, _ in weighted_roles[:3]] if reliable else []
        avoid = [role for role, _ in weighted_roles[-2:] if role not in recommended]
        total_score = sum(float(values["recommended_weight"]) for _, values in weighted_roles)
        budget_bias = {
            role: round(float(values["recommended_weight"]) / total_score, 6)
            for role, values in weighted_roles
            if total_score > 0 and reliable
        }
        buckets[bucket] = {
            "recommended_agents": recommended,
            "avoid_agents": avoid,
            "budget_bias": budget_bias,
            "profile_reliable": reliable,
            "best_role_gap_percent": round(best_gap, 6) if best_gap is not None else None,
            "roles": roles,
        }

    return {"version": 1, "role_generators": ROLE_GENERATORS, "buckets": buckets}


def _size_tag(customer_count: int) -> str:
    if customer_count <= 30:
        return "small"
    if customer_count <= 60:
        return "medium"
    return "large"


def _load_tag(instance: CVRPInstance) -> str:
    total_demand = sum(customer.demand for customer in instance.customers)
    total_capacity = instance.vehicle_count * instance.vehicle_capacity
    load_ratio = total_demand / total_capacity if total_capacity > 0 else 0.0
    if load_ratio >= 0.82:
        return "tight"
    if load_ratio >= 0.68:
        return "balanced"
    return "loose"


def _structure_tag(instance: CVRPInstance) -> str:
    if not instance.customers:
        return "mixed"
    depot = instance.depot
    distances = [math.hypot(customer.x - depot.x, customer.y - depot.y) for customer in instance.customers]
    angles = [math.atan2(customer.y - depot.y, customer.x - depot.x) for customer in instance.customers]
    dist_mean = mean(distances)
    dist_std = _pstdev(distances)
    dist_max = max(distances)
    far_ratio = sum(1 for value in distances if value >= dist_mean + dist_std) / len(distances)
    outer_ring_ratio = sum(1 for value in distances if value >= 0.8 * dist_max) / len(distances) if dist_max > 1e-9 else 0.0
    sin_mean = mean(math.sin(angle) for angle in angles)
    cos_mean = mean(math.cos(angle) for angle in angles)
    angular_dispersion = 1.0 - math.sqrt(sin_mean * sin_mean + cos_mean * cos_mean)
    if outer_ring_ratio >= 0.32 and angular_dispersion < 0.55:
        return "radial"
    if angular_dispersion >= 0.72 and far_ratio >= 0.24:
        return "dispersed"
    if outer_ring_ratio >= 0.24 or far_ratio >= 0.28:
        return "clustered"
    return "mixed"


def _merge_bucket_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    role_scores: dict[str, list[float]] = {}
    for profile in profiles:
        roles = profile.get("roles", {})
        if not isinstance(roles, dict):
            continue
        for role, values in roles.items():
            if not isinstance(values, dict):
                continue
            role_scores.setdefault(str(role), []).append(float(values.get("recommended_weight") or 0.0))
    averaged = {role: mean(scores) for role, scores in role_scores.items() if scores}
    total = sum(averaged.values())
    budget = {role: value / total for role, value in averaged.items()} if total > 0 else {}
    ordered = [role for role, _ in sorted(budget.items(), key=lambda item: (-item[1], item[0]))]
    return {
        "recommended_agents": ordered[:3],
        "avoid_agents": ordered[-2:] if len(ordered) > 3 else [],
        "budget_bias": budget,
        "profile_reliable": bool(ordered),
        "best_role_gap_percent": None,
        "roles": {
            role: {
                "recommended_weight": round(value, 6),
                "mean_gap_percent": None,
                "mean_wall_time_seconds": 0.0,
                "win_rate": 0.0,
                "stability": 0.0,
                "run_count": 0,
            }
            for role, value in averaged.items()
        },
    }


def _profile_is_reliable(profile: dict[str, Any]) -> bool:
    explicit = profile.get("profile_reliable")
    if isinstance(explicit, bool):
        return explicit
    best_gap = _as_float(profile.get("best_role_gap_percent"))
    if best_gap is not None:
        return best_gap <= PROFILE_MAX_BEST_GAP
    roles = profile.get("roles", {})
    if not isinstance(roles, dict):
        return False
    role_gaps = [
        _as_float(values.get("mean_gap_percent"))
        for values in roles.values()
        if isinstance(values, dict) and _as_float(values.get("mean_gap_percent")) is not None
    ]
    if not role_gaps:
        return False
    return min(role_gaps) <= PROFILE_MAX_BEST_GAP


def _best_role_by_case(rows: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    best: dict[tuple[str, int], tuple[float, str]] = {}
    for row in rows:
        key = (str(row.get("benchmark_name")), int(row.get("seed", 0)))
        objective = _as_float(row.get("objective"))
        role = str(row.get("agent_role"))
        if objective is None:
            continue
        if key not in best or objective < best[key][0] - 1e-9:
            best[key] = (objective, role)
    return {key: role for key, (_, role) in best.items()}


def _role_score(mean_gap: float | None, mean_time: float, win_rate: float, stability: float) -> float:
    gap_penalty = 1.0 / (1.0 + max(0.0, mean_gap if mean_gap is not None else 25.0))
    time_penalty = 1.0 / (1.0 + max(0.0, mean_time) / 90.0)
    stability_penalty = 1.0 / (1.0 + max(0.0, stability) / 5.0)
    return round(max(0.01, 0.52 * gap_penalty + 0.28 * win_rate + 0.12 * time_penalty + 0.08 * stability_penalty), 6)


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pstdev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))
