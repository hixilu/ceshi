from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from evaluator.cvrp_evaluator import evaluate_solution
from solver.models import CVRPInstance, EvaluationResult, Solution


@dataclass(frozen=True)
class ExternalBaselineResult:
    method: str
    available: bool
    status: str
    solution: Solution | None
    evaluation: EvaluationResult | None
    wall_time_seconds: float
    note: str


def lkh3_cvrp_baseline(
    instance: CVRPInstance,
    instance_path: str | Path | None = None,
    time_limit_seconds: int = 10,
    seed: int = 0,
    runs: int = 1,
    executable_path: str | Path | None = None,
) -> ExternalBaselineResult:
    """Run the official LKH-3 executable on a VRPLIB CVRP instance."""
    started_at = perf_counter()
    method = "LKH-3"
    if instance_path is None:
        return ExternalBaselineResult(
            method=method,
            available=False,
            status="missing_instance_path",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="LKH-3 wrapper currently requires the original VRPLIB benchmark path.",
        )

    exe_path = _resolve_lkh_executable(executable_path)
    if exe_path is None or not exe_path.exists():
        return ExternalBaselineResult(
            method=method,
            available=False,
            status="unavailable",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="LKH-3 executable not found. Set CVRP_LKH_EXECUTABLE or place LKH-3.exe under third_party/lkh.",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="cvrp_lkh_") as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            tour_path = temp_dir / "solution.tour"
            parameter_path = temp_dir / "run.par"
            parameter_path.write_text(
                "\n".join(
                    [
                        f"PROBLEM_FILE = {Path(instance_path).resolve()}",
                        f"RUNS = {max(1, int(runs))}",
                        f"TIME_LIMIT = {max(1, int(time_limit_seconds))}",
                        f"SEED = {max(1, int(seed))}",
                        f"TOUR_FILE = {tour_path.resolve()}",
                        "TRACE_LEVEL = 1",
                    ]
                )
                + "\n",
                encoding="ascii",
            )
            completed = subprocess.run(
                [str(exe_path.resolve()), str(parameter_path.resolve())],
                capture_output=True,
                text=True,
                timeout=max(30, int(time_limit_seconds) * max(1, int(runs)) + 20),
                check=False,
            )
            if not tour_path.exists():
                note = (completed.stderr or completed.stdout or "").strip()
                if len(note) > 400:
                    note = note[:400]
                return ExternalBaselineResult(
                    method=method,
                    available=True,
                    status="no_solution",
                    solution=None,
                    evaluation=None,
                    wall_time_seconds=perf_counter() - started_at,
                    note=note or f"LKH-3 exited with code {completed.returncode} and produced no tour file.",
                )
            solution = _parse_lkh_cvrp_tour(tour_path, instance)
    except subprocess.TimeoutExpired:
        return ExternalBaselineResult(
            method=method,
            available=True,
            status="timeout",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="LKH-3 hit the wrapper timeout before producing a tour file.",
        )
    except Exception as exc:
        return ExternalBaselineResult(
            method=method,
            available=True,
            status="solver_error",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note=f"{type(exc).__name__}: {exc}",
        )

    evaluation = evaluate_solution(instance, solution)
    status = "ok" if evaluation.feasible else "infeasible_solution"
    return ExternalBaselineResult(
        method=method,
        available=True,
        status=status,
        solution=solution,
        evaluation=evaluation,
        wall_time_seconds=perf_counter() - started_at,
        note="",
    )


def ortools_cvrp_baseline(instance: CVRPInstance, time_limit_seconds: int = 10) -> ExternalBaselineResult:
    """Run OR-Tools Routing Solver when it is installed.

    The project does not require OR-Tools at import time. This optional wrapper lets
    benchmark experiments include a standard external baseline without making local
    development depend on the package.
    """
    started_at = perf_counter()
    method = "OR-Tools GLS"
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except Exception as exc:
        return ExternalBaselineResult(
            method=method,
            available=False,
            status="unavailable",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note=f"{type(exc).__name__}: {exc}",
        )

    nodes = [instance.depot, *instance.customers]
    manager = pywrapcp.RoutingIndexManager(len(nodes), instance.vehicle_count, 0)
    routing = pywrapcp.RoutingModel(manager)

    scale = 1000 if instance.edge_weight_type.upper() != "EUC_2D" else 1

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(round(instance.distance_matrix[from_node][to_node] * scale))

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        return nodes[node].demand

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        [instance.vehicle_capacity] * instance.vehicle_count,
        True,
        "Capacity",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.FromSeconds(max(1, int(time_limit_seconds)))

    assignment = routing.SolveWithParameters(search_parameters)
    if assignment is None:
        return ExternalBaselineResult(
            method=method,
            available=True,
            status="no_solution",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="OR-Tools returned no assignment.",
        )

    routes: list[list[int]] = []
    for vehicle_id in range(instance.vehicle_count):
        index = routing.Start(vehicle_id)
        route: list[int] = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node != 0:
                route.append(nodes[node].id)
            index = assignment.Value(routing.NextVar(index))
        if route:
            routes.append(route)

    solution = Solution(routes, source="ortools_guided_local_search")
    evaluation = evaluate_solution(instance, solution)
    status = "ok" if evaluation.feasible else "infeasible_solution"
    return ExternalBaselineResult(
        method=method,
        available=True,
        status=status,
        solution=solution,
        evaluation=evaluation,
        wall_time_seconds=perf_counter() - started_at,
        note="",
    )


def _resolve_lkh_executable(executable_path: str | Path | None) -> Path | None:
    if executable_path is not None:
        return Path(executable_path)

    raw_env = os.environ.get("CVRP_LKH_EXECUTABLE", "").strip()
    if raw_env:
        return Path(raw_env)

    return Path(__file__).resolve().parents[1] / "third_party" / "lkh" / "LKH-3.exe"


def _parse_lkh_cvrp_tour(tour_path: Path, instance: CVRPInstance) -> Solution:
    sequence: list[int] = []
    in_tour_section = False
    for raw_line in tour_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper() == "TOUR_SECTION":
            in_tour_section = True
            continue
        if not in_tour_section:
            continue
        if line.upper() == "EOF":
            break
        value = int(line)
        if value == -1:
            break
        sequence.append(value)

    if not sequence:
        raise ValueError(f"LKH-3 produced an empty TOUR_SECTION: {tour_path}")

    problem_dimension = len(instance.customers) + 1
    depot_markers = {1}
    depot_markers.update(range(problem_dimension + 1, problem_dimension + instance.vehicle_count))

    try:
        start_index = next(index for index, value in enumerate(sequence) if value in depot_markers)
        rotated = sequence[start_index:] + sequence[:start_index]
    except StopIteration:
        rotated = sequence

    routes: list[list[int]] = []
    current_route: list[int] = []
    scan_order = rotated[1:] + [rotated[0]] if rotated else []
    for value in scan_order:
        if value in depot_markers:
            if current_route:
                routes.append([node - 1 for node in current_route])
                current_route = []
            continue
        if 2 <= value <= problem_dimension:
            current_route.append(value)
            continue
        raise ValueError(f"Unexpected node id {value} in LKH tour: {tour_path}")

    if current_route:
        routes.append([node - 1 for node in current_route])

    return Solution(routes, source="lkh3_official")


def pyvrp_hgs_baseline(
    instance: CVRPInstance,
    instance_path: str | Path | None = None,
    time_limit_seconds: int = 10,
    seed: int = 0,
) -> ExternalBaselineResult:
    """Run PyVRP's HGS-based solver on a VRPLIB instance when available."""
    started_at = perf_counter()
    method = "PyVRP HGS"
    if instance_path is None:
        return ExternalBaselineResult(
            method=method,
            available=False,
            status="missing_instance_path",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="PyVRP wrapper currently requires the original VRPLIB benchmark path.",
        )

    try:
        from pyvrp import read, solve
        from pyvrp.stop import MaxRuntime
    except Exception as exc:
        return ExternalBaselineResult(
            method=method,
            available=False,
            status="unavailable",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note=f"{type(exc).__name__}: {exc}",
        )

    round_func = "round" if instance.edge_weight_type.upper() == "EUC_2D" else "none"

    try:
        data = read(Path(instance_path), round_func=round_func)
        if data.num_vehicle_types > 0:
            vehicle_types = [
                data.vehicle_type(idx).replace(
                    num_available=instance.vehicle_count if idx == 0 else data.vehicle_type(idx).num_available
                )
                for idx in range(data.num_vehicle_types)
            ]
            data = data.replace(vehicle_types=vehicle_types)
        result = solve(
            data,
            stop=MaxRuntime(max(0.1, float(time_limit_seconds))),
            seed=max(0, int(seed)),
            collect_stats=False,
            display=False,
        )
    except Exception as exc:
        return ExternalBaselineResult(
            method=method,
            available=True,
            status="solver_error",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note=f"{type(exc).__name__}: {exc}",
        )

    if not result.is_feasible():
        return ExternalBaselineResult(
            method=method,
            available=True,
            status="infeasible_solution",
            solution=None,
            evaluation=None,
            wall_time_seconds=perf_counter() - started_at,
            note="PyVRP returned an infeasible solution.",
        )

    routes = [list(route.visits()) for route in result.best.routes()]
    solution = Solution(routes, source="pyvrp_hgs")
    evaluation = evaluate_solution(instance, solution)
    status = "ok" if evaluation.feasible else "infeasible_solution"
    return ExternalBaselineResult(
        method=method,
        available=True,
        status=status,
        solution=solution,
        evaluation=evaluation,
        wall_time_seconds=perf_counter() - started_at,
        note="",
    )
