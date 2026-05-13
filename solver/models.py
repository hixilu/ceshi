from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class Customer:
    id: int
    x: float
    y: float
    demand: int


@dataclass(frozen=True)
class CVRPInstance:
    depot: Customer
    customers: List[Customer]
    vehicle_count: int
    vehicle_capacity: int
    edge_weight_type: str = "FLOAT_2D"
    distance_matrix: Tuple[Tuple[float, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        nodes = [self.depot, *self.customers]
        matrix: list[tuple[float, ...]] = []
        use_euc_2d = self.edge_weight_type.upper() == "EUC_2D"
        for left in nodes:
            row: list[float] = []
            for right in nodes:
                dist = math.hypot(left.x - right.x, left.y - right.y)
                if use_euc_2d:
                    dist = float(int(dist + 0.5))
                row.append(dist)
            matrix.append(tuple(row))
        object.__setattr__(self, "distance_matrix", tuple(matrix))

    @property
    def customer_ids(self) -> List[int]:
        return [customer.id for customer in self.customers]

    def get_customer(self, customer_id: int) -> Customer:
        if customer_id == self.depot.id:
            return self.depot
        for customer in self.customers:
            if customer.id == customer_id:
                return customer
        raise ValueError(f"Unknown customer id: {customer_id}")

    def get_distance(self, from_id: int, to_id: int) -> float:
        return self.distance_matrix[from_id][to_id]


@dataclass
class Solution:
    routes: List[List[int]]
    source: str = "unknown"

    def clone(self, source: str | None = None) -> "Solution":
        return Solution([route[:] for route in self.routes], source or self.source)

    def normalized_routes(self) -> List[List[int]]:
        return [route[:] for route in self.routes if route]


@dataclass(frozen=True)
class EvaluationResult:
    objective: float
    total_distance: float
    penalty: float
    feasible: bool
    capacity_violations: int
    missing_customers: int
    duplicate_customers: int
    vehicle_count_used: int
    route_loads: Tuple[int, ...]
