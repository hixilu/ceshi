from __future__ import annotations

import math
import random

from evaluator.cvrp_evaluator import distance, evaluate_solution
from solver.models import CVRPInstance, Solution


class LocalSearchOptimizer:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def improve(self, instance: CVRPInstance, solution: Solution, attempts: int = 80) -> Solution:
        best = solution.clone(source=f"optimized_{solution.source}")
        best_eval = evaluate_solution(instance, best)

        for _ in range(attempts):
            candidate = best.clone(source=best.source)
            changed = self._apply_operator(instance, candidate, improve_mode=True)
            if not changed:
                continue

            candidate_eval = evaluate_solution(instance, candidate)
            if candidate_eval.objective < best_eval.objective:
                best = candidate
                best_eval = candidate_eval

        return best

    def mutate(self, instance: CVRPInstance, solution: Solution) -> Solution:
        candidate = solution.clone(source=f"mutated_{solution.source}")
        self._apply_operator(instance, candidate, improve_mode=False)
        return candidate

    def destroy_repair(self, instance: CVRPInstance, solution: Solution, removals: int | None = None) -> Solution:
        candidate = solution.clone(source=f"destroy_repair_{solution.source}")
        self._worst_arc_removal_regret_reinsert(instance, candidate, removals=removals)
        return candidate

    def focused_destroy_repair(
        self,
        instance: CVRPInstance,
        solution: Solution,
        focus_route_indices: list[int] | tuple[int, ...],
        removals: int | None = None,
    ) -> Solution:
        candidate = solution.clone(source=f"focused_destroy_repair_{solution.source}")
        changed = self._focused_route_destroy_repair(
            instance,
            candidate,
            focus_route_indices=focus_route_indices,
            removals=removals,
        )
        if not changed:
            self._worst_arc_removal_regret_reinsert(instance, candidate, removals=removals)
        return candidate

    def related_destroy_repair(
        self,
        instance: CVRPInstance,
        solution: Solution,
        removals: int | None = None,
    ) -> Solution:
        candidate = solution.clone(source=f"related_destroy_repair_{solution.source}")
        changed = self._related_customer_destroy_repair(instance, candidate, removals=removals)
        if not changed:
            self._worst_arc_removal_regret_reinsert(instance, candidate, removals=removals)
        return candidate

    def route_inheritance_crossover(
        self,
        instance: CVRPInstance,
        primary: Solution,
        secondary: Solution,
    ) -> Solution:
        selected_routes: list[list[int]] = []
        used_customers: set[int] = set()

        for route in self._rank_routes_for_inheritance(instance, primary):
            route_set = set(route)
            if used_customers & route_set:
                continue
            selected_routes.append(route[:])
            used_customers.update(route_set)

        for route in self._rank_routes_for_inheritance(instance, secondary):
            route_set = set(route)
            if used_customers & route_set:
                continue
            if len(selected_routes) >= instance.vehicle_count:
                break
            selected_routes.append(route[:])
            used_customers.update(route_set)

        remaining = [customer_id for customer_id in instance.customer_ids if customer_id not in used_customers]
        candidate = Solution([route[:] for route in selected_routes], source=f"route_inheritance_{primary.source}_{secondary.source}")
        for customer_id in remaining:
            self._regret_insert_customer(instance, candidate, customer_id)
        self._normalize_routes(candidate)
        return candidate

    def segment_exchange(
        self,
        instance: CVRPInstance,
        solution: Solution,
        attempts: int = 16,
        max_segment_length: int = 3,
    ) -> Solution:
        best = solution.clone(source=f"segment_exchange_{solution.source}")
        best_eval = evaluate_solution(instance, best)

        for _ in range(max(1, attempts)):
            candidate = best.clone(source=best.source)
            changed = self._segment_exchange_once(instance, candidate, max_segment_length=max_segment_length)
            if not changed:
                continue
            candidate_eval = evaluate_solution(instance, candidate)
            if candidate_eval.objective < best_eval.objective:
                best = candidate
                best_eval = candidate_eval

        return best

    def _apply_operator(self, instance: CVRPInstance, solution: Solution, improve_mode: bool) -> bool:
        route_count = len([route for route in solution.routes if route])
        if improve_mode and route_count >= 4:
            operators = [
                "relocate_best_insert",
                "two_opt",
                "two_opt_star",
                "capacity_slack_rebalance",
                "worst_arc_removal_regret_reinsert",
                "swap",
            ]
        else:
            operators = [
                "swap",
                "relocate",
                "two_opt",
                "relocate_best_insert",
                "two_opt_star",
                "worst_arc_removal_regret_reinsert",
            ]

        operator = self.rng.choice(operators)
        if operator == "swap":
            return self._swap(solution)
        if operator == "relocate":
            return self._relocate(solution)
        if operator == "two_opt":
            return self._two_opt(solution)
        if operator == "relocate_best_insert":
            return self._relocate_best_insert(instance, solution)
        if operator == "two_opt_star":
            return self._two_opt_star(instance, solution)
        if operator == "capacity_slack_rebalance":
            return self._capacity_slack_rebalance(instance, solution)
        return self._worst_arc_removal_regret_reinsert(instance, solution)

    def _non_empty_route_indices(self, solution: Solution) -> list[int]:
        return [index for index, route in enumerate(solution.routes) if route]

    def _route_load(self, instance: CVRPInstance, route: list[int]) -> int:
        return sum(instance.get_customer(customer_id).demand for customer_id in route)

    def _customer_demand(self, instance: CVRPInstance, customer_id: int) -> int:
        return instance.get_customer(customer_id).demand

    def _normalize_routes(self, solution: Solution) -> None:
        solution.routes = [route for route in solution.routes if route]

    def _swap(self, solution: Solution) -> bool:
        route_indices = self._non_empty_route_indices(solution)
        if not route_indices:
            return False
        first_route_index = self.rng.choice(route_indices)
        second_route_index = self.rng.choice(route_indices)
        first_route = solution.routes[first_route_index]
        second_route = solution.routes[second_route_index]
        first_customer_index = self.rng.randrange(len(first_route))
        second_customer_index = self.rng.randrange(len(second_route))
        first_route[first_customer_index], second_route[second_customer_index] = (
            second_route[second_customer_index],
            first_route[first_customer_index],
        )
        return True

    def _relocate(self, solution: Solution) -> bool:
        route_indices = self._non_empty_route_indices(solution)
        if not route_indices:
            return False
        from_route_index = self.rng.choice(route_indices)
        from_route = solution.routes[from_route_index]
        customer_index = self.rng.randrange(len(from_route))
        customer_id = from_route.pop(customer_index)

        possible_targets = list(range(len(solution.routes)))
        if not possible_targets:
            solution.routes.append([customer_id])
            return True
        to_route_index = self.rng.choice(possible_targets)
        to_route = solution.routes[to_route_index]
        insert_index = self.rng.randrange(len(to_route) + 1)
        to_route.insert(insert_index, customer_id)
        self._normalize_routes(solution)
        return True

    def _two_opt(self, solution: Solution) -> bool:
        route_indices = [index for index, route in enumerate(solution.routes) if len(route) >= 4]
        if not route_indices:
            return False
        route = solution.routes[self.rng.choice(route_indices)]
        left = self.rng.randrange(0, len(route) - 2)
        right = self.rng.randrange(left + 2, len(route))
        route[left:right] = reversed(route[left:right])
        return True

    def _relocate_best_insert(self, instance: CVRPInstance, solution: Solution) -> bool:
        route_indices = self._non_empty_route_indices(solution)
        if not route_indices:
            return False

        from_route_index = self.rng.choice(route_indices)
        from_route = solution.routes[from_route_index]
        customer_index = self.rng.randrange(len(from_route))
        customer_id = from_route.pop(customer_index)
        customer_demand = self._customer_demand(instance, customer_id)

        best_target: tuple[bool, float, int, int] | None = None
        for to_route_index, to_route in enumerate(solution.routes):
            if to_route_index != from_route_index:
                current_load = self._route_load(instance, to_route)
                feasible = current_load + customer_demand <= instance.vehicle_capacity
            else:
                feasible = True
            for insert_index in range(len(to_route) + 1):
                delta = self._route_insertion_cost(instance, to_route, customer_id, insert_index)
                candidate = (not feasible, delta, to_route_index, insert_index)
                if best_target is None or candidate < best_target:
                    best_target = candidate

        if best_target is None:
            from_route.insert(customer_index, customer_id)
            return False

        _, _, to_route_index, insert_index = best_target
        solution.routes[to_route_index].insert(insert_index, customer_id)
        self._normalize_routes(solution)
        return True

    def _two_opt_star(self, instance: CVRPInstance, solution: Solution) -> bool:
        route_indices = [index for index, route in enumerate(solution.routes) if len(route) >= 2]
        if len(route_indices) < 2:
            return False

        sampled_pairs: list[tuple[int, int]] = []
        for _ in range(8):
            left_index, right_index = self.rng.sample(route_indices, 2)
            if left_index != right_index:
                sampled_pairs.append((left_index, right_index))

        best_move: tuple[bool, float, int, int, int, int] | None = None
        for left_index, right_index in sampled_pairs:
            left_route = solution.routes[left_index]
            right_route = solution.routes[right_index]
            for left_cut in range(1, len(left_route)):
                for right_cut in range(1, len(right_route)):
                    left_head = left_route[:left_cut]
                    left_tail = left_route[left_cut:]
                    right_head = right_route[:right_cut]
                    right_tail = right_route[right_cut:]
                    new_left = left_head + right_tail
                    new_right = right_head + left_tail
                    left_load = self._route_load(instance, new_left)
                    right_load = self._route_load(instance, new_right)
                    feasible = left_load <= instance.vehicle_capacity and right_load <= instance.vehicle_capacity
                    before = self._route_distance(instance, left_route) + self._route_distance(instance, right_route)
                    after = self._route_distance(instance, new_left) + self._route_distance(instance, new_right)
                    candidate = (not feasible, after - before, left_index, right_index, left_cut, right_cut)
                    if best_move is None or candidate < best_move:
                        best_move = candidate

        if best_move is None:
            return False

        _, _, left_index, right_index, left_cut, right_cut = best_move
        left_route = solution.routes[left_index]
        right_route = solution.routes[right_index]
        solution.routes[left_index] = left_route[:left_cut] + right_route[right_cut:]
        solution.routes[right_index] = right_route[:right_cut] + left_route[left_cut:]
        self._normalize_routes(solution)
        return True

    def _capacity_slack_rebalance(self, instance: CVRPInstance, solution: Solution) -> bool:
        route_indices = self._non_empty_route_indices(solution)
        if len(route_indices) < 2:
            return False

        route_loads = {
            route_index: self._route_load(instance, solution.routes[route_index])
            for route_index in route_indices
        }
        donors = sorted(route_indices, key=lambda index: route_loads[index], reverse=True)
        receivers = sorted(route_indices, key=lambda index: route_loads[index])

        for donor_index in donors:
            donor_route = solution.routes[donor_index]
            ranked_customers = sorted(
                range(len(donor_route)),
                key=lambda customer_index: self._customer_removal_score(instance, donor_route, customer_index),
                reverse=True,
            )
            for customer_index in ranked_customers[: min(4, len(ranked_customers))]:
                customer_id = donor_route[customer_index]
                customer_demand = self._customer_demand(instance, customer_id)
                for receiver_index in receivers:
                    if receiver_index == donor_index:
                        continue
                    receiver_route = solution.routes[receiver_index]
                    if route_loads[receiver_index] + customer_demand > instance.vehicle_capacity:
                        continue
                    donor_route.pop(customer_index)
                    _, insert_index = self._best_insertion(instance, receiver_route, customer_id)
                    receiver_route.insert(insert_index, customer_id)
                    self._normalize_routes(solution)
                    return True
        return False

    def _worst_arc_removal_regret_reinsert(
        self,
        instance: CVRPInstance,
        solution: Solution,
        removals: int | None = None,
    ) -> bool:
        route_positions: list[tuple[float, int, int]] = []
        for route_index, route in enumerate(solution.routes):
            for customer_index in range(len(route)):
                score = self._customer_removal_score(instance, route, customer_index)
                route_positions.append((score, route_index, customer_index))

        if not route_positions:
            return False

        if removals is None:
            customer_count = sum(len(route) for route in solution.routes)
            removals = 2 if customer_count <= 30 else 3 if customer_count <= 80 else 4

        route_positions.sort(reverse=True)
        removed_customers: list[int] = []
        removed_positions = sorted(route_positions[:removals], key=lambda item: (item[1], item[2]), reverse=True)
        for _, route_index, customer_index in removed_positions:
            route = solution.routes[route_index]
            if customer_index < len(route):
                removed_customers.append(route.pop(customer_index))

        self._normalize_routes(solution)
        if not removed_customers:
            return False

        for customer_id in removed_customers:
            self._regret_insert_customer(instance, solution, customer_id)
        self._normalize_routes(solution)
        return True

    def _focused_route_destroy_repair(
        self,
        instance: CVRPInstance,
        solution: Solution,
        focus_route_indices: list[int] | tuple[int, ...],
        removals: int | None = None,
    ) -> bool:
        valid_focus = [
            route_index
            for route_index in dict.fromkeys(int(index) for index in focus_route_indices)
            if 0 <= route_index < len(solution.routes) and solution.routes[route_index]
        ]
        if not valid_focus:
            return False

        route_positions: list[tuple[float, int, int]] = []
        for route_index in valid_focus:
            route = solution.routes[route_index]
            for customer_index in range(len(route)):
                score = self._customer_removal_score(instance, route, customer_index)
                route_positions.append((score, route_index, customer_index))

        if not route_positions:
            return False

        if removals is None:
            focused_customer_count = sum(len(solution.routes[route_index]) for route_index in valid_focus)
            removals = 2 if focused_customer_count <= 14 else 3 if focused_customer_count <= 28 else 4
        removals = max(1, min(removals, len(route_positions)))

        route_positions.sort(reverse=True)
        removed_customers: list[int] = []
        removed_positions = sorted(route_positions[:removals], key=lambda item: (item[1], item[2]), reverse=True)
        for _, route_index, customer_index in removed_positions:
            route = solution.routes[route_index]
            if customer_index < len(route):
                removed_customers.append(route.pop(customer_index))

        self._normalize_routes(solution)
        if not removed_customers:
            return False

        for customer_id in removed_customers:
            self._regret_insert_customer(instance, solution, customer_id)
        self._normalize_routes(solution)
        return True

    def _related_customer_destroy_repair(
        self,
        instance: CVRPInstance,
        solution: Solution,
        removals: int | None = None,
    ) -> bool:
        customers = [customer_id for route in solution.routes for customer_id in route]
        if not customers:
            return False

        if removals is None:
            customer_count = len(customers)
            removals = 2 if customer_count <= 30 else 3 if customer_count <= 80 else 4

        seed_customer = self.rng.choice(customers)
        related = sorted(
            customers,
            key=lambda customer_id: self._relatedness_score(instance, seed_customer, customer_id),
        )
        remove_set = set(related[: max(1, min(removals, len(related)))])
        removed_customers: list[int] = []

        for route in solution.routes:
            kept: list[int] = []
            for customer_id in route:
                if customer_id in remove_set:
                    removed_customers.append(customer_id)
                else:
                    kept.append(customer_id)
            route[:] = kept

        self._normalize_routes(solution)
        if not removed_customers:
            return False

        for customer_id in removed_customers:
            self._regret_insert_customer(instance, solution, customer_id)
        self._normalize_routes(solution)
        return True

    def _rank_routes_for_inheritance(self, instance: CVRPInstance, solution: Solution) -> list[list[int]]:
        ranked = sorted(
            (route[:] for route in solution.normalized_routes()),
            key=lambda route: (
                self._route_distance(instance, route) / max(1, len(route)),
                abs(self._route_load(instance, route) - instance.vehicle_capacity * 0.92),
                -len(route),
            ),
        )
        return ranked

    def _relatedness_score(self, instance: CVRPInstance, anchor_id: int, candidate_id: int) -> float:
        if anchor_id == candidate_id:
            return -1.0
        anchor = instance.get_customer(anchor_id)
        candidate = instance.get_customer(candidate_id)
        distance_score = distance(instance, anchor_id, candidate_id)
        demand_score = abs(anchor.demand - candidate.demand) * 0.35
        anchor_angle = math.atan2(anchor.y - instance.depot.y, anchor.x - instance.depot.x)
        candidate_angle = math.atan2(candidate.y - instance.depot.y, candidate.x - instance.depot.x)
        angle_gap = abs(anchor_angle - candidate_angle)
        angle_gap = min(angle_gap, abs((2 * math.pi) - angle_gap))
        return distance_score + demand_score + angle_gap * 6.0

    def _segment_exchange_once(
        self,
        instance: CVRPInstance,
        solution: Solution,
        max_segment_length: int,
    ) -> bool:
        route_indices = [index for index, route in enumerate(solution.routes) if len(route) >= 2]
        if len(route_indices) < 2:
            return False

        left_index, right_index = self.rng.sample(route_indices, 2)
        left_route = solution.routes[left_index]
        right_route = solution.routes[right_index]

        left_len = min(max_segment_length, len(left_route))
        right_len = min(max_segment_length, len(right_route))
        left_seg_len = self.rng.randint(1, left_len)
        right_seg_len = self.rng.randint(1, right_len)
        left_start = self.rng.randrange(0, len(left_route) - left_seg_len + 1)
        right_start = self.rng.randrange(0, len(right_route) - right_seg_len + 1)

        left_segment = left_route[left_start:left_start + left_seg_len]
        right_segment = right_route[right_start:right_start + right_seg_len]
        new_left = left_route[:left_start] + right_segment + left_route[left_start + left_seg_len:]
        new_right = right_route[:right_start] + left_segment + right_route[right_start + right_seg_len:]

        if self._route_load(instance, new_left) > instance.vehicle_capacity:
            return False
        if self._route_load(instance, new_right) > instance.vehicle_capacity:
            return False

        solution.routes[left_index] = new_left
        solution.routes[right_index] = new_right
        self._normalize_routes(solution)
        return True

    def _regret_insert_customer(self, instance: CVRPInstance, solution: Solution, customer_id: int) -> None:
        customer_demand = self._customer_demand(instance, customer_id)
        insertion_costs: list[tuple[bool, float, int, int]] = []

        for route_index, route in enumerate(solution.routes):
            feasible = self._route_load(instance, route) + customer_demand <= instance.vehicle_capacity
            cost, insert_index = self._best_insertion(instance, route, customer_id)
            insertion_costs.append((not feasible, cost, route_index, insert_index))

        if len(solution.routes) < instance.vehicle_count:
            singleton_cost = 2.0 * distance(instance, 0, customer_id)
            insertion_costs.append((False, singleton_cost, len(solution.routes), 0))

        insertion_costs.sort()
        if not insertion_costs:
            solution.routes.append([customer_id])
            return

        best = insertion_costs[0]
        second_cost = insertion_costs[1][1] if len(insertion_costs) > 1 else best[1]
        best_feasible = not best[0]
        regret = second_cost - best[1]

        if not best_feasible and len(solution.routes) < instance.vehicle_count:
            solution.routes.append([customer_id])
            return

        _, _, route_index, insert_index = best
        if route_index == len(solution.routes):
            solution.routes.append([customer_id])
            return
        if regret >= 0 or best_feasible:
            solution.routes[route_index].insert(insert_index, customer_id)
            return
        solution.routes[route_index].insert(insert_index, customer_id)

    def _best_insertion(self, instance: CVRPInstance, route: list[int], customer_id: int) -> tuple[float, int]:
        best_cost: float | None = None
        best_index = 0
        for insert_index in range(len(route) + 1):
            cost = self._route_insertion_cost(instance, route, customer_id, insert_index)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_index = insert_index
        return (best_cost if best_cost is not None else 0.0, best_index)

    def _customer_removal_score(self, instance: CVRPInstance, route: list[int], customer_index: int) -> float:
        customer_id = route[customer_index]
        prev_id = 0 if customer_index == 0 else route[customer_index - 1]
        next_id = 0 if customer_index == len(route) - 1 else route[customer_index + 1]
        return (
            distance(instance, prev_id, customer_id)
            + distance(instance, customer_id, next_id)
            - distance(instance, prev_id, next_id)
        )

    def _route_insertion_cost(
        self,
        instance: CVRPInstance,
        route: list[int],
        customer_id: int,
        insert_index: int,
    ) -> float:
        prev_id = 0 if insert_index == 0 else route[insert_index - 1]
        next_id = 0 if insert_index == len(route) else route[insert_index]
        return (
            distance(instance, prev_id, customer_id)
            + distance(instance, customer_id, next_id)
            - distance(instance, prev_id, next_id)
        )

    def _route_distance(self, instance: CVRPInstance, route: list[int]) -> float:
        if not route:
            return 0.0
        total = distance(instance, 0, route[0])
        for from_id, to_id in zip(route, route[1:]):
            total += distance(instance, from_id, to_id)
        total += distance(instance, route[-1], 0)
        return total
