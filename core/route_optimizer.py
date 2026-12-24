from __future__ import annotations

import heapq
from typing import Iterable, Mapping, Sequence

import numpy as np


class RouteOptimizer:
    """Dijkstra route planning for verified synthetic road graphs."""

    def __init__(self, road_graph: Mapping[object, Iterable[object]] | None = None) -> None:
        self.graph: dict[object, list[tuple[object, float]]] = {}
        self.blocked_edges: set[tuple[object, object]] = set()
        if road_graph is not None:
            self.set_road_graph(road_graph)

    def set_road_graph(
        self,
        road_graph: Mapping[object, Iterable[object]],
    ) -> None:
        for node, edges in road_graph.items():
            normalized = []
            for edge in edges:
                if isinstance(edge, Mapping):
                    neighbor = edge["node"]
                    cost = edge.get("cost", 1.0)
                else:
                    if not isinstance(edge, (tuple, list)) or len(edge) != 2:
                        raise ValueError("road edges must be mappings or (node, cost)")
                    neighbor, cost = edge
                if not np.isfinite(cost) or cost < 0:
                    raise ValueError("road edge cost must be finite and non-negative")
                normalized.append((neighbor, float(cost)))
            self.graph[node] = normalized

    def block_edge(self, node_a: object, node_b: object) -> None:
        self.blocked_edges.add((node_a, node_b))
        self.blocked_edges.add((node_b, node_a))

    def unblock_edge(self, node_a: object, node_b: object) -> None:
        self.blocked_edges.discard((node_a, node_b))
        self.blocked_edges.discard((node_b, node_a))

    def shortest_route(
        self,
        start: object,
        destination: object,
    ) -> dict[str, object]:
        if start not in self.graph or destination not in self.graph:
            return {
                "route": [],
                "cost": None,
                "status": "unverified_or_unavailable",
                "verified": False,
            }
        queue: list[tuple[float, object]] = [(0.0, start)]
        distances: dict[object, float] = {start: 0.0}
        previous: dict[object, object] = {}
        while queue:
            cost, node = heapq.heappop(queue)
            if cost != distances.get(node):
                continue
            if node == destination:
                break
            for neighbor, edge_cost in self.graph.get(node, []):
                if (node, neighbor) in self.blocked_edges:
                    continue
                next_cost = cost + edge_cost
                if next_cost < distances.get(neighbor, float("inf")):
                    distances[neighbor] = next_cost
                    previous[neighbor] = node
                    heapq.heappush(queue, (next_cost, neighbor))
        if destination not in distances:
            return {
                "route": [],
                "cost": None,
                "status": "blocked",
                "verified": False,
            }
        route = [destination]
        while route[-1] != start:
            route.append(previous[route[-1]])
        route.reverse()
        return {
            "route": route,
            "cost": float(distances[destination]),
            "status": "verified",
            "verified": True,
        }
