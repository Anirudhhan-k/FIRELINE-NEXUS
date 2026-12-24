"""External adapter for the frozen Member 4 coordination package.

Only the public interfaces documented in ``INTEGRATION_GUIDE.md`` and the
simulator's public commander methods are used here.  Member 4 source files are
not imported as a package because their documented standalone layout uses
top-level imports; the adapter supplies that import boundary explicitly.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .contracts import ResponseCoordination


class CoordinationAdapter:
    """Load and invoke Member 4 without changing its internal architecture."""

    def __init__(self, member4_dir: str | Path | None = None) -> None:
        root = Path(member4_dir) if member4_dir else Path(__file__).parents[1] / "THE_FIRELINE_MEMBER4"
        self.member4_dir = root.resolve()
        if not self.member4_dir.is_dir():
            raise FileNotFoundError(f"Member 4 directory not found: {self.member4_dir}")
        if str(self.member4_dir) not in sys.path:
            sys.path.insert(0, str(self.member4_dir))

        from agents import create_agents  # type: ignore[import-not-found]
        from models import fires_from_records  # type: ignore[import-not-found]
        from simulation_engine import WildfireCoordinationSimulator  # type: ignore[import-not-found]

        self._create_agents = create_agents
        self._fires_from_records = fires_from_records
        self._simulator_type = WildfireCoordinationSimulator

    def create_simulator(
        self,
        incidents: Sequence[Mapping[str, Any]],
        *,
        strategy: str = "optimized",
        seed: int = 42,
        auto_deploy: bool = False,
    ) -> Any:
        """Create Member 4's simulator from normalized incident dictionaries."""
        fires = self._fires_from_records(list(incidents), is_simulated=False)
        return self._simulator_type(
            fires=fires,
            agents=self._create_agents(),
            strategy=strategy,
            seed=seed,
            auto_deploy=auto_deploy,
        )

    def dispatch(self, simulator: Any, *, strategy: Optional[str] = None) -> ResponseCoordination:
        """Generate deployment recommendations without applying them."""
        chosen = strategy or str(simulator.strategy)
        decisions = simulator.dispatch_unserved_fires(strategy=chosen, apply_immediately=False)
        from optimizer import get_deployment_results  # type: ignore[import-not-found]

        results = get_deployment_results(decisions)
        snapshot = simulator.get_snapshot()
        metrics = snapshot.get("metrics", {})
        fires = snapshot.get("fires", [])
        agents = snapshot.get("agents", [])
        warnings = sorted(
            {
                warning
                for fire in fires
                for warning in (
                    ["missing_fields"] if fire.get("missing_fields") else []
                )
            }
        )
        return ResponseCoordination(
            scenario_id=str(getattr(simulator, "scenario_name", "member4")),
            incident_records=fires,
            available_agents=[a for a in agents if a.get("availability") == "available"],
            assignments_by_fire=results["assignments_by_fire"],
            all_assignments_by_fire=results["all_assignments_by_fire"],
            resource_availability={
                "water_l": metrics.get("total_water_remaining_l"),
                "fuel_l": metrics.get("total_fuel_remaining_l"),
                "battery_pct": metrics.get("total_battery_remaining_pct"),
                "alerts_count": metrics.get("alerts_count", 0),
            },
            deployment_routes=[
                {
                    "fire_id": fire_id,
                    "assignments": assignments,
                }
                for fire_id, assignments in results["all_assignments_by_fire"].items()
            ],
            mission_feasibility=[
                decision
                for decision in results["decisions"]
                if decision.get("selected_agent_id") is None
                or decision.get("score_breakdown") is not None
            ],
            response_priorities=[
                {
                    "fire_id": fire.get("fire_id"),
                    "risk_score": fire.get("risk_score"),
                    "severity": fire.get("severity"),
                }
                for fire in fires
            ],
            commander_decisions=snapshot.get("pending_decisions", []),
            data_warnings=warnings,
        )

    @staticmethod
    def approve(simulator: Any, decision_id: str, operator_note: str = "") -> tuple[bool, str]:
        return simulator.approve_decision(decision_id, operator_note=operator_note)

    @staticmethod
    def reject(simulator: Any, decision_id: str, reason: str) -> tuple[bool, str]:
        return simulator.reject_decision(decision_id, reason=reason)

    @staticmethod
    def snapshot(simulator: Any) -> dict[str, Any]:
        return simulator.get_snapshot()
