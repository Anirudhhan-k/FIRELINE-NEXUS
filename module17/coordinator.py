"""Parallel & asynchronous Multi-Agent Coordinator with contradiction detection & consensus."""

from __future__ import annotations

import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from emergency_response import EmergencyResponseManager

from .agents import (
    BaseDisasterAgent,
    EmergencyResponseAgent,
    EvacuationIntelligenceAgent,
    FireIntelligenceAgent,
    GISInfrastructureAgent,
    PredictiveRiskAgent,
    ResourceOptimizationAgent,
    SatelliteObservationAgent,
    WeatherIntelligenceAgent,
)
from .models import (
    AgentOutput,
    AgentStatus,
    ContradictionRecord,
    SharedIntelligenceState,
    utc_now_iso,
)


class MultiAgentCoordinator:
    """Orchestrates specialized disaster intelligence agents in parallel DAG waves."""

    def __init__(self, agents: list[BaseDisasterAgent] | None = None) -> None:
        self.agents: list[BaseDisasterAgent] = agents or [
            FireIntelligenceAgent(),
            WeatherIntelligenceAgent(),
            GISInfrastructureAgent(),
            SatelliteObservationAgent(),
            PredictiveRiskAgent(),
            EmergencyResponseAgent(),
            ResourceOptimizationAgent(),
            EvacuationIntelligenceAgent(),
        ]

    def _compute_waves(self) -> list[list[BaseDisasterAgent]]:
        remaining = {a.agent_id: a for a in self.agents}
        completed: set[str] = set()
        waves: list[list[BaseDisasterAgent]] = []

        while remaining:
            ready = [
                ag for ag in remaining.values() if all(dep in completed for dep in ag.dependencies)
            ]
            if not ready:
                # Cycle or missing dependency: place remaining in final wave safely
                ready = list(remaining.values())
            waves.append(ready)
            for ag in ready:
                completed.add(ag.agent_id)
                remaining.pop(ag.agent_id, None)
        return waves

    def _detect_contradictions(self, outputs: dict[str, AgentOutput]) -> list[ContradictionRecord]:
        contradictions: list[ContradictionRecord] = []
        fire = outputs.get("fire_agent")
        sat = outputs.get("satellite_agent")
        weather = outputs.get("weather_agent")
        risk = outputs.get("risk_agent")
        evac = outputs.get("evacuation_agent")
        resp = outputs.get("response_agent")

        if fire and sat and fire.status == AgentStatus.SUCCESS:
            fire_p = float(fire.findings.get("max_reconstructed_prob", 0.0))
            sat_cnt = int(sat.findings.get("observation_count", 0))
            if fire_p >= 0.5 and sat_cnt == 0:
                contradictions.append(
                    ContradictionRecord(
                        contradiction_id="CTR-001",
                        agents_involved=["fire_agent", "satellite_agent"],
                        topic="Active fire vs. empty satellite cache",
                        severity="medium",
                        description=(
                            f"Fire reconstruction indicates active probability {fire_p:.2f}, while "
                            "satellite cache holds 0 observations."
                        ),
                        resolution=(
                            "Retain BLACKOUT reconstruction as synthetic/local evidence; do not treat "
                            "empty satellite cache as proof of zero fire."
                        ),
                    )
                )

        if weather and risk and weather.status == AgentStatus.SUCCESS and risk.status == AgentStatus.SUCCESS:
            w_danger = weather.findings.get("weather_danger_level")
            mean_r = float(risk.findings.get("mean_risk_score", 0.0))
            if w_danger == "HIGH" and mean_r < 0.35:
                contradictions.append(
                    ContradictionRecord(
                        contradiction_id="CTR-002",
                        agents_involved=["weather_agent", "risk_agent"],
                        topic="High weather danger vs. low grid-mean susceptibility",
                        severity="low",
                        description=(
                            f"Weather danger is HIGH while spatial mean risk is {mean_r:.3f}."
                        ),
                        resolution="Focus monitoring on localized high-risk hotspots rather than grid mean.",
                    )
                )

        if evac and resp and evac.status == AgentStatus.SUCCESS and resp.status == AgentStatus.SUCCESS:
            blocked = int(evac.findings.get("blocked_or_unsafe_count", 0))
            if blocked > 0:
                contradictions.append(
                    ContradictionRecord(
                        contradiction_id="CTR-003",
                        agents_involved=["evacuation_agent", "response_agent"],
                        topic="Blocked evacuation corridor alert",
                        severity="high",
                        description=f"{blocked} evacuation corridor(s) flagged BLOCKED_OR_UNSAFE.",
                        resolution="Require human commander review before routing civilian or response traffic.",
                    )
                )
        return contradictions

    def run(self, context: dict[str, Any] | None = None) -> SharedIntelligenceState:
        t0 = time.perf_counter()
        ctx = dict(context or {})
        ctx.setdefault("emergency_manager", EmergencyResponseManager())

        state = SharedIntelligenceState(
            run_id=f"M17-{uuid.uuid4().hex[:8]}",
            scenario_id=str(ctx.get("scenario_id", "CAL01")),
            checkpoint_step=int(ctx.get("checkpoint_step", 6)),
            requires_human_approval=True,
            real_dispatch_authorized=False,
        )

        waves = self._compute_waves()
        for wave_idx, wave_agents in enumerate(waves, start=1):
            with ThreadPoolExecutor(max_workers=len(wave_agents)) as pool:
                futures = {
                    pool.submit(ag.run_with_recovery, ctx, state.agent_outputs, wave=wave_idx): ag
                    for ag in wave_agents
                }
                for fut, ag in futures.items():
                    out = fut.result()
                    state.agent_outputs[ag.agent_id] = out
                    for dep in ag.dependencies:
                        state.communications.append(
                            {
                                "from": dep,
                                "to": ag.agent_id,
                                "wave": wave_idx,
                                "status": out.status.value,
                                "timestamp": out.finished_at_utc,
                            }
                        )
                    state.audit_trail.append(
                        {
                            "timestamp": out.finished_at_utc,
                            "agent_id": ag.agent_id,
                            "wave": wave_idx,
                            "status": out.status.value,
                            "confidence": out.confidence,
                            "provenance": out.provenance,
                            "duration_ms": out.duration_ms,
                        }
                    )

        state.contradictions = self._detect_contradictions(state.agent_outputs)

        # Consensus synthesis
        valid_outs = [o for o in state.agent_outputs.values() if o.status in {AgentStatus.SUCCESS, AgentStatus.DEGRADED}]
        mean_conf = round(sum(o.confidence for o in valid_outs) / max(1, len(valid_outs)), 3)
        mean_unc = round(sum(o.uncertainty for o in valid_outs) / max(1, len(valid_outs)), 3)
        failed_agents = [o.agent_id for o in state.agent_outputs.values() if o.status in {AgentStatus.FAILED, AgentStatus.TIMED_OUT}]

        state.consensus = {
            "overall_confidence": mean_conf,
            "propagated_uncertainty": mean_unc,
            "agents_succeeded": len([o for o in state.agent_outputs.values() if o.status == AgentStatus.SUCCESS]),
            "agents_degraded": len([o for o in state.agent_outputs.values() if o.status == AgentStatus.DEGRADED]),
            "agents_failed": len(failed_agents),
            "failed_agent_ids": failed_agents,
            "contradiction_count": len(state.contradictions),
            "requires_human_approval": True,
            "real_dispatch_authorized": False,
            "summary": (
                f"Synthesized {len(valid_outs)}/{len(state.agent_outputs)} agents "
                f"(mean confidence {mean_conf:.2f}, uncertainty {mean_unc:.2f}, "
                f"{len(state.contradictions)} contradiction(s)). Human approval required for all actions."
            ),
            "synthesized_at_utc": utc_now_iso(),
        }
        state.total_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return state

    async def run_async(self, context: dict[str, Any] | None = None) -> SharedIntelligenceState:
        return await asyncio.to_thread(self.run, context)
