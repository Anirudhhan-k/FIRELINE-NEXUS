from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi.testclient import TestClient

from api.app import app
from emergency_response import EmergencyResponseManager
from module17 import (
    AgentOutput,
    AgentStatus,
    BaseDisasterAgent,
    MultiAgentCoordinator,
)


class _FlakyAgent(BaseDisasterAgent):
    agent_id = "flaky_agent"
    agent_name = "Flaky Test Agent"
    role = "Fails once then recovers"
    dependencies = []

    def __init__(self) -> None:
        super().__init__(timeout_s=2.0, max_retries=1)
        self.calls = 0

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Transient sensor glitch")
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=[],
            status=AgentStatus.SUCCESS,
            confidence=0.9,
            uncertainty=0.1,
            provenance="SIMULATED",
            findings={"recovered": True},
        )


class _TimeoutAgent(BaseDisasterAgent):
    agent_id = "timeout_agent"
    agent_name = "Timeout Test Agent"
    role = "Simulates timeout isolation"
    dependencies = []

    def __init__(self) -> None:
        super().__init__(timeout_s=0.1, max_retries=0)

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        time.sleep(0.35)
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=[],
            status=AgentStatus.SUCCESS,
            confidence=1.0,
            uncertainty=0.0,
            provenance="SIMULATED",
            findings={},
        )


def test_full_multi_agent_dag_and_safety() -> None:
    coord = MultiAgentCoordinator()
    state = coord.run(
        {
            "scenario_id": "CAL01",
            "checkpoint_step": 6,
            "emergency_manager": EmergencyResponseManager(),
        }
    )
    assert len(state.agent_outputs) == 8
    assert state.requires_human_approval is True
    assert state.real_dispatch_authorized is False
    assert state.consensus["requires_human_approval"] is True
    assert state.consensus["real_dispatch_authorized"] is False
    assert len(state.communications) >= 6
    assert len(state.audit_trail) == 8
    # Verify wave ordering: wave 1 agents have no dependencies
    for out in state.agent_outputs.values():
        if not out.dependencies:
            assert out.wave == 1
        else:
            assert out.wave >= 2


def test_async_execution() -> None:
    coord = MultiAgentCoordinator()
    state = asyncio.run(
        coord.run_async(
            {
                "scenario_id": "BLIND01",
                "checkpoint_step": 6,
                "emergency_manager": EmergencyResponseManager(),
            }
        )
    )
    assert state.scenario_id == "BLIND01"
    assert len(state.agent_outputs) == 8


def test_retry_and_timeout_isolation() -> None:
    coord = MultiAgentCoordinator(agents=[_FlakyAgent(), _TimeoutAgent()])
    state = coord.run({})
    assert state.agent_outputs["flaky_agent"].status == AgentStatus.SUCCESS
    assert state.agent_outputs["flaky_agent"].attempts == 2
    assert state.agent_outputs["timeout_agent"].status == AgentStatus.TIMED_OUT
    assert state.consensus["agents_failed"] == 1


def test_module17_api_endpoints() -> None:
    client = TestClient(app)
    r_stat = client.get("/api/v17/status")
    assert r_stat.status_code == 200
    assert len(r_stat.json()["agents"]) == 8

    r_run = client.post("/api/v17/run?scenario_id=CAL01&checkpoint_step=6")
    assert r_run.status_code == 200
    body = r_run.json()
    assert body["requires_human_approval"] is True
    assert body["real_dispatch_authorized"] is False
    assert len(body["agent_outputs"]) == 8
