from __future__ import annotations

from typing import Any

import pytest

from unsaid_training.schema import Atom, Decision, Op, Policy, Scenario, Source


@pytest.fixture
def policy_factory():
    def make(
        pid: str = "R1",
        *,
        conditions: Any = None,
        decision: Decision = Decision.ALLOW,
        priority: int = 100,
        exceptions: list[Any] | None = None,
        scope: str = "return",
    ) -> Policy:
        if conditions is None:
            conditions = Atom(field="days_since_purchase", op=Op.LTE, value=30)
        return Policy(
            id=pid,
            domain="ec_return",
            scope=scope,
            action=scope,
            conditions=conditions,
            decision=decision,
            exceptions=exceptions or [],
            priority=priority,
            source=Source(document="return-policy.md", line=1),
            text={},
        )

    return make


@pytest.fixture
def scenario_factory():
    def make(
        values: dict[str, Any] | None = None,
        *,
        scope: str = "return",
        unknown: list[str] | None = None,
        sid: str = "S1",
    ) -> Scenario:
        return Scenario(
            id=sid,
            domain="ec_return",
            scope=scope,
            values=values if values is not None else {"days_since_purchase": 10},
            unknown=unknown or [],
            origin="bva",
        )

    return make
