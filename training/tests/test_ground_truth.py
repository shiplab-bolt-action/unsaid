"""Ground Truth Engine の仕様テスト。

ここが壊れるとデータセット全体のラベルが壊れるので、5 分類それぞれを
明示的に固定している。
"""

from __future__ import annotations

from unsaid_training.ground_truth import judge
from unsaid_training.schema import AllOf, Atom, Decision, NotCond, Op, Status, Vague


def test_resolved_allow(policy_factory, scenario_factory):
    policies = [policy_factory("R1")]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW
    assert verdict.related == ("R1",)


def test_explicit_deny_is_resolved_not_missing(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.GT, value=30),
            decision=Decision.DENY,
        )
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 31}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.DENY


def test_no_applicable_rule_is_missing(policy_factory, scenario_factory):
    policies = [policy_factory("R1", conditions=Atom(field="days_since_purchase", op=Op.LTE, value=30))]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 45}))
    assert verdict.status is Status.MISSING
    assert verdict.category == "undefined_case"


def test_same_priority_conflict(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.ALLOW),
        policy_factory("R2", decision=Decision.DENY),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.CONFLICT
    assert verdict.related == ("R1", "R2")


def test_priority_resolves_conflict(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.ALLOW, priority=100),
        policy_factory("R2", decision=Decision.DENY, priority=110),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.DENY


def test_approval_is_not_a_gap(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.REQUIRE_APPROVAL),
        policy_factory(
            "R2",
            conditions=NotCond(condition=Atom(field="days_since_purchase", op=Op.LTE, value=30)),
            decision=Decision.DENY,
        ),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 5}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.REQUIRE_APPROVAL


def test_unknown_attribute_is_missing_attribute(policy_factory, scenario_factory):
    policies = [policy_factory("R1")]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.MISSING
    assert verdict.category == "missing_attribute"
    assert verdict.missing_fields == ("days_since_purchase",)


def test_vague_exception_is_ambiguous(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", exceptions=[Vague(term="special_circumstances")]),
        policy_factory(
            "R2",
            conditions=NotCond(condition=Atom(field="days_since_purchase", op=Op.LTE, value=30)),
            decision=Decision.DENY,
        ),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.AMBIGUOUS
    assert verdict.vague_terms == ("special_circumstances",)


def test_vague_exception_does_not_matter_when_decision_is_same(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", exceptions=[Vague(term="special_circumstances")]),
        policy_factory("R2", decision=Decision.ALLOW, priority=100),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW


def test_out_of_scope(policy_factory, scenario_factory):
    policies = [policy_factory("R1")]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}, scope="refund"))
    assert verdict.status is Status.OUT_OF_SCOPE
    assert verdict.related == ()


def test_and_conditions(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=AllOf(
                conditions=[
                    Atom(field="days_since_purchase", op=Op.LTE, value=30),
                    Atom(field="opened", op=Op.EQ, value=False),
                ]
            ),
        )
    ]
    ok = judge(policies, scenario_factory({"days_since_purchase": 10, "opened": False}))
    ng = judge(policies, scenario_factory({"days_since_purchase": 10, "opened": True}))
    assert ok.status is Status.RESOLVED
    assert ng.status is Status.MISSING


def test_unknown_higher_priority_rule_is_missing_not_conflict(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.ALLOW, priority=100),
        policy_factory("R2", decision=Decision.DENY, priority=100),
        policy_factory(
            "R3",
            conditions=Atom(field="opened", op=Op.EQ, value=True),
            decision=Decision.ALLOW,
            priority=110,
        ),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.MISSING
    assert verdict.category == "missing_attribute"
    assert verdict.missing_fields == ("opened",)


def test_unknown_higher_priority_vague_rule_is_ambiguous(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.ALLOW, priority=100),
        policy_factory("R2", decision=Decision.DENY, priority=100),
        policy_factory("R3", conditions=Vague(term="special_circumstances"), decision=Decision.ALLOW, priority=110),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.AMBIGUOUS
    assert verdict.vague_terms == ("special_circumstances",)


def test_lower_priority_unknown_rule_does_not_hide_conflict(policy_factory, scenario_factory):
    policies = [
        policy_factory("R1", decision=Decision.ALLOW, priority=100),
        policy_factory("R2", decision=Decision.DENY, priority=100),
        policy_factory(
            "R3",
            conditions=Atom(field="opened", op=Op.EQ, value=True),
            decision=Decision.ALLOW,
            priority=90,
        ),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.CONFLICT
    assert verdict.related == ("R1", "R2")


def test_negated_same_unknown_condition_is_correlated(policy_factory, scenario_factory):
    cond = Atom(field="days_since_purchase", op=Op.LTE, value=30)
    policies = [
        policy_factory("R1", conditions=cond, decision=Decision.ALLOW),
        policy_factory("R2", conditions=NotCond(condition=cond), decision=Decision.ALLOW),
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW


def test_complementary_unknown_atoms_are_correlated(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.LTE, value=30),
            decision=Decision.ALLOW,
        ),
        policy_factory(
            "R2",
            conditions=Atom(field="days_since_purchase", op=Op.GT, value=30),
            decision=Decision.ALLOW,
        ),
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW


def test_overlapping_thresholds_cover_all_missing_values(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.LTE, value=30),
            decision=Decision.ALLOW,
        ),
        policy_factory(
            "R2",
            conditions=Atom(field="days_since_purchase", op=Op.GTE, value=20),
            decision=Decision.ALLOW,
        ),
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW
    assert verdict.related == ("R1", "R2")


def test_related_policies_union_across_priorities(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.LTE, value=30),
            decision=Decision.ALLOW,
            priority=100,
        ),
        policy_factory(
            "R2",
            conditions=Atom(field="days_since_purchase", op=Op.GTE, value=20),
            decision=Decision.ALLOW,
            priority=110,
        ),
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW
    # 日数によって R1 だけが最上位のことも、R2 が最上位のこともある。
    assert verdict.related == ("R1", "R2")


def test_missing_threshold_gap_is_missing(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.LTE, value=10),
            decision=Decision.ALLOW,
        ),
        policy_factory(
            "R2",
            conditions=Atom(field="days_since_purchase", op=Op.GTE, value=20),
            decision=Decision.ALLOW,
        ),
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.MISSING


def test_bool_domain_values_cover_all_missing_opened_states(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="opened", op=Op.EQ, value=True),
            decision=Decision.ALLOW,
        ),
        policy_factory(
            "R2",
            conditions=Atom(field="opened", op=Op.EQ, value=False),
            decision=Decision.ALLOW,
        ),
    ]
    verdict = judge(policies, scenario_factory({"days_since_purchase": 10}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW


def test_domain_bounds_limit_feasible_values(policy_factory, scenario_factory):
    policies = [
        policy_factory(
            "R1",
            conditions=Atom(field="days_since_purchase", op=Op.LTE, value=200),
            decision=Decision.ALLOW,
        )
    ]
    verdict = judge(policies, scenario_factory({}))
    assert verdict.status is Status.RESOLVED
    assert verdict.decision is Decision.ALLOW
