"""生成パイプラインのテスト。"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from unsaid_training.build import BuildConfig, build_samples
from unsaid_training.export import to_training_row
from unsaid_training.prompts import build_completion, build_prompt
from unsaid_training.schema import ModelOutput, Status
from unsaid_training.validate import fatal_issues, fidelity_issues, validate


def _small_config(**kwargs) -> BuildConfig:
    base = dict(seed=7, families=24, scenarios_per_kb=6, mutations_per_kb=2)
    base.update(kwargs)
    return BuildConfig(**base)


def test_build_is_deterministic():
    a = build_samples(_small_config())
    b = build_samples(_small_config())
    assert [s.id for s in a] == [s.id for s in b]
    assert [s.output.model_dump() for s in a] == [s.output.model_dump() for s in b]
    assert [s.input.model_dump() for s in a] == [s.input.model_dump() for s in b]


def test_different_seed_changes_data():
    a = build_samples(_small_config(seed=7))
    b = build_samples(_small_config(seed=8))
    assert {s.id for s in a} != {s.id for s in b} or [s.output.status for s in a] != [s.output.status for s in b]


def test_all_five_statuses_are_generated():
    samples = build_samples(_small_config())
    present = {s.output.status for s in samples}
    assert present == set(Status), f"missing: {set(Status) - present}"


def test_labels_are_not_dominated_by_one_class():
    samples = build_samples(_small_config())
    counts = Counter(s.output.status for s in samples)
    top = counts.most_common(1)[0][1]
    assert top / len(samples) < 0.6, counts


def test_no_family_leaks_and_no_duplicates():
    samples = build_samples(_small_config())
    report = validate(samples)
    assert report["lineage_leaks"]["count"] == 0
    assert report["family_leaks"]["count"] == 0
    assert report["exact_duplicates"]["count"] == 0
    assert report["near_duplicates"]["cross_split_count"] == 0
    assert report["schema_invalid"]["count"] == 0


def test_render_keeps_semantics():
    samples = build_samples(_small_config())
    for sample in samples:
        assert fidelity_issues(sample) == [], sample.id


def test_prompt_and_completion_are_valid_json_contract():
    samples = build_samples(_small_config())
    for sample in samples[:50]:
        prompt = build_prompt(sample.input)
        completion = build_completion(sample.output)
        assert '"policies"' in prompt and '"facts"' in prompt and '"action"' in prompt
        ModelOutput.model_validate_json(completion)
        row = to_training_row(sample)
        assert set(row) == {"instruction", "response"}


def test_mutations_change_labels():
    """変異を入れた知識ベースでは、同じシナリオのラベルが変わるはず。"""
    samples = build_samples(_small_config())
    by_scenario: dict[tuple[str, str, str], set[str]] = {}
    for s in samples:
        key = (s.family, s.lang, s.id.split("-")[2])
        by_scenario.setdefault(key, set()).add(s.output.status.value)
    changed = sum(1 for v in by_scenario.values() if len(v) > 1)
    assert changed > 0


def test_fatal_issues_flags_invalid_reports():
    report = validate(build_samples(_small_config()))
    assert fatal_issues(report) == []
    for key, field in [
        ("exact_duplicates", "count"),
        ("near_duplicates", "cross_split_count"),
        ("lineage_leaks", "count"),
        ("family_leaks", "count"),
        ("render_fidelity", "violations"),
        ("schema_invalid", "count"),
    ]:
        bad = deepcopy(report)
        bad[key][field] = 1
        assert fatal_issues(bad), key
    bad = deepcopy(report)
    bad["missing_statuses"] = ["MISSING"]
    assert fatal_issues(bad)
    bad = deepcopy(report)
    bad["total"] = 0
    assert fatal_issues(bad)
