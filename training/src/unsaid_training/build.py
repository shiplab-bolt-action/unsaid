"""データセット生成パイプライン。

    Formal Policy Generator
            ↓
    Policy Mutator
            ↓
    Scenario Generator
            ↓
    Ground Truth Engine
            ↓
    Natural Language Renderer
            ↓
    Dataset Validator

同じ seed からは常に同じデータセットが出る。

学習/検証/評価の分割は **テンプレート系統（lineage）単位** で行う。
同じ規則構造・同じ業務の言い換えが学習と評価の両方に入らないようにするため。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .domain import DOMAIN_KEYS, get_domain
from .generate.mutate import mutate
from .generate.policies import KnowledgeBase, generate_kb
from .generate.scenarios import foreign_scenarios, generate_scenarios
from .ground_truth import Verdict, judge
from .render import build_label, policy_refs
from .schema import Label, ModelInput, ModelOutput, Sample, Scenario

LANGS = ("ja", "en")


@dataclass
class BuildConfig:
    seed: int = 20260101
    families: int = 300
    scenarios_per_kb: int = 8
    mutations_per_kb: int = 3
    langs: tuple[str, ...] = LANGS
    structured: bool = False  # 入力に構造化条件を含めるか（契約の決定待ち）
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    foreign_per_kb: int = 1


def _split_assignment(lineage_of: dict[str, str], cfg: BuildConfig) -> dict[str, str]:
    """テンプレート系統単位で分割を決める。

    系統を「形（shape）」で層化してから分割する。層化しないと、特定の形
    （例: 曖昧さを含む規則）だけが train に偏り、評価セットのラベル分布が
    崩れる。
    """
    by_shape: dict[str, list[str]] = {}
    for lineage in sorted(set(lineage_of.values())):
        shape = lineage.split(":")[1] if ":" in lineage else lineage
        by_shape.setdefault(shape, []).append(lineage)

    rng = random.Random(f"{cfg.seed}:split")
    split_of_lineage: dict[str, str] = {}
    for shape in sorted(by_shape):
        lineages = by_shape[shape]
        rng.shuffle(lineages)
        n = len(lineages)
        if n == 1:
            split_of_lineage[lineages[0]] = "train"
            continue
        n_train = max(1, int(round(n * cfg.train_ratio)))
        n_val = max(1, int(round(n * cfg.validation_ratio))) if n >= 5 else 0
        if n_train + n_val >= n:
            n_train = max(1, n - n_val - 1)
        for i, lineage in enumerate(lineages):
            if i < n_train:
                split_of_lineage[lineage] = "train"
            elif i < n_train + n_val:
                split_of_lineage[lineage] = "validation"
            else:
                split_of_lineage[lineage] = "test"

    return {family: split_of_lineage[lineage] for family, lineage in lineage_of.items()}


def _kbs(cfg: BuildConfig) -> list[KnowledgeBase]:
    out: list[KnowledgeBase] = []
    for index in range(cfg.families):
        domain = get_domain(DOMAIN_KEYS[index % len(DOMAIN_KEYS)])
        rng = random.Random(f"{cfg.seed}:F{index:04d}")
        out.append(generate_kb(domain, rng, f"F{index:04d}"))
    return out


def build_samples(cfg: BuildConfig | None = None) -> list[Sample]:
    cfg = cfg or BuildConfig()
    kbs = _kbs(cfg)
    split_of = _split_assignment({kb.family: kb.lineage for kb in kbs}, cfg)

    samples: list[Sample] = []
    for kb in kbs:
        domain = get_domain(kb.domain)
        rng = random.Random(f"{cfg.seed}:{kb.family}")
        scenarios = generate_scenarios(domain, kb, rng, limit=cfg.scenarios_per_kb)
        scenarios.extend(foreign_scenarios(kb, rng, count=cfg.foreign_per_kb))

        variants = [("base", kb)]
        for variant in mutate(kb, domain, rng, count=cfg.mutations_per_kb):
            variants.append((variant.kind, variant.kb))

        for kind, variant_kb in variants:
            for scenario in scenarios:
                verdict = judge(variant_kb.policies, scenario)
                for lang in cfg.langs:
                    label = build_label(domain, verdict, scenario, lang)
                    samples.append(
                        _make_sample(
                            cfg,
                            split_of[kb.family],
                            kind,
                            variant_kb,
                            scenario,
                            verdict,
                            label,
                            lang,
                        )
                    )
    return samples


def _make_sample(
    cfg: BuildConfig,
    split: str,
    kind: str,
    kb: KnowledgeBase,
    scenario: Scenario,
    verdict: Verdict,
    label: Label,
    lang: str,
) -> Sample:
    sample_id = f"{kb.family}-{kind}-{scenario.id}-{lang}"
    model_input = ModelInput(
        scope=get_domain(kb.domain).action(kb.scope).noun[lang],
        policies=policy_refs(kb.policies, lang, structured=cfg.structured),
        scenario=scenario.text[lang],
    )
    model_output = ModelOutput(
        status=label.status,
        category=label.category,
        related_policies=label.related_policies,
        missing_information=label.missing_information,
        clarification_question=label.clarification_question,
    )
    return Sample(
        id=sample_id,
        family=kb.family,
        lang=lang,
        split=split,  # type: ignore[arg-type]
        input=model_input,
        output=model_output,
        meta={
            "mutation": kind,
            "origin": scenario.origin,
            "domain": kb.domain,
            "lineage": kb.lineage,
            "decision": verdict.decision.value if verdict.decision else None,
            "reason": verdict.reason,
            "scenario": scenario.model_dump(mode="json", exclude={"text"}),
            "policies": [p.model_dump(mode="json", exclude={"text"}) for p in kb.policies],
        },
    )
