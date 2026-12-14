"""Local multinomial Naive Bayes control. No policy engine or generated labels at inference."""

import csv
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from engine import Record
from inference import validate


def features(prompt: Record) -> list[str]:
    text = json.dumps(prompt, ensure_ascii=False, sort_keys=True)
    words = re.findall(r"[a-zA-Z]+|\d+|[^\x00-\x7f]", text)
    return words + [a + "_" + b for a, b in itertools.pairwise(words)]


class Control:
    def __init__(self, path: Path):
        self.freq: Counter = Counter()
        self.words: dict[tuple, Counter] = defaultdict(Counter)
        vocab: set[str] = set()
        with path.open() as f:
            for item in csv.DictReader(f):
                x = json.loads(item["instruction"])
                y = json.loads(item["response"])
                key = (y["status"], tuple(y["related_policies"]))
                self.freq[key] += 1
                tokens = features(x)
                self.words[key].update(tokens)
                vocab.update(tokens)
        self.den = {k: math.log(v.total() + len(vocab)) for k, v in self.words.items()}

    def predict(self, x: Record) -> Record:
        tokens = features(x)

        def score(k):
            return math.log(self.freq[k]) + sum(
                math.log(1 + self.words[k][w]) - self.den[k] for w in tokens
            )

        status, ids = max(
            (k for k in self.freq if set(k[1]) <= x["policies"].keys()), key=score
        )
        needs = status in ("MISSING", "CONFLICT")
        q = (
            "どの判断を適用しますか？"
            if not x["action"].isascii()
            else "Which decision applies?"
        )
        return validate(
            {
                "status": status,
                "category": "unspecified" if needs else "",
                "related_policies": list(ids),
                "missing_information": json.dumps(x["facts"], ensure_ascii=False)
                if needs
                else "",
                "clarification_question": q if needs else "",
            },
            x["policies"],
        )
