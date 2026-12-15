# results

Unsaid Bench の評価結果を置く。**実際に測定した値だけを入れる。**

## 3 モデル比較（2026-12-15 実測、同一 600 行）

テストセット 2,502 行から `(言語, 正解ラベル)` で層化抽出した 600 行
（`data/test.sub600.jsonl`、ja/en 各 300・ラベル分布は全件と同じ比率）で、
3 モデルを**同じ行・同じプロンプト**で測った。配信はローカルの vLLM（T4）。

| 指標 | gemma-4-31b-it | Qwen3.5-4B (base) | Qwen3.5-4B + Unsaid LoRA |
|---|---:|---:|---:|
| Accuracy | **0.6483** | 0.2400 | 0.2417 |
| Macro-F1 | **0.5615** | 0.1759 | 0.1797 |
| Weighted-F1 | **0.6680** | 0.2556 | 0.2573 |
| Gap Detection Recall | 0.6032 | 0.7460 | 0.7500 |
| Gap False Positive Rate | **0.1449** | 0.5870 | 0.5870 |
| Evidence Accuracy | **0.6589** | 0.1641 | 0.1624 |
| Unsupported Decision Rate | 0.0000 | 0.0017 | 0.0000 |
| Structured Output Validity | 0.9283 | **0.9850** | **0.9850** |

クラス別 F1（RESOLVED / MISSING / CONFLICT / AMBIGUOUS / OUT_OF_SCOPE）

| モデル | RESOLVED | MISSING | CONFLICT | AMBIGUOUS | OUT_OF_SCOPE |
|---|---:|---:|---:|---:|---:|
| gemma-4-31b-it | 0.7972 | 0.5749 | 0.3855 | 0.3333 | 0.7167 |
| Qwen3.5-4B (base) | 0.4722 | 0.0518 | 0.2449 | 0.1108 | 0.0000 |
| Qwen3.5-4B + Unsaid LoRA | 0.4732 | 0.0518 | 0.2626 | 0.1108 | 0.0000 |

### 読み取れること

- **4B は 5 分類が成立していない。** 予測の 58%（347/600）が AMBIGUOUS に寄り、
  OUT_OF_SCOPE は 1 件も出さない。そのため gap_detection_recall は高い（0.75）のに
  gap_false_positive_rate も高い（0.587）。「迷ったら AMBIGUOUS」に collapse している。
- **SFT（1 iteration / 100 step）はほぼ挙動を変えていない。** 精度差は +0.0017、
  予測分布もほぼ同一（AMBIGUOUS 347 件で同じ）。Adaption 側の `best_win_rate` 0.3032
  （ベースに勝った割合）と整合する。この run のアダプタはベースを上回っていない。
- **gemma-4-31b-it（31B）は別次元。** 5 クラスすべてを出し分け、根拠の一致率も 0.66。
  根拠なしの断定は 0 件。
- 構造化出力の遵守だけは 4B が上（0.985 vs 0.928）。**JSON は書けるが判断ができない**、
  という切り分けになる。

### 配信時の注意（実測で踏んだ罠）

- `--enable-lora` は T4 で `EngineCore initialization failed` になる。LoRA は
  `colab/merge_lora.py` でベースに畳み込んでから配信した。
- `--enforce-eager` を付けないと CUDA Graph の確保で OOM。
- 再起動前に残った `VLLM::EngineCore` を落とさないと、次の起動が OOM で落ちる。
- **`chat_template_kwargs: {"enable_thinking": false}` が必須。** 既定（thinking 有効）だと
  600/600 件が `Thinking Process: ...` の途中で `max_tokens` に達し、JSON が 1 件も出ない
  （strict/lenient どちらの抽出でも valid 0.000）。この設定で 0.985 まで戻る。
  この検証は `results/` に残していない（失敗した予測なので測定値として扱わない）。

### latency について

`qwen3.5-4b-*.sub600.json` の `latency_ms`（mean 約 30 秒）は、T4 1 枚で
同時 64 リクエストを捌いたときの**キュー待ち込み**の値。ホステッド API の
gemma（mean 1.7 秒）とは同じ土俵ではないので、表に出していない。

## 参考: gemma-4-31b-it の全 2,502 行

| 指標 | 値 |
|---|---:|
| Accuracy | 0.6563 |
| Macro-F1 | 0.5602 |
| Gap Detection Recall | 0.6090 |
| False Positive Rate | 0.1241 |
| Evidence Accuracy | 0.6392 |
| Unsupported Decision Rate | 0.0000 |
| Structured Output Validity | 0.9460 |
| Latency (mean / p95) | 1973 ms / 3186 ms |

600 行の値（0.6483 / 0.5615）とほぼ一致するので、サブセットは全件の代用として使える。

## ファイル

| ファイル | 内容 |
|---|---|
| `gemma-4-31b-it.json` | gemma-4-31b-it、テスト全 2,502 行 |
| `gemma-4-31b-it.sub600.json` | 同上、層化サブセット 600 行 |
| `qwen3.5-4b-base.sub600.json` | Qwen3.5-4B（学習前）、600 行 |
| `qwen3.5-4b-unsaid.sub600.json` | Qwen3.5-4B + Unsaid LoRA、600 行 |
| `../adaption/run.json` | AutoScientist の run（`best_win_rate` など） |

## 作り方

```bash
# 1. 層化サブセットを切る（id の sha256 順なので何度でも同じ行）
uv run python scripts/make_eval_subset.py

# 2. 同じサーバで推論する（学習後は --model unsaid など、配信名を変える）
uv run python scripts/predict.py \
    --input data/test.sub600.jsonl \
    --output results/pred-unsaid600.jsonl \
    --base-url http://localhost:8000/v1 \
    --model unsaid --concurrency 64 \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'

# 3. 採点
uv run python scripts/evaluate.py \
    --gold data/test.sub600.jsonl \
    --predictions results/pred-unsaid600.jsonl \
    --out results/finetuned.sub600.json \
    --model "Qwen3.5-4B + Unsaid LoRA"
```

## 注意

- `best_win_rate`（AutoScientist のリーダーボード指標）とここの Accuracy / Macro-F1 は
  **別の指標**。同じ表に並べない。
- 評価していないモデルの欄は空欄にする。推定値で埋めない。
- 全 2,502 行は 4B だと 1 モデル 2 時間（thinking 有効時）。thinking を切れば約 20 分。
