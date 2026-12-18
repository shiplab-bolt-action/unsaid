# results

Unsaid Bench の評価結果を置く。**実際に測定した値だけを入れる。**

## 3 モデル比較（2026-12-18 更新、同一 600 行）

2026-12-18 に比較演算子の自然文化と Ground Truth の実現可能な値の列挙を修正し、
データセットを再生成した（`data/test.sub600.jsonl`、ja/en 各 300 の層化サブセット）。
同じ 600 行で 3 モデルを測り直した。Qwen は vLLM（Colab T4）で再推論、gemma は入力が
変更された 116 行を Adaption API で再推論し、未変更の 484 行は同一プロンプト・同一条件の
既存予測を使用した。

| 指標 | gemma-4-31b-it | Qwen3.5-4B (base) | Qwen3.5-4B + Unsaid LoRA |
|---|---:|---:|---:|
| Accuracy | **0.6417** | 0.2467 | 0.2450 |
| Macro-F1 | **0.5618** | 0.1853 | 0.1814 |
| Weighted-F1 | **0.6590** | 0.2616 | 0.2603 |
| Gap Detection Recall | 0.5913 | 0.7341 | 0.7341 |
| Gap False Positive Rate | **0.1558** | 0.5652 | 0.5688 |
| Evidence Accuracy（全件） | **0.6017** | 0.1567 | 0.1567 |
| Evidence Precision（全件） | **0.6987** | 0.4055 | 0.4057 |
| Evidence Recall（全件） | 0.8698 | 0.9427 | 0.9444 |
| Evidence Accuracy（有効な予測のみ） | **0.6435** | 0.1626 | 0.1626 |
| Unsupported Decision Rate（バリデーション前） | **0.0350** | 0.0000 | 0.0000 |
| Unsupported Decision Rate（検証後） | 0.0000 | 0.0000 | 0.0000 |
| Structured Output Validity | 0.9350 | **0.9633** | **0.9633** |
| Parse Error Rate | 0.0650 | 0.0367 | 0.0367 |

クラス別 F1（RESOLVED / MISSING / CONFLICT / AMBIGUOUS / OUT_OF_SCOPE）

| モデル | RESOLVED | MISSING | CONFLICT | AMBIGUOUS | OUT_OF_SCOPE |
|---|---:|---:|---:|---:|---:|
| gemma-4-31b-it | 0.7811 | 0.5670 | 0.3953 | 0.3607 | 0.7049 |
| Qwen3.5-4B (base) | 0.4798 | 0.0515 | 0.2745 | 0.1209 | 0.0000 |
| Qwen3.5-4B + Unsaid LoRA | 0.4798 | 0.0518 | 0.2549 | 0.1205 | 0.0000 |

### 読み取れること

- **4B は 5 分類が成立していない。** 予測の約 55%（base 332/600、LoRA 333/600）が
  AMBIGUOUS に寄り、OUT_OF_SCOPE は 1 件も出さない。そのため gap_detection_recall は
  高い（0.73）のに gap_false_positive_rate も高い（0.57）。「迷ったら AMBIGUOUS」に
  collapse している。
- **SFT（1 iteration / 100 step）は挙動を変えていない。** Accuracy は 0.2467 → 0.2450、
  Macro-F1 は 0.1853 → 0.1814 で、改善どころかわずかに下がっている。予測分布もほぼ同じ。
  Adaption 側の `best_win_rate` 0.3032（ベースに勝った割合）と整合する。
- **gemma-4-31b-it（31B）は別次元。** 5 クラスすべてを出し分け、根拠の一致率（有効な
  予測のみ）も 0.64。ただし生出力には根拠なしの RESOLVED（12 行）・2 件未満の CONFLICT
  （9 行）があり、バリデーション前の Unsupported Decision Rate は 0.035 だった。
- 構造化出力の遵守率は 4B がやや上（0.963 vs 0.935）。**JSON は書けるが判断ができない**、
  という切り分けになる。

### 指標の定義

- 無効な予測は Accuracy・Evidence Accuracy（全件）・Evidence Recall（全件）で誤り・欠落として
  数える。有効な予測だけに限定した値は `evidence_*_valid_only` に分けて保存している。
- `unsupported_decision_rate` は **バリデーション前の生 JSON** に、入力にない規則 ID・
  根拠なしの RESOLVED・2 件未満の CONFLICT のいずれかが含まれる行の割合（分母は全件）。
  内訳は `unsupported_decision_violation_counts`。`unsupported_decision_rate_post_validation`
  は検証通過後の値で、出力契約上 0 になる。
- 未知の規則 ID の捏造は `related_policies` の検証で parse error になるため、有効な予測だけを
  対象にした指標では常に 0 になる。上記のようにバリデーション前の値を別に計測している。

### 配信時の注意（実測で踏んだ罠）

- `--enable-lora` は T4 で `EngineCore initialization failed` になる。LoRA は
  `colab/merge_lora.py` でベースに畳み込んでから配信した。
- `--enforce-eager` を付けないと CUDA Graph の確保で OOM。
- 再起動前に残った `VLLM::EngineCore` を落とさないと、次の起動が OOM で落ちる。
- **`chat_template_kwargs: {"enable_thinking": false}` が必須。** 既定（thinking 有効）だと
  600/600 件が `Thinking Process: ...` の途中で `max_tokens` に達し、JSON が 1 件も出ない。
  評価クライアントは `--extra-body` でリクエストごとに渡し、**アプリ（`inference.py`）は
  `chat_template_kwargs` を送らないので、サーバ側で
  `--default-chat-template-kwargs '{"enable_thinking": false}'` を付ける**（vLLM 0.35 で確認）。
  この設定で `inference.infer` からマージ済みモデルへ 3 件推論し、アプリ側バリデータを
  通ることを確認済み（2026-12-18 再確認）。
- 失敗した thinking 有効時の予測は `results/` に残していない（測定値として扱わない）。

### latency について

`qwen3.5-4b-*.sub600.json` の `latency_ms`（mean 30〜37 秒）は、T4 1 枚で
同時 64 リクエストを捌いたときの**キュー待ち込み**の値。ホステッド API の
gemma（mean 1.9 秒）とは同じ土俵ではないので、表に出していない。

## 参考: gemma-4-31b-it の全 2,502 行

再生成したテストセット（2,502 行）で採点した値。入力が変わった 486 行を再推論し、
未変更の 2,016 行は同一条件の既存予測を使用した。

| 指標 | 値 |
|---|---:|
| Accuracy | 0.6507 |
| Macro-F1 | 0.5498 |
| Gap Detection Recall | 0.6134 |
| False Positive Rate | 0.1444 |
| Evidence Accuracy（全件） | 0.6127 |
| Evidence Accuracy（有効な予測のみ） | 0.6479 |
| Unsupported Decision Rate（バリデーション前） | 0.0220 |
| Unsupported Decision Rate（検証後） | 0.0000 |
| Structured Output Validity | 0.9456 |
| Parse Error Rate | 0.0544 |
| Latency (mean / p95) | 2009 ms / 3651 ms |

600 行の値（0.6417 / 0.5618）とほぼ一致するので、サブセットは全件の代用として使える。

## ファイル

| ファイル | 内容 |
|---|---|
| `gemma-4-31b-it.json` | gemma-4-31b-it、テスト全 2,502 行 |
| `gemma-4-31b-it.sub600.json` | 同上、層化サブセット 600 行（全件予測から抽出） |
| `qwen3.5-4b-base.sub600.json` | Qwen3.5-4B（学習前）、600 行 |
| `qwen3.5-4b-unsaid.sub600.json` | Qwen3.5-4B + Unsaid LoRA、600 行 |
| `../adaption/run.json` | AutoScientist の run（`best_win_rate` など） |

## 作り方

```bash
# 1. データセットと層化サブセットを作る（id の sha256 順なので何度でも同じ行）
uv run python scripts/build_dataset.py
uv run python scripts/make_eval_subset.py

# 2. 同じサーバで推論する（学習後は --model /content/merged など、配信名を変える）
uv run python scripts/predict.py \
    --input data/test.sub600.jsonl \
    --output results/pred-unsaid600.jsonl \
    --base-url http://localhost:8000/v1 \
    --model /content/merged --concurrency 64 \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'

# 3. 採点（失敗率が 20% を超えたら結果を書かず終了コード 3）
uv run python scripts/evaluate.py \
    --gold data/test.sub600.jsonl \
    --predictions results/pred-unsaid600.jsonl \
    --out results/qwen3.5-4b-unsaid.sub600.json \
    --model "Qwen3.5-4B + Unsaid LoRA"
```

## 注意

- `best_win_rate`（AutoScientist のリーダーボード指標）とここの Accuracy / Macro-F1 は
  **別の指標**。同じ表に並べない。
- 評価していないモデルの欄は空欄にする。推定値で埋めない。
- T4 では 600 行で 1 モデル約 4 分（thinking 無効時）。全 2,502 行なら約 20 分。
- Adaption のホステッド gemma はレート制限（25 リクエスト/分）があるため、大きな評価は
  少しずつ時間を置いて実行する。
