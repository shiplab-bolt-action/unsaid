# Unsaid — training

Unsaid の **データセット構築 / モデル学習 / 評価 / 配信** を担当するディレクトリです。
アプリ本体（`app.py`, `engine.py`, `inference.py` …）とは
[docs/model-contract.md](docs/model-contract.md) の入出力仕様だけで接続します。

```
training/
├── src/unsaid_training/
│   ├── schema.py          # データモデル（Policy / Scenario / ModelInput / ModelOutput）
│   ├── domain.py          # 6 業務ドメインの属性スキーマと言い回し
│   ├── generate/          # Policy Generator / Mutator / Scenario Generator
│   ├── ground_truth.py    # 決定的な正解計算（3 値論理）
│   ├── render.py          # 規則の自然文化（ja / en、複数文型）
│   ├── build.py           # パイプラインと学習/評価分割
│   ├── validate.py        # 重複・リーク・分布・自然文の忠実性チェック
│   ├── prompts.py         # アプリと共有するシステムプロンプト・直列化
│   ├── export.py          # instruction / response CSV と manifest
│   └── evaluation/        # Unsaid Bench の指標
├── scripts/
│   ├── build_dataset.py   # データセット生成
│   ├── predict.py         # OpenAI 互換エンドポイントで推論
│   ├── evaluate.py        # 指標の計算と保存
│   ├── check_adaption.py  # キーとモデル一覧の確認（課金なし）
│   ├── make_eval_subset.py # 評価用の層化サブセット 600 行
│   └── make_colab_bundle.py
├── train.py               # Adaption AutoScientist での学習（check / launch / download）
├── data/                  # 生成物（git 管理外）
├── results/               # 実測した評価結果
├── colab/                 # 配信・評価（ノートブック + setup/bench/merge スクリプト）
└── docs/                  # 入出力仕様・データセットカード・Adaption メモ
```

## セットアップ

リポジトリのルートで:

```bash
uv sync --group training     # adaption SDK も入れる場合
uv run pytest training/tests
```

`make check test` がアプリ側とまとめて検証します。

## 1. データセットを生成する

```bash
uv run python training/scripts/build_dataset.py                    # 300 知識ベース / 約 18,000 行
uv run python training/scripts/build_dataset.py --families 400     # 約 24,000 行
uv run python training/scripts/build_dataset.py --families 20      # 動作確認用
```

同じ `--seed` からは常に同じデータセットが出ます。検証で致命的な問題（重複・リーク・
自然文の忠実性違反・スキーマ不正・status 欠落）があれば `build_dataset.py` は非ゼロで終了します。

`training/data/` に出力:

| ファイル | 用途 |
|---|---|
| `train.csv` / `validation.csv` / `test.csv` | `instruction` / `response`。`training/train.py` がそのまま使う |
| `*.full.jsonl` | 入力・期待出力・生成メタデータ。評価とデバッグ用 |
| `manifest.json` | 件数・言語・split ごとの sha256 |
| `validation_report.json` | 重複・リーク・分布・自然文の検証結果 |
| `sample.jsonl` | 目視確認用の 20 行 |

### ラベルの作り方

正解ラベルは LLM ではなく **プログラムが計算** します。

1. 架空の業務ルール（形式規則）を生成する
2. 規則を削除・変更・矛盾の挿入・曖昧表現の追加で壊す
3. シナリオを境界値分析・同値分割・2 因子組み合わせで生成する
4. 壊した後の規則集合に対して、3 値論理の Rule Engine で期待ラベルを計算する
5. 形式規則を自然文に変換する（ja / en、複数の文型）

詳しくは [docs/dataset-card.md](docs/dataset-card.md)。

## 2. Adaption で学習する

```bash
# キーとモデル一覧の確認（課金なし）
uv run --group training python training/scripts/check_adaption.py

# 学習（クレジットを消費するので --approve-cost が必要）
uv run --group training python training/train.py launch --approve-cost

# 状態確認とアダプタ取得
uv run --group training python training/train.py download --run-id <id>
```

- `ADAPTION_API_KEY` は `training/.env` に書く（git 管理外）。
- 生データは `processing_mode="raw"` で投入する。Adaptive Data は completion を書き換えるため、
  プログラムで計算した正解が壊れる。
- 学習時に **汎用データを 40%** 混ぜる（catastrophic forgetting 対策）。
- 学習結果は **LoRA アダプタの tar** として `training/Unsaid.tgz` に落ちる。
  ホスティングされた推論 API は提供されないので、配信は自前になる。

プラットフォームの仕様は [docs/adaption-notes.md](docs/adaption-notes.md)。

## 3. 推論して評価する

```bash
# ベースモデル（vLLM など OpenAI 互換サーバ）
uv run python training/scripts/predict.py \
    --input training/data/test.full.jsonl \
    --output training/results/pred-base.jsonl \
    --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-4B \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'

uv run python training/scripts/evaluate.py \
    --gold training/data/test.full.jsonl \
    --predictions training/results/pred-base.jsonl \
    --out training/results/baseline.json \
    --model Qwen/Qwen3.5-4B --label "Qwen3.5-4B (base)"
```

> Qwen3.5-4B は既定で thinking が有効で、600 件中 600 件が JSON を出す前に `max_tokens` に
> 達しました。`--extra-body` で thinking を切るのが必須です。T4 実測の比較は
> [results/README.md](results/README.md)。

`--extra-body` は JSON オブジェクトのみ受け付け、専用引数がある `model` / `messages` /
`temperature` / `max_tokens` の上書きは拒否します（`chat_template_kwargs` などは指定可）。

`predict.py` は予測レコードに実行構成（`run_config` / `run_id`）と正解ラベルを除く入力の
ハッシュ（`input_sha256`）を記録します。`evaluate.py` は正解データの入力ハッシュ、
`--model`、`run_config`、ファイル全体の単一 run を照合し、不一致（来歴なしの旧形式を含む）が
あれば結果を書かず終了コード 3 にします。正解ラベルだけの変更は入力ハッシュを変えないため
再採点できます。

指標: Accuracy / Macro-F1 / Precision / Recall / Gap Detection Recall / False Positive Rate /
Evidence Accuracy / Unsupported Decision Rate / Structured Output Validity / Latency。
証拠（`related_policies`）の Accuracy / Precision / Recall は全件対象（無効な予測は誤り・
recall の FN に算入）と、有効な予測だけに限定した `*_valid_only` の両方を保存します。
結果 JSON には検証済みの `run_id` / `run_config` / `served_model` と正解データの
`gold_sha256` も記録します。

`unsupported_decision_rate` はバリデーション前の生 JSON に、入力にない規則 ID / 根拠なしの
RESOLVED / 2 件未満の CONFLICT が含まれる行の割合（分母は全件）で、内訳を
`unsupported_decision_violation_counts` に、検証通過後の値（契約上 0）を
`unsupported_decision_rate_post_validation` に分けて保存します。

> `results/` には **実際に測った値しか置きません**。
> AutoScientist の `best_win_rate`（プラットフォーム内部の holdout 比較）と Unsaid Bench の
> 実測値は別物として記録します。

## 4. 配信

### Google Colab（推奨）

1. `uv run python training/scripts/make_colab_bundle.py` → `training/colab/unsaid-colab.zip`
2. 50MB 以下の分割ファイルにして Colab のセッション ストレージへアップロード
   （Drive の OAuth ポップアップは Chrome にブロックされるため、Drive マウントは使わない）
3. [colab/unsaid_bench.ipynb](colab/unsaid_bench.ipynb) を GPU (T4) で上から実行

T4 では `--enable-lora` が通らないので、LoRA を `colab/merge_lora.py` でベースに畳み込んでから
`--enforce-eager` 付きで vLLM 配信し、層化サブセット 600 行でベースと学習後を同じ条件で採点します。
Qwen3.5 の thinking は `--default-chat-template-kwargs '{"enable_thinking": false}'` で止めます
（アプリの `inference.py` は `chat_template_kwargs` を送らないため。`inference.infer` からの接続確認済み）。
cloudflared の一時 URL も発行できます。手順と罠は [colab/unsaid_bench.ipynb](colab/unsaid_bench.ipynb) と
`colab/setup.sh` / `colab/bench.sh` にまとめてあります。

### ローカル（llama.cpp）

```bash
python llama.cpp/convert_lora_to_gguf.py /path/to/adapter --base /path/to/base --outtype q8
llama-server -m base-q4.gguf --lora adapter.gguf --port 8000
```

## 現状

- [x] データセット生成（seed 再現可能、5 分類 + 根拠）
- [x] アプリ側 `inference.py` の契約に準拠（`test_contract.py` で検証）
- [x] データセット検証（重複・リーク・分布・自然文の忠実性）
- [x] Unsaid Bench の指標と評価スクリプト
- [x] Adaption 学習スクリプト
- [x] Adaption での実学習と `best_win_rate` の記録（`adaption/run.json`）
- [x] ベースモデル / 学習後モデルの実測比較（600 行、[results/README.md](results/README.md)）
- [x] 推論サーバの配信（Colab / vLLM、`colab/unsaid_bench.ipynb`）
- [ ] アプリ（`inference.py`）から配信サーバへの接続確認

## ライセンス

未定です。LICENSE などは作成していません。
