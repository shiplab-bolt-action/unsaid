# Unsaid

[English](README.md) · **日本語**

**Unit tests for human knowledge.**　人間の知識に、テストコードを

A testing framework for human knowledge, built for the AI agent era.

業務マニュアルを判断のテストに変えます。判断できない入力を担当者に提示し、承認した規則で同じ入力を再実行します。初回は架空の返品規定を読み込みます。

## 起動

[uv](https://docs.astral.sh/uv/getting-started/installation/) をインストールし、リポジトリ直下で実行します。Python 3.12 は uv が管理します。アプリ本体は標準ライブラリだけで動作します。

```sh
uv run --locked --no-dev python app.py
```

http://127.0.0.1:8765 を開きます。文書ごとに独立したスイートを持ち、SQLite に版と実行結果を保存します。デモを分けるには新しいパスを指定して起動します。

```sh
UNSAID_DB=demo.sqlite PORT=8766 uv run --locked --no-dev python app.py
```

ローカル単独利用向けです。認証や暗号化はありません。DB を保護し、インターネットに直接公開しないでください。配布は下記の make build で作成する dist/unsaid.zip を展開し、展開先で uv run --locked --no-dev python app.py を実行します。ZIP は UI と実行エンジンのみを含み、データ生成・学習・評価はリポジトリから実行します。

## 3 分デモ

- 0:00–0:30　2026 年、返金業務を任された AI が、解約済みカードへの返金で止まる。ここで代替手段を勝手に決めてよいかを問いかけます。
- 0:30–1:10　Overview の 16 件から Test Suites を開きます。返品の 29・30・31 日と、返金の「決済有効 = false」を比較します。判定根拠の Trace には一致、非一致、情報不足が true、false、null で記録されます。
- 1:10–2:05　Review Queue の返金を開き、末尾の修正案で上長確認を選びます。変更を確認 → 承認して再テスト。未解決が 3 件から 2 件になります。v1 と比較し、交換の矛盾と曖昧な原文が残っていることを示します。
- 2:05–2:35　交換で不良品とセール品が重なる場合を確認。規則の優先度を変えると競合が解消すること、他の判断の変化も追えることを示します。
- 2:35–3:00　Benchmarks で測定範囲を説明。モデル接続済みならケース詳細の Analyze で結果と根拠を比較します。未接続時はローカル判定のみです。締めは「業務を渡す前に、人間がまだ決めていないことを見つける」。

## 入力と解釈

Documents で UTF-8 の .md / .txt または直接入力。64 KiB・100 行・各行 600 文字まで。空行と先頭の「# 」見出しを除き 1 行 1 規則です。Policies の JSON で原文、行番号、条件、版を確認します。

```text
購入後30日以内の未開封商品に限り返品を認める
金額が5000円以上の場合、申請を禁止する
Allow returns if days is at most 30
返品: 開封済=true & 経過日数<=30 => escalate
取消@法人: 残日数<7 | 当日=true => deny P2
入室: 署名? & !停止=true except 代理=true => approve
```

条件式は !、空白で挟む &、空白で挟む | の順に結合します。括弧や小数、日時の直接比較は未対応です。経過日数などの整数を利用してください。値は整数、true / false、空白を含まない列挙値。* は無条件、? は存在検査。P の大きい方を優先し、同順位の異なる結論は競合です。allow / deny / approve / escalate は定義済みの判断、review は保留。入力の不足は明示的な禁止と区別します。

ローカル抽出は限定した日英文型と上記の記法に対応します。曖昧語を含む未解釈行は AMBIGUOUS、その他の未対応行は UNPARSED として残します。原文の後に「 || 」と条件式付きの規則を追記して解釈を明示できます。モデルの下書きもこの形式で承認前に表示します。初回サンプル以外はプレビューで確認してから承認してください。

## 設計と検証範囲

- policy.py が原文と構造を対応付け、engine.py が三値論理、例外、スコープ、優先度を処理します。未知の上位条件が判断を変え得る場合は保留します。
- scenarios.py は既存ケースを先に保持し、代表値、整数境界、スコープ外、二因子、組合せを重複排除して最大 240 件まで生成します。全組合せの網羅保証はありません。OTHER は列挙外入力、__outside__ は範囲外の試験値です。変異テストは最大 60 変異の判定差を集計します。検出できない等価変異も分母に含みます。
- app.py は各操作で文書・結果を追記保存し、古い版からの更新を拒否します。履歴画面は直近 50 版。回帰の基準は過去の判断または手動設定した期待値です。却下はレビューを閉じ、判定自体を維持します。修正案の上長確認は編集可能な定型案です。
- inference.py が許可された操作でだけ外部推論を呼び出します。ユーザー入力を system 指示と分離し、未知の ID や不正な出力を拒否します。原文への埋め込み指示を完全に排除する保証はありません。ツール実行権は付与しません。再テストではモデル結果を過去版に保存し、新しい版の外部判定は手動で再実行します。

アプリとデータ生成で判定器を共有し、規則の二重実装を避けています。[OPA](https://www.openpolicyagent.org/docs/policy-language) の未定義、[DMN](https://docs.camunda.io/docs/components/modeler/dmn/decision-table-hit-policy/) の複数一致を参考に最高優先度で合意を確認。[SNLI](https://nlp.stanford.edu/projects/snli/) の中立と矛盾の区別を意味判定にも反映。[fast-check](https://fast-check.dev/docs/introduction/why-property-based/) の再現可能な入力生成と [Stryker](https://stryker-mutator.io/) の変異検出を採用。

## 開発・テスト

Python 3.12、Node 24、Google Chrome、make を使用します。

```sh
uv sync --locked
make check test e2e build
uv run --locked python dataset.py 2026
uv run --locked python bench.py --control
```

Chrome E2E は一時 DB と動的ポートを利用します。本番文書や課金 API を使用しません。ベンチマーク再測定後はブラウザを再読み込みしてください。

## Adaption でのモデル学習

[対応モデル表](https://docs.adaptionlabs.ai/autoscientist/supported-models/) には Qwen 3.5 の 0.8B / 4B / 9B、Qwen 3.6 35B、Gemma、Llama、Mistral、GPT-OSS などが掲載されています。今回は [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) を第一候補にしました。日英の構造化出力を比較しやすい多言語モデルで、9B より小さく、SFT と LoRA に対応します。テスト 600 行の層化サブセットで測った Unsaid Bench の結果は [training/results/README.md](training/results/README.md) にあります。費用対効果は未測定です。時点・契約により異なるため check で一覧を再取得します。

[AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) の instruction は通常 1,000 実効行、対象の大型モデルは 10,000 行、alignment は 12,000 実効選好ペアが最低条件です。実効行数は元データと拡張分の合計です。今回は既知の正解を保持するため自動拡張を指定せず、[raw CSV](https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/) の instruction を prompt、response を completion に割り当てます。

### 実行手順

1. ルートで uv run --locked python dataset.py 2026 を実行。training/data/manifest.json と CSV を確認します。訓練には架空規則だけを使い、テスト CSV と実文書をアップロードしません。
2. uv の training グループで SDK を使用します。ADAPTION_API_KEY をシェルのシークレット管理から渡します。.env.example は変数の一覧です。アプリは .env を自動読込しません。

```sh
uv run --locked --group training python training/train.py check
```

3. [注文画面の手順](https://docs.adaptionlabs.ai/runbooks/autoscientist-app-walkthrough/) に沿って、学習、ドメイン拡張、多様性拡張の必要クレジットと残高を照合します。API の create に見積もりモードはなく、正確な消費量は未確認です。予算が確定しない場合は開始しないでください。画面で注文を確定した場合は SDK で重複起動しません。
4. SDK で発注する場合のみ次を実行します。launch は実際にアップロードして最大 1 イテレーションの有料ジョブを開始します。コスト上限を強制する機能はありません。返された run ID を控えてください。

```sh
uv run --locked --group training python training/train.py launch --approve-cost
uv run --locked --group training python training/train.py download --run-id "$RUN_ID"
```

5. download は状態と best_win_rate を表示し、成功してダウンロード可能なら [最良のチェックポイント](https://docs.adaptionlabs.ai/autoscientist/download-the-model/) を training/Unsaid.tgz に保存します。[学習勝率](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/) は投入データ由来の比較で適応モデルが勝った比率です。[公開ランキング](https://adaptionlabs.ai/auto-scientist-leaderboard) は領域別の提出結果で、ハッカソンの独立賞の提出処理や同点処理までは確認していません。
6. [Adaption の推論機能](https://docs.adaptionlabs.ai/inference-stacks/models/) が任意の学習済み run ID をそのまま受け付けることは未確認です。LoRA なら展開して adapter_config.json、元モデルと rank を確認し、対応する推論環境で読み込みます。以下は [vLLM の LoRA 配信](https://docs.vllm.ai/en/stable/features/lora/) に対応した GPU 環境用の例です。モデルとアダプターの互換性を実環境で検証してください。

```sh
mkdir -p training/checkpoint
tar xf training/Unsaid.tgz -C training/checkpoint
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --enable-lora --max-lora-rank 64 --lora-modules Unsaid=training/checkpoint
```

Colab T4 では `--enable-lora` はエンジン初期化に失敗しました。実際に通ったのは、`training/colab/merge_lora.py` でアダプターをベースに畳み込み、`--enforce-eager` 付きで配信し、Qwen3.5 の thinking を切る（`chat_template_kwargs: {"enable_thinking": false}`）手順です。[training/colab/unsaid_bench.ipynb](training/colab/unsaid_bench.ipynb) と [training/README.md](training/README.md) を参照してください。

7. 別シェルで接続します。MODEL_URL は chat completions の完全な URL です。外部の場合は HTTPS と信頼できるホストを使い、必要な場合のみ MODEL_KEY を渡します。MODEL_KIND は設定者の申告であり、配信モデルが一致することを確認してください。

```sh
export MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
export MODEL_KIND=adaption
export MODEL_ID=Unsaid
uv run --locked python app.py
```

Documents のモデル下書きは未解釈行を送信します。ケース詳細の Analyze は当該文書の全規則の原文、ID、業務、範囲と入力を送信します。Generate edge case は同じ情報でケースを生成し、検証後に追加の判定を依頼します。既定の実行は外部通信を伴いません。学習対象は欠落検出なので、同じモデルでの抽出とケース生成は精度未検証です。モデルの質問と根拠を確認し、提案を人間が編集して承認します。

## Unsaid Bench

dataset.py と procedures.py は 2026 を基に分割別の乱数列を作り、境界、例外、競合、優先順位、範囲変更、代替手続きの有無を生成します。training/data に学習 5,000 件（うち手続き系 480 件）、検証 500 件、独立評価 500 件を出力します。返品・参加・購買・在庫と手続き系は学習、施設・教育は検証、IT と返金は独立評価に固定。文型も分離しています。比較演算などの基本構造は共通です。別の比較式でラベルを照合し、数値・用語・例外の検査、スキーマ、重複、SHA-256 を確認します。自然な言い換えの意味の完全な一致は保証できません。

曖昧さは人手確認用に分離し、自動正解には含めません。独立評価は合成の数値条件中心で、実業務への汎化や代替手続き全般の性能は測れません。検証用データを調整に使い、テスト用データは固定してください。

```sh
uv run --locked python bench.py --control
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py --plain
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py
MODEL_KIND=adaption MODEL_ID=Unsaid uv run --locked python bench.py
MODEL_KIND=general MODEL_ID="$GENERAL_MODEL" MODEL_URL="$GENERAL_URL" uv run --locked python bench.py
```

control は標準ライブラリの多項ナイーブベイズで、単語・文字と隣接ペアからラベルと根拠 ID の組を分類します。質問は定型文です。benchmarks/control.json に保存します。その他は実行ごとに 500 リクエストを送るので利用料金に注意してください。benchmarks/results に入力ハッシュ、モデル情報、個別出力、測定値を保存します。最初の 5 件が連続無効なら打ち切ります。

正解サポートのあるクラスの F1 を単純平均し、クラス別 Precision / Recall も保存します。Gap Recall は不足・競合・曖昧のいずれかを検出した割合、FPR は判断可能・対象外を欠落とした割合。Unsupported Decision Rate は判断可能と出力したうち正解が異なる割合です。根拠は ID 集合の完全一致、Validity は出力検証通過率、Latency は逐次推論時間の算術平均。無効出力は誤りに含め、分母ゼロは null です。

質問の人手評価では各モデルの同一 20 件を固定抽出し、モデル名を隠して担当者 2 名が「原文に忠実」「回答で規則を確定できる」「誘導や不要な確認がない」を各 0–2 点で採点します。不一致は原文と照合し、根拠とともに記録します。実際の担当者評価は未実施です。
