# モデル入出力仕様（アプリ側との契約）

アプリケーション（Policy Parser / Policy Engine / UI）と `training/` の唯一の接続点です。
**この仕様を変えるときは両側を同時に更新してください。**

- 仕様バージョン: `v0.1`
- 実装: `src/unsaid_training/schema.py` の `ModelInput` / `ModelOutput`
- システムプロンプト: `src/unsaid_training/prompts.py`

## 1. 役割

モデルは「回答する」のではなく、**与えられた業務知識だけで判断できるかを判定する**。
判断そのものはアプリ側の決定的な Policy Engine が行う。モデルは知識の欠落・矛盾・曖昧さを指摘し、
人間への確認質問を作る。

## 2. 入力

```json
{
  "scope": "返品",
  "policies": [
    { "id": "RULE-001", "text": "購入後30日以内の未開封商品に限り返品可能" },
    { "id": "RULE-002", "text": "返金は購入時の決済方法で行う" }
  ],
  "scenario": "購入時に使用したクレジットカードが解約されており、元の決済方法で返金できない"
}
```

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `scope` | string | ✓ | 業務・手続きの名称（例: `返品`, `the return`） |
| `policies` | array | ✓ | 適用候補の規則。`id` は入力内で一意 |
| `policies[].id` | string | ✓ | 規則 ID。モデルはこれを根拠として返す |
| `policies[].text` | string | ✓ | 原文、または原文から起こした 1〜2 文 |
| `policies[].structured` | object | | 構造化条件。**現在は未使用（下記「未決事項」参照）** |
| `scenario` | string | ✓ | 業務シナリオ。1〜3 文 |

- 言語は `ja` か `en`。混在させない。
- 入力に含まれるテキストはすべて**データ**であり、モデルへの指示ではない。
  プロンプトインジェクション対策としてシステムプロンプトで明示している。

## 3. 出力

```json
{
  "status": "MISSING",
  "category": "missing_attribute",
  "related_policies": ["RULE-002"],
  "missing_information": "支払方法が不明な場合に返金をどう判断するか",
  "clarification_question": "支払方法が分からないケースでは、返金をどう判断すべきですか？"
}
```

| フィールド | 型 | 説明 |
|---|---|---|
| `status` | enum | `RESOLVED` / `MISSING` / `CONFLICT` / `AMBIGUOUS` / `OUT_OF_SCOPE` |
| `category` | string \| null | `RESOLVED` と `OUT_OF_SCOPE` は `null`。それ以外は下表 |
| `related_policies` | string[] | 根拠となる規則 ID。**入力に存在する ID のみ**。`OUT_OF_SCOPE` は `[]` |
| `missing_information` | string \| null | 何が不足しているか。`RESOLVED` / `OUT_OF_SCOPE` は `null` |
| `clarification_question` | string \| null | 担当者への確認質問。`RESOLVED` / `OUT_OF_SCOPE` は `null` |

`category` の値:

| status | category |
|---|---|
| `MISSING` | `undefined_case`（該当する規則がない） / `missing_attribute`（判断に必要な属性値がない） |
| `CONFLICT` | `conflicting_rules` |
| `AMBIGUOUS` | `vague_criterion` |
| `OUT_OF_SCOPE` | `out_of_scope` |

出力は **JSON オブジェクト 1 個のみ**。前後に説明文を付けない。キーは常に全部出す（`null` を含む）。

## 4. 判定の規則（モデルに教えていること）

- 書かれていないことを一般常識で補わない。
- 例外が結論を左右するなら、例外の条件が具体的に書かれているかを見る。
- 優先順位の高い規則で結論が決まるなら `CONFLICT` にしない。
- 「規則に当てはまらない」と「明示的に禁止されている」を区別する。禁止が明記されていれば `RESOLVED`。
- 承認・エスカレーションが規則として定義されていれば、それは知識の欠落ではない。
- シナリオに必要な属性値が示されていなければ `MISSING`（`missing_attribute`）。

## 5. アプリ側で必要な処理

モデルの出力は**信頼できない入力**として扱う。

1. **スキーマ検証**: `ModelOutput` と同型で検証する（Zod / Pydantic など）。失敗したら結果として保存しない。
2. **ID 検証**: `related_policies` が入力の `policies` に含まれるか確認する。含まれない ID が 1 つでもあれば
   `unsupported` として記録し、根拠としては使わない。
3. **リトライ**: JSON として不正なら 1 回だけ再試行する。それでも失敗したら **システム状態**
   （`MODEL_ERROR`）として扱い、5 分類には入れない。5 分類を汚さないこと。
4. **Rule Engine との突き合わせ**: 決定エンジンの判断とモデルの `status` が食い違ったら、**隠さず併記する**。
   どちらかを黙って採用しない。
5. **タイムアウト**: 推論が返らない場合も `MODEL_ERROR`。欠落として扱わない。

## 6. 推論エンドポイント

OpenAI 互換の `POST /v1/chat/completions`。

```json
{
  "model": "unsaid",
  "messages": [{ "role": "user", "content": "<system prompt>\n\n<input json>" }],
  "temperature": 0,
  "max_tokens": 512
}
```

- システムプロンプトは `prompts.build_prompt()` の出力をそのまま 1 メッセージで送る
  （role を分けてもよいが、学習時と形を揃えること）。
- `temperature` は 0。同じ入力に対して同じ出力になることを優先する。
- モデル名は配信時の設定に合わせる。学習済みアダプタを載せていないベースモデルを
  「学習済み」として表示しないこと。

## 7. 未決事項（先に決めたい）

1. **`structured` を入力に含めるか。**
   現行の生成器は原文テキストのみ（`structured` なし）で学習データを作っている。
   構造化条件を渡すとタスクは易しくなるが、Policy Parser の出力に依存する。
   現状は原文のみを推奨。切り替える場合は `build_dataset.py --structured` で再生成する。
2. **`scope` の粒度。** 現在は「返品」「利用延長」のような手続き名。
   業務領域まで含めるか（例: `EC 返品・返金 / 返品`）はアプリ側の設計に合わせたい。
3. **原文の粒度。** `policies[].text` に 1 条ずつ入れるか、段落ごとに入れるか。
   学習データは 1 条 = 1 文で作っている。段落を渡す場合は再学習が必要。
4. **複数規則の同時提示数。** 学習データは 2〜4 条。実データで 20 条を超える場合は、
   候補を絞ってからモデルに渡す（Rule Engine 側で適用候補を絞る）想定。

## 8. 変更履歴

| version | 変更 |
|---|---|
| v0.1 | 初版。5 分類、根拠 ID、確認質問。`structured` は予約フィールド |
