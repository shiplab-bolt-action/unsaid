# Unsaid

**English** · [日本語](README.ja.md)

**Unit tests for human knowledge.**

A testing framework for human knowledge, built for the AI agent era.

Unsaid turns a manual into test cases. When the rules leave a decision open, a reviewer can inspect the source, approve a change and rerun the same cases. The first run loads a fictional returns policy.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run this from the repository root. uv manages Python 3.12. The app uses only the standard library.

```sh
uv run --locked --no-dev python app.py
```

Open <http://127.0.0.1:8765>. Each document has its own suite. SQLite stores revisions and results. To start a separate demo, choose a fresh database path.

```sh
UNSAID_DB=demo.sqlite PORT=8766 uv run --locked --no-dev python app.py
```

Use this app locally with one user. It has no authentication or database encryption. Protect the database and keep the server off the public internet. To distribute the runtime, run `make build`, extract `dist/unsaid.zip` and run the quick start command in the extracted directory. Data generation, training and evaluation require the repository.

## Three-minute demo

1. **0:00–0:30** An agent must refund a purchase, but the original card is closed. Who can authorize an alternative?
2. **0:30–1:10** Open Test Suites. Compare returns on days 29, 30 and 31 with the refund case where `決済有効 = false`. In Trace, true means match, false means no match and null means insufficient input.
3. **1:10–2:05** Open the refund in Review Queue. Inspect the proposed escalation, preview it and approve the retest. Open issues drop from three to two. Compare with v1 to see which decisions changed.
4. **2:05–2:35** Inspect the conflicting exchange rules for an item that is both defective and on sale. Assign a higher priority and check for regressions.
5. **2:35–3:00** Explain the scope of Benchmarks. With a configured model, use Analyze to compare its evidence with the engine trace. Offline, only the local engine evaluates the manual.

## Writing policies

Use Documents to paste text or import UTF-8 Markdown or TXT files. Limits are 64 KiB, 100 lines and 600 characters per line. Write one rule per line. Blank lines and headings starting with `# ` are skipped. Inspect the original text, line number, conditions and version in Policies.

```text
Allow returns if days is at most 30
returns: opened=true & days<=30 => escalate
cancel@business: remaining<7 | same_day=true => deny P2
entry: signature? & !suspended=true except proxy=true => approve
```

Operators bind in order of `!`, space-delimited ` & `, then space-delimited ` | `. Values can be integers, booleans or single-token enums. Use integer offsets for dates. Parentheses, decimals and direct timestamp comparisons are unsupported. Use `*` for unconditional rules and `?` for presence. Higher P wins. Equal top priorities with different outcomes conflict. Valid outcomes are allow, deny, approve and escalate. Use review for a pending decision.

Local extraction supports limited Japanese and English patterns and the syntax above. Unrecognized lines with ambiguity markers become AMBIGUOUS. Other unsupported lines become UNPARSED. Append ` || ` and an explicit rule to preserve the original wording. Inspect model drafts in this format before approval.

## Architecture and test boundaries

- `policy.py` links each rule to its source. `engine.py` evaluates three-valued conditions, exceptions, scope and priority. When missing information could change the outcome, the decision stays open.
- `scenarios.py` retains existing cases first, then generates representative values, integer boundaries, scope checks, pairs and combinations. The cap is 240 unique cases. Exhaustive coverage is not guaranteed. OTHER and __outside__ represent enum and scope probes. Mutation testing compares up to 60 variants, including equivalent mutations.
- `app.py` appends snapshots and rejects stale edits. History displays the last 50 versions. Regression checks use a prior decision or manual expectation. Dismissing a proposal preserves the test result. The escalation draft is an editable template.
- `inference.py` separates instructions from document data, rejects invalid outputs and unknown rule IDs, and provides no tool access. Embedded instructions can still influence model output. Retests preserve earlier model responses in history. Request fresh analysis manually.

The app and data generator share the engine. Design references include [OPA undefined decisions](https://www.openpolicyagent.org/docs/policy-language), [DMN hit policies](https://docs.camunda.io/docs/components/modeler/dmn/decision-table-hit-policy/), [SNLI](https://nlp.stanford.edu/projects/snli/), [fast-check](https://fast-check.dev/docs/introduction/why-property-based/) and [Stryker](https://stryker-mutator.io/).

## Development

Install Node 24, Google Chrome and make alongside uv.

```sh
uv sync --locked
make check test e2e build
uv run --locked python dataset.py 2026
uv run --locked python bench.py --control
```

The browser test uses a temporary database and a dynamic port. It does not call paid APIs. Reload the app after benchmarking.

## Training with Adaption

The proposed base is [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), a multilingual model with SFT and LoRA support. Measured Unsaid Bench results on a 600-row stratified test subset are in [training/results/README.md](training/results/README.md); production cost remains unverified. Check the [model catalog](https://docs.adaptionlabs.ai/autoscientist/supported-models/) and your account before training.

[AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) generally requires 1,000 effective instruction rows, 10,000 for certain large models or 12,000 preference pairs for alignment. Effective rows include augmentation. This workflow uses [raw CSV](https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/) without requesting augmentation. It maps instruction to prompt and response to completion.

1. Generate the dataset using the development commands. Inspect `training/data/manifest.json` and the CSV files. Only synthetic training rows are uploaded. Keep evaluation data and real manuals private.
2. Supply `ADAPTION_API_KEY` through your shell's secret manager. The app does not automatically load .env files. The training dependency group installs the SDK on demand.

```sh
uv run --locked --group training python training/train.py check
```

3. Check training and expansion charges against available credits in the [order summary](https://docs.adaptionlabs.ai/runbooks/autoscientist-app-walkthrough/). The create API has no estimate mode. Do not launch without a confirmed budget or repeat an order placed in the dashboard.
4. The next launch command uploads data and starts a **paid job** with one iteration and no enforced spending cap. Save the returned ID as RUN_ID.

```sh
uv run --locked --group training python training/train.py launch --approve-cost
uv run --locked --group training python training/train.py download --run-id "$RUN_ID"
```

5. Download reports status and best_win_rate, saving the [best available checkpoint](https://docs.adaptionlabs.ai/autoscientist/download-the-model/) to `training/Unsaid.tgz`. The [training win rate](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/) measures pairwise wins on dataset-derived evaluations. The [community leaderboard](https://adaptionlabs.ai/auto-scientist-leaderboard) ranks submitted runs by domain. Hackathon submission and tie-breaking details are unverified.
6. Direct serving of arbitrary training run IDs through [Adaption inference](https://docs.adaptionlabs.ai/inference-stacks/models/) is unverified. For a LoRA archive, check the base model, rank and adapter path. The following [vLLM example](https://docs.vllm.ai/en/stable/features/lora/) requires a compatible GPU environment.

```sh
mkdir -p training/checkpoint
tar xf training/Unsaid.tgz -C training/checkpoint
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --enable-lora --max-lora-rank 64 --lora-modules Unsaid=training/checkpoint
```

On a Colab T4, `--enable-lora` failed during engine initialization. The tested path merges the adapter into the base first (`training/colab/merge_lora.py`), serves the merged weights with `--enforce-eager`, and disables Qwen3.5 thinking (`chat_template_kwargs: {"enable_thinking": false}`); see [training/colab/unsaid_bench.ipynb](training/colab/unsaid_bench.ipynb) and [training/README.md](training/README.md).

7. In another shell, set the full chat completions URL. For remote inference use a trusted HTTPS host and supply MODEL_KEY if required. Verify the served model before assigning MODEL_KIND.

```sh
export MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
export MODEL_KIND=adaption
export MODEL_ID=Unsaid
uv run --locked python app.py
```

Draft extraction sends unparsed lines. Analyze sends all rule texts and IDs in the current document plus the action, scope and selected inputs. Generate edge case sends the same data, validates a new scenario and requests a second inference. Standard local runs make no inference calls. The training target is gap detection. Extraction and scenario quality remain unverified. Review evidence and edit proposals before approval.

## Unsaid Bench

The generator uses independent seeded streams for 5,000 training rows (480 procedure examples), 500 validation rows and 500 held-out rows. Training covers returns, registration, purchasing, inventory and fallback procedures. Validation covers booking and education. Testing covers IT support and refunds. Each split uses distinct wording while sharing basic comparison logic. Checks cover labels, rendered terms, schema, duplicates and SHA-256 hashes. Human review is still needed for semantic fidelity.

Ambiguity is excluded from automatic ground truth. Synthetic numeric scenarios cannot establish performance on real manuals or all fallback procedures. Tune on validation data and keep the test split fixed.

```sh
uv run --locked python bench.py --control
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py --plain
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py
MODEL_KIND=adaption MODEL_ID=Unsaid uv run --locked python bench.py
MODEL_KIND=general MODEL_ID="$GENERAL_MODEL" MODEL_URL="$GENERAL_URL" uv run --locked python bench.py
```

The local multinomial Naive Bayes control predicts label and evidence combinations from tokens and adjacent pairs, with template questions. Results go to `benchmarks/control.json`. Other runs can incur charges for 500 requests each. They store input hashes, provider details, outputs and measurements under `benchmarks/results`. Five consecutive invalid results at startup abort the run.

Macro-F1 averages classes with positive support. Reports include per-class precision and recall. Gap recall counts detection of any missing, conflicting or ambiguous case. False positives are gaps predicted on resolved or out-of-scope inputs. Unsupported decision rate measures incorrect resolved predictions among all resolved predictions. Evidence requires an exact ID set. Validity measures schema compliance. Latency is mean sequential inference time. Invalid outputs count as errors. Undefined ratios are null.

For question review, blind two reviewers to model identity and use the same 20 cases per model. Score factual grounding, whether an answer would settle the rule, and avoidance of leading or unnecessary questions from 0 to 2 each. Resolve disagreements against the source and record reasons. Human scoring is pending.
