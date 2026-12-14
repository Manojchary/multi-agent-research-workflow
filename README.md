# Multi Agent Research Workflow

## Summary

This Python 3.11 project answers questions over a 40-document fictional employee handbook. A planner coordinates BM25 retrieval, cited summarization, claim verification, and one optional reflection pass. It writes structured per-question results and aggregate evaluation reports for 150 questions. The offline test and `--dry-run` paths use an in-process scripted model client and `InMemoryBus`; the live path uses Gemini through `google-genai`.

## Mermaid architecture diagram

```mermaid
flowchart LR
  Q[Question] --> P[Planner loop]
  P -->|retrieve request| B[Message bus]
  B --> R[Retrieval specialist]
  R -->|BM25 passages| P
  P -->|summarize request| B
  B --> S[Summarization specialist]
  S -->|cited summary| P
  P -->|draft and verify| V[Verification specialist]
  V --> P
  P --> A[Validated answer / RunRecord]
  P -. live model calls .-> G[Gemini]
  B -. optional transport .-> PS[Google Pub/Sub]
```

## Reflection loop diagram

```mermaid
flowchart TD
  D[Draft answer] --> V{All claims supported?}
  V -->|yes| A[Return answered]
  V -->|no, first failure| R[One reflection pass with unsupported claims]
  R --> D2[Revise answer once]
  D2 --> V2{Re-verify}
  V2 -->|pass| A
  V2 -->|fail| F[Return verification_failed]
```

## Agent and tool table with read/write column

| Agent/tool | Purpose | Reads | Writes |
|---|---|---|---|
| Planner | Bounded coordination, drafting, reflection | Question, specialist outputs, model response | Subtask requests, Answer, RunRecord |
| Retrieval specialist | BM25 top-k search | Query, corpus | RetrievalResult with passages and scores |
| Summarization specialist | Evidence summary with citations | Query, retrieved passages | Summary |
| Verification specialist | Per-claim support check | Claims, retrieved passages | Verdict |
| InMemoryBus / PubSubBus | Deliver specialist requests and responses | Topic, ID, payload | Message delivery; duplicate IDs are dropped per topic |
| Baseline | One-call comparison | Question, first `top_k` corpus documents | Answer and RunRecord |

## Design decisions and tradeoffs

- The app's public inputs and outputs use Pydantic v2 models. Specialist functions validate tool inputs and return serialized Pydantic outputs; bus errors use a typed `ToolError` envelope.
- The live planner uses Gemini's native function-call interface to produce its schema-shaped `Answer`; a deterministic state machine dispatches specialist requests through the configured message bus.
- The planner uses an explicit bounded coordinator loop rather than delegating control to an orchestration framework. Google ADK `LlmAgent` objects are exposed for the three specialist tools when ADK is installed; the testable coordinator invokes the same typed specialist functions directly.
- The baseline and agent path receive the same document-count budget (`top_k`). The baseline receives the first `top_k` corpus records, while the agent path retrieves the best `top_k` by BM25. This isolates retrieval and coordination differences but can disadvantage the baseline if corpus order is poor.
- The dry-run's `ScriptedClient` returns fixture gold answers by question ID. Its metrics validate output generation, schema flow, and aggregation only; they are not model accuracy results. Use a configured Gemini key for a real comparison.
- Pub/Sub topic and subscription provisioning is deployment-owned. The included adapter uses a blocking publish acknowledgement with the configured timeout; subscriber lifecycle and cloud delivery are not exercised in offline tests.
- Retries apply only to timeout, 429, and 5xx failures. Auth, invalid requests, and other statuses fail immediately. Model output validation gets one repair generation.
- The corpus and gold labels are authored synthetic examples, not a policy source of truth.

## Setup

Requires Python 3.11. Create and activate a virtual environment, then install pinned packages:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` for the Streamlit app; the app maps it to the existing config module's `GOOGLE_API_KEY` setting at runtime. Direct evaluation commands use `GOOGLE_API_KEY`. The offline commands do not require credentials.

One offline demonstration run:

```powershell
python scripts/demo.py
```

## Environment variables table

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `gemini-3.8-flash` | Gemini model name |
| `GEMINI_API_KEY` | empty | Streamlit app key; set locally or in Streamlit Cloud secrets |
| `GOOGLE_API_KEY` | empty | Gemini API credential |
| `API_TIMEOUT_SECONDS` | `10` | Deadline for each external call |
| `STEP_LIMIT` | `6` | Maximum specialist-loop steps per question |
| `TOP_K` | `5` | Retrieval and baseline evidence budget |
| `RETRY_COUNT` | `2` | Retries for timeout, HTTP 429, and HTTP 5xx only |
| `BUS_TYPE` | `memory` | `memory` or `pubsub` |
| `GCP_PROJECT` | empty | Required when selecting Pub/Sub |
| `CORPUS_PATH` | `data/corpus.jsonl` | Corpus file setting |
| `LOG_LEVEL` | `INFO` | Python logging level |

## .env.example

```dotenv
MODEL_NAME=gemini-3.8-flash
GEMINI_API_KEY=
GOOGLE_API_KEY=
API_TIMEOUT_SECONDS=10
STEP_LIMIT=6
TOP_K=5
RETRY_COUNT=2
BUS_TYPE=memory
GCP_PROJECT=
CORPUS_PATH=data/corpus.jsonl
LOG_LEVEL=INFO
```

## Test command

```powershell
python -m pytest --cov=config --cov=schemas --cov=reliability --cov=messaging --cov=retrieval --cov=agents --cov=planner --cov=baseline --cov-report=term-missing
```

Most recent run: **268 passed**, **83% total coverage**. The total covers the listed workflow modules. The available interpreter in this workspace was Python 3.13; Python 3.11 is the documented target.

## Evaluation command

```powershell
python scripts/evaluate.py
```

This makes live Gemini requests and replaces `eval/results.json` and `eval/report.md` with generated results.

## Dry-run command

```powershell
python scripts/evaluate.py --dry-run
```

For a quick subset, append `--limit 10`. Dry-run results are scripted fixture results, not a model benchmark.

## Results

<!-- EVAL_RESULTS_START -->
# Evaluation report

Mode: **dry-run scripted fixture**
Questions: **150**

| Metric | Multi-agent | Baseline |
|---|---:|---:|
| Answer correctness | 1.000 | 1.000 |
| Citation precision | 1.000 | 1.000 |
| Citation recall | 1.000 | 1.000 |
| Abstention accuracy | 1.000 | 1.000 |
| Mean latency (seconds) | 0.001 | 0.000 |

Reflection rescue rate: **0.000** (0 rescued)

## By question type

| Type | Count | Multi-agent accuracy | Baseline accuracy |
|---|---:|---:|---:|
| abstain | 15 | 1.000 | 1.000 |
| multi-hop | 45 | 1.000 | 1.000 |
| numeric | 45 | 1.000 | 1.000 |
| single-hop-compare | 45 | 1.000 | 1.000 |

<!-- EVAL_RESULTS_END -->

<!-- TEST_RESULTS_START -->
Pytest: **268 passed**. Coverage: **83%** across `config`, `schemas`, `reliability`, `messaging`, `retrieval`, `agents`, `planner`, and `baseline`. Run on the available Python 3.13 interpreter; Python 3.11 target remains unverified in this workspace.
<!-- TEST_RESULTS_END -->

## Limitations

- The overlap verifier is a simple lexical check and can miss entailment, negation, or subtle numeric mismatches.
- Synthetic questions use a scripted gold-keyed fixture in offline mode, so dry-run scores cannot support an accuracy claim.
- The current direct coordinator path exercises typed specialist tools. A complete ADK-managed runtime/session lifecycle is not included.
- Pub/Sub infrastructure setup, live cloud delivery, and live Gemini quality were not evaluated offline.
- A one-question live Gemini smoke attempt reached the API but received repeated 503/504 responses; no full live evaluation was run.
- Streamlit Community Cloud deployment is pending account authorization and secret configuration.
- Baseline evidence is corpus-order selected to keep the supplied document budget comparable, not to provide an independently tuned baseline retrieval system.

## Next steps

- Run repeated live evaluations with fixed model versions, record token/cost data, and manually audit a sample of answers and citations.
- Replace lexical verification with calibrated evidence entailment and adversarial tests.
- Provision Pub/Sub resources and add a cloud integration test with a disposable project.
- Add confidence intervals and paired significance tests for the agent versus baseline comparison.

## Deploy

1. This project is in the public GitHub repository [Manojchary/multi-agent-research-workflow](https://github.com/Manojchary/multi-agent-research-workflow). The local `.env` file is ignored and must not be committed.
2. In Streamlit Community Cloud, create a new app and select this repository, the `main` branch, and `app_ui.py` as the main file.
3. In the app's secrets settings, add `GEMINI_API_KEY = "your-rotated-key"`. Do not add the key to source files or a committed secrets file.
4. Select Python 3.11 in the advanced settings, save, and deploy.

Deployed app: [Open the Streamlit app](https://multi-agent-research-workflow-mmehpr92hhnvpa6wscvfmt.streamlit.app/)
