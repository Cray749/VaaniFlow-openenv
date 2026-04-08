---
title: intentflow-env
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
license: mit
---

# IntentFlow OpenEnv

**Meta OpenEnv RL Challenge Submission**

IntentFlow is a multi-agent enterprise IT support simulation environment. An LLM agent resolves customer support tickets by navigating a deterministic 6-step pipeline with per-step rewards, empathy gating, RAG-based knowledge retrieval, safety validation, and self-healing fallback logic.

**Note:** The container exits after completing inference by design (non-server workload).
---

## Environment Overview

IntentFlow simulates the full lifecycle of a customer support ticket — from initial triage to API execution. It is designed around real enterprise operations: billing disputes, account lockouts, and fraud investigations.

The agent operates inside a **stateful episode** controlled by a ticket state machine. It must follow the pipeline in order or face penalties.

### Pipeline Steps

```
TRIAGE → EMPATHIZE (if stress≥0.3) → RETRIEVE → VALIDATE → EXECUTE → LEARN (on failure)
```

---

## Observation Space

Each `step()` returns a JSON observation:

| Field | Type | Description |
|---|---|---|
| `ticket_id` | `str` | Unique episode ID |
| `transcript` | `str` | Customer's raw text |
| `step_name` | `str` | Current required step |
| `stress_level` | `float [0,1]` | Deterministic urgency score |
| `intent` | `str\|null` | Filled after TRIAGE |
| `knowledge_context` | `str\|null` | Retrieved policy after RETRIEVE |
| `last_action_error` | `str\|null` | Error from last step, or null |
| `done` | `bool` | Episode terminal flag |

---

## Action Space

| action_type | payload fields |
|---|---|
| `route` | `intent` (string label) |
| `empathize` | `response` (text reflecting customer's specific issue) |
| `query_rag` | `keywords` (list of strings) |
| `validate` | `api_call` (endpoint), `confidence` (0–100) |
| `execute` | `api_call`, `parameters` (dict) |
| `report_failure` | `error_code`, `fallback_hint` |

---

## Tasks

| Task | Difficulty | Max Steps | Key Challenge |
|---|---|---|---|
| `billing-dispute-simple` | Easy | 5 | Correct routing + refund execution |
| `password-reset-stressed` | Medium | 7 | Mandatory empathy gate (stress≥0.3) |
| `multi-system-failure-recovery` | Hard | 10 | 404 injection + self-healing fallback |

---

## Reward Function

| Event | Reward |
|---|---|
| Correct intent classification | +0.20 |
| Wrong intent | -0.15 |
| Empathy triggered (stress≥0.3) | +0.15 to +0.25 |
| Empathy skipped (stress≥0.3) | -0.20 |
| RAG retrieves relevant policy | +0.15 |
| Validate with confidence≥75 | +0.10 |
| Execute correct action | +0.25 |
| Execute wrong/unsafe action | -0.30 |
| Graceful failure report | +0.15 |
| Fallback execute succeeds | +0.20 (next execute) |
| Blind retry after failure | -0.20 |
| Step limit exceeded | -0.10 |

---

## Setup & Usage

### Docker

```bash
docker build -t intentflow-env .
docker run -p 7860:7860 intentflow-env
```

### Running Inference

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4.1-mini"
export HF_TOKEN="your_token_here"
export ENV_BASE_URL="http://localhost:7860"

python inference.py
```

### Validate Submission

```bash
pip install openenv-core
openenv validate --url http://localhost:7860
```

---

## Baseline Performance

| Task | Model | Score |
|---|---|---|
| `billing-dispute-simple` | gpt-4.1-mini | ~0.85 |
| `password-reset-stressed` | gpt-4.1-mini | ~0.65 |
| `multi-system-failure-recovery` | gpt-4.1-mini | ~0.40 |
| **Average** | | **~0.63** |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/reset` | Start new episode `{"task_name": "..."}` |
| POST | `/step` | Take action `{"action": {...}}` |
| GET | `/state` | Full episode state snapshot |
| POST | `/close` | End episode |
