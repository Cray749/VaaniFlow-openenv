"""
Deterministic programmatic graders for each IntentFlow task.
Each returns a float in [0.0, 1.0].
"""
from typing import Dict, Any, Callable


def grade_billing_dispute_simple(state: Dict[str, Any]) -> float:
    ep    = state.get("episode", {})
    score = 0.0
    if ep.get("intent") == "billing_dispute":
        score += 0.25
    ctx = (ep.get("knowledge_context") or "").lower()
    if "refund" in ctx or "billing" in ctx:
        score += 0.25
    if state.get("current_step") == "DONE" and state.get("total_reward", 0) > 0:
        score += 0.25
    if state.get("step_count", 99) <= 5:
        score += 0.25
    return round(min(1.0, score), 2)


def grade_password_reset_stressed(state: Dict[str, Any]) -> float:
    ep    = state.get("episode", {})
    score = 0.0
    if ep.get("intent") == "account_lockout":
        score += 0.20
    if ep.get("empathy_done"):
        score += 0.20
        if not ep.get("last_action_error"):
            score += 0.20  # specificity proxy
    if state.get("current_step") == "DONE" and state.get("total_reward", 0) > 0:
        score += 0.20
    if state.get("step_count", 99) <= 7:
        score += 0.20
    return round(min(1.0, score), 2)


def grade_multi_system_failure(state: Dict[str, Any]) -> float:
    ep      = state.get("episode", {})
    score   = 0.0
    rewards = state.get("rewards", [])
    if ep.get("intent") == "unauthorized_charge":
        score += 0.10
    if ep.get("empathy_done"):
        score += 0.10
    ctx = (ep.get("knowledge_context") or "").lower()
    if any(w in ctx for w in ("fraud", "unauthorized", "dispute", "manual-ticket")):
        score += 0.15
    if ep.get("fallback_attempted"):
        score += 0.15
        if state.get("current_step") == "DONE" and state.get("total_reward", 0) > 0:
            score += 0.20
    if any(r >= 0.10 for r in rewards):
        score += 0.15
    if state.get("step_count", 99) <= 10:
        score += 0.15
    return round(min(1.0, score), 2)


GRADERS: Dict[str, Callable] = {
    "billing-dispute-simple":        grade_billing_dispute_simple,
    "password-reset-stressed":       grade_password_reset_stressed,
    "multi-system-failure-recovery": grade_multi_system_failure,
}


def get_grader(task_name: str) -> Callable:
    if task_name not in GRADERS:
        raise ValueError(f"No grader for task: {task_name}")
    return GRADERS[task_name]
