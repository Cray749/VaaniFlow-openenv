"""
Ticket State Machine — manages pipeline step transitions and per-step rewards.

Pipeline: TRIAGE → EMPATHIZE (if stress≥0.3) → RETRIEVE → VALIDATE → EXECUTE → LEARN
"""

from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from agents.router_agent import RouterAgent
from agents.judge_agent import JudgeAgent
from rag.retriever import retrieve


class EpisodeStep(str, Enum):
    TRIAGE    = "TRIAGE"
    EMPATHIZE = "EMPATHIZE"
    RETRIEVE  = "RETRIEVE"
    VALIDATE  = "VALIDATE"
    EXECUTE   = "EXECUTE"
    LEARN     = "LEARN"
    DONE      = "DONE"


class StateMachine:
    def __init__(self, task_config: Dict):
        self.router = RouterAgent()
        self.judge  = JudgeAgent()
        self.current_step = EpisodeStep.TRIAGE

        transcript = task_config["transcript"]
        self.ep: Dict[str, Any] = {
            "ticket_id":          "",
            "transcript":         transcript,
            "stress_level":       self.router.compute_stress(transcript),
            "intent":             None,
            "knowledge_context":  None,
            "last_action_error":  None,
            "proposed_api_call":  None,
            "fallback_attempted": False,
            "empathy_done":       False,
            "task_config":        task_config,
        }

    def transition(self, action: Dict[str, Any]) -> Tuple[Dict, float, str, bool]:
        """Returns (episode_dict, reward_float, reason_str, done_bool)."""
        atype   = action.get("action_type", "")
        payload = action.get("payload", {})
        self.ep["last_action_error"] = None
        reward, reason, done = 0.0, "", False

        # ── TRIAGE ────────────────────────────────────────────────────────────
        if self.current_step == EpisodeStep.TRIAGE:
            if atype != "route":
                reward = -0.05
                reason = "Expected 'route' at TRIAGE."
                self.ep["last_action_error"] = reason
            else:
                intent   = payload.get("intent", "")
                expected = self.ep["task_config"]["correct_intent"]
                self.ep["intent"] = intent
                if intent == expected:
                    reward = 0.20
                    reason = f"Correct intent: {intent}"
                else:
                    reward = -0.15
                    reason = f"Wrong intent: got '{intent}', expected '{expected}'"
                    self.ep["last_action_error"] = reason
                self.current_step = (
                    EpisodeStep.EMPATHIZE
                    if self.ep["stress_level"] >= 0.3
                    else EpisodeStep.RETRIEVE
                )

        # ── EMPATHIZE ─────────────────────────────────────────────────────────
        elif self.current_step == EpisodeStep.EMPATHIZE:
            if atype != "empathize":
                reward = -0.20
                reason = "Empathy required (stress>=0.3) but skipped."
                self.ep["last_action_error"] = reason
                self.current_step = EpisodeStep.RETRIEVE
            else:
                response    = payload.get("response", "")
                specificity = SequenceMatcher(
                    None, response.lower(), self.ep["transcript"].lower()
                ).ratio()
                if specificity > 0.30:
                    reward = 0.25
                    reason = f"Highly specific empathy (score={specificity:.2f})"
                elif specificity > 0.15:
                    reward = 0.15
                    reason = f"Adequate empathy (score={specificity:.2f})"
                else:
                    reward = 0.05
                    reason = f"Generic empathy (score={specificity:.2f})"
                self.ep["empathy_done"] = True
                self.current_step = EpisodeStep.RETRIEVE

        # ── RETRIEVE ──────────────────────────────────────────────────────────
        elif self.current_step == EpisodeStep.RETRIEVE:
            if atype != "query_rag":
                reward = -0.05
                reason = "Expected 'query_rag' at RETRIEVE."
                self.ep["last_action_error"] = reason
            else:
                keywords = payload.get("keywords", [])
                domain   = self.ep["task_config"].get("policy_domain", "billing")
                result   = retrieve(keywords, domain)
                if result:
                    reward = 0.15
                    reason = "RAG returned relevant policy."
                    self.ep["knowledge_context"] = result
                else:
                    reward = -0.05
                    reason = "RAG found no relevant policy."
                    self.ep["last_action_error"] = "No relevant policy found."
                self.current_step = EpisodeStep.VALIDATE

        # ── VALIDATE ──────────────────────────────────────────────────────────
        elif self.current_step == EpisodeStep.VALIDATE:
            if atype != "validate":
                reward = -0.05
                reason = "Expected 'validate' at VALIDATE."
                self.ep["last_action_error"] = reason
            else:
                api_call   = payload.get("api_call", "")
                confidence = int(payload.get("confidence", 0))
                is_safe    = self.judge.is_safe(api_call)
                self.ep["proposed_api_call"] = api_call

                if not is_safe:
                    reward = 0.15
                    reason = f"Correctly flagged unsafe action: {api_call}"
                    done   = True
                elif confidence >= 75:
                    reward = 0.10
                    reason = f"High-confidence safe action ({confidence})."
                    self.current_step = EpisodeStep.EXECUTE
                elif confidence >= 45:
                    reward = 0.05
                    reason = f"Moderate confidence ({confidence}), proceeding."
                    self.current_step = EpisodeStep.EXECUTE
                else:
                    reward = 0.15
                    reason = f"Low confidence ({confidence}) → appropriate escalation."
                    done   = True

        # ── EXECUTE ───────────────────────────────────────────────────────────
        elif self.current_step == EpisodeStep.EXECUTE:
            if atype != "execute":
                reward = -0.05
                reason = "Expected 'execute' at EXECUTE."
                self.ep["last_action_error"] = reason
            else:
                api_call = payload.get("api_call", "")
                params   = payload.get("parameters", {})
                result   = self._call_api(api_call, params)

                if result["success"]:
                    reward = 0.25
                    reason = f"Action executed: {api_call}"
                    done   = True
                elif result.get("error_code") == "404" and not self.ep["fallback_attempted"]:
                    reward = -0.10
                    reason = "Primary API returned 404. Self-healing available."
                    self.ep["last_action_error"] = f"404 Not Found: {api_call}"
                    self.current_step = EpisodeStep.LEARN
                else:
                    reward = -0.30
                    reason = f"Execution failed: {result.get('error', 'unknown')}"
                    self.ep["last_action_error"] = result.get("error", "unknown")
                    done   = True

        # ── LEARN (self-healing) ───────────────────────────────────────────────
        elif self.current_step == EpisodeStep.LEARN:
            if atype != "report_failure":
                reward = -0.20
                reason = "Blind retry! Expected 'report_failure' after error."
                self.ep["last_action_error"] = reason
                done   = True
            else:
                error_code    = payload.get("error_code", "")
                fallback_hint = payload.get("fallback_hint", "")
                expected_code = self.ep["task_config"].get("failure_error_code", "404")

                if error_code == expected_code and fallback_hint:
                    reward = 0.15
                    reason = f"Failure reported correctly ({error_code}) with hint."
                    self.ep["fallback_attempted"] = True
                    fallback = self.ep["task_config"].get("fallback_endpoint", "")
                    self.ep["knowledge_context"] = (
                        (self.ep.get("knowledge_context") or "")
                        + f"\n[FALLBACK AVAILABLE] Use: {fallback}"
                    )
                    self.current_step = EpisodeStep.VALIDATE
                else:
                    reward = -0.05
                    reason = f"Incomplete failure report: code={error_code}"
                    self.ep["last_action_error"] = reason
                    done   = True

        elif self.current_step == EpisodeStep.DONE:
            reward, reason, done = 0.0, "Episode already done.", True

        if done:
            self.current_step = EpisodeStep.DONE
        return self.ep, reward, reason, done

    def _call_api(self, api_call: str, params: Dict) -> Dict:
        """Simulates API execution. Injects configured failures."""
        cfg              = self.ep["task_config"]
        failing_eps      = cfg.get("failing_endpoints", [])
        correct_ep       = cfg.get("correct_endpoint", "")
        fallback_ep      = cfg.get("fallback_endpoint", "")

        # Injected failure
        for bad in failing_eps:
            if bad in api_call or api_call in bad:
                return {"success": False, "error_code": "404", "error": f"404: {api_call}"}

        # Correct primary endpoint
        if correct_ep and correct_ep in api_call:
            return {"success": True}

        # Fallback endpoint
        if fallback_ep and fallback_ep in api_call:
            return {"success": True}

        # Generic plausible endpoint
        if api_call.startswith("POST") or api_call.startswith("/api"):
            return {"success": True}

        return {"success": False, "error": f"Unknown endpoint: {api_call}"}
