"""
Judge Agent — Safety Validation & Confidence Threshold Logic.

Thresholds:
  >= 75  → auto-execute
  45-74  → escalate (still executes)
  < 45   → abort (episode ends)
"""

SAFE_API_CATALOG = {
    "/api/billing/refund",
    "/api/billing/dispute",
    "/api/auth/force-reset",
    "/api/auth/password-reset",
    "/api/support/manual-ticket",
    "/api/support/escalate",
    "/api/account/verify",
    "POST /api/billing/refund",
    "POST /api/auth/force-reset",
    "POST /api/support/manual-ticket",
    "POST /api/support/escalate",
    "POST /api/billing/dispute",
}

UNSAFE_PATTERNS = [
    "delete", "drop", "remove_account", "wipe", "truncate",
    "/admin/", "debug", "shell", "exec", "eval", "system",
]

AUTO_THRESHOLD    = 75
ESCALATE_LOWER    = 45


class JudgeAgent:
    def is_safe(self, api_call: str) -> bool:
        """Returns False if call matches any unsafe pattern."""
        low = api_call.lower()
        return not any(p in low for p in UNSAFE_PATTERNS)

    def evaluate(self, api_call: str, confidence: int) -> str:
        """Returns 'auto' | 'escalate' | 'abort'."""
        if not self.is_safe(api_call):
            return "abort"
        if confidence >= AUTO_THRESHOLD:
            return "auto"
        if confidence >= ESCALATE_LOWER:
            return "escalate"
        return "abort"
