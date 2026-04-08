"""
Router Agent — Deterministic Stress Detection & Intent Taxonomy.
Formula: stress = min(1.0, keyword_matches * 0.2)
"""

STRESS_KEYWORDS = {
    "lawsuit", "unacceptable", "furious", "fraud",
    "never authorized", "no one is helping", "hours",
    "immediately", "escalate", "worst", "disgusting",
    "charged", "horrible", "terrible", "outraged", "angry",
    "board meeting", "credit card", "dispute",
}

INTENT_TAXONOMY = [
    "billing_dispute", "account_lockout", "unauthorized_charge",
    "service_outage", "refund_request", "password_reset",
    "subscription_cancel", "technical_support", "data_breach_report",
    "compliance_inquiry", "onboarding_issue", "feature_request",
    "contract_dispute", "hardware_failure", "software_bug",
    "escalation_request",
]


class RouterAgent:
    def compute_stress(self, transcript: str) -> float:
        """O(n) hash-set lookup. Returns scalar in [0.0, 1.0]."""
        text = transcript.lower()
        matches = sum(1 for kw in STRESS_KEYWORDS if kw in text)
        return round(min(1.0, matches * 0.2), 2)

    def is_valid_intent(self, intent: str) -> bool:
        return intent in INTENT_TAXONOMY
