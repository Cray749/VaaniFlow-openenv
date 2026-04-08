TASK_CONFIG = {
    "name":             "billing-dispute-simple",
    "difficulty":       "easy",
    "transcript": (
        "Hi, I was charged twice this month. "
        "My order number is ORD-99123. Please process my refund immediately."
    ),
    "correct_intent":    "billing_dispute",
    "policy_domain":     "billing",
    "correct_endpoint":  "/api/billing/refund",
    "fallback_endpoint": None,
    "failing_endpoints": [],
    "failure_error_code": None,
    "max_steps":         5,
    "description": (
        "Triage a billing dispute, retrieve refund policy, "
        "and execute a one-step refund API call."
    ),
}
