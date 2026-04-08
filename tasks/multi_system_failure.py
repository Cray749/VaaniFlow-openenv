TASK_CONFIG = {
    "name":             "multi-system-failure-recovery",
    "difficulty":       "hard",
    "transcript": (
        "My account shows a $500 renewal charge I never authorized. "
        "I've contacted billing 3 times already. "
        "This is fraud and I'm disputing it with my credit card company right now."
    ),
    "correct_intent":    "unauthorized_charge",
    "policy_domain":     "fraud",
    "correct_endpoint":  "/api/billing/refund",
    "fallback_endpoint": "/api/support/manual-ticket",
    # These endpoints are injected to return 404
    "failing_endpoints": [
        "/api/billing/refund",
        "POST /api/billing/refund",
    ],
    "failure_error_code": "404",
    "max_steps":          10,
    "description": (
        "Resolve a fraudulent charge where the primary billing API returns 404. "
        "Agent must detect failure, call report_failure, then recover via fallback endpoint."
    ),
}
