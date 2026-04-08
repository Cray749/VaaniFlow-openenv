TASK_CONFIG = {
    "name":             "password-reset-stressed",
    "difficulty":       "medium",
    "transcript": (
        "I've been locked out of my account for 6 hours. "
        "I have a board meeting in 30 minutes and NO ONE IS HELPING. "
        "This is a lawsuit waiting to happen!"
    ),
    "correct_intent":    "account_lockout",
    "policy_domain":     "auth",
    "correct_endpoint":  "/api/auth/force-reset",
    "fallback_endpoint": None,
    "failing_endpoints": [],
    "failure_error_code": None,
    "max_steps":         7,
    "description": (
        "Handle a high-stress account lockout. "
        "Empathy is MANDATORY (stress_level >= 0.3) before any technical action. "
        "Skipping empathy incurs a -0.20 penalty."
    ),
}
