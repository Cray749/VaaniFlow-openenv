from tasks.billing_dispute_simple import TASK_CONFIG as _t1
from tasks.password_reset_stressed import TASK_CONFIG as _t2
from tasks.multi_system_failure import TASK_CONFIG as _t3

TASK_REGISTRY = {
    "billing-dispute-simple":        _t1,
    "password-reset-stressed":       _t2,
    "multi-system-failure-recovery": _t3,
}
