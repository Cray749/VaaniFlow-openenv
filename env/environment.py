"""
IntentFlow Core Environment
Implements OpenEnv interface: reset(), step(), state(), close()
"""

import uuid
from typing import Any, Dict, Optional, Tuple
from pydantic import BaseModel

from env.state_machine import StateMachine, EpisodeStep
from env.graders import get_grader


class Observation(BaseModel):
    ticket_id: str
    transcript: str
    step_name: str
    stress_level: float
    intent: Optional[str] = None
    knowledge_context: Optional[str] = None
    last_action_error: Optional[str] = None
    done: bool = False


class Reward(BaseModel):
    value: float
    reason: str


class IntentFlowEnv:
    """Stateful episode environment for enterprise support ticket resolution."""

    def __init__(self):
        self._sm: Optional[StateMachine] = None
        self._grader = None
        self._task_name: Optional[str] = None
        self._step_count = 0
        self._total_reward = 0.0
        self._rewards: list = []

    def reset(self, task_name: str = "billing-dispute-simple") -> Observation:
        from tasks import TASK_REGISTRY
        if task_name not in TASK_REGISTRY:
            raise ValueError(
                f"Unknown task '{task_name}'. Available: {list(TASK_REGISTRY.keys())}"
            )
        cfg = TASK_REGISTRY[task_name]
        self._task_name = task_name
        self._grader = get_grader(task_name)
        self._step_count = 0
        self._total_reward = 0.0
        self._rewards = []

        self._sm = StateMachine(cfg)
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        self._sm.ep["ticket_id"] = ticket_id

        return Observation(
            ticket_id=ticket_id,
            transcript=cfg["transcript"],
            step_name=EpisodeStep.TRIAGE.value,
            stress_level=self._sm.ep["stress_level"],
            done=False,
        )

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict]:
        if self._sm is None:
            raise RuntimeError("Call reset() first.")

        self._step_count += 1
        ep, r_val, reason, done = self._sm.transition(action)

        # Hard step-limit
        if self._step_count >= 15 and not done:
            r_val -= 0.10
            reason += " | Step limit."
            done = True

        self._total_reward = round(self._total_reward + r_val, 4)
        self._rewards.append(round(r_val, 2))

        obs = Observation(
            ticket_id=ep["ticket_id"],
            transcript=ep["transcript"],
            step_name=self._sm.current_step.value,
            stress_level=ep["stress_level"],
            intent=ep.get("intent"),
            knowledge_context=ep.get("knowledge_context"),
            last_action_error=ep.get("last_action_error"),
            done=done,
        )
        reward = Reward(value=round(r_val, 2), reason=reason)
        info = {
            "step": self._step_count,
            "total_reward": self._total_reward,
            "task": self._task_name,
        }
        return obs, reward, done, info

    def state(self) -> Dict:
        if self._sm is None:
            return {"status": "not_initialized"}
        return {
            "task": self._task_name,
            "step_count": self._step_count,
            "total_reward": self._total_reward,
            "current_step": self._sm.current_step.value,
            "episode": self._sm.ep,
            "rewards": self._rewards,
        }

    def close(self) -> None:
        self._sm = None
        self._grader = None
