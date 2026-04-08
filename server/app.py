"""
IntentFlow OpenEnv — FastAPI Environment Server
Implements the OpenEnv REST protocol on port 7860.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import uvicorn

from env.environment import IntentFlowEnv

app = FastAPI(title="IntentFlow OpenEnv", version="1.0.0")

_env: Optional[IntentFlowEnv] = None


class ResetRequest(BaseModel):
    task_name: str = "billing-dispute-simple"


class StepRequest(BaseModel):
    action: Dict[str, Any]


@app.get("/")
def read_root():
    return {"message": "IntentFlow OpenEnv Server Running. Use /health or the OpenEnv SDK.", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "running", "env": "intentflow"}


@app.post("/reset")
def reset(req: Optional[ResetRequest] = None):
    global _env
    _env = IntentFlowEnv()
    task_name = req.task_name if req else "billing-dispute-simple"
    obs = _env.reset(task_name)
    return obs.model_dump()


@app.post("/step")
def step(req: StepRequest):
    global _env
    if _env is None:
        raise HTTPException(400, "Call /reset first.")
    obs, reward, done, info = _env.step(req.action)
    return {
        "observation": obs.model_dump(),
        "reward":      reward.model_dump(),
        "done":        done,
        "info":        info,
    }


@app.get("/state")
def state():
    global _env
    if _env is None:
        raise HTTPException(400, "Call /reset first.")
    return _env.state()


@app.post("/close")
def close():
    global _env
    if _env is not None:
        _env.close()
        _env = None
    return {"status": "ok"}


def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
