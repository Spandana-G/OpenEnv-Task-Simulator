from typing import Any, Dict, Optional, Union
from pydantic import BaseModel, Field


class Observation(BaseModel):
    """
    Represents the state observation returned to the agent.
    """
    task_id: str
    instruction: str
    data: Any
    history: list[Dict[str, Any]] = Field(default_factory=list)


class Action(BaseModel):
    """
    Represents an action taken by the agent.
    """
    action_type: str
    payload: Dict[str, Any]


class Reward(BaseModel):
    """
    Represents the reward returned to the agent.
    """
    value: float = Field(ge=0.0, le=1.0)
    reason: str


class EnvironmentState(BaseModel):
    """
    Internal state tracking for the environment.
    """
    task_id: Optional[str] = None
    step_count: int = 0
    max_steps: int = 10
    is_done: bool = False
    current_score: float = 0.0
    internal_data: Any = None
    action_history: list[Action] = Field(default_factory=list)
