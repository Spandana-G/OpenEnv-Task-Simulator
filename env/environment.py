from typing import Tuple, Dict, Any, Optional
from pydantic import ValidationError

from .models import Observation, Action, Reward, EnvironmentState
from .tasks.email_triage import EmailTriageTask
from .tasks.data_cleaning import DataCleaningTask
from .tasks.customer_support import CustomerSupportTask
from .graders.task_graders import TaskGraders

class RealWorldEnv:
    """
    OpenEnv implementation for real-world tasks.
    """
    def __init__(self):
        self._state = EnvironmentState()
        self.task_instance = None
        self.tasks = {
            "email_triage": EmailTriageTask,
            "data_cleaning": DataCleaningTask,
            "customer_support": CustomerSupportTask
        }
    
    def reset(self, task_id: str = "email_triage") -> Observation:
        """
        Resets the environment to a specific task.
        """
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not found. Available tasks: {list(self.tasks.keys())}")
            
        self.task_instance = self.tasks[task_id]()
        self._state = EnvironmentState(
            task_id=task_id,
            max_steps=10 if task_id != "email_triage" else 10,
            internal_data=self.task_instance.get_initial_state()
        )
        
        return Observation(
            task_id=self._state.task_id,
            instruction=self.task_instance.get_instruction(),
            data=self._state.internal_data,
            history=[]
        )

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Applies an action to the environment.
        """
        if self._state.is_done:
            return self._build_obs(), Reward(value=0.0, reason="Episode already done"), True, {"error": "Episode already done"}

        self._state.step_count += 1
        
        # 1. Parse and validate action
        try:
            parsed_action = Action(**action)
            self._state.action_history.append(parsed_action)
        except ValidationError as e:
            return self._build_obs(), Reward(value=0.0, reason=f"Invalid action format: {str(e)}"), False, {"error": "validation_error"}

        # 2. Process action in task
        result = self.task_instance.process_action(parsed_action.payload)
        self._state.internal_data = self.task_instance.get_initial_state()
        
        # 3. Step-wise reward & penalty logic
        step_reward_value = 0.0
        reason = result.get("message", "Action processed")
        
        if result.get("status") == "error":
            step_reward_value = 0.0 # Penalty for invalid task logic
            reason = f"Error: {result.get('message')}"
        else:
            step_reward_value = 0.1 # Small reward for a valid step

        # Check loop / step limit
        if self._state.step_count >= self._state.max_steps:
            self._state.is_done = True
            reason += " | Max steps reached"
            step_reward_value = 0.0
            
        # Check task completion
        if self.task_instance.is_done():
            self._state.is_done = True
            # Grade the final result
            final_score = self._grade_task()
            step_reward_value = final_score
            reason += f" | Task completed. Final Score: {final_score}"

        reward = Reward(value=min(1.0, max(0.0, step_reward_value)), reason=reason)
        
        info = {
            "step": self._state.step_count,
            "result": result
        }

        return self._build_obs(), reward, self._state.is_done, info

    def state(self) -> EnvironmentState:
        """
        Returns the internal state of the environment.
        """
        return self._state

    def _build_obs(self) -> Observation:
        return Observation(
            task_id=self._state.task_id,
            instruction=self.task_instance.get_instruction(),
            data=self._state.internal_data,
            history=[a.model_dump() for a in self._state.action_history]
        )

    def _grade_task(self) -> float:
        task_id = self._state.task_id
        ground_truth = self.task_instance.get_ground_truth()
        
        if task_id == "email_triage":
            return TaskGraders.grade_email_triage(self.task_instance.processed_emails, ground_truth)
        elif task_id == "data_cleaning":
            return TaskGraders.grade_data_cleaning(self.task_instance.cleaned_data, ground_truth)
        elif task_id == "customer_support":
            return TaskGraders.grade_customer_support(self.task_instance.agent_decision, ground_truth)
        return 0.0
