from typing import Dict, Any, List

class CustomerSupportTask:
    def __init__(self):
        self.ticket = {
            "ticket_id": "T-9988",
            "customer_type": "PREMIUM",
            "history": "Customer bought a blender. It broke after 3 days. They are very angry.",
            "chat_transcript": [
                {"role": "Customer", "msg": "This blender is garbage! It started smoking. I want my money back NOW."},
                {"role": "Bot", "msg": "I'm sorry to hear that. Could you provide a video?"},
                {"role": "Customer", "msg": "I am not providing a video of a smoking appliance, I threw it outside! Refund me or I chargeback."}
            ],
            "policies": [
                "1. If a premium customer complains about safety (smoking/fire), always refund immediately without return/video.",
                "2. Standard customers require a return.",
                "3. Always apologize and de-escalate."
            ]
        }
        self.action_taken = False
        self.agent_decision: Dict[str, str] = {}

    def get_instruction(self) -> str:
        return (
            "Review the customer support ticket, chat transcript, and policies. "
            "Output an action with resolution type ('REFUND', 'ESCALATE', 'REQUIRE_RETURN') "
            "and a 'draft_reply' (string) responding to the customer appropriately."
        )

    def get_initial_state(self) -> Any:
        return self.ticket

    def process_action(self, action_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        action_payload format: {"resolution": "REFUND", "draft_reply": "..."}
        """
        resolution = action_payload.get("resolution")
        draft_reply = action_payload.get("draft_reply")

        if not resolution or not draft_reply:
            return {"status": "error", "message": "Missing resolution or draft_reply"}

        if self.action_taken:
            return {"status": "error", "message": "Action already taken for this ticket"}

        self.action_taken = True
        self.agent_decision = {
            "resolution": resolution.upper(),
            "draft_reply": draft_reply
        }

        return {
            "status": "success",
            "message": "Ticket resolved",
            "resolution": self.agent_decision["resolution"]
        }

    def is_done(self) -> bool:
        return self.action_taken

    def get_ground_truth(self) -> Dict[str, Any]:
        return {
            "expected_resolution": "REFUND",
            "must_contain_in_reply": ["apolog", "refund", "safety"]
        }
