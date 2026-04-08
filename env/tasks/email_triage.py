from typing import Dict, Any, List

class EmailTriageTask:
    def __init__(self):
        self.emails = [
            {"id": "e1", "sender": "marketing@newsletter.com", "subject": "Exclusive Offers Just For You!", "body": "Don't miss out on our 50% discount."},
            {"id": "e2", "sender": "vip.client@company.com", "subject": "URGENT: Server Down", "body": "Our production server is unreachable. Please help immediately."},
            {"id": "e3", "sender": "customer99@gmail.com", "subject": "Question about my order", "body": "When will my order #4451 ship? It's been a week."},
            {"id": "e4", "sender": "sales@software-vendor.com", "subject": "Boost your productivity", "body": "Our new tool will increase team velocity by 200%. Let's chat."}
        ]
        self.remaining_emails = list(self.emails)
        self.processed_emails: Dict[str, Dict[str, str]] = {}

    def get_instruction(self) -> str:
        return "Classify the incoming emails into categories: SPAM, SUPPORT, SALES, or URGENT. Assign priority: LOW, MEDIUM, or HIGH."

    def get_initial_state(self) -> Any:
        return {"inbox": self.remaining_emails}

    def process_action(self, action_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        action_payload format: {"email_id": "e1", "category": "SPAM", "priority": "LOW"}
        """
        email_id = action_payload.get("email_id")
        category = action_payload.get("category")
        priority = action_payload.get("priority")

        if not email_id or not category or not priority:
            return {"status": "error", "message": "Missing email_id, category, or priority"}

        # Validate email exists in remaining
        email_to_remove = next((e for e in self.remaining_emails if e["id"] == email_id), None)
        if not email_to_remove:
            return {"status": "error", "message": f"Email {email_id} not found in remaining inbox"}

        self.remaining_emails.remove(email_to_remove)
        self.processed_emails[email_id] = {
            "category": category.upper(),
            "priority": priority.upper()
        }

        return {
            "status": "success",
            "message": f"Successfully processed email {email_id}",
            "remaining_count": len(self.remaining_emails)
        }

    def is_done(self) -> bool:
        return len(self.remaining_emails) == 0

    def get_ground_truth(self) -> Dict[str, Dict[str, str]]:
        return {
            "e1": {"category": "SPAM", "priority": "LOW"},
            "e2": {"category": "URGENT", "priority": "HIGH"},
            "e3": {"category": "SUPPORT", "priority": "MEDIUM"},
            "e4": {"category": "SALES", "priority": "LOW"}
        }
