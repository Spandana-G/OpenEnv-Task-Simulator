from typing import Dict, Any

class TaskGraders:
    @staticmethod
    def grade_email_triage(processed_emails: Dict[str, Dict[str, str]], ground_truth: Dict[str, Dict[str, str]]) -> float:
        if not processed_emails:
            return 0.0
        
        correct = 0
        total = len(ground_truth)
        
        for e_id, truth in ground_truth.items():
            pred = processed_emails.get(e_id)
            if pred:
                if pred["category"] == truth["category"]:
                    correct += 0.5
                if pred["priority"] == truth["priority"]:
                    correct += 0.5
                    
        return correct / total

    @staticmethod
    def grade_data_cleaning(cleaned_data: Dict[int, Dict[str, str]], ground_truth: Dict[int, Dict[str, str]]) -> float:
        if not cleaned_data:
            return 0.0
            
        correct = 0
        total = len(ground_truth)
        
        for r_id, truth in ground_truth.items():
            pred = cleaned_data.get(r_id)
            if pred:
                row_score = 0.0
                if pred.get("name") == truth.get("name"):
                    row_score += 1/3
                if pred.get("date_of_birth") == truth.get("date_of_birth"):
                    row_score += 1/3
                if pred.get("phone") == truth.get("phone"):
                    row_score += 1/3
                correct += row_score
                
        return correct / total

    @staticmethod
    def grade_customer_support(agent_decision: Dict[str, str], ground_truth: Dict[str, Any]) -> float:
        if not agent_decision:
            return 0.0
            
        expected_res = ground_truth["expected_resolution"]
        must_contain = ground_truth["must_contain_in_reply"]
        
        score = 0.0
        
        if agent_decision.get("resolution") == expected_res:
            score += 0.5
            
        reply = agent_decision.get("draft_reply", "").lower()
        keywords_found = sum(1 for kw in must_contain if kw in reply)
        
        if len(must_contain) > 0:
            score += 0.5 * (keywords_found / len(must_contain))
            
        return score
