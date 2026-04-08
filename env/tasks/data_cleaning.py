from typing import Dict, Any, List

class DataCleaningTask:
    def __init__(self):
        self.raw_data = [
            {"id": 1, "name": "John Doe", "date_of_birth": "1990/05/12", "phone": "123-456-7890"},
            {"id": 2, "name": "jane smith", "date_of_birth": "1985-11-20", "phone": "(987) 654-3210"},
            {"id": 3, "name": "Alice M.", "date_of_birth": "02-15-1992", "phone": "N/A"},
            {"id": 4, "name": "bob", "date_of_birth": "unknown", "phone": "5555555555"}
        ]
        self.uncleaned_rows = list(self.raw_data)
        self.cleaned_data: Dict[int, Dict[str, str]] = {}

    def get_instruction(self) -> str:
        return (
            "Clean the dataset row by row. Rules: "
            "1) Convert dates to 'YYYY-MM-DD'. If invalid/unknown, use '1970-01-01'. "
            "2) Standardize phone numbers to just numeric characters (e.g. 1234567890) or '0000000000' if invalid. "
            "3) Capitalize first and last names nicely (e.g. 'Jane Smith')."
        )

    def get_initial_state(self) -> Any:
        return {"rows_to_clean": self.uncleaned_rows}

    def process_action(self, action_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        action_payload format: {"id": 1, "cleaned_row": {"name": "John Doe", "date_of_birth": "1990-05-12", "phone": "1234567890"}}
        """
        row_id = action_payload.get("id")
        cleaned_row = action_payload.get("cleaned_row")

        if not row_id or not cleaned_row:
            return {"status": "error", "message": "Missing id or cleaned_row"}

        target_row = next((r for r in self.uncleaned_rows if r["id"] == row_id), None)
        if not target_row:
            return {"status": "error", "message": f"Row {row_id} not found in uncleaned rows"}

        self.uncleaned_rows.remove(target_row)
        self.cleaned_data[row_id] = cleaned_row

        return {
            "status": "success",
            "message": f"Successfully cleaned row {row_id}",
            "remaining_count": len(self.uncleaned_rows)
        }

    def is_done(self) -> bool:
        return len(self.uncleaned_rows) == 0

    def get_ground_truth(self) -> Dict[int, Dict[str, str]]:
        return {
            1: {"name": "John Doe", "date_of_birth": "1990-05-12", "phone": "1234567890"},
            2: {"name": "Jane Smith", "date_of_birth": "1985-11-20", "phone": "9876543210"},
            3: {"name": "Alice M.", "date_of_birth": "1992-02-15", "phone": "0000000000"},
            4: {"name": "Bob", "date_of_birth": "1970-01-01", "phone": "5555555555"}
        }
