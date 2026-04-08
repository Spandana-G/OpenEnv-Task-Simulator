import os
import json
import openai
from env.environment import RealWorldEnv

def get_action_from_llm(client, obs, model="gpt-4o-mini"):
    """
    Prompts the LLM to provide an action based on the observation.
    """
    prompt = f"""
You are an AI agent operating in a Real-World Task Environment.
Task ID: {obs.task_id}
Instructions: {obs.instruction}
Current Data: {json.dumps(obs.data, indent=2)}
Action History: {json.dumps(obs.history, indent=2)}

You must respond with a JSON object representing your next action.
The JSON must strictly match this format:
{{
  "action_type": "<a name for your action>",
  "payload": {{
    // payload keys according to the instructions
  }}
}}

For example, if doing email triage, payload could be {{"email_id": "...", "category": "...", "priority": "..."}}.
Respond ONLY with valid JSON. Do not include markdown formatting or extra text.
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        content = response.choices[0].message.content.strip()
    except Exception as e:
        if "Incorrect API key" in str(e) or "invalid_api_key" in str(e) or getattr(client, "api_key", "") == "dummy_token":
            print("  [Notice] No valid API key provided. Falling back to mocked deterministic response.")
            if obs.task_id == "email_triage":
                inbox = obs.data.get("inbox", []) if isinstance(obs.data, dict) else []
                if inbox:
                    email_id = inbox[0]["id"]
                    content = f'{{"action_type": "classify", "payload": {{"email_id": "{email_id}", "category": "SPAM", "priority": "LOW"}}}}'
                else:
                    content = '{"action_type": "done", "payload": {}}'
            elif obs.task_id == "data_cleaning":
                rows = obs.data.get("rows_to_clean", []) if isinstance(obs.data, dict) else []
                if rows:
                    row_id = rows[0]["id"]
                    content = f'{{"action_type": "clean", "payload": {{"id": {row_id}, "cleaned_row": {{"name": "Mocked", "date_of_birth": "2000-01-01", "phone": "0000000000"}}}}}}'
                else:
                    content = '{"action_type": "done", "payload": {}}'
            elif obs.task_id == "customer_support":
                content = '{"action_type": "resolve", "payload": {"resolution": "REFUND", "draft_reply": "Apologies for the safety issue. Refund issued."}}'
            else:
                content = '{"action_type": "unknown", "payload": {}}'
        else:
            raise e
    # Basic cleanup in case of markdown
    if content.startswith("```json"):
        content = content[7:-3]
    elif content.startswith("```"):
        content = content[3:-3]
        
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        print(f"Failed to parse JSON: {content}")
        return {"action_type": "invalid", "payload": {}}

def main():
    # Read API key from HF_TOKEN as per requested
    hf_token = os.environ.get("HF_TOKEN")
    
    # We instantiate the client. If hf_token exists, we use it, otherwise fall back to dummy/standard ENV
    client = openai.OpenAI(api_key=hf_token or os.environ.get("OPENAI_API_KEY", "dummy_token"))
    
    env = RealWorldEnv()
    tasks_to_eval = ["email_triage", "data_cleaning", "customer_support"]
    
    total_score = 0.0
    
    for task_id in tasks_to_eval:
        print(f"\n{'='*40}")
        print(f"Evaluating Task: {task_id.upper()}")
        print(f"{'='*40}")
        
        obs = env.reset(task_id)
        done = False
        step_count = 0
        final_reward = 0.0
        
        while not done:
            step_count += 1
            print(f"--- Step {step_count} ---")
            
            # Predict action
            action = get_action_from_llm(client, obs)
            print(f"Action Taken: {json.dumps(action)}")
            
            # Step environment
            obs, reward, done, info = env.step(action)
            print(f"Reward: {reward.value} (Reason: {reward.reason})")
            
            if done:
                print(f"Task Done. Steps taken: {step_count}")
                if "Task completed." in reward.reason:
                    final_reward = reward.value
                break
                
        total_score += final_reward
        print(f"Final Score for {task_id}: {final_reward:.2f}")

    average_score = total_score / len(tasks_to_eval)
    print(f"\n{'='*40}")
    print(f"OVERALL EVALUATION COMPLETE")
    print(f"Average Score across all tasks: {average_score:.2f}")
    print(f"{'='*40}")

if __name__ == "__main__":
    main()
