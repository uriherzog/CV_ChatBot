import json
import os
from datetime import datetime
from typing import Callable, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from prompts import ACTOR_SYSTEM_PROMPT, CRITIC_SYSTEM_PROMPT

# Load environment variables (expects GEMINI_API_KEY in .env)
load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
LOG_FILE = "logs/execution_log.json"
MAX_ATTEMPTS = 3

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)


class Evaluation(BaseModel):
    """Structured schema that the Critic model must follow."""
    is_acceptable: bool = Field(
        description="Whether the candidate response meets all evaluation criteria."
    )
    feedback: str = Field(
        description="Brief reasoning. If rejected, specify the exact problem and actionable instructions to fix it."
    )


def load_background() -> str:
    # Read both background text files once at startup to avoid repeated disk I/O
    with open("data/linkedin.txt", "r", encoding="utf-8") as f:
        linkedin_text = f.read()
    with open("data/summary.txt", "r", encoding="utf-8") as f:
        summary_text = f.read()
    return f"=== LINKEDIN PROFILE ===\n{linkedin_text}\n\n=== PERSONAL SUMMARY ===\n{summary_text}"


BACKGROUND_CONTEXT = load_background()


def format_history(history) -> str:
    # Normalize Gradio's history (supports both dict-based messages and legacy tuples) into plain text
    if not history:
        return "No previous messages."
    lines = []
    for item in history:
        if isinstance(item, dict):
            role = "User" if item.get("role") == "user" else "Assistant"
            content = item.get("content", "")
            # Handle multimodal/block content lists if Gradio passes them
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", str(part)) if isinstance(part, dict) else str(part)
                    for part in content
                )
            lines.append(f"{role}: {content}")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if item[0]:
                lines.append(f"User: {item[0]}")
            if item[1]:
                lines.append(f"Assistant: {item[1]}")
    return "\n".join(lines) if lines else "No previous messages."


def generate_actor_response(
    user_message: str,
    history,
    previous_draft: Optional[str] = None,
    critic_feedback: Optional[str] = None,
) -> tuple[str, str]:
    history_text = format_history(history)
    prompt = (
        f"Background Sources:\n{BACKGROUND_CONTEXT}\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"Current User Question:\n{user_message}"
    )

    # If this is a retry, append the rejected draft and Critic feedback so the Actor knows what to fix
    if previous_draft and critic_feedback:
        prompt += (
            f"\n\n--- REVISION REQUIRED ---\n"
            f"Your previous draft was rejected by the evaluator.\n"
            f"Rejected Draft:\n{previous_draft}\n\n"
            f"Evaluator Feedback:\n{critic_feedback}\n\n"
            f"Please generate a corrected response in Hebrew that resolves all issues noted in the feedback while strictly following all grounding rules."
        )

    # Low temperature helps keep the Actor strictly grounded in the source text
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=ACTOR_SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    if not response.text:
        raise RuntimeError("Actor returned an empty response.")
    return response.text.strip(), MODEL_NAME


def evaluate_candidate(
    user_message: str,
    history,
    candidate_response: str,
) -> tuple[Evaluation, str]:
    # Give the Critic full access to the sources, history, question, and draft so it can verify every claim
    history_text = format_history(history)
    user_evaluator_prompt = (
        f"Background Sources:\n{BACKGROUND_CONTEXT}\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"User Question:\n{user_message}\n\n"
        f"Candidate Response to Evaluate:\n{candidate_response}"
    )

    # Enforce JSON output matching the Evaluation Pydantic schema; temperature=0 for consistent grading
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_evaluator_prompt,
        config=types.GenerateContentConfig(
            system_instruction=CRITIC_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=Evaluation,
            temperature=0.0,
        ),
    )

    if not response.text:
        raise ValueError("Critic returned empty output.")

    # Parse raw JSON and validate field types/presence through Pydantic
    raw_data = json.loads(response.text)
    evaluation = Evaluation.model_validate(raw_data)
    return evaluation, MODEL_NAME


def append_execution_log(log_entry: dict) -> None:
    # Ensure the logs directory exists and append the current run to the JSON log array
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except (json.JSONDecodeError, OSError):
            # Start fresh if the log file was corrupted or unreadable
            logs = []

    logs.append(log_entry)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)


def run_actor_critic_loop(
    user_message: str,
    history=None,
    scenario_id: str = "interactive_chat",
    initial_flawed_draft: Optional[str] = None,
    custom_evaluator: Optional[Callable[[str, list, str], tuple[Evaluation, str]]] = None,
) -> dict:
    """
    Runs up to MAX_ATTEMPTS (3) of generation and evaluation for a single user question.
    Optional parameters let us inject a flawed first draft (Scenario 4) or a mock Critic (Scenario 5).
    """
    if history is None:
        history = []

    attempts_log = []
    previous_draft = None
    critic_feedback = None
    evaluator_fn = custom_evaluator or evaluate_candidate

    for attempt_num in range(1, MAX_ATTEMPTS + 1):
        # Step 1: Generate a candidate draft (or use the injected test draft on attempt 1)
        try:
            if attempt_num == 1 and initial_flawed_draft is not None:
                candidate = initial_flawed_draft
                actor_model = "injected_test_draft"
            else:
                candidate, actor_model = generate_actor_response(
                    user_message=user_message,
                    history=history,
                    previous_draft=previous_draft,
                    critic_feedback=critic_feedback,
                )
        except Exception as e:
            # Stop immediately on API/generation failure rather than retrying blindly
            error_msg = f"Actor generation failed on attempt {attempt_num}: {e}"
            attempts_log.append(
                {
                    "attempt_number": attempt_num,
                    "actor_model": None,
                    "candidate_response": None,
                    "is_acceptable": None,
                    "evaluation_status": "evaluation_not_completed",
                    "feedback": error_msg,
                }
            )
            result = {
                "timestamp": datetime.now().isoformat(),
                "scenario_id": scenario_id,
                "question": user_message,
                "final_status": "technical_error",
                "final_response": "אירעה שגיאה טכנית בעת יצירת התשובה. אנא נסו שוב מאוחר יותר.",
                "attempts": attempts_log,
            }
            append_execution_log(result)
            return result

        # Step 2: Run the Critic and validate its structured output with Pydantic
        try:
            evaluation, critic_model = evaluator_fn(user_message, history, candidate)
        except (ValidationError, json.JSONDecodeError, Exception) as e:
            # Never treat a parsing/validation crash as content approval
            error_msg = f"Critic evaluation/validation failed on attempt {attempt_num}: {e}"
            attempts_log.append(
                {
                    "attempt_number": attempt_num,
                    "actor_model": actor_model,
                    "critic_model": None,
                    "candidate_response": candidate,
                    "is_acceptable": None,
                    "evaluation_status": "evaluation_not_completed",
                    "feedback": error_msg,
                }
            )
            result = {
                "timestamp": datetime.now().isoformat(),
                "scenario_id": scenario_id,
                "question": user_message,
                "final_status": "technical_error",
                "final_response": "אירעה שגיאה טכנית בתהליך אימות התשובה. התהליך נעצר מטעמי אמינות.",
                "attempts": attempts_log,
            }
            append_execution_log(result)
            return result

        # Step 3: Save this attempt's result to the trace log
        attempts_log.append(
            {
                "attempt_number": attempt_num,
                "actor_model": actor_model,
                "critic_model": critic_model,
                "candidate_response": candidate,
                "is_acceptable": evaluation.is_acceptable,
                "evaluation_status": "completed",
                "feedback": evaluation.feedback,
            }
        )

        # Step 4: Exit early if the Critic approved the response
        if evaluation.is_acceptable:
            result = {
                "timestamp": datetime.now().isoformat(),
                "scenario_id": scenario_id,
                "question": user_message,
                "final_status": "approved",
                "final_response": candidate,
                "attempts": attempts_log,
            }
            append_execution_log(result)
            return result

        # Step 5: Otherwise pass this draft and feedback into the next iteration
        previous_draft = candidate
        critic_feedback = evaluation.feedback

    # Step 6: All 3 attempts failed evaluation; return a safe fallback message to the user
    result = {
        "timestamp": datetime.now().isoformat(),
        "scenario_id": scenario_id,
        "question": user_message,
        "final_status": "max_attempts_exhausted",
        "final_response": "לא התקבלה תשובה מאושרת העומדת בכללי האמינות במסגרת מגבלת הניסיונות (3 ניסיונות).",
        "attempts": attempts_log,
    }
    append_execution_log(result)
    return result