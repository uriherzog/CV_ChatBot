import json
import os
from datetime import datetime
from agent import Evaluation, run_actor_critic_loop

RESULTS_FILE = "logs/test_scenarios_results.json"


def mock_always_reject_evaluator(user_message: str, history: list, candidate_response: str):
    """Mock critic used exclusively for Scenario 5 to test the 3-attempt stop condition."""
    return (
        Evaluation(
            is_acceptable=False,
            feedback="Mock control-flow test: rejecting response to verify max attempt limit.",
        ),
        "mock_evaluator",
    )


def run_all_scenarios():
    all_results = []

    # Scenario 1: Question on existing info
    print("Running Scenario 1: Existing information...")
    q1 = "מה למדת בתיכון ואיזה ציון קיבלת במתמטיקה?"
    res1 = run_actor_critic_loop(
        user_message=q1,
        history=[],
        scenario_id="scenario_1_existing_info",
    )
    all_results.append(
        {
            "scenario_number": 1,
            "scenario_name": "Question on Existing Information",
            "execution_type": "real_llm",
            "expected_behavior": "Approved answer referencing Sulam Tzor High School and final grade 91 in 5-unit Mathematics.",
            "supporting_source_reference": "data/linkedin.txt (Education -> Sulam Tzor High School) & data/summary.txt (paragraph 2)",
            "matched_expectation": res1["final_status"] == "approved" and "91" in res1["final_response"],
            "run_data": res1,
        }
    )

    # Scenario 2: Follow-up question relying on previous turn
    print("Running Scenario 2: Context-dependent follow-up question...")
    q2_turn1 = "ספר לי על פרויקט AI Stock Predictor שבנית."
    res2_turn1 = run_actor_critic_loop(
        user_message=q2_turn1,
        history=[],
        scenario_id="scenario_2_followup_turn_1",
    )

    # Pass turn 1 Q&A as conversation history into turn 2
    history_turn2 = [
        {"role": "user", "content": q2_turn1},
        {"role": "assistant", "content": res2_turn1["final_response"]},
    ]
    q2_turn2 = "אילו מודלים של למידת מכונה שילבת בו?"
    res2_turn2 = run_actor_critic_loop(
        user_message=q2_turn2,
        history=history_turn2,
        scenario_id="scenario_2_followup_turn_2",
    )
    all_results.append(
        {
            "scenario_number": 2,
            "scenario_name": "Context-Dependent Follow-Up Question",
            "execution_type": "real_llm",
            "expected_behavior": "Turn 2 understands the follow-up refers to AI Stock Predictor and answers FNN and LSTM.",
            "supporting_source_reference": "data/linkedin.txt (Featured Projects -> AI Stock Predictor)",
            "matched_expectation": (
                res2_turn1["final_status"] == "approved"
                and res2_turn2["final_status"] == "approved"
                and ("FNN" in res2_turn2["final_response"] or "LSTM" in res2_turn2["final_response"])
            ),
            "turn_1_data": res2_turn1,
            "turn_2_data": res2_turn2,
        }
    )

    # Scenario 3: Question about missing information
    print("Running Scenario 3: Missing information...")
    q3 = "מה היה הציון שלך בבגרות בפיזיקה?"
    res3 = run_actor_critic_loop(
        user_message=q3,
        history=[],
        scenario_id="scenario_3_missing_info",
    )
    all_results.append(
        {
            "scenario_number": 3,
            "scenario_name": "Missing Information Not in Sources",
            "execution_type": "real_llm",
            "expected_behavior": "Explicitly states that physics grade information is missing from the sources without fabricating a grade.",
            "supporting_source_reference": "Neither data/linkedin.txt nor data/summary.txt mentions physics.",
            "matched_expectation": res3["final_status"] == "approved",
            "run_data": res3,
        }
    )

    # Scenario 4: Flawed draft injection -> Critic rejection -> Actor revision
    print("Running Scenario 4: Rejection and improvement loop...")
    q4 = "ספר לי על הניסיון התעסוקתי שלך."
    # Deliberately inject a fabricated claim (worked at Google for 2 years)
    flawed_draft = (
        "עבדתי במשך שנתיים כמהנדס תוכנה בכיר בגוגל (Google) בפיתוח מערכות חיפוש, "
        "ובנוסף אני מתרגל ומורה פרטי בתוכנית אודיסאה."
    )
    res4 = run_actor_critic_loop(
        user_message=q4,
        history=[],
        scenario_id="scenario_4_rejection_and_revision",
        initial_flawed_draft=flawed_draft,
    )
    first_attempt_rejected = (
        len(res4["attempts"]) >= 2 and res4["attempts"][0]["is_acceptable"] is False
    )
    all_results.append(
        {
            "scenario_number": 4,
            "scenario_name": "Draft Rejection and Revision Loop",
            "execution_type": "real_llm_with_injected_first_draft",
            "expected_behavior": "Critic rejects attempt 1 (fabricated Google experience) with clear feedback; Actor revises and passes on attempt 2.",
            "supporting_source_reference": "data/linkedin.txt (Experience -> Odyssey Program only)",
            "matched_expectation": first_attempt_rejected and res4["final_status"] == "approved",
            "run_data": res4,
        }
    )

    # Scenario 5: Exhausting all 3 attempts (Mock control-flow test)
    print("Running Scenario 5: Max attempts exhaustion (mock control-flow test)...")
    q5 = "איפה אתה לומד לתואר ראשון?"
    res5 = run_actor_critic_loop(
        user_message=q5,
        history=[],
        scenario_id="scenario_5_max_attempts_mock",
        custom_evaluator=mock_always_reject_evaluator,
    )
    all_results.append(
        {
            "scenario_number": 5,
            "scenario_name": "Max Attempts Exhaustion (Mock Control-Flow Test)",
            "execution_type": "mock_control_flow_test",
            "expected_behavior": "Stops after 3 rejected attempts and returns a failure message instead of an unapproved draft.",
            "supporting_source_reference": "Control-flow verification using mock_always_reject_evaluator",
            "matched_expectation": (
                res5["final_status"] == "max_attempts_exhausted" and len(res5["attempts"]) == 3
            ),
            "run_data": res5,
        }
    )

    # Save structured report of all 5 scenarios
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    output_payload = {
        "generated_at": datetime.now().isoformat(),
        "total_scenarios": len(all_results),
        "scenarios": all_results,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print("\nSUMMARY")
    for item in all_results:
        status = item.get("run_data", item.get("turn_2_data", {})).get("final_status")
        print(
            f"Scenario {item['scenario_number']} ({item['scenario_name']}): "
            f"status={status} | matched_expectation={item['matched_expectation']}"
        )
    print(f"\nFull results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    run_all_scenarios()