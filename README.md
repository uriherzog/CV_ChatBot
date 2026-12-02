# Personal AI Chatbot with Actor–Critic Evaluation Loop

**Course:** Artificial Intelligence Systems (Assignment 1)  
**Lecturer:** Dr. Paul Avrahami  

This project is a personal chatbot built in Python and Gradio that answers questions on behalf of Uri Herzog in Hebrew, grounded strictly in provided background documents. Instead of trusting the model's first output, every response goes through a runtime **Actor–Critic** loop:

1. **Actor:** Generates a candidate response based on the background files and conversation history.
2. **Critic:** Audits the draft against four quality and grounding criteria, returning a structured decision (`is_acceptable` + `feedback`) validated with **Pydantic**.
3. **Revision Loop:** If a draft is rejected, the Critic's feedback is passed back to the Actor to fix the response (up to 3 attempts per question).

---

## Project Structure

* `app.py` – Launches the Hebrew RTL Gradio chat interface and displays only the final approved responses.
* `agent.py` – Core Actor–Critic logic, Pydantic `Evaluation` schema, the 3-attempt revision loop, technical error handling, and JSON logging.
* `prompts.py` – System prompts for both the Actor (`ACTOR_SYSTEM_PROMPT`) and the Critic (`CRITIC_SYSTEM_PROMPT`).
* `test_scenarios.py` – Automated script that runs the 5 required test scenarios and saves a structured summary.
* `data/linkedin.txt` – Professional background (education, experience, featured projects, and technical skills).
* `data/summary.txt` – Personal summary (~half a page).
* `logs/execution_log.json` – Full trace of every run (attempts, drafts, Critic decisions, feedback, and final exit status).
* `logs/test_scenarios_results.json` – Saved inputs, outputs, and pass/fail checks for all 5 test scenarios.
* `.env.example` – Template showing the required environment variable without exposing real keys.

---

## Model & Experiment Settings

* **API & Model:** Google Gemini API (`google-genai`), using **`gemini-3.5-flash-lite`** for both the Actor and Critic (via separate API calls and role-specific system instructions).
* **Actor Settings:** `temperature=0.2` to keep answers closely grounded in the source texts.
* **Critic Settings:** `temperature=0.0` with enforced JSON structured output (`response_schema=Evaluation`) for consistent evaluation.
* **Retry Limit:** `MAX_ATTEMPTS = 3` per user question.

---

## Setup & Installation

* **Python Version:** Tested on **Python 3.12** (requires Python 3.11+).

### Option 1: Using `uv` (Recommended)
```bash
uv sync
```

### Option 2: Using standard `pip`
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Environment Variables

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Google AI Studio API key:
   ```env
   GEMINI_API_KEY="your_actual_gemini_api_key"
   ```

---

## Running the Project

### 1. Start the Gradio Chat Interface
```bash
uv run app.py
```
*(Or `python app.py` if your virtual environment is activated.)*  
Open the local URL shown in the terminal (usually `http://127.0.0.1:7860`) to chat with the bot.

### 2. Run the 5 Test Scenarios (Part D)
```bash
uv run test_scenarios.py
```
This runs all 5 scenarios in sequence, prints a summary in the terminal, and saves the detailed logs to `logs/test_scenarios_results.json` and `logs/execution_log.json`.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Sources ["Background Sources"]
        LI["data/linkedin.txt"]
        SUM["data/summary.txt"]
    end

    UI["Gradio Chat UI (Hebrew)<br/>& Conversation History"] -->|User Question + History| ACTOR["Actor (Response Generator)<br/>gemini-3.5-flash-lite"]
    LI --> ACTOR
    SUM --> ACTOR

    ACTOR -->|Candidate Draft| CRITIC["Critic (Response Evaluator)<br/>gemini-3.5-flash-lite + Pydantic"]
    LI --> CRITIC
    SUM --> CRITIC
    UI -.->|Question & History| CRITIC

    CRITIC -->|Structured Output: Evaluation| CHECK{"Pydantic Valid &<br/>is_acceptable?"}

    CHECK -->|"Valid & True<br/>(Exit: Approved)"| APPROVED["Display Approved Response<br/>Update UI History & Log"]
    CHECK -->|"Valid & False<br/>(Attempts < 3)"| FEEDBACK["Feedback Loop:<br/>Pass Rejected Draft + Feedback"]
    FEEDBACK --> ACTOR

    CHECK -->|"Valid & False<br/>(Attempts == 3)<br/>(Exit: Max Attempts)"| EXHAUSTED["Stop & Show Limit Notice<br/>(No Unapproved Draft Shown)"]
    CHECK -->|"API / JSON / Pydantic Error<br/>(Exit: Technical Error)"| TECHERR["Stop Immediately &<br/>Show Technical Error Notice"]

    APPROVED --> LOG[("logs/execution_log.json")]
    EXHAUSTED --> LOG
    TECHERR --> LOG
```