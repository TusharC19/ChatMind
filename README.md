 # ChatMind --- AI-Powered Conversation Intelligence

ChatMind is a **WhatsApp conversation intelligence platform** that
turns unstructured group conversations into useful, actionable
information.

Instead of only showing chat statistics, ChatMind identifies
**tasks, requests, deadlines, and decisions** hidden inside everyday
conversations and lets users search their conversations using natural
language.

------------------------------------------------------------------------

## 🚀 Why ChatMind?

Important information in WhatsApp groups is often buried among hundreds
or thousands of casual messages.

For example:

> "Please submit the assignment by tomorrow."

A normal chat analytics application may count this as just another
message.

ChatMind can identify that it contains a:

-   **Deadline:** tomorrow
-   **Task:** submit assignment
-   **Priority:** high
-   **Evidence:** "submit the assignment by tomorrow"

This turns a conversation into **actionable information**.

------------------------------------------------------------------------

## ✨ Features

### 📊 Chat Analytics

The original chat-analysis functionality is preserved.

-   Total messages
-   Total words
-   Media shared
-   Links shared
-   Monthly activity timeline
-   Daily activity timeline
-   Most active day
-   Most active month
-   Weekly activity heatmap
-   Most active users
-   Word cloud
-   Most common words
-   Emoji analysis

------------------------------------------------------------------------

### 🧠 AI Commitment & Conversation Intelligence

The AI pipeline analyzes candidate messages and extracts structured,
evidence-grounded commitments such as:

-   **Type:** `task`, `request`, `deadline`, `decision`, `information`
-   **Ownership Separation:** `requested_by` vs. `assigned_to` (explicit
    `unassigned` when ownership is unclear — never inferred just from a
    name mention)
-   **Explicit Commitments:** `is_commitment` distinguishes clear
    commitments (*"I'll upload it tonight"*) from suggestions or open
    requests
-   **Deadlines:** Preserves `deadline_text` and resolves
    `normalized_deadline` (`YYYY-MM-DD`) only when unambiguous
-   **Status:** `pending`, `completed`, `overdue`, or `uncertain`
-   **Priority, Confidence & Source Evidence:** Exact supporting phrase
    verified against the surrounding conversation

The system first filters potentially useful messages instead of sending
the entire conversation to the LLM.

------------------------------------------------------------------------

### 🎯 Action & Accountability Center

Extracted actions are organized into an interactive dashboard featuring:

-   **Commitment-Aware Deduplication:** Merges duplicate extractions
    without collapsing distinct assignees, deadlines, or conversation
    contexts
-   **Scope Filters:** Filter by participant (*My To-Dos*, *Waiting on
    Others*, *Unassigned*) or category (*Commitments*, *Requests*, *High
    Priority*, *Overdue*, *Completed*)
-   **Non-Destructive User Corrections:** Inline overrides for assignee,
    deadline wording/date, and status while keeping original AI
    extractions (`ai_*` fields) and source messages intact
-   **Calendar Export (`.ics` & Google Calendar):** Emits RFC 5545
    all-day events for date-only deadlines, timed events (with optional
    timezone) when clock times are explicit, and blocks export with a
    confirmation prompt when dates are ambiguous or missing
-   **WhatsApp Handover Digest & CSV Export:** Live-updating summary of
    completed/pending tasks and open questions ready to paste back into
    WhatsApp or download as `.txt` / `.md` / `.csv`

------------------------------------------------------------------------

### ❓ Question Intelligence (`Answered` / `Uncertain` / `Unanswered`)

Automatically detects English and Hinglish questions in the chat and
evaluates subsequent replies across a 25-message / 48-hour lookahead
window using topical and entity relevance rather than blindly treating
any non-question message as an answer:

-   **Three Explicit Outcomes:** `Answered`, `Uncertain` (generic
    acknowledgements, deferrals like *"let me check"*, or ambiguous
    media), and `Unanswered`
-   **Transparent Traceability:** Preserves `response_message_id`,
    candidate reply text, reply latency, and `status_reason` explaining
    why each question received its status

------------------------------------------------------------------------

### 📖 Discussion Storylines & Chapters

Groups conversations into coherent chronological/topical chapters using
idle-gap segmentation (`ai/storyline_detector.py`), extracting topic
keywords, participant lists, excerpts, and linking originated actions
and unresolved questions to each thread.

------------------------------------------------------------------------

### 🔎 Evidence & Source Traceability

Every extracted action and question can be traced back to its original
WhatsApp message.

The source viewer displays:

-   AI evidence
-   Original message & speaker
-   Surrounding conversation context (`±2` messages)
-   Message ID

This makes AI-generated insights **verifiable rather than opaque**.

Example:

``` text
Extracted:
Upload the sprint report

Requested by: null | Assigned to: Aarav | Explicit Commitment: True
Deadline: tomorrow -> 2026-10-13 | Status: pending
Evidence: "I will upload the sprint report tomorrow."
```

------------------------------------------------------------------------

### 💬 Grounded Conversational Copilot

Users can ask multi-turn natural-language questions about the export in
the single integrated Copilot (`ai/copilot.py`):

-   **Hybrid Search + Nearby Context:** Combines semantic embeddings
    (`all-MiniLM-L6-v2` + FAISS when available, lexical fallback
    otherwise), keyword overlap, AI metadata, surrounding conversation
    windows, and structured commitments
-   **Follow-Up Anchoring:** Resolves pronouns and follow-up questions
    (*"Who was supposed to do that?"*, *"When did they say it was
    due?"*) using recent turns and previously cited message IDs
-   **Optional Scope Constraints:** Filter retrieval by participant and
    date window
-   **Strict Grounding & Auditable Citations:** Validates `[Msg #ID]`
    citations and claim-level evidence against retrieved text, strips
    invalid references, reports insufficient evidence when the export
    lacks an answer, and degrades honestly during offline/quota/error
    fallbacks (separating **Cited in Answer** from **Retrieved Context**)

------------------------------------------------------------------------

### 📊 Evaluation Benchmark & Local Feedback

-   **Synthetic Benchmark (`evaluation/run_evaluation.py`):** Measures
    Precision, Recall, F1 (overall & per category), Assignee Accuracy,
    Deadline Normalization Accuracy, Evidence Support Rate, Question
    Detection/Status Accuracy, and Retrieval `Recall@3` / `MRR` offline
    with zero API calls
-   **Local Feedback Capture (`ai/feedback.py`):** Allows rating actions
    and Copilot replies (`correct`, `incorrect`, `wrong classification`,
    `wrong assignee / deadline`, `missing action`) stored locally in
    gitignored `feedback_logs/feedback.jsonl` without storing full chat
    transcripts

------------------------------------------------------------------------

## 🏗️ System Architecture

``` text
                 WhatsApp TXT Export
                         │
                         ▼
                ┌─────────────────┐
                │  Preprocessing  │
                │   + Parsing     │
                └────────┬────────┘
                         │
                         ▼
                  Pandas DataFrame
                         │
         ┌───────────────┼───────────────┬──────────────────┐
         │               │               │                  │
         ▼               ▼               ▼                  ▼
  Chat Analytics   Question Tracker  Storylines     Candidate Filtering
  & Timelines      (Answered /       & Chapters             │
                   Uncertain /                              ▼
                   Unanswered)                      Context Extraction
                                                            │
                                                            ▼
                                                   Gemini AI Extraction
                                                            │
                                                            ▼
                                                 Postprocessor Validation
                                                 (Evidence, Owner, Dates)
                                                            │
                                        ┌───────────────────┴───────────────────┐
                                        ▼                                       ▼
                           Action & Accountability Center           Hybrid Semantic Search
                           (Dedup, Overrides, Calendar/ICS,         + Grounded RAG Copilot
                            Handover Digest, Feedback)              (Claim & Citation Checks)
                                        │                                       │
                                        └───────────────────┬───────────────────┘
                                                            ▼
                                                   Streamlit Interface
```

------------------------------------------------------------------------

## 🔄 AI Processing Pipeline

The AI system is designed as a multi-stage pipeline rather than sending
every message directly to an LLM.

### 1. Preprocessing

The WhatsApp `.txt` export is parsed into structured records containing
information such as:

-   Message ID
-   Date/time
-   User
-   Message
-   Date components
-   Activity periods

### 2. Candidate Filtering

Rule-based patterns identify messages that are potentially actionable.

Examples include:

-   Action words (English & Hinglish)
-   Requests
-   Deadline expressions
-   Decision-related phrases
-   Questions

This reduces unnecessary LLM calls.

### 3. Context Extraction

Each candidate is processed together with nearby messages and timestamps.

The default context window is:

``` text
2 previous messages
+
current message (with timestamp)
+
2 next messages
```

This provides conversational context for ambiguous messages and relative
date expressions.

### 4. Gemini Extraction

Gemini converts the conversational context into structured information
via Pydantic (`ExtractionResult`):

``` text
message_id
is_important
type
task
requested_by
assigned_to
is_commitment
deadline
deadline_text
normalized_deadline
status
priority
confidence
evidence
```

### 5. Postprocessor Validation & Date/Ownership Normalization

The extracted results are deterministically validated before being
displayed:

-   Valid message IDs, result types, priorities, confidence bounds
-   Evidence presence in the surrounding conversation context
-   Ownership checked against actual chat participants (unclear owners
    default to `unassigned` rather than guessing)
-   Ambiguous dates (e.g., bare `"Friday"`, `"next week"`, `"soon"`) are
    kept as `normalized_deadline = None` (`deadline_status = "unresolved"`)
    instead of fabricating calendar dates
-   `is_commitment` downgraded on non-actionable items and unassigned
    requests

### 6. Commitment-Aware Deduplication

Similar extractions are merged only when normalized task text, deadline,
`assigned_to`, `requested_by`, `is_commitment`, and conversation context
align — preventing distinct commitments by different people or different
deadlines from being collapsed together.

### 7. Hybrid Semantic Search & Grounded Copilot

Conversation messages are embedded using:

``` text
all-MiniLM-L6-v2
```

and indexed with FAISS (falling back cleanly to lexical/AI scoring when
offline or when weights are unavailable).

Search ranking combines:

``` text
With AI results:    55% Semantic Similarity + 25% Keyword Matching + 20% AI Relevance
Without AI results: 70% Semantic Similarity + 30% Keyword Matching
```

The Grounded Copilot (`ai/copilot.py`) retrieves top hits plus nearby
context, matches structured commitments, anchors follow-up questions to
previous turns, validates cited `[Msg #ID]` tags and individual claims,
and refuses to guess when evidence is insufficient.

------------------------------------------------------------------------

## 🛠️ Tech Stack

### Frontend / Interface

-   Streamlit

### Programming

-   Python

### Data Processing

-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn

### AI / NLP

-   Google Gemini API
-   `google-genai`
-   Sentence Transformers

### Semantic Search

-   FAISS
-   `all-MiniLM-L6-v2`

### Validation

-   Pydantic

### Configuration

-   Python environment variables / `.env`

------------------------------------------------------------------------

## 📁 Project Structure

``` text
ChatMind/
│
├── app.py
├── preprocessor.py
├── helper.py
│
├── ai/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── candidate_filter.py
│   ├── commitment_utils.py
│   ├── context.py
│   ├── copilot.py
│   ├── evaluation.py
│   ├── extractor.py
│   ├── feedback.py
│   ├── pipeline.py
│   ├── postprocessor.py
│   ├── semantic_search.py
│   └── storyline_detector.py
│
├── evaluation/
│   ├── __init__.py
│   ├── run_evaluation.py
│   └── synthetic_eval_dataset.json
│
├── test_files/
│   ├── test_commitment_intelligence.py
│   ├── test_grounded_copilot.py
│   ├── test_evaluation_and_feedback.py
│   ├── test_reliability_fixes.py
│   └── ...
│
├── requirements.txt
├── .gitignore
└── README.md
```

------------------------------------------------------------------------

## ⚙️ Installation

### 1. Clone the repository

``` bash
git clone https://github.com/TusharC19/ChatMind.git
cd ChatMind
```

### 2. Create a virtual environment

``` bash
python -m venv venv
```

Activate it on Windows:

``` bash
venv\Scripts\activate
```

On Linux/macOS:

``` bash
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

If dependencies are not already listed in `requirements.txt`, the core
AI/search packages include:

``` bash
pip install google-genai sentence-transformers faiss-cpu pydantic
```

### 4. Configure Gemini API

Create a `.env` file:

``` env
GEMINI_API_KEY=your_api_key_here
```

Do **not** commit `.env` to Git.

Make sure `.gitignore` contains:

``` text
.env
__pycache__/
*.pyc
```

------------------------------------------------------------------------

## ▶️ Running the Application

Start Streamlit:

``` bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

------------------------------------------------------------------------

## 📱 How to Use

### Step 1 --- Export a WhatsApp Chat

Export a WhatsApp conversation as a `.txt` file.

The exported file should contain the standard WhatsApp chat format.

### Step 2 --- Upload the File

Upload the `.txt` file using the sidebar.

### Step 3 --- Select Analysis Scope

Choose:

``` text
Overall
```

or a specific participant.

### Step 4 --- View Chat Analytics

Explore the existing statistics and visualizations.

### Step 5 --- Run AI Analysis

Click:

``` text
🔍 Analyze Conversation with AI
```

The system extracts actionable information.

### Step 6 --- Explore the Action & Accountability Center

Switch between **Tasks & Deadlines**, **Unanswered Questions**, and
**Executive Handover Digest**:

-   Review requester, assignee (`unassigned` when unclear), original vs.
    normalized deadlines, status (`pending` / `completed` / `overdue` /
    `uncertain`), confidence, and commitment badges
-   Expand **✏️ Correct Assignee / Deadline / Status** to fix any
    extraction without altering original AI fields
-   Export resolved items via **📅 Google Cal** or **💾 Save `.ics`**
    (ambiguous dates prompt for confirmation first)
-   Filter open, uncertain, or answered questions with **ℹ️ Why:** status
    explanations

### Step 7 --- Verify Source & Log Feedback

Open **🔎 Source Context (Message ID)** on any card to inspect the exact
evidence and surrounding conversation, or rate extraction quality under
**💬 Feedback** / **➕ Report Missing Action**.

### Step 8 --- Explore Storylines & Ask the Grounded Copilot

Browse auto-discovered **📖 Discussion Storylines & Chapters** or ask
multi-turn questions in **💬 ChatMind Conversational Copilot** (with
optional **⚙️ Copilot Retrieval Scope** participant/date filters and
claim/citation inspection).

------------------------------------------------------------------------

## 🔐 Privacy & Security

ChatMind processes the uploaded conversation for analysis.

Important considerations:

-   Keep API keys in `.env`.
-   Never commit API keys to GitHub.
-   Avoid uploading sensitive/private conversations to services unless
    you understand the relevant privacy implications.
-   The application should be used only with conversations that you are
    authorized to analyze.

------------------------------------------------------------------------

## 🎯 Example Use Cases

ChatMind can be useful for conversations where important information
is mixed with casual messages.

### Student Groups

Find:

-   Assignment deadlines
-   Questions to solve
-   Notes/resources people promised to send
-   Decisions about projects
-   Exam-related information

### Project Teams

Find:

-   Assigned tasks
-   Requests between teammates
-   Submission deadlines
-   Project decisions
-   Important technical discussions

### Event / Organization Groups

Find:

-   Responsibilities
-   Pending actions
-   Dates and deadlines
-   Decisions
-   Requests for resources

------------------------------------------------------------------------

## 🧪 Testing & Evaluation

The project includes separate components for testing and benchmarking the pipeline.

### Running Unit Tests

```bash
python -m unittest test_files/test_commitment_intelligence.py test_files/test_grounded_copilot.py test_files/test_evaluation_and_feedback.py test_files/test_reliability_fixes.py -v
```

### Running the Synthetic Evaluation Benchmark

Run the deterministic offline evaluation (Precision, Recall, F1, Evidence Support, Question Detection, Confusion Matrices, and Retrieval Recall@3/MRR on `evaluation/synthetic_eval_dataset.json`, zero API calls):

```bash
python -m evaluation.run_evaluation
```

To generate and save PNG Confusion Matrices (`confusion_matrices.png`) and Precision/Recall/F1 testing graphs (`metrics_charts.png`) in `evaluation/plots/`:

```bash
python -m evaluation.run_evaluation --plots
```

To optionally run live Gemini extraction against the synthetic benchmark (requires `GEMINI_API_KEY`):

```bash
python -m evaluation.run_evaluation --mode live
```

Note: The synthetic dataset contains 20 representative messages and 5 QA queries; it validates pipeline behavior and regression safety rather than claiming production-scale accuracy.

The structured output schema produced by the pipeline contains:

``` text
message_id
date
user
message
candidate_score
candidate_reason
is_important
type
task
requested_by
assigned_to
is_commitment
deadline
deadline_text
normalized_deadline
deadline_status
status
priority
confidence
evidence
```

A representative extracted result:

``` text
Message ID: synthetic-example

Type: task | Explicit Commitment: True
Task: Upload the sprint report
Requested by: null | Assigned to: Aarav
Deadline Text: tomorrow | Normalized Deadline: 2026-10-13
Status: pending | Priority: high | Confidence: 0.95
Evidence: "I will upload the sprint report tomorrow."
```

------------------------------------------------------------------------

## ⚠️ Current Limitations

ChatMind is an AI-assisted system and extraction quality depends on
conversational context.

Current limitations include:

-   Action corrections, completion states, and question resolution
    states are held in Streamlit session state (not persisted across
    reloads in a database), while user quality feedback is stored locally
    in `feedback_logs/feedback.jsonl`.
-   WhatsApp parsing in `preprocessor.py` currently targets Android
    12-hour `.txt` exports (`DD/MM/YY, HH:MM am/pm -`) rather than
    24-hour or iOS bracketed formats.
-   Informal Hinglish phrasing, abbreviations, and bare weekday/time
    references without explicit context (e.g., `"Friday"` or `"7 baje"`)
    remain marked as unresolved/uncertain until confirmed by the user.
-   Claim-level Copilot validation and question-reply classification rely
    on deterministic lexical/entity heuristics, so heavily paraphrased
    cross-lingual replies may be flagged for manual verification.
-   AI extraction and LLM-synthesized Copilot answers require a configured
    `GEMINI_API_KEY` and network access (an excerpt-only fallback is used
    otherwise).
-   The synthetic benchmark (`20` messages, `5` queries) verifies
    pipeline behavior rather than production-scale accuracy on unseen
    chats.

------------------------------------------------------------------------

## 🔮 Future Improvements

Potential future extensions include:

-   Multi-format WhatsApp parser support (24-hour Android & iOS exports)
-   Persistent database storage & file-hash caching for AI results and
    action states
-   Expanded annotated Hinglish/multilingual evaluation datasets
-   Optional LLM tie-breaker for `Uncertain` question replies
-   Automated ingestion workflows and multi-format report exports (e.g.
    Notion/PDF)

------------------------------------------------------------------------

## 💡 What Makes This Different?

Traditional WhatsApp chat analyzers primarily answer:

> **"What happened in this conversation?"**

ChatMind aims to answer:

> **"What useful information can I take from this conversation?"**

The system combines:

``` text
Chat Analytics
      +
Rule-based Candidate Filtering
      +
Gemini Commitment Extraction
      +
Postprocessor Validation & Date/Owner Normalization
      +
Action Dashboard & Question Intelligence
      +
Grounded Conversational Copilot & Synthetic Evaluation
```

This makes the project an end-to-end, evidence-grounded **conversation
intelligence** system rather than only a visualization tool.

------------------------------------------------------------------------

## 👨‍💻 Author

**Tushar**

B.Tech --- Computer Science & Engineering\
National Institute of Technology Raipur

GitHub: `TusharC19`

------------------------------------------------------------------------

## 📄 License

This project is intended for educational and portfolio purposes.
