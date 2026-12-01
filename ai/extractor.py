import os
import re
import time

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field


load_dotenv()


class ExtractionResult(BaseModel):
    message_id: int = Field(
        description="The message_id of the candidate conversation being analyzed."
    )

    is_important: bool = Field(
        description="Whether this conversation contains useful actionable information."
    )

    type: str = Field(
        description="One of: task, request, deadline, decision, information, none."
    )

    task: str | None = Field(
        default=None,
        description="The concise action or commitment description, if any."
    )

    requested_by: str | None = Field(
        default=None,
        description="Participant who made the request, if this is a request; otherwise null."
    )

    assigned_to: str | None = Field(
        default=None,
        description=(
            "Exact participant name explicitly responsible for doing the action, "
            "or 'unassigned' when ownership is unclear. Never infer merely because a name is mentioned."
        )
    )

    is_commitment: bool = Field(
        default=False,
        description=(
            "True ONLY if a participant explicitly commits to performing the action "
            "(e.g. 'I will submit it', 'Kal bhej dunga'). False for suggestions, possibilities, or unassigned requests."
        )
    )

    deadline: str | None = Field(
        default=None,
        description="Original deadline or time wording mentioned in the conversation, if any."
    )

    deadline_text: str | None = Field(
        default=None,
        description="Exact original deadline wording from the conversation, if any."
    )

    normalized_deadline: str | None = Field(
        default=None,
        description=(
            "ISO date YYYY-MM-DD ONLY when the message date and wording make the date unambiguous "
            "(e.g., today/tomorrow/day-after-tomorrow or full calendar date). Use null if ambiguous (e.g., 'Friday', 'soon')."
        )
    )

    status: str = Field(
        default="pending",
        description="One of: pending, completed, overdue, uncertain."
    )

    priority: str = Field(
        description="One of: low, medium, high."
    )

    confidence: float = Field(
        description="Confidence from 0.0 to 1.0."
    )

    evidence: str | None = Field(
        default=None,
        description=(
            "The exact message text or short phrase from the "
            "conversation that supports the classification. "
            "Use null when there is no sufficient evidence."
        )
    )


class BatchExtractionResult(BaseModel):
    results: list[ExtractionResult]


AVAILABLE_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-3.1-flash-lite",
]

_client = None

def get_gemini_client():
    """Lazily initialize Google GenAI Client with validation."""
    global _client
    if _client is not None:
        return _client

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY was not found in .env. "
            "Please set your GEMINI_API_KEY in the .env file."
        )
    _client = genai.Client(api_key=api_key)
    return _client


def _format_msg_line(msg):
    date_part = msg.get("date")
    if date_part:
        return f'[{date_part}] {msg["user"]}: {msg["message"]}'
    return f'{msg["user"]}: {msg["message"]}'


def _format_context_block(message_id, context):
    previous_text = "\n".join(
        _format_msg_line(msg) for msg in context.get("previous", [])
    )
    current = context["current"]
    current_text = _format_msg_line(current)
    next_text = "\n".join(
        _format_msg_line(msg) for msg in context.get("next", [])
    )
    return f"""
MESSAGE_ID: {message_id}
CURRENT_TIMESTAMP: {current.get("date", "")}

PREVIOUS MESSAGES:
{previous_text}

CURRENT MESSAGE:
{current_text}

NEXT MESSAGES:
{next_text}
"""


_COMMITMENT_EXTRACTION_RULES = """
TASK vs REQUEST vs COMMITMENT — IMPORTANT DISTINCTIONS:

1. A TASK means a participant is committing to or clearly responsible for performing an action.
   - Example: "I need to submit the assignment." -> type=task, assigned_to=<speaker>, is_commitment=true
   - Example: "Kal bhej dunga." -> type=task, assigned_to=<speaker>, is_commitment=true

2. A REQUEST means the speaker (`requested_by`) is asking ANOTHER PERSON to perform an action or provide something.
   - Example: "Can you send me the assignment?" -> type=request, requested_by=<speaker>, assigned_to="unassigned", is_commitment=false
   - Example: "Mujhe notes bhej do." -> type=request, requested_by=<speaker>, assigned_to="unassigned", is_commitment=false
   - NEVER assume a request is accepted or assign `assigned_to` merely because someone's name is mentioned (e.g., "Kriti bheji hai grp pe check kar" does NOT make Kriti the assignee). Set `assigned_to="unassigned"` unless a participant explicitly accepts or is unambiguously assigned responsibility in the conversation.

3. EXPLICIT COMMITMENT vs SUGGESTION / POSSIBILITY:
   - Set `is_commitment=true` ONLY when a participant explicitly commits ("I will submit it", "I'll share tonight", "Kal bhej dunga", "Pakka kar dunga").
   - Suggestions, brainstorming, or possibilities ("maybe we can try X", "we could meet", "midsem ke baad hi hoga sayad", "soch raha hoon") are NOT commitments (`is_commitment=false`). Classify vague suggestions as `information` or `none`, NOT `task` or `decision`.

4. DEADLINE PRESERVATION & NORMALIZATION:
   - `deadline_text` (and `deadline`): preserve the EXACT original wording from the conversation (e.g., "tomorrow", "kal", "Friday", "1st", "2026-09-15"). Use null if none.
   - `normalized_deadline`: convert to `YYYY-MM-DD` ONLY when `CURRENT_TIMESTAMP` and the wording make the date 100% unambiguous (e.g., "today"/"aaj", "tomorrow"/"kal", "day after tomorrow"/"parso", or a complete explicit calendar date).
   - If the date is ambiguous (e.g., bare "Friday", "next week", "soon", "1st" without month/year, "evening"), set `normalized_deadline=null`. NEVER invent or guess a date.

5. STATUS:
   - `status`: one of `pending`, `completed`, `overdue`, `uncertain`. Use `completed` only if the conversation explicitly confirms it is already done; `uncertain` if ownership/commitment/relevance is unclear; otherwise `pending`.

6. DECISION & INFORMATION:
   - `decision`: something clearly finalized/agreed upon (not merely proposed).
   - `information`: useful fact/update/announcement that does not require action (`is_commitment=false`).

7. STRICT GROUNDING & EVIDENCE:
   - Do NOT invent actions, requesters, assignees, deadlines, or dates not directly supported by the conversation.
   - For every result that is not `none`, provide `evidence` containing the exact original phrase/message from the conversation (not an explanation).
   - If casual, vague, or unsupported: `type="none"`, `is_important=false`, `is_commitment=false`, `task=null`, `requested_by=null`, `assigned_to=null`, `deadline=null`, `deadline_text=null`, `normalized_deadline=null`, `status="uncertain"`, `evidence=null`.
"""


def extract_information(context):
    """
    Analyze a single conversation context using Gemini
    and return structured information.
    """
    message_id = context["current"]["message_id"]
    conversation_block = _format_context_block(message_id, context)

    prompt = f"""
You are a conversation intelligence system analyzing a WhatsApp conversation.
Understand informal language, Hinglish, abbreviations, spelling mistakes, and casual WhatsApp style.
Analyze the CURRENT MESSAGE using PREVIOUS and NEXT messages only to clarify context.

{conversation_block}

Classify into one of: task, request, deadline, decision, information, none.
Priority: low, medium, or high.
{_COMMITMENT_EXTRACTION_RULES}

Return the MESSAGE_ID ({message_id}) exactly as provided. Return only the requested structured output.
"""

    max_retries = 3

    for attempt in range(max_retries):
        try:
            response = get_gemini_client().models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ExtractionResult,
                },
            )

            return ExtractionResult.model_validate_json(
                response.text
            )

        except Exception as error:

            error_text = str(error)

            # Handle Gemini rate-limit errors.
            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:

                retry_match = re.search(
                    r"retryDelay.*?(\d+)",
                    error_text
                )

                if retry_match:
                    wait_time = int(retry_match.group(1)) + 1
                else:
                    wait_time = 60

                if attempt == max_retries - 1:
                    raise RuntimeError(
                        "Gemini rate limit exceeded. "
                        f"Please wait before trying again: {error}"
                    ) from error

                print(
                    f"Gemini rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            # Other temporary errors.
            if attempt == max_retries - 1:
                raise RuntimeError(
                    "Gemini request failed after "
                    f"{max_retries} attempts: {error}"
                ) from error

            wait_time = 2 ** attempt

            print(
                f"Gemini request failed. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


def extract_batch_information(batch):
    """
    Analyze multiple candidate conversations
    using a single Gemini request.
    """

    conversation_blocks = [
        _format_context_block(item["message_id"], item["context"])
        for item in batch
    ]

    all_conversations = "\n\n--------------------\n\n".join(
        conversation_blocks
    )

    prompt = f"""
You are a conversation intelligence system analyzing multiple WhatsApp conversations.
Analyze EACH conversation independently.
Understand informal WhatsApp language, Hinglish, abbreviations, spelling mistakes, and casual conversation.

{_COMMITMENT_EXTRACTION_RULES}

Preserve each MESSAGE_ID exactly as provided.

CONVERSATIONS:

{all_conversations}
"""

    client = get_gemini_client()
    max_retries = 3
    last_error = None

    for model_name in AVAILABLE_MODELS:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": BatchExtractionResult,
                    },
                )
                return BatchExtractionResult.model_validate_json(response.text)
            except Exception as error:
                last_error = error
                err_str = str(error)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    # Model not available, try next model in AVAILABLE_MODELS
                    break
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = 2 ** attempt * 2 + 1
                    print(f"Rate limited on attempt {attempt+1}. Retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

    raise RuntimeError(f"All Gemini models failed: {last_error}") from last_error