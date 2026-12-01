import re
import pandas as pd
from pydantic import BaseModel, Field

from ai.extractor import AVAILABLE_MODELS, get_gemini_client
from ai.semantic_search import _is_network_available


class ClaimCitation(BaseModel):
    statement: str = Field(description="A single factual claim from the answer.")
    message_ids: list[int] = Field(
        default_factory=list,
        description="Exact message_id values from the supplied context supporting this claim.",
    )


class CopilotGroundedOutput(BaseModel):
    sufficient_evidence: bool = Field(
        description="True only if the supplied messages/actions contain enough evidence to answer the question."
    )
    answer: str = Field(
        description=(
            "Grounded answer citing message IDs inline as [Msg #ID]. "
            "If evidence is insufficient, explicitly state that the export does not contain enough information."
        )
    )
    claims: list[ClaimCitation] = Field(
        default_factory=list,
        description="Claim-to-message mapping for factual statements in the answer.",
    )
    cited_message_ids: list[int] = Field(
        default_factory=list,
        description="All message_id values cited in the answer.",
    )
    limitation_note: str | None = Field(
        default=None,
        description="Optional note when context is partial, ambiguous, or inconclusive.",
    )


_FOLLOWUP_PATTERNS = [
    r"\b(?:that|it|this|they|them|their|theirs|he|she|him|her|his|those|these|same)\b",
    r"\b(?:who was supposed|when did they|what about|what else|why did they|did they)\b",
]

_ACTION_INTENT_KEYWORDS = {
    "deadline", "deadlines", "due", "task", "tasks", "action", "actions",
    "request", "requests", "commit", "commitment", "commitments", "promised",
    "supposed", "assigned", "pending", "overdue", "status", "todo", "deliverable",
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "what",
    "when", "where", "who", "whom", "whose", "which", "were", "was", "are",
    "about", "into", "their", "there", "they", "them", "then", "than",
    "does", "did", "done", "supposed", "said", "say", "tell", "told",
    "please", "could", "would", "should", "can", "will", "not", "msg",
}


def _extract_keywords(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", str(text or "").lower())
    return {t for t in tokens if (len(t) >= 3 or t.isdigit()) and t not in _STOPWORDS}


def _is_followup_query(query, chat_history):
    if not chat_history:
        return False
    q_lower = str(query or "").strip().lower()
    if not q_lower:
        return False
    if any(re.search(pat, q_lower) for pat in _FOLLOWUP_PATTERNS):
        return True
    return len(q_lower.split()) <= 5


def _extract_prior_turn_anchors(chat_history):
    """Extract cited message IDs and anchor keywords from the most recent turns."""
    prior_msg_ids = []
    anchor_texts = []

    for turn in (chat_history or [])[-4:]:
        content = str(turn.get("content") or "")
        anchor_texts.append(content)

        # Pull message IDs explicitly cited in assistant answers ([Msg #12])
        for match in re.findall(r"\[Msg\s*#?(\d+)\]", content, flags=re.IGNORECASE):
            m_id = int(match)
            if m_id not in prior_msg_ids:
                prior_msg_ids.append(m_id)

        # Pull message IDs stored on turn citations metadata
        for cit in turn.get("citations") or []:
            try:
                m_id = int(cit.get("message_id"))
                if m_id not in prior_msg_ids:
                    prior_msg_ids.append(m_id)
            except (TypeError, ValueError):
                continue

    return prior_msg_ids, " ".join(anchor_texts[-2:])


def _matches_action_constraints(act_row, participant=None, date_from=None, date_to=None):
    if participant and str(participant).strip() not in {"", "Overall"}:
        p_lower = str(participant).strip().lower()
        candidates = [
            str(act_row.get("user") or "").strip().lower(),
            str(act_row.get("assigned_to") or "").strip().lower(),
            str(act_row.get("requested_by") or "").strip().lower(),
        ]
        if p_lower not in candidates:
            return False

    if date_from is not None or date_to is not None:
        dt_val = pd.to_datetime(act_row.get("date"), errors="coerce")
        if pd.isna(dt_val):
            return False
        act_day = dt_val.date()
        if date_from is not None:
            f_dt = pd.to_datetime(date_from, errors="coerce")
            if pd.notna(f_dt) and act_day < f_dt.date():
                return False
        if date_to is not None:
            t_dt = pd.to_datetime(date_to, errors="coerce")
            if pd.notna(t_dt) and act_day > t_dt.date():
                return False

    return True


def _select_relevant_actions(actionable_df, effective_query, participant=None, date_from=None, date_to=None, limit=12):
    if actionable_df is None or actionable_df.empty:
        return []

    q_words = _extract_keywords(effective_query)
    is_action_intent = bool(q_words & _ACTION_INTENT_KEYWORDS)

    matched_rows = []
    for _, act in actionable_df.iterrows():
        if not _matches_action_constraints(act, participant=participant, date_from=date_from, date_to=date_to):
            continue

        item_type = str(act.get("type") or "").strip().lower()
        if item_type == "none":
            continue

        searchable = " ".join(
            str(act.get(col) or "")
            for col in [
                "task", "message", "user", "assigned_to", "requested_by",
                "deadline", "deadline_text", "normalized_deadline", "status", "evidence", "type"
            ]
        )
        row_words = _extract_keywords(searchable)
        overlap = len(q_words & row_words)

        if overlap > 0 or (is_action_intent and item_type in {"task", "request", "deadline", "decision"}):
            matched_rows.append((overlap, act))

    matched_rows.sort(key=lambda item: item[0], reverse=True)
    return [act for _, act in matched_rows[:limit]]


def _is_meaningful_hit(result):
    sem = float(result.get("semantic_score", 0.0) or 0.0)
    kw = float(result.get("keyword_score", 0.0) or 0.0)
    ai_s = float(result.get("ai_score", 0.0) or 0.0)
    return sem >= 0.22 or kw >= 0.15 or ai_s >= 0.15


def _claim_supported_by_evidence(statement, message_ids, evidence_lookup):
    """
    Deterministically check whether cited message IDs exist and lexically
    support the factual claim (without inventing truth beyond supplied evidence).
    """
    valid_ids = [m for m in message_ids if m in evidence_lookup]
    if not valid_ids:
        return False, []

    combined_evidence = " ".join(evidence_lookup[m]["text_blob"] for m in valid_ids)
    ev_tokens = _extract_keywords(combined_evidence)
    claim_tokens = _extract_keywords(statement)

    if not claim_tokens:
        return True, valid_ids

    overlap = claim_tokens & ev_tokens
    # Require meaningful lexical/entity grounding against cited messages
    overlap_ratio = len(overlap) / max(len(claim_tokens), 1)
    supported = len(overlap) >= 2 or overlap_ratio >= 0.25
    return supported, valid_ids


def _format_offline_fallback(reason_label, relevant_hits, matched_actions):
    """Build an honest fallback response disclosing why AI synthesis was unavailable."""
    parts = [f"**Note ({reason_label}):** Unable to synthesize an AI answer; showing matching source excerpts directly from the export.\n"]

    if matched_actions:
        parts.append("**Matching Extracted Commitments / Actions:**")
        for act in matched_actions[:5]:
            due_val = act.get("normalized_deadline") or act.get("deadline_text") or act.get("deadline") or "Not specified"
            assignee = act.get("assigned_to") or "unassigned"
            req = act.get("requested_by")
            req_str = f", Requested by: {req}" if req and not pd.isna(req) else ""
            parts.append(
                f"- **[Msg #{int(act['message_id'])}]** {act.get('task') or act.get('message')} "
                f"(Assignee: {assignee}{req_str}, Due: {due_val}, Status: {act.get('status', 'pending')})"
            )
        parts.append("")

    if relevant_hits:
        parts.append("**Matching Conversation Excerpts:**")
        for hit in relevant_hits[:4]:
            parts.append(
                f"- **[Msg #{hit['message_id']}] {hit['user']}** ({hit.get('date', '')}): \"{hit['message']}\""
            )

    return "\n".join(parts).strip()


def ask_copilot(
    query,
    df,
    semantic_search,
    chat_history=None,
    actionable_df=None,
    participant=None,
    date_from=None,
    date_to=None,
    top_k=8,
):
    """
    Multi-turn Grounded Conversational RAG Copilot for WhatsApp chat exports.
    """
    if chat_history is None:
        chat_history = []

    if not query or not query.strip():
        return {
            "answer": "Please enter a question to ask your conversation.",
            "citations": [],
            "claim_citations": [],
            "grounding_status": "insufficient_evidence",
            "sufficient_evidence": False,
            "limitation_note": None,
        }

    # 1. Resolve follow-up context cleanly
    is_followup = _is_followup_query(query, chat_history)
    prior_msg_ids, prior_text = _extract_prior_turn_anchors(chat_history)
    effective_query = f"{query} {prior_text}".strip() if is_followup and prior_text else query

    # 2. Retrieve relevant messages with optional participant/date constraints
    search_results = semantic_search.search(
        query,
        top_k=top_k,
        participant=participant,
        date_from=date_from,
        date_to=date_to,
    )

    # For follow-ups, also search with expanded prior context and merge unique hits
    if is_followup and effective_query != query:
        expanded_hits = semantic_search.search(
            effective_query,
            top_k=top_k,
            participant=participant,
            date_from=date_from,
            date_to=date_to,
        )
        seen_ids = {r["message_id"] for r in search_results}
        for hit in expanded_hits:
            if hit["message_id"] not in seen_ids:
                search_results.append(hit)
                seen_ids.add(hit["message_id"])

    meaningful_hits = [r for r in search_results if _is_meaningful_hit(r)]

    # Anchor previously cited messages for follow-up questions (e.g. "Who was supposed to do that?")
    anchored_hits = []
    if is_followup and prior_msg_ids and hasattr(semantic_search, "get_message_with_context"):
        seen_ids = {r["message_id"] for r in meaningful_hits}
        for p_id in prior_msg_ids[:4]:
            if p_id in seen_ids:
                continue
            anchored = semantic_search.get_message_with_context(p_id)
            if anchored and semantic_search._matches_constraints(
                anchored, participant=participant, date_from=date_from, date_to=date_to
            ):
                anchored["relevance_percent"] = 100.0
                anchored["score"] = 1.0
                anchored["semantic_score"] = 1.0
                anchored["keyword_score"] = 0.0
                anchored["ai_score"] = 0.0
                anchored_hits.append(anchored)
                seen_ids.add(p_id)

    combined_hits = anchored_hits + meaningful_hits
    matched_actions = _select_relevant_actions(
        actionable_df,
        effective_query,
        participant=participant,
        date_from=date_from,
        date_to=date_to,
    )

    # If neither strong messages nor matching actions exist, honestly report insufficient evidence
    if not combined_hits and not matched_actions:
        scope_note = ""
        if participant and participant != "Overall":
            scope_note += f" for participant '{participant}'"
        if date_from or date_to:
            scope_note += f" within dates {date_from or '...'} to {date_to or '...'}"
        return {
            "answer": (
                f"The conversation export does not contain enough relevant information{scope_note} "
                "to answer this question reliably."
            ),
            "citations": [],
            "claim_citations": [],
            "grounding_status": "insufficient_evidence",
            "sufficient_evidence": False,
            "limitation_note": "No retrieved messages or extracted commitments cleared the relevance threshold.",
        }

    # 3. Assemble chronological context including nearby conversational window
    context_by_id = {}
    hit_ids = {r["message_id"] for r in combined_hits}

    for r in combined_hits[:10]:
        for ctx_msg in r.get("context") or [r]:
            c_id = int(ctx_msg["message_id"])
            if c_id not in context_by_id:
                context_by_id[c_id] = {
                    "message_id": c_id,
                    "date": str(ctx_msg.get("date", "")),
                    "user": str(ctx_msg.get("user", "")),
                    "message": str(ctx_msg.get("message", "")),
                    "is_hit": c_id in hit_ids,
                    "relevance": r.get("relevance_percent", 0) if c_id == r["message_id"] else 0,
                    "ai_result": r.get("ai_result") if c_id == r["message_id"] else None,
                }

    sorted_ctx = sorted(context_by_id.values(), key=lambda x: x["message_id"])

    evidence_lookup = {}
    context_lines = []
    for item in sorted_ctx:
        m_id = item["message_id"]
        tag = "[MATCH]" if item["is_hit"] else "[CONTEXT]"
        context_lines.append(f"{tag} [Msg #{m_id}] {item['date']} - {item['user']}: {item['message']}")
        evidence_lookup[m_id] = {
            **item,
            "text_blob": f"{item['user']} {item['date']} {item['message']}",
        }

    action_context_lines = []
    for act in matched_actions:
        m_id = int(act["message_id"])
        due_val = act.get("normalized_deadline") or act.get("deadline_text") or act.get("deadline") or "Not specified"
        assignee = act.get("assigned_to") or "unassigned"
        requester = act.get("requested_by")
        status = act.get("status") or "pending"
        is_comm = bool(act.get("is_commitment", False))
        req_info = f", Requested by: {requester}" if requester and not pd.isna(requester) else ""
        action_line = (
            f"• [Msg #{m_id}] ({act.get('type', 'action')} | commitment={is_comm}): "
            f"{act.get('task') or act.get('message')} "
            f"[Assigned to: {assignee}{req_info}, Due: {due_val}, Status: {status}, Priority: {act.get('priority')}]"
        )
        action_context_lines.append(action_line)
        if m_id not in evidence_lookup:
            evidence_lookup[m_id] = {
                "message_id": m_id,
                "date": str(act.get("date", "")),
                "user": str(act.get("user", "")),
                "message": str(act.get("evidence") or act.get("message") or act.get("task") or ""),
                "is_hit": False,
                "relevance": 0,
                "ai_result": None,
                "text_blob": action_line,
            }
        else:
            evidence_lookup[m_id]["text_blob"] += " " + action_line

    context_str = "\n".join(context_lines) if context_lines else "None"
    actions_str = "\n".join(action_context_lines) if action_context_lines else "None"

    history_lines = []
    for turn in chat_history[-6:]:
        role_label = "User" if turn.get("role") == "user" else "Assistant"
        history_lines.append(f"{role_label}: {turn.get('content')}")
    history_str = "\n".join(history_lines) if history_lines else "No prior turns."

    # 4. Query Gemini for strictly grounded structured answer
    client = None
    failure_reason = None
    if not _is_network_available():
        failure_reason = "offline"
    else:
        try:
            client = get_gemini_client()
        except ValueError:
            failure_reason = "missing_api_key"
        except Exception:
            failure_reason = "error_fallback"

    parsed_output = None
    raw_fallback_text = None

    if client is not None:
        system_instruction = (
            "You are ChatMind Copilot analyzing a WhatsApp conversation export.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Answer ONLY using facts explicitly present in Conversation Messages and Structured Actions.\n"
            "2. NEVER guess, extrapolate, or invent assignees, deadlines, dates, or decisions.\n"
            "3. Cite exact supporting message IDs inline as [Msg #ID] and in `claims` / `cited_message_ids`.\n"
            "4. Resolve follow-up pronouns ('that', 'it', 'they', 'when was it due') using Recent Conversation History + retrieved evidence.\n"
            "5. If the supplied context does not contain enough information, set sufficient_evidence=false and explicitly state that the export does not contain enough information."
        )

        prompt = f"""Conversation Messages (with surrounding context):
{context_str}

Structured Actions & Commitments:
{actions_str}

Recent Conversation History:
{history_str}

Current User Question: {query}

Return a strictly grounded structured response."""

        for model_name in AVAILABLE_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "system_instruction": system_instruction,
                        "temperature": 0.1,
                        "response_mime_type": "application/json",
                        "response_schema": CopilotGroundedOutput,
                    },
                )
                resp_text = getattr(response, "text", None)
                if not resp_text or not str(resp_text).strip():
                    failure_reason = "malformed_response"
                    continue
                try:
                    parsed_output = CopilotGroundedOutput.model_validate_json(resp_text)
                    failure_reason = None
                    break
                except Exception:
                    # Graceful handling if model returned non-JSON prose instead of schema JSON
                    raw_fallback_text = str(resp_text).strip()
                    failure_reason = "malformed_response"
                    break
            except Exception as err:
                err_str = str(err)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    continue
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    failure_reason = "quota_exhausted"
                    break
                failure_reason = "error_fallback"
                continue

    # 5. Validate structured or plain-text model response against supplied evidence
    claim_citations = []
    valid_cited_ids = []
    limitation_note = None
    sufficient_evidence = True
    grounding_status = "grounded"

    if parsed_output is not None:
        answer_text = parsed_output.answer.strip()
        sufficient_evidence = bool(parsed_output.sufficient_evidence)
        limitation_note = parsed_output.limitation_note

        # Gather all claimed IDs (both from structured claims & inline [Msg #ID] tags)
        inline_ids = [int(x) for x in re.findall(r"\[Msg\s*#?(\d+)\]", answer_text, flags=re.IGNORECASE)]
        candidate_cited = list(dict.fromkeys(list(parsed_output.cited_message_ids) + inline_ids))
        valid_cited_ids = [m_id for m_id in candidate_cited if m_id in evidence_lookup]

        # Strip hallucinated [Msg #999] references that don't exist in supplied evidence
        invalid_ids = [m_id for m_id in candidate_cited if m_id not in evidence_lookup]
        for bad_id in invalid_ids:
            answer_text = re.sub(rf"\[Msg\s*#?{bad_id}\]", "[unverified ref removed]", answer_text, flags=re.IGNORECASE)

        unsupported_claims = 0
        for cl in parsed_output.claims:
            cl_ids = list(dict.fromkeys(cl.message_ids or valid_cited_ids))
            supported, checked_ids = _claim_supported_by_evidence(cl.statement, cl_ids, evidence_lookup)
            if not supported:
                unsupported_claims += 1
            claim_citations.append({
                "statement": cl.statement,
                "message_ids": checked_ids,
                "supported": supported,
            })
            for cid in checked_ids:
                if cid not in valid_cited_ids:
                    valid_cited_ids.append(cid)

        if not sufficient_evidence:
            grounding_status = "insufficient_evidence"
        elif not valid_cited_ids:
            grounding_status = "insufficient_evidence"
            sufficient_evidence = False
            limitation_note = (
                "No specific message IDs in the export verified this response. "
                "Please inspect the retrieved context messages directly."
            )
            answer_text += f"\n\n*Note: {limitation_note}*"
        elif unsupported_claims > 0:
            limitation_note = (
                f"{unsupported_claims} statement(s) could not be fully verified against their cited message text; "
                "inspect the cited messages below to confirm."
            )
        elif not claim_citations:
            limitation_note = (
                "Claim-level validation was inferred from message IDs without granular claim breakdown."
            )

    elif raw_fallback_text and re.search(r"\[Msg\s*#?\d+\]", raw_fallback_text, flags=re.IGNORECASE):
        # Plain text fallback containing explicit citations -> validate IDs and sentences
        answer_text = raw_fallback_text
        inline_ids = [int(x) for x in re.findall(r"\[Msg\s*#?(\d+)\]", answer_text, flags=re.IGNORECASE)]
        valid_cited_ids = [m_id for m_id in dict.fromkeys(inline_ids) if m_id in evidence_lookup]
        for bad_id in dict.fromkeys(inline_ids):
            if bad_id not in evidence_lookup:
                answer_text = re.sub(rf"\[Msg\s*#?{bad_id}\]", "[unverified ref removed]", answer_text, flags=re.IGNORECASE)

        if not valid_cited_ids:
            sufficient_evidence = False
            grounding_status = "insufficient_evidence"
            answer_text = _format_offline_fallback("Malformed model output without valid citations", combined_hits, matched_actions)
        else:
            grounding_status = "grounded"
            limitation_note = "Model returned unstructured text; citations were verified by message ID."

    else:
        # Honest offline / quota / key / error fallback
        reason_map = {
            "offline": ("Offline mode — network unavailable", "offline_fallback"),
            "missing_api_key": ("GEMINI_API_KEY not configured", "offline_fallback"),
            "quota_exhausted": ("Gemini API quota exhausted", "quota_fallback"),
            "malformed_response": ("Model returned malformed output", "error_fallback"),
            "error_fallback": ("AI service temporarily unavailable", "error_fallback"),
        }
        label, status_code = reason_map.get(
            failure_reason or "offline",
            ("AI synthesis unavailable", "error_fallback"),
        )
        grounding_status = status_code
        sufficient_evidence = bool(combined_hits or matched_actions)
        answer_text = _format_offline_fallback(label, combined_hits, matched_actions)
        valid_cited_ids = [r["message_id"] for r in combined_hits[:4]]
        limitation_note = f"Direct excerpt fallback ({label})."

    # 6. Build auditable citations distinguishing cited evidence vs retrieved context
    citations = []
    seen_cit_ids = set()

    for m_id in valid_cited_ids:
        if m_id in evidence_lookup and m_id not in seen_cit_ids:
            ev = evidence_lookup[m_id]
            citations.append({
                "message_id": m_id,
                "user": ev["user"],
                "message": ev["message"],
                "date": str(ev["date"]),
                "relevance": ev.get("relevance", 0),
                "ai_result": ev.get("ai_result"),
                "cited_in_answer": True,
                "grounding_role": "cited_evidence",
            })
            seen_cit_ids.add(m_id)

    for r in combined_hits[:6]:
        m_id = int(r["message_id"])
        if m_id not in seen_cit_ids:
            citations.append({
                "message_id": m_id,
                "user": r["user"],
                "message": r["message"],
                "date": str(r.get("date", "")),
                "relevance": r.get("relevance_percent", 0),
                "ai_result": r.get("ai_result"),
                "cited_in_answer": False,
                "grounding_role": "retrieved_context",
            })
            seen_cit_ids.add(m_id)

    return {
        "answer": answer_text,
        "citations": citations,
        "claim_citations": claim_citations,
        "grounding_status": grounding_status,
        "sufficient_evidence": sufficient_evidence,
        "limitation_note": limitation_note,
    }


def get_suggested_prompts(df=None, actionable_df=None):
    """
    Return context-aware starter prompts for the copilot.
    """
    prompts = [
        "What are all the upcoming deadlines and due dates?",
        "Which questions were asked in the chat but never answered?",
        "Summarize the main topics discussed between participants.",
        "What tasks or commitments were made by the team?",
    ]
    return prompts
