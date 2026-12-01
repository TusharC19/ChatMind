import sys
import os
import pandas as pd
from ai.extractor import get_gemini_client, AVAILABLE_MODELS
from ai.semantic_search import _is_network_available


def ask_copilot(
    query,
    df,
    semantic_search,
    chat_history=None,
    actionable_df=None
):
    """
    Multi-turn Conversational RAG Copilot for WhatsApp chat exports.

    Parameters
    ----------
    query : str
        User question.
    df : pd.DataFrame
        Preprocessed chat DataFrame.
    semantic_search : SemanticSearch
        Indexed SemanticSearch instance.
    chat_history : list of dict, optional
        Previous turns [{'role': 'user'|'assistant', 'content': str}].
    actionable_df : pd.DataFrame, optional
        Detected action items to cross-reference.

    Returns
    -------
    dict
        {
            'answer': str,
            'citations': list of dict
        }
    """
    if chat_history is None:
        chat_history = []

    if not query or not query.strip():
        return {
            'answer': "Please enter a question to ask your conversation.",
            'citations': []
        }

    # 1. Retrieve top-k semantically & lexically relevant messages
    search_results = semantic_search.search(query, top_k=5)

    # 2. Extract citations and format retrieval context
    context_lines = []
    citations = []
    for r in search_results:
        m_id = r['message_id']
        u = r['user']
        m = r['message']
        d = r.get('date', '')
        score = r.get('relevance_percent', 0)
        context_lines.append(f"[Msg #{m_id}] {d} - {u}: {m}")
        citations.append({
            'message_id': m_id,
            'user': u,
            'message': m,
            'date': str(d),
            'relevance': score,
            'ai_result': r.get('ai_result')
        })

    # Add any matching action items
    action_context = []
    if actionable_df is not None and not actionable_df.empty:
        q_words = set(query.lower().split())
        for _, act in actionable_df.iterrows():
            act_text = str(act.get('task') or act.get('message', '')).lower()
            if any(w in act_text for w in q_words if len(w) > 3):
                due_val = act.get('normalized_deadline') or act.get('deadline_text') or act.get('deadline')
                assignee = act.get('assigned_to') or act.get('user') or 'unassigned'
                requester = act.get('requested_by')
                status = act.get('status') or 'pending'
                req_info = f", Requested by: {requester}" if requester and not pd.isna(requester) else ""
                action_context.append(
                    f"• Task [Msg #{act.get('message_id')}]: {act.get('task')} "
                    f"(Due: {due_val}, Assignee: {assignee}{req_info}, Status: {status}, Priority: {act.get('priority')})"
                )

    context_str = "\n".join(context_lines)
    actions_str = "\n".join(action_context) if action_context else "None"

    # Multi-turn history summary (last 3 turns)
    history_lines = []
    for turn in chat_history[-6:]:
        role_label = "User" if turn.get('role') == 'user' else "Assistant"
        history_lines.append(f"{role_label}: {turn.get('content')}")
    history_str = "\n".join(history_lines) if history_lines else "No prior turns."

    # 3. Query Gemini if network and client available
    client = get_gemini_client() if _is_network_available() else None
    answer_text = None

    if client:
        system_instruction = (
            "You are ChatMind Copilot, an AI assistant analyzing a WhatsApp conversation export. "
            "Answer the user's question accurately, concisely, and helpfully based strictly on the provided conversation messages and action items. "
            "Cite message IDs as [Msg #ID] when making specific claims or quoting participants. "
            "If the information is not present in the provided context, state that clearly without guessing or hallucinating."
        )

        prompt = f"""Conversation Messages Context:
{context_str}

Relevant Action Items:
{actions_str}

Recent Conversation History:
{history_str}

Current User Question: {query}

Provide a grounded, comprehensive answer:"""

        for model_name in AVAILABLE_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        'system_instruction': system_instruction,
                        'temperature': 0.2
                    }
                )
                if response and response.text:
                    answer_text = response.text.strip()
                    break
            except Exception:
                continue

    # Fallback synthesizer if offline or Gemini unconfigured
    if not answer_text:
        if search_results:
            top = search_results[0]
            answer_text = (
                f"Based on the most relevant discussion in **Message #{top['message_id']}** by **{top['user']}**:\n\n"
                f"> \"{top['message']}\"\n\n"
            )
            if len(search_results) > 1:
                answer_text += "Additional related context messages:\n"
                for sub in search_results[1:3]:
                    answer_text += f"- **{sub['user']}** ([Msg #{sub['message_id']}]): \"{sub['message']}\"\n"
        else:
            answer_text = "I couldn't find any relevant messages in the chat matching your question."

    return {
        'answer': answer_text,
        'citations': citations
    }


def get_suggested_prompts(df=None, actionable_df=None):
    """
    Return context-aware starter prompts for the copilot.
    """
    prompts = [
        "What are all the upcoming deadlines and due dates?",
        "Which questions were asked in the chat but never answered?",
        "Summarize the main topics discussed between participants.",
        "What tasks or commitments were made by the team?"
    ]
    return prompts
