import re
import pandas as pd
from datetime import timedelta
from collections import Counter
import helper


SYSTEM_PHRASES = {
    'end', 'encrypted', 'encryption', 'security', 'code',
    'omitted', 'deleted', 'disappearing', 'turned', 'tap',
    'change', 'timer', 'message', 'messages', 'call', 'calls'
}


def detect_storylines(
    df,
    gap_hours=4,
    min_messages=4,
    actionable_df=None,
    questions_df=None
):
    """
    Cluster chat messages into coherent conversational storylines/threads
    based on temporal idle intervals and topical keyword extraction.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed conversation DataFrame.
    gap_hours : int, optional
        Idle gap between messages to consider a new discussion thread (default: 4 hours).
    min_messages : int, optional
        Minimum number of messages for a session to be a valid storyline (default: 4).
    actionable_df : pd.DataFrame, optional
        DataFrame of AI-extracted action items to correlate with threads.
    questions_df : pd.DataFrame, optional
        DataFrame of detected questions/inquiries to correlate with threads.

    Returns
    -------
    list of dict
        List of storyline dictionaries containing metadata, keywords,
        excerpts, linked tasks, and open questions.
    """
    if df is None or df.empty:
        return []

    working_df = df.copy()
    if 'message_id' not in working_df.columns:
        working_df['message_id'] = range(1, len(working_df) + 1)

    working_df['date_dt'] = pd.to_datetime(working_df['date'], errors='coerce')
    working_df = working_df.sort_values('date_dt').reset_index(drop=True)

    # Session boundaries
    time_diff = working_df['date_dt'].diff()
    new_session = time_diff > timedelta(hours=gap_hours)
    working_df['session_id'] = new_session.cumsum()

    stopwords = helper.get_stop_words()
    url_pattern = re.compile(r'https?://\S+|www\.\S+', re.I)

    storylines = []

    for sid, group in working_df.groupby('session_id'):
        if len(group) < min_messages:
            continue

        start_time = group['date_dt'].min()
        end_time = group['date_dt'].max()
        duration_mins = max(1, int((end_time - start_time).total_seconds() / 60.0))

        users = [u for u in group['user'].unique() if u != 'group_notification']
        if not users:
            continue

        # Extract topical keywords
        words = []
        for msg in group['message']:
            msg_str = str(msg).lower()
            if msg_str == '<media omitted>' or 'end-to-end' in msg_str:
                continue
            clean = url_pattern.sub('', msg_str)
            clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', clean)
            for w in clean.split():
                w_clean = w.strip()
                if (
                    len(w_clean) > 2
                    and w_clean not in stopwords
                    and w_clean not in SYSTEM_PHRASES
                    and not w_clean.isdigit()
                ):
                    words.append(w_clean)

        top_words = [w.capitalize() for w, _ in Counter(words).most_common(5)]

        if top_words:
            title_core = " & ".join(top_words[:3])
            title = f"{title_core}"
        else:
            title = f"Chat Session ({start_time.strftime('%b %d')})"

        # Substantive excerpts
        substantive = []
        for _, r in group.iterrows():
            m = str(r['message']).strip()
            if (
                len(m) > 12
                and m != '<Media omitted>'
                and not m.startswith('http')
                and 'end-to-end' not in m
            ):
                substantive.append({
                    'message_id': int(r['message_id']),
                    'user': r['user'],
                    'message': m,
                    'date': r['date']
                })

        excerpts = substantive[:3]

        # Link action items
        group_msg_ids = set(group['message_id'].astype(int))
        linked_actions = []
        if actionable_df is not None and not actionable_df.empty:
            for _, act in actionable_df.iterrows():
                try:
                    act_m_id = int(act.get('message_id', -1))
                    if act_m_id in group_msg_ids:
                        linked_actions.append(act.to_dict())
                except Exception:
                    pass

        # Link unanswered questions
        linked_questions = []
        if questions_df is not None and not questions_df.empty:
            for _, q in questions_df.iterrows():
                try:
                    q_m_id = int(q.get('message_id', -1))
                    if q_m_id in group_msg_ids and not q.get('is_answered', True):
                        linked_questions.append(q.to_dict())
                except Exception:
                    pass

        storylines.append({
            'storyline_id': len(storylines) + 1,
            'title': title,
            'start_time': start_time,
            'end_time': end_time,
            'duration_mins': duration_mins,
            'message_count': len(group),
            'participants': users,
            'keywords': top_words,
            'excerpts': excerpts,
            'actions': linked_actions,
            'questions': linked_questions,
            'message_ids': list(group_msg_ids)
        })

    return storylines


def filter_storylines(storylines, query="", participant="Overall"):
    """
    Filter storylines by keyword query or participant.
    """
    if not storylines:
        return []

    filtered = storylines
    if participant != "Overall":
        filtered = [s for s in filtered if participant in s['participants']]

    if query and query.strip():
        q_lower = query.strip().lower()
        res = []
        for s in filtered:
            # Match title, keywords, or participants
            title_match = q_lower in s['title'].lower()
            kw_match = any(q_lower in kw.lower() for kw in s['keywords'])
            part_match = any(q_lower in p.lower() for p in s['participants'])
            excerpt_match = any(q_lower in ex['message'].lower() for ex in s['excerpts'])
            if title_match or kw_match or part_match or excerpt_match:
                res.append(s)
        filtered = res

    return filtered
