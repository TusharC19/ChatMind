import calendar
import re
from datetime import date, datetime, timedelta
import pandas as pd


UNASSIGNED_VALUE = "unassigned"
VALID_STATUSES = {"pending", "completed", "overdue", "uncertain"}

_UNKNOWN_TOKENS = {
    "", "none", "null", "nan", "unknown", "unassigned", "anyone",
    "unclear", "n/a", "na", "not specified", "unspecified", "someone", "team"
}

_AMBIGUOUS_DEADLINE_PATTERNS = [
    r"\b(?:monday|mon|tuesday|tue|tues|wednesday|wed|thursday|thu|thur|thurs|friday|fri|saturday|sat|sunday|sun)\b",
    r"\b(?:next\s+week|this\s+week|weekend|next\s+month|this\s+month|later|soon|asap|sometime|eventually|shortly)\b",
    r"\b(?:kal\s+ya\s+parso|aaj\s+ya\s+kal)\b",
    r"\b\d{1,2}(?:st|nd|rd|th)\b(?!\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec))",
]

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def clean_optional_text(value):
    """Return stripped text or None for empty/null-like values."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "null", "nan"}:
        return None
    return text


def normalize_participant(value, valid_participants=None, allow_unassigned=True):
    """
    Normalize requester or assignee name against known chat participants.
    Never invents ownership when unclear.
    """
    cleaned = clean_optional_text(value)
    if cleaned is None or cleaned.lower() in _UNKNOWN_TOKENS:
        return UNASSIGNED_VALUE if allow_unassigned else None

    if valid_participants:
        # Exact match first
        for participant in valid_participants:
            if participant == cleaned:
                return participant
        # Case-insensitive match
        cleaned_lower = cleaned.lower()
        for participant in valid_participants:
            if participant.lower() == cleaned_lower:
                return participant
        # Partial match only when unambiguous (single match on prefix/word)
        partial_matches = [
            p for p in valid_participants
            if cleaned_lower in p.lower().split() or p.lower().startswith(cleaned_lower)
        ]
        if len(partial_matches) == 1 and len(cleaned_lower) >= 3:
            return partial_matches[0]
        # Reject unknown / hallucinated names not in the conversation
        return UNASSIGNED_VALUE if allow_unassigned else None

    return cleaned


def _parse_base_date(base_date):
    """Convert base_date to a datetime.date object or return None."""
    if base_date is None or pd.isna(base_date):
        return None
    if isinstance(base_date, date) and not isinstance(base_date, datetime):
        return base_date
    if isinstance(base_date, datetime):
        return base_date.date()
    parsed = pd.to_datetime(base_date, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def normalize_deadline_expression(deadline_text, base_date=None):
    """
    Preserve the original deadline wording and resolve an unambiguous ISO date
    (YYYY-MM-DD) ONLY when the wording + message date make it unambiguous.

    Ambiguous deadlines (e.g., "Friday", "next week", "soon", "1st") remain
    unresolved (normalized_deadline=None, deadline_status="unresolved").
    """
    raw = clean_optional_text(deadline_text)
    if raw is None:
        return {
            "deadline_text": None,
            "normalized_deadline": None,
            "deadline_status": "none",
        }

    text_lower = raw.lower().strip()
    ref_date = _parse_base_date(base_date)

    # 1. Explicit ISO date: YYYY-MM-DD
    iso_match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text_lower)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        try:
            resolved = date(y, m, d)
            return {
                "deadline_text": raw,
                "normalized_deadline": resolved.isoformat(),
                "deadline_status": "resolved",
            }
        except ValueError:
            pass

    # 2. Explicit numeric date with 4-digit year: DD/MM/YYYY or DD-MM-YYYY
    dmy_match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text_lower)
    if dmy_match:
        d, m, y = int(dmy_match.group(1)), int(dmy_match.group(2)), int(dmy_match.group(3))
        try:
            resolved = date(y, m, d)
            return {
                "deadline_text": raw,
                "normalized_deadline": resolved.isoformat(),
                "deadline_status": "resolved",
            }
        except ValueError:
            pass

    # 3. Explicit "DD Month YYYY" or "Month DD, YYYY"
    d_mon_y = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+),?\s+(\d{4})\b",
        text_lower,
    )
    if d_mon_y and d_mon_y.group(2) in _MONTH_MAP:
        d = int(d_mon_y.group(1))
        m = _MONTH_MAP[d_mon_y.group(2)]
        y = int(d_mon_y.group(3))
        try:
            resolved = date(y, m, d)
            return {
                "deadline_text": raw,
                "normalized_deadline": resolved.isoformat(),
                "deadline_status": "resolved",
            }
        except ValueError:
            pass

    mon_d_y = re.search(
        r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
        text_lower,
    )
    if mon_d_y and mon_d_y.group(1) in _MONTH_MAP:
        m = _MONTH_MAP[mon_d_y.group(1)]
        d = int(mon_d_y.group(2))
        y = int(mon_d_y.group(3))
        try:
            resolved = date(y, m, d)
            return {
                "deadline_text": raw,
                "normalized_deadline": resolved.isoformat(),
                "deadline_status": "resolved",
            }
        except ValueError:
            pass

    # 4. Reject inherently ambiguous phrases before attempting relative rules
    for pattern in _AMBIGUOUS_DEADLINE_PATTERNS:
        if re.search(pattern, text_lower):
            return {
                "deadline_text": raw,
                "normalized_deadline": None,
                "deadline_status": "unresolved",
            }

    # 5. Unambiguous relative day offsets when base_date is known
    if ref_date is not None:
        has_parso = bool(re.search(r"\b(?:day\s+after\s+tomorrow|parso|parson)\b", text_lower))
        text_no_parso = re.sub(r"\bday\s+after\s+tomorrow\b", "", text_lower)
        has_kal = bool(re.search(r"\b(?:tomorrow|kal|tmrw|tmw)\b", text_no_parso))
        has_aaj = bool(re.search(r"\b(?:today|tonight|aaj)\b", text_no_parso))

        # Only resolve if multiple conflicting days aren't combined
        matches_count = sum([has_parso, has_kal, has_aaj])
        if matches_count == 1:
            if has_parso:
                resolved = ref_date + timedelta(days=2)
            elif has_kal:
                resolved = ref_date + timedelta(days=1)
            else:
                resolved = ref_date
            return {
                "deadline_text": raw,
                "normalized_deadline": resolved.isoformat(),
                "deadline_status": "resolved",
            }

    # Everything else (e.g., "by 5 pm" without date, "before exam", "end of sprint")
    return {
        "deadline_text": raw,
        "normalized_deadline": None,
        "deadline_status": "unresolved",
    }


def resolve_commitment_status(
    status=None,
    normalized_deadline=None,
    confidence=1.0,
    item_type="task",
    is_important=True,
    is_completed=False,
    reference_date=None,
):
    """
    Determine reliable commitment status: pending, completed, overdue, or uncertain.
    """
    if is_completed:
        return "completed"

    raw_status = clean_optional_text(status)
    if raw_status:
        raw_status = raw_status.lower()
        if raw_status == "completed":
            return "completed"

    item_type_clean = str(item_type or "none").strip().lower()
    try:
        conf_val = float(confidence)
    except (TypeError, ValueError):
        conf_val = 0.0

    if not bool(is_important) or item_type_clean in {"none", "information"} or conf_val < 0.5:
        return "uncertain"

    if raw_status == "uncertain":
        return "uncertain"

    norm_dl = clean_optional_text(normalized_deadline)
    if norm_dl:
        parsed_dl = _parse_base_date(norm_dl)
        ref_day = _parse_base_date(reference_date) or date.today()
        if parsed_dl is not None and parsed_dl < ref_day:
            return "overdue"

    if raw_status in {"pending", "overdue"}:
        return raw_status

    return "pending"


def _normalize_task_text(value):
    text = clean_optional_text(value)
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    stop_words = {"provided", "the", "a", "an"}
    return " ".join(w for w in text.split() if w not in stop_words)


def _normalize_key_part(value, default=""):
    cleaned = clean_optional_text(value)
    if cleaned is None:
        return default
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def deduplicate_actions(actions_df):
    """
    Merge duplicate extractions ONLY when they represent the same practical
    commitment/action in the same ownership, deadline, and conversation context.

    Does NOT merge:
    - Different assignees (e.g., Alice vs Bob committing to the same task)
    - Different requesters
    - Different deadlines
    - An unassigned request vs an explicit commitment
    - Identical wording occurring in distinct conversation contexts (>24h apart
      when no normalized deadline ties them together)
    """
    if actions_df is None or actions_df.empty:
        return actions_df

    result = actions_df.copy()

    def build_context_bucket(row):
        norm_dl = clean_optional_text(row.get("normalized_deadline"))
        if norm_dl:
            return f"dl:{norm_dl}"
        row_date = _parse_base_date(row.get("date"))
        if row_date is not None:
            return f"day:{row_date.isoformat()}"
        return "day:unknown"

    def build_action_key(row):
        task_key = _normalize_task_text(row.get("task")) or _normalize_task_text(row.get("message"))
        dl_key = (
            _normalize_key_part(row.get("normalized_deadline"))
            or _normalize_key_part(row.get("deadline_text"))
            or _normalize_key_part(row.get("deadline"))
        )
        assignee_key = _normalize_key_part(row.get("assigned_to"), default=UNASSIGNED_VALUE)
        requester_key = _normalize_key_part(row.get("requested_by"), default="")
        commitment_key = "commit" if bool(row.get("is_commitment", False)) else "non_commit"
        context_key = build_context_bucket(row)
        return (task_key, dl_key, assignee_key, requester_key, commitment_key, context_key)

    result["_action_key"] = result.apply(build_action_key, axis=1)

    result["_confidence_num"] = pd.to_numeric(
        result["confidence"],
        errors="coerce"
    ).fillna(0.0)

    type_priority = {
        "deadline": 4,
        "task": 3,
        "request": 2,
        "decision": 1,
    }

    result["_type_priority"] = (
        result["type"]
        .astype(str)
        .str.lower()
        .map(type_priority)
        .fillna(0)
    )

    result = (
        result
        .sort_values(
            ["_action_key", "_confidence_num", "_type_priority"],
            ascending=[True, False, False],
        )
        .drop_duplicates(subset="_action_key", keep="first")
        .drop(columns=["_action_key", "_confidence_num", "_type_priority"])
    )

    if "message_id" in result.columns:
        result = result.sort_values("message_id")

    return result.reset_index(drop=True)


def apply_user_overrides(
    actions_df,
    overrides_dict=None,
    action_status_dict=None,
    reference_date=None,
):
    """
    Apply user corrections (assignee, deadline, status) without overwriting
    the original AI extraction fields (`ai_assigned_to`, `ai_deadline_text`,
    `ai_normalized_deadline`, `ai_status`) or original message/evidence.
    """
    if actions_df is None or actions_df.empty:
        return actions_df

    overrides_dict = overrides_dict or {}
    action_status_dict = action_status_dict or {}

    df = actions_df.copy()

    # Ensure backward-compatible commitment columns exist
    if "requested_by" not in df.columns:
        df["requested_by"] = None
    if "assigned_to" not in df.columns:
        df["assigned_to"] = UNASSIGNED_VALUE
    if "deadline_text" not in df.columns:
        df["deadline_text"] = df["deadline"] if "deadline" in df.columns else None
    if "normalized_deadline" not in df.columns:
        df["normalized_deadline"] = None
    if "deadline_status" not in df.columns:
        df["deadline_status"] = df["deadline_text"].apply(
            lambda v: "unresolved" if clean_optional_text(v) else "none"
        )
    if "is_commitment" not in df.columns:
        df["is_commitment"] = False
    if "status" not in df.columns:
        df["status"] = "pending"

    # Snapshot immutable AI extraction values before applying user edits
    df["ai_assigned_to"] = df["assigned_to"]
    df["ai_deadline_text"] = df["deadline_text"]
    df["ai_normalized_deadline"] = df["normalized_deadline"]
    df["ai_status"] = df["status"]
    df["is_user_edited"] = False

    for idx, row in df.iterrows():
        m_id = int(row["message_id"])
        override = overrides_dict.get(m_id) or overrides_dict.get(str(m_id)) or {}
        chk_done = action_status_dict.get(m_id)

        edited = False

        if "assigned_to" in override:
            df.at[idx, "assigned_to"] = normalize_participant(override["assigned_to"])
            edited = True

        if "deadline_text" in override:
            new_dl_text = clean_optional_text(override["deadline_text"])
            df.at[idx, "deadline_text"] = new_dl_text
            df.at[idx, "deadline"] = new_dl_text
            if "normalized_deadline" in override:
                norm_val = clean_optional_text(override["normalized_deadline"])
                df.at[idx, "normalized_deadline"] = norm_val
                df.at[idx, "deadline_status"] = (
                    "resolved" if norm_val else ("unresolved" if new_dl_text else "none")
                )
            else:
                parsed = normalize_deadline_expression(new_dl_text, base_date=row.get("date"))
                df.at[idx, "normalized_deadline"] = parsed["normalized_deadline"]
                df.at[idx, "deadline_status"] = parsed["deadline_status"]
            edited = True
        elif "normalized_deadline" in override:
            norm_val = clean_optional_text(override["normalized_deadline"])
            df.at[idx, "normalized_deadline"] = norm_val
            df.at[idx, "deadline_status"] = (
                "resolved" if norm_val else ("unresolved" if clean_optional_text(df.at[idx, "deadline_text"]) else "none")
            )
            edited = True

        # Status resolution: explicit override > checkbox state > computed status
        if "status" in override and override["status"] in VALID_STATUSES:
            df.at[idx, "status"] = override["status"]
            edited = True
        elif chk_done is not None:
            is_done = bool(chk_done)
            df.at[idx, "status"] = resolve_commitment_status(
                status=df.at[idx, "status"],
                normalized_deadline=df.at[idx, "normalized_deadline"],
                confidence=df.at[idx, "confidence"],
                item_type=df.at[idx, "type"],
                is_important=df.at[idx, "is_important"],
                is_completed=is_done,
                reference_date=reference_date,
            )
            if is_done and df.at[idx, "ai_status"] != "completed":
                edited = True

        if edited:
            df.at[idx, "is_user_edited"] = True

    return df
