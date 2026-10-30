import re


# Strong action phrases.
# Includes common English + Hinglish/WhatsApp expressions with flexible spelling.
ACTION_PATTERNS = [
    r"\b(submit|complete|finish|prepare|create|make|update|fix|review|fill|solve|send|share|upload|forward|attach|download)\b",
    r"\b(bhar\s*d[eo]|bhej\s*d[eo]|bhej\s*dena|send\s*kar|share\s*kar|upload\s*kar|forward\s*kar)\b",
    r"\b(check\s*kar|check\s*karke|bata\s*dena|bata\s*do|bata\s*de|bta\s*d[eo]|pta\s*krke|pata\s*karke)\b",
    r"\b(kar\s*dena|kar\s*do|kar\s*de|kr\s*dena|kr\s*do|kr\s*de|karke\s*bhej|karna\s*hai|krna\s*hai)\b",
    r"\b(ans\s*bhej|answer\s*bhej|questions?\s*solve|form\s*bhar|assignment\s*bhej)\b",
]


# Requests.
REQUEST_PATTERNS = [
    r"\b(can\s*you|could\s*you|would\s*you|please|pls|plz|plzz)\b",
    r"\b(mujhe.*bhej|mujhe.*chahiye|hume.*chahiye|humko.*bhej)\b",
    r"\b(ek\s*baar.*bata|ek\s*bar.*bata|bta\s*sakte\s*ho|bata\s*sakte\s*ho)\b",
    r"\b(de\s*de|de\s*do|bhej\s*na|bata\s*na)\b",
]


# Deadline / time-related signals.
DEADLINE_PATTERNS = [
    r"\b(today|tomorrow|tonight|morning|evening|afternoon)\b",
    r"\b(aaj|kal|parso|raat|subah|shaam|dopahar)\b",
    r"\b(deadline|due\s*date|due\s*time|due|before|within|by|last\s*date)\b",
    r"\b(\d{1,2}\s*(?:baje|bje|am|pm))\b",
    r"\b(submit.*\d+|assignment.*\d+|exam.*\d+|test.*\d+)\b",
    r"\b\d{1,2}(st|nd|rd|th)\b",
]


# Decision-related signals.
DECISION_PATTERNS = [
    r"\b(decide|decided|decision|final|finalized|choose|selected|agreed|confirmed|fixed)\b",
    r"\b(decide\s*kar|decide\s*kr|final\s*kar|select\s*kar|confirm\s*kar|done\s*hai|pakka)\b",
    r"\b(we\s*will|we\'ll|lets|let\'s|plan\s*hai)\b",
]


# Obvious messages that should never go to the AI.
NOISE_PATTERNS = [
    r"^(ok|okay|okk|k|kk|yes|no|haan|ha|hmm|hm|lol|haha|hehe)$",
    r"^(good morning|good night|gn|gm)$",
    r"^[😂🤣😭❤️👍🙏😊😅🙂🙃]+$",
]


def _contains_pattern(message, patterns):
    """Return True if any pattern matches."""
    return any(
        re.search(pattern, message, flags=re.IGNORECASE)
        for pattern in patterns
    )


def calculate_candidate_score(message):
    """
    Calculate how likely a message is to contain
    actionable information.
    """

    if not isinstance(message, str):
        return 0, []

    message = message.strip().lower()

    if not message:
        return 0, []

    # Very short conversational messages are usually noise.
    if len(message.split()) <= 1:
        return 0, []

    # Obvious noise.
    for pattern in NOISE_PATTERNS:
        if re.fullmatch(pattern, message):
            return 0, []

    # URLs alone are not enough to make a message actionable.
    text_without_urls = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        message
    ).strip()

    if not text_without_urls:
        return 0, []

    score = 0
    reasons = []

    if _contains_pattern(message, ACTION_PATTERNS):
        score += 3
        reasons.append("action")

    if _contains_pattern(message, REQUEST_PATTERNS):
        score += 2
        reasons.append("request")

    if _contains_pattern(message, DEADLINE_PATTERNS):
        score += 3
        reasons.append("deadline")

    if _contains_pattern(message, DECISION_PATTERNS):
        score += 2
        reasons.append("decision")

    # A question by itself is weak evidence, but when combined with keywords it's actionable
    if "?" in message:
        score += 1
        reasons.append("question")

    return score, reasons


def is_candidate(message):
    """
    Return True when a message has enough evidence
    to be sent for further AI analysis.
    """

    score, _ = calculate_candidate_score(message)

    # Conservative threshold.
    return score >= 3


def filter_candidates(df):
    """
    Filter the DataFrame and attach candidate metadata.
    """

    result = df.copy()

    scores = []
    reasons = []

    for message in result["message"]:
        score, reason = calculate_candidate_score(message)
        scores.append(score)
        reasons.append(", ".join(reason))

    result["candidate_score"] = scores
    result["candidate_reason"] = reasons
    result["is_candidate"] = result["candidate_score"] >= 3

    # Remove WhatsApp system/group notifications.
    candidates = result[
        (result["is_candidate"])
        & (result["user"] != "group_notification")
    ].copy()

    return candidates
