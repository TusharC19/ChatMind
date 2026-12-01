import json
import os
import uuid
from datetime import datetime, timezone


VALID_FEEDBACK_LABELS = [
    "correct",
    "incorrect",
    "wrong classification",
    "wrong assignee / deadline",
    "missing action",
]

DEFAULT_FEEDBACK_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "feedback_logs", "feedback.jsonl")
)


def save_feedback(
    label,
    target_type="action",
    message_id=None,
    predicted_type=None,
    predicted_assigned_to=None,
    predicted_deadline=None,
    note=None,
    filepath=DEFAULT_FEEDBACK_PATH,
):
    """
    Append a lightweight, privacy-conscious feedback record to local JSONL storage.
    Avoids storing raw chat text or unnecessary personal identifiers.
    """
    clean_label = str(label or "").strip().lower()
    if clean_label not in VALID_FEEDBACK_LABELS:
        raise ValueError(f"Unsupported feedback label: {label}")

    clean_note = str(note).strip()[:200] if note else None

    record = {
        "feedback_id": str(uuid.uuid4())[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_type": str(target_type),
        "message_id": int(message_id) if message_id is not None else None,
        "label": clean_label,
        "predicted_type": str(predicted_type) if predicted_type else None,
        "predicted_assigned_to": str(predicted_assigned_to) if predicted_assigned_to else None,
        "predicted_deadline": str(predicted_deadline) if predicted_deadline else None,
        "note": clean_note,
    }

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def load_feedback(filepath=DEFAULT_FEEDBACK_PATH):
    """Load saved local feedback records."""
    if not os.path.exists(filepath):
        return []

    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def summarize_feedback(records):
    """Summarize feedback counts by category and perceived accuracy rate."""
    counts = {lbl: 0 for lbl in VALID_FEEDBACK_LABELS}
    for rec in records:
        lbl = str(rec.get("label", "")).lower()
        if lbl in counts:
            counts[lbl] += 1

    total = len(records)
    reviewed_items = total - counts["missing action"]
    accuracy_estimate = (
        round(counts["correct"] / reviewed_items, 4)
        if reviewed_items > 0
        else None
    )

    return {
        "total": total,
        "counts": counts,
        "reviewed_items": reviewed_items,
        "correct_rate": accuracy_estimate,
    }
