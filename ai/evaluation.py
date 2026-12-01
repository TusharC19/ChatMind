import json
import os
from datetime import date
import pandas as pd

from ai.candidate_filter import filter_candidates
from ai.commitment_utils import UNASSIGNED_VALUE, clean_optional_text, deduplicate_actions
from ai.postprocessor import _evidence_exists_in_context, _get_context_text, validate_ai_results
from ai.semantic_search import SemanticSearch
import helper


DEFAULT_DATASET_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "evaluation", "synthetic_eval_dataset.json")
)


def compute_binary_metrics(y_true, y_pred):
    """Compute precision, recall, F1, and counts for binary labels."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if bool(t) and bool(p))
    fp = sum(1 for t, p in zip(y_true, y_pred) if not bool(t) and bool(p))
    fn = sum(1 for t, p in zip(y_true, y_pred) if bool(t) and not bool(p))
    support = sum(1 for t in y_true if bool(t))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": support,
    }


def load_evaluation_dataset(dataset_path=DEFAULT_DATASET_PATH):
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_chat_dataframe(dataset):
    rows = []
    for item in dataset.get("messages", []):
        rows.append({
            "message_id": int(item["message_id"]),
            "date": pd.to_datetime(item["date"]),
            "user": item["user"],
            "message": item["message"],
        })
    return pd.DataFrame(rows)


def evaluate_candidate_filter(dataset, chat_df):
    candidates = filter_candidates(chat_df)
    pred_ids = set(candidates["message_id"].astype(int)) if not candidates.empty else set()

    y_true = []
    y_pred = []
    for item in dataset.get("messages", []):
        m_id = int(item["message_id"])
        y_true.append(bool(item["expected"].get("is_candidate", False)))
        y_pred.append(m_id in pred_ids)

    return compute_binary_metrics(y_true, y_pred)


def evaluate_extraction_results(dataset, chat_df, raw_predictions_df):
    """
    Validate raw predictions through validate_ai_results and compute:
    - Overall actionable precision / recall / F1
    - Per-category precision / recall / F1 (task, request, deadline, decision)
    - Explicit commitment F1
    - Assignee accuracy & normalized deadline accuracy
    - Evidence support rate (against actual message context)
    """
    ref_str = dataset.get("metadata", {}).get("reference_date")
    ref_date = pd.to_datetime(ref_str).date() if ref_str else date.today()

    # Align date/user/message onto raw_predictions_df if only message_id + extracted fields supplied
    merged_raw = raw_predictions_df.copy()
    if "date" not in merged_raw.columns or "user" not in merged_raw.columns or "message" not in merged_raw.columns:
        msg_meta = chat_df[["message_id", "date", "user", "message"]].copy()
        merged_raw = merged_raw.merge(
            msg_meta,
            on="message_id",
            how="left",
            suffixes=("", "_chat"),
        )

    validated = validate_ai_results(merged_raw, chat_df, reference_date=ref_date)
    pred_by_id = {int(r["message_id"]): r for _, r in validated.iterrows()} if not validated.empty else {}

    messages = dataset.get("messages", [])
    y_true_actionable = []
    y_pred_actionable = []
    y_true_commit = []
    y_pred_commit = []

    categories = ["task", "request", "deadline", "decision"]
    cat_true = {c: [] for c in categories}
    cat_pred = {c: [] for c in categories}

    assignee_matches = 0
    assignee_total = 0
    deadline_matches = 0
    deadline_total = 0
    evidence_supported = 0
    evidence_total = 0

    for item in messages:
        m_id = int(item["message_id"])
        exp = item["expected"]
        exp_type = str(exp.get("type", "none")).lower()
        exp_actionable = bool(exp.get("is_important", False)) and exp_type in {"task", "request", "deadline", "decision"}
        exp_commit = bool(exp.get("is_commitment", False))

        pred_row = pred_by_id.get(m_id)
        if pred_row is not None:
            pred_type = str(pred_row.get("type", "none")).lower()
            pred_actionable = bool(pred_row.get("is_important", False)) and pred_type in {"task", "request", "deadline", "decision"}
            pred_commit = bool(pred_row.get("is_commitment", False))
            pred_assignee = clean_optional_text(pred_row.get("assigned_to")) or UNASSIGNED_VALUE
            pred_norm_dl = clean_optional_text(pred_row.get("normalized_deadline"))
            pred_evidence = clean_optional_text(pred_row.get("evidence"))
        else:
            pred_type = "none"
            pred_actionable = False
            pred_commit = False
            pred_assignee = UNASSIGNED_VALUE
            pred_norm_dl = None
            pred_evidence = None

        y_true_actionable.append(exp_actionable)
        y_pred_actionable.append(pred_actionable)
        y_true_commit.append(exp_commit)
        y_pred_commit.append(pred_commit)

        for cat in categories:
            cat_true[cat].append(exp_type == cat)
            cat_pred[cat].append(pred_type == cat)

        if exp_actionable or pred_actionable:
            assignee_total += 1
            exp_assignee = clean_optional_text(exp.get("assigned_to")) or UNASSIGNED_VALUE
            if pred_assignee.lower() == exp_assignee.lower():
                assignee_matches += 1

            deadline_total += 1
            exp_norm_dl = clean_optional_text(exp.get("normalized_deadline"))
            if pred_norm_dl == exp_norm_dl:
                deadline_matches += 1

        if pred_row is not None and pred_type != "none" and bool(pred_row.get("is_important", False)):
            evidence_total += 1
            ctx = _get_context_text(chat_df, m_id, window=2)
            ctx_ok = bool(pred_evidence and _evidence_exists_in_context(pred_evidence, ctx))
            gold_sub = clean_optional_text(exp.get("evidence_substring"))
            gold_ok = True if not gold_sub else bool(pred_evidence and gold_sub.lower() in pred_evidence.lower())
            if ctx_ok and gold_ok:
                evidence_supported += 1

    deduped = deduplicate_actions(
        validated[validated["type"].isin(["task", "request", "deadline", "decision"])]
        if not validated.empty
        else validated
    )

    return {
        "overall_actionable": compute_binary_metrics(y_true_actionable, y_pred_actionable),
        "explicit_commitment": compute_binary_metrics(y_true_commit, y_pred_commit),
        "by_category": {
            cat: compute_binary_metrics(cat_true[cat], cat_pred[cat])
            for cat in categories
        },
        "assignee_accuracy": round(assignee_matches / assignee_total, 4) if assignee_total > 0 else 0.0,
        "deadline_normalization_accuracy": round(deadline_matches / deadline_total, 4) if deadline_total > 0 else 0.0,
        "evidence_support_rate": round(evidence_supported / evidence_total, 4) if evidence_total > 0 else 0.0,
        "evidence_supported_count": evidence_supported,
        "evidence_checked_count": evidence_total,
        "raw_validated_count": len(validated) if not validated.empty else 0,
        "deduplicated_action_count": len(deduped) if deduped is not None and not deduped.empty else 0,
    }


def evaluate_questions(dataset, chat_df):
    q_df = helper.detect_unanswered_questions(chat_df)
    detected_by_id = {int(r["message_id"]): r for _, r in q_df.iterrows()} if not q_df.empty else {}

    y_true_q = []
    y_pred_q = []
    unanswered_matches = 0
    unanswered_total = 0

    for item in dataset.get("messages", []):
        m_id = int(item["message_id"])
        exp_q = bool(item["expected"].get("is_question", False))
        exp_ans = bool(item["expected"].get("is_answered", False))

        pred_row = detected_by_id.get(m_id)
        pred_q = pred_row is not None
        y_true_q.append(exp_q)
        y_pred_q.append(pred_q)

        if exp_q:
            unanswered_total += 1
            pred_ans = bool(pred_row["is_answered"]) if pred_row is not None else False
            if pred_ans == exp_ans:
                unanswered_matches += 1

    return {
        "question_detection": compute_binary_metrics(y_true_q, y_pred_q),
        "answer_status_accuracy": round(unanswered_matches / unanswered_total, 4) if unanswered_total > 0 else 0.0,
        "questions_evaluated": unanswered_total,
    }


def evaluate_retrieval(dataset, chat_df, validated_df=None, use_vector_model=False, top_k=3):
    queries = dataset.get("retrieval_queries", [])
    if not queries:
        return {"recall_at_k": 0.0, "mrr": 0.0, "queries_evaluated": 0, "top_k": top_k}

    if use_vector_model:
        ss = SemanticSearch(window=1)
    else:
        # Deterministic lexical/AI hybrid mode (zero heavy model dependency)
        from unittest.mock import patch
        with patch("ai.semantic_search.get_shared_encoder", return_value=None):
            ss = SemanticSearch(window=1)

    ss.build_index(chat_df, ai_results=validated_df)

    hits_at_k = 0
    rr_sum = 0.0
    for q_item in queries:
        expected_ids = set(int(x) for x in q_item["expected_message_ids"])
        results = ss.search(q_item["query"], top_k=top_k)
        returned_ids = [int(r["message_id"]) for r in results]

        if expected_ids & set(returned_ids):
            hits_at_k += 1

        rr = 0.0
        for rank, r_id in enumerate(returned_ids, start=1):
            if r_id in expected_ids:
                rr = 1.0 / rank
                break
        rr_sum += rr

    n = len(queries)
    return {
        "recall_at_k": round(hits_at_k / n, 4),
        "mrr": round(rr_sum / n, 4),
        "queries_evaluated": n,
        "top_k": top_k,
    }


def run_benchmark(dataset_path=DEFAULT_DATASET_PATH, mode="deterministic", use_vector_model=False):
    """
    Run full reproducible evaluation suite on the synthetic benchmark dataset.
    `mode="deterministic"` runs offline with zero API calls using the dataset's
    reference fixture; `mode="live"` calls `analyze_chat` (requires GEMINI_API_KEY).
    """
    dataset = load_evaluation_dataset(dataset_path)
    chat_df = build_chat_dataframe(dataset)

    candidate_metrics = evaluate_candidate_filter(dataset, chat_df)

    if mode == "live":
        from ai.analyzer import analyze_chat
        raw_df = analyze_chat(chat_df, window=2, batch_size=5, delay=1)
    else:
        raw_df = pd.DataFrame(dataset.get("deterministic_model_fixture", []))

    extraction_metrics = evaluate_extraction_results(dataset, chat_df, raw_df)
    question_metrics = evaluate_questions(dataset, chat_df)

    ref_str = dataset.get("metadata", {}).get("reference_date")
    ref_date = pd.to_datetime(ref_str).date() if ref_str else date.today()
    merged_raw = raw_df.merge(
        chat_df[["message_id", "date", "user", "message"]],
        on="message_id",
        how="left",
    ) if not raw_df.empty and "date" not in raw_df.columns else raw_df
    validated_df = validate_ai_results(merged_raw, chat_df, reference_date=ref_date)

    retrieval_metrics = evaluate_retrieval(
        dataset,
        chat_df,
        validated_df=validated_df,
        use_vector_model=use_vector_model,
        top_k=3,
    )

    meta = dataset.get("metadata", {})
    return {
        "dataset_name": meta.get("name", "Synthetic Benchmark"),
        "dataset_size": len(dataset.get("messages", [])),
        "retrieval_query_count": len(dataset.get("retrieval_queries", [])),
        "mode": mode,
        "candidate_filter": candidate_metrics,
        "extraction": extraction_metrics,
        "questions": question_metrics,
        "retrieval": retrieval_metrics,
        "limitations": meta.get("limitations", []),
    }


def format_evaluation_report(report):
    ext = report["extraction"]
    overall = ext["overall_actionable"]
    comm = ext["explicit_commitment"]
    cand = report["candidate_filter"]
    ques = report["questions"]
    ret = report["retrieval"]

    lines = [
        f"=== {report['dataset_name']} ===",
        f"Mode: {report['mode']} | Messages: {report['dataset_size']} | QA Queries: {report['retrieval_query_count']}",
        "",
        f"Candidate Filter        -> P={cand['precision']:.3f}  R={cand['recall']:.3f}  F1={cand['f1']:.3f} (TP={cand['tp']}, FP={cand['fp']}, FN={cand['fn']})",
        f"Actionable Extraction   -> P={overall['precision']:.3f}  R={overall['recall']:.3f}  F1={overall['f1']:.3f} (TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']})",
        f"Explicit Commitments    -> P={comm['precision']:.3f}  R={comm['recall']:.3f}  F1={comm['f1']:.3f}",
        "",
        "Per-Category Extraction Metrics:",
    ]

    for cat, m in ext["by_category"].items():
        lines.append(
            f"  - {cat:<10} -> P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f} (support={m['support']})"
        )

    lines.extend([
        "",
        f"Assignee Accuracy       -> {ext['assignee_accuracy']:.3f}",
        f"Deadline Norm Accuracy  -> {ext['deadline_normalization_accuracy']:.3f}",
        f"Evidence Support Rate   -> {ext['evidence_support_rate']:.3f} ({ext['evidence_supported_count']}/{ext['evidence_checked_count']})",
        f"Deduplicated Actions    -> {ext['deduplicated_action_count']} (from {ext['raw_validated_count']} validated rows)",
        "",
        f"Question Detection      -> P={ques['question_detection']['precision']:.3f}  R={ques['question_detection']['recall']:.3f}  F1={ques['question_detection']['f1']:.3f}",
        f"Question Answer Status  -> Accuracy={ques['answer_status_accuracy']:.3f} ({ques['questions_evaluated']} questions)",
        f"Retrieval (Top-{ret['top_k']})       -> Recall@{ret['top_k']}={ret['recall_at_k']:.3f}  MRR={ret['mrr']:.3f}",
        "",
        "Limitations:",
    ])

    for lim in report.get("limitations", []):
        lines.append(f"  * {lim}")

    return "\n".join(lines)
