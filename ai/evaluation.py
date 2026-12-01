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
    tn = sum(1 for t, p in zip(y_true, y_pred) if not bool(t) and not bool(p))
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
        "tn": tn,
        "support": support,
    }


def compute_confusion_matrix(y_true, y_pred, labels):
    """Build a deterministic confusion matrix (rows=actual, cols=predicted)."""
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx_map and p in idx_map:
            matrix[idx_map[t]][idx_map[p]] += 1
    return {
        "labels": list(labels),
        "matrix": matrix,
        "total": sum(sum(row) for row in matrix),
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

    metrics = compute_binary_metrics(y_true, y_pred)
    metrics["confusion_matrix"] = compute_confusion_matrix(
        ["Candidate" if t else "Non-Candidate" for t in y_true],
        ["Candidate" if p else "Non-Candidate" for p in y_pred],
        labels=["Non-Candidate", "Candidate"],
    )
    return metrics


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
    all_type_labels = ["task", "request", "deadline", "decision", "information", "none"]
    cat_true = {c: [] for c in categories}
    cat_pred = {c: [] for c in categories}
    y_true_types = []
    y_pred_types = []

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
        y_true_types.append(exp_type if exp_type in all_type_labels else "none")
        y_pred_types.append(pred_type if pred_type in all_type_labels else "none")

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
        "type_confusion_matrix": compute_confusion_matrix(y_true_types, y_pred_types, all_type_labels),
        "actionable_confusion_matrix": compute_confusion_matrix(
            ["Actionable" if t else "Non-Actionable" for t in y_true_actionable],
            ["Actionable" if p else "Non-Actionable" for p in y_pred_actionable],
            labels=["Non-Actionable", "Actionable"],
        ),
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
    y_true_q_status = []
    y_pred_q_status = []
    unanswered_matches = 0
    unanswered_total = 0

    for item in dataset.get("messages", []):
        m_id = int(item["message_id"])
        exp = item["expected"]
        exp_q = bool(exp.get("is_question", False))
        exp_ans = bool(exp.get("is_answered", False))

        pred_row = detected_by_id.get(m_id)
        pred_q = pred_row is not None
        y_true_q.append(exp_q)
        y_pred_q.append(pred_q)

        if exp_q:
            unanswered_total += 1
            pred_ans = bool(pred_row["is_answered"]) if pred_row is not None else False
            if pred_ans == exp_ans:
                unanswered_matches += 1
            exp_status = exp.get("question_status") or ("Answered" if exp_ans else "Unanswered")
            pred_status = str(pred_row["status"]) if pred_row is not None else "Unanswered"
            y_true_q_status.append(exp_status)
            y_pred_q_status.append(pred_status)

    q_status_labels = ["Answered", "Uncertain", "Unanswered"]
    return {
        "question_detection": compute_binary_metrics(y_true_q, y_pred_q),
        "answer_status_accuracy": round(unanswered_matches / unanswered_total, 4) if unanswered_total > 0 else 0.0,
        "questions_evaluated": unanswered_total,
        "status_confusion_matrix": compute_confusion_matrix(y_true_q_status, y_pred_q_status, q_status_labels),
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


def _format_confusion_matrix_lines(title, cm_data):
    labels = cm_data["labels"]
    matrix = cm_data["matrix"]
    col_w = max(max(len(lbl) for lbl in labels), 5) + 2
    header = " " * (col_w + 2) + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    lines = [f"{title} (rows=actual, cols=predicted):", header]
    for lbl, row in zip(labels, matrix):
        row_str = "".join(f"{val:>{col_w}}" for val in row)
        lines.append(f"  {lbl:<{col_w}}{row_str}")
    return lines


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
        f"Candidate Filter        -> P={cand['precision']:.3f}  R={cand['recall']:.3f}  F1={cand['f1']:.3f} (TP={cand['tp']}, FP={cand['fp']}, FN={cand['fn']}, TN={cand.get('tn', 0)})",
        f"Actionable Extraction   -> P={overall['precision']:.3f}  R={overall['recall']:.3f}  F1={overall['f1']:.3f} (TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']}, TN={overall.get('tn', 0)})",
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
    ])

    if "type_confusion_matrix" in ext:
        lines.extend(_format_confusion_matrix_lines("Extraction Type Confusion Matrix", ext["type_confusion_matrix"]))
        lines.append("")
    if "confusion_matrix" in cand:
        lines.extend(_format_confusion_matrix_lines("Candidate Filter Confusion Matrix", cand["confusion_matrix"]))
        lines.append("")
    if "status_confusion_matrix" in ques:
        lines.extend(_format_confusion_matrix_lines("Question Status Confusion Matrix", ques["status_confusion_matrix"]))
        lines.append("")

    lines.append("Limitations:")
    for lim in report.get("limitations", []):
        lines.append(f"  * {lim}")

    return "\n".join(lines)


def _draw_heatmap_axis(ax, cm_data, title, cmap="Blues"):
    import numpy as np

    labels = cm_data["labels"]
    matrix = np.array(cm_data["matrix"], dtype=int)
    im = ax.imshow(matrix, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)

    thresh = matrix.max() / 2.0 if matrix.size and matrix.max() > 0 else 0.5
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            ax.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > thresh else "#111827",
                fontsize=10, fontweight="bold",
            )
    return im


def build_confusion_matrices_figure(report):
    """Build a 1x3 matplotlib Figure with Candidate, Extraction Type, and Question Status confusion matrices."""
    import sys
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    cand_cm = report.get("candidate_filter", {}).get("confusion_matrix")
    type_cm = report.get("extraction", {}).get("type_confusion_matrix")
    ques_cm = report.get("questions", {}).get("status_confusion_matrix")

    if cand_cm:
        _draw_heatmap_axis(axes[0], cand_cm, "Candidate Filter", cmap="Greens")
    if type_cm:
        _draw_heatmap_axis(axes[1], type_cm, "Extraction Classification", cmap="Blues")
    if ques_cm:
        _draw_heatmap_axis(axes[2], ques_cm, "Question Status", cmap="Purples")

    fig.suptitle(
        f"ChatMind Confusion Matrices ({report.get('mode', 'deterministic')} mode, n={report.get('dataset_size', 0)})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def build_metrics_charts_figure(report):
    """Build a 1x2 matplotlib Figure showing per-category P/R/F1 bars and overall pipeline metrics."""
    import sys
    import numpy as np
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = report["extraction"]
    cand = report["candidate_filter"]
    ques = report["questions"]
    ret = report["retrieval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.0))

    # Left panel: Precision / Recall / F1 per category + overall
    cat_entries = [
        ("Task", ext["by_category"]["task"]),
        ("Request", ext["by_category"]["request"]),
        ("Deadline", ext["by_category"]["deadline"]),
        ("Decision", ext["by_category"]["decision"]),
        ("All Actionable", ext["overall_actionable"]),
        ("Commitments", ext["explicit_commitment"]),
    ]
    names = [c[0] for c in cat_entries]
    precisions = [c[1]["precision"] for c in cat_entries]
    recalls = [c[1]["recall"] for c in cat_entries]
    f1s = [c[1]["f1"] for c in cat_entries]

    x = np.arange(len(names))
    w = 0.25
    b1 = ax1.bar(x - w, precisions, width=w, label="Precision", color="#3b82f6")
    b2 = ax1.bar(x, recalls, width=w, label="Recall", color="#10b981")
    b3 = ax1.bar(x + w, f1s, width=w, label="F1-Score", color="#8b5cf6")

    ax1.set_title("Per-Category Extraction Precision / Recall / F1", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    # Right panel: End-to-End Reliability & Retrieval Summary
    summary_labels = [
        "Candidate F1",
        "Actionable F1",
        "Assignee Acc",
        "Deadline Norm",
        "Evidence Support",
        "Question Det F1",
        "Q Status Acc",
        f"Recall@{ret['top_k']}",
        "MRR",
    ]
    summary_vals = [
        cand["f1"],
        ext["overall_actionable"]["f1"],
        ext["assignee_accuracy"],
        ext["deadline_normalization_accuracy"],
        ext["evidence_support_rate"],
        ques["question_detection"]["f1"],
        ques["answer_status_accuracy"],
        ret["recall_at_k"],
        ret["mrr"],
    ]

    y_pos = np.arange(len(summary_labels))
    colors = ["#0ea5e9" if v >= 0.8 else ("#f59e0b" if v >= 0.6 else "#ef4444") for v in summary_vals]
    hbars = ax2.barh(y_pos, summary_vals, color=colors, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(summary_labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Score")
    ax2.set_title("End-to-End Quality, Grounding & Retrieval", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, val in zip(hbars, summary_vals):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8, fontweight="bold")

    fig.suptitle(
        f"ChatMind Testing Overview ({report.get('mode', 'deterministic')} mode, n={report.get('dataset_size', 0)})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def generate_evaluation_charts(report, output_dir="evaluation/plots"):
    """
    Generate and save PNG confusion matrices and evaluation bar charts.
    Returns dict with paths to saved PNG files.
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    cm_path = os.path.join(output_dir, "confusion_matrices.png")
    metrics_path = os.path.join(output_dir, "metrics_charts.png")

    fig_cm = build_confusion_matrices_figure(report)
    fig_cm.savefig(cm_path, dpi=180, bbox_inches="tight")
    plt.close(fig_cm)

    fig_metrics = build_metrics_charts_figure(report)
    fig_metrics.savefig(metrics_path, dpi=180, bbox_inches="tight")
    plt.close(fig_metrics)

    return {
        "confusion_matrices_path": cm_path,
        "metrics_charts_path": metrics_path,
    }
