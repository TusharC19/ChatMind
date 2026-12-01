import os
import tempfile
import unittest

import pandas as pd

from ai.evaluation import (
    build_chat_dataframe,
    compute_binary_metrics,
    compute_confusion_matrix,
    evaluate_extraction_results,
    format_evaluation_report,
    generate_evaluation_charts,
    load_evaluation_dataset,
    run_benchmark,
)
from ai.feedback import (
    VALID_FEEDBACK_LABELS,
    load_feedback,
    save_feedback,
    summarize_feedback,
)


class TestEvaluationAndFeedback(unittest.TestCase):
    def test_synthetic_dataset_is_safe_and_complete(self):
        ds = load_evaluation_dataset()
        self.assertTrue(ds["metadata"]["is_synthetic"])
        tags = {m["case_tag"] for m in ds["messages"]}
        required_tags = {
            "explicit_task_and_assignee",
            "request_without_assignee",
            "explicit_commitment",
            "suggestion_not_commitment",
            "relative_deadline_hinglish",
            "ambiguous_deadline",
            "decision",
            "duplicate_repeated_action",
            "hinglish_wording",
            "unanswered_question",
            "question_followed_by_unrelated_message",
        }
        self.assertTrue(required_tags.issubset(tags))

    def test_benchmark_is_reproducible_without_api_calls(self):
        r1 = run_benchmark(mode="deterministic", use_vector_model=False)
        r2 = run_benchmark(mode="deterministic", use_vector_model=False)

        self.assertEqual(r1["dataset_size"], 20)
        self.assertEqual(r1["extraction"], r2["extraction"])
        self.assertEqual(r1["candidate_filter"], r2["candidate_filter"])
        self.assertEqual(r1["retrieval"], r2["retrieval"])
        self.assertGreater(len(r1["limitations"]), 0)

        report_text = format_evaluation_report(r1)
        self.assertIn("Limitations:", report_text)
        self.assertIn("Evidence Support Rate", report_text)

    def test_binary_metrics_and_evidence_rejection(self):
        m = compute_binary_metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)

        ds = load_evaluation_dataset()
        chat_df = build_chat_dataframe(ds)

        # Inject a fabricated evidence prediction -> postprocessor must reject it
        bad_pred = pd.DataFrame([
            {
                "message_id": 2,
                "is_important": True,
                "type": "task",
                "task": "Upload the sprint report",
                "assigned_to": "Aarav",
                "is_commitment": True,
                "deadline": "tomorrow",
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-10-13",
                "priority": "high",
                "confidence": 0.9,
                "evidence": "Completely fabricated phrase not in chat",
            }
        ])
        ext = evaluate_extraction_results(ds, chat_df, bad_pred)
        # Because postprocessor rejects ungrounded evidence, recall on overall_actionable drops to 0.0
        self.assertEqual(ext["overall_actionable"]["tp"], 0)
        self.assertEqual(ext["overall_actionable"]["recall"], 0.0)

    def test_feedback_storage_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = os.path.join(tmpdir, "feedback.jsonl")
            for idx, lbl in enumerate(VALID_FEEDBACK_LABELS, start=1):
                save_feedback(
                    label=lbl,
                    target_type="action" if lbl != "missing action" else "missing_action",
                    message_id=idx,
                    predicted_type="task",
                    note=f"Test note for {lbl}",
                    filepath=fb_path,
                )

            with self.assertRaises(ValueError):
                save_feedback(label="invalid_category", filepath=fb_path)

            loaded = load_feedback(filepath=fb_path)
            self.assertEqual(len(loaded), len(VALID_FEEDBACK_LABELS))

            summary = summarize_feedback(loaded)
            self.assertEqual(summary["total"], 5)
            self.assertEqual(summary["reviewed_items"], 4)
            self.assertAlmostEqual(summary["correct_rate"], 0.25)
            self.assertEqual(summary["counts"]["missing action"], 1)

    def test_confusion_matrices_and_plot_generation(self):
        cm = compute_confusion_matrix(
            ["task", "request", "none", "task"],
            ["task", "task", "none", "deadline"],
            labels=["task", "request", "deadline", "none"],
        )
        self.assertEqual(cm["total"], 4)
        # actual 'task' -> predicted 'task':1, 'deadline':1
        self.assertEqual(cm["matrix"][0], [1, 0, 1, 0])
        # actual 'request' -> predicted 'task':1
        self.assertEqual(cm["matrix"][1], [1, 0, 0, 0])

        report = run_benchmark(mode="deterministic", use_vector_model=False)
        self.assertEqual(report["candidate_filter"]["confusion_matrix"]["total"], 20)
        self.assertEqual(report["extraction"]["type_confusion_matrix"]["total"], 20)
        self.assertEqual(report["questions"]["status_confusion_matrix"]["total"], 5)

        report_text = format_evaluation_report(report)
        self.assertIn("Extraction Type Confusion Matrix", report_text)
        self.assertIn("Question Status Confusion Matrix", report_text)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = generate_evaluation_charts(report, output_dir=tmpdir)
            for key in ("confusion_matrices_path", "metrics_charts_path"):
                self.assertTrue(os.path.exists(paths[key]))
                self.assertGreater(os.path.getsize(paths[key]), 1000)


if __name__ == "__main__":
    unittest.main()
