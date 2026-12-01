import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from ai.commitment_utils import (
    UNASSIGNED_VALUE,
    apply_user_overrides,
    deduplicate_actions,
    normalize_deadline_expression,
    resolve_commitment_status,
)
from ai.extractor import BatchExtractionResult, ExtractionResult
from ai.pipeline import analyze_candidates
from ai.postprocessor import validate_ai_results
import helper


class TestCommitmentIntelligence(unittest.TestCase):
    def setUp(self):
        self.chat_df = pd.DataFrame([
            {
                "message_id": 1,
                "date": pd.Timestamp("2026-09-10 10:00:00"),
                "user": "Alice",
                "message": "Can someone send the lab report tomorrow?",
            },
            {
                "message_id": 2,
                "date": pd.Timestamp("2026-09-10 10:05:00"),
                "user": "Bob",
                "message": "I will submit the lab report tomorrow.",
            },
            {
                "message_id": 3,
                "date": pd.Timestamp("2026-09-10 10:10:00"),
                "user": "Charlie",
                "message": "Maybe we can review the slides on Friday.",
            },
            {
                "message_id": 4,
                "date": pd.Timestamp("2026-09-10 10:15:00"),
                "user": "Alice",
                "message": "Kriti shared the doc, check it soon.",
            },
            {
                "message_id": 5,
                "date": pd.Timestamp("2026-09-18 11:00:00"),
                "user": "Bob",
                "message": "I will submit the lab report by 2026-09-20.",
            },
        ])

    def test_unambiguous_and_ambiguous_deadlines(self):
        base = "2026-09-10 10:00:00"

        kal = normalize_deadline_expression("kal", base_date=base)
        self.assertEqual(kal["deadline_text"], "kal")
        self.assertEqual(kal["normalized_deadline"], "2026-09-11")
        self.assertEqual(kal["deadline_status"], "resolved")

        parso = normalize_deadline_expression("day after tomorrow", base_date=base)
        self.assertEqual(parso["normalized_deadline"], "2026-09-12")
        self.assertEqual(parso["deadline_status"], "resolved")

        explicit = normalize_deadline_expression("15/09/2026", base_date=base)
        self.assertEqual(explicit["normalized_deadline"], "2026-09-15")
        self.assertEqual(explicit["deadline_status"], "resolved")

        # Ambiguous deadlines must remain unresolved (never fabricated)
        for ambiguous in ["Friday", "next week", "soon", "1st", "kal ya parso"]:
            res = normalize_deadline_expression(ambiguous, base_date=base)
            self.assertEqual(res["deadline_text"], ambiguous)
            self.assertIsNone(res["normalized_deadline"])
            self.assertEqual(res["deadline_status"], "unresolved")

    def test_postprocessor_separates_requester_assignee_and_rejects_hallucinations(self):
        raw_results = pd.DataFrame([
            {
                "message_id": 1,
                "date": "2026-09-10 10:00:00",
                "user": "Alice",
                "message": "Can someone send the lab report tomorrow?",
                "is_important": True,
                "type": "request",
                "task": "Send the lab report",
                "requested_by": "Alice",
                "assigned_to": "Rahul",  # Not in chat participants -> must become unassigned
                "is_commitment": True,   # Unassigned request cannot remain a commitment
                "deadline": "tomorrow",
                "deadline_text": "tomorrow",
                "normalized_deadline": None,
                "status": "pending",
                "priority": "medium",
                "confidence": 0.9,
                "evidence": "Can someone send the lab report tomorrow?",
            },
            {
                "message_id": 2,
                "date": "2026-09-10 10:05:00",
                "user": "Bob",
                "message": "I will submit the lab report tomorrow.",
                "is_important": True,
                "type": "task",
                "task": "Submit the lab report",
                "requested_by": None,
                "assigned_to": "Bob",
                "is_commitment": True,
                "deadline": "tomorrow",
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-09-11",
                "status": "pending",
                "priority": "high",
                "confidence": 0.95,
                "evidence": "I will submit the lab report tomorrow.",
            },
            {
                "message_id": 3,
                "date": "2026-09-10 10:10:00",
                "user": "Charlie",
                "message": "Maybe we can review the slides on Friday.",
                "is_important": True,
                "type": "information",
                "task": "Review slides",
                "requested_by": None,
                "assigned_to": "Charlie",
                "is_commitment": True,  # Suggestion / information cannot stay is_commitment=True
                "deadline": "Friday",
                "deadline_text": "Friday",
                "normalized_deadline": "2026-09-11",  # Hallucinated date for bare Friday -> cleared!
                "status": "pending",
                "priority": "low",
                "confidence": 0.6,
                "evidence": "Maybe we can review the slides on Friday.",
            },
        ])

        cleaned = validate_ai_results(
            raw_results,
            self.chat_df,
            reference_date=date(2026, 9, 10),
        )

        row1 = cleaned[cleaned["message_id"] == 1].iloc[0]
        self.assertEqual(row1["requested_by"], "Alice")
        self.assertEqual(row1["assigned_to"], UNASSIGNED_VALUE)
        self.assertFalse(row1["is_commitment"])
        self.assertEqual(row1["normalized_deadline"], "2026-09-11")
        self.assertEqual(row1["status"], "pending")

        row2 = cleaned[cleaned["message_id"] == 2].iloc[0]
        self.assertTrue(pd.isna(row2["requested_by"]) or row2["requested_by"] is None)
        self.assertEqual(row2["assigned_to"], "Bob")
        self.assertTrue(row2["is_commitment"])
        self.assertEqual(row2["normalized_deadline"], "2026-09-11")

        row3 = cleaned[cleaned["message_id"] == 3].iloc[0]
        self.assertFalse(row3["is_commitment"])
        self.assertIsNone(row3["normalized_deadline"])
        self.assertEqual(row3["deadline_status"], "unresolved")
        self.assertEqual(row3["status"], "uncertain")

    def test_status_overdue_detection(self):
        status_past = resolve_commitment_status(
            status="pending",
            normalized_deadline="2026-09-01",
            confidence=0.9,
            item_type="task",
            is_important=True,
            is_completed=False,
            reference_date=date(2026, 9, 10),
        )
        self.assertEqual(status_past, "overdue")

        status_done = resolve_commitment_status(
            status="pending",
            normalized_deadline="2026-09-01",
            confidence=0.9,
            item_type="task",
            is_important=True,
            is_completed=True,
            reference_date=date(2026, 9, 10),
        )
        self.assertEqual(status_done, "completed")

    def test_deduplication_preserves_distinct_commitments_and_contexts(self):
        df_actions = pd.DataFrame([
            # Unassigned request vs Alice's commitment vs Bob's commitment -> ALL THREE must stay separate!
            {
                "message_id": 1,
                "date": "2026-09-10 10:00:00",
                "user": "Alice",
                "type": "request",
                "task": "Submit the lab report",
                "requested_by": "Alice",
                "assigned_to": UNASSIGNED_VALUE,
                "is_commitment": False,
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-09-11",
                "confidence": 0.9,
            },
            {
                "message_id": 2,
                "date": "2026-09-10 10:05:00",
                "user": "Bob",
                "type": "task",
                "task": "Submit the lab report",
                "requested_by": None,
                "assigned_to": "Bob",
                "is_commitment": True,
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-09-11",
                "confidence": 0.95,
            },
            {
                "message_id": 3,
                "date": "2026-09-10 10:06:00",
                "user": "Alice",
                "type": "task",
                "task": "Submit the lab report",
                "requested_by": None,
                "assigned_to": "Alice",
                "is_commitment": True,
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-09-11",
                "confidence": 0.92,
            },
            # Exact duplicate of Bob's commitment on same day/deadline -> should merge (keep 0.95)
            {
                "message_id": 4,
                "date": "2026-09-10 10:08:00",
                "user": "Bob",
                "type": "deadline",
                "task": "Submit   lab   report",
                "requested_by": None,
                "assigned_to": "Bob",
                "is_commitment": True,
                "deadline_text": "2026-09-11",
                "normalized_deadline": "2026-09-11",
                "confidence": 0.85,
            },
            # Different deadline / later week -> must stay separate
            {
                "message_id": 5,
                "date": "2026-09-18 11:00:00",
                "user": "Bob",
                "type": "task",
                "task": "Submit the lab report",
                "requested_by": None,
                "assigned_to": "Bob",
                "is_commitment": True,
                "deadline_text": "2026-09-20",
                "normalized_deadline": "2026-09-20",
                "confidence": 0.91,
            },
        ])

        deduped = deduplicate_actions(df_actions)
        self.assertEqual(len(deduped), 4)
        self.assertEqual(set(deduped["message_id"]), {1, 2, 3, 5})

    def test_user_overrides_do_not_mutate_original_ai_fields(self):
        base_df = pd.DataFrame([
            {
                "message_id": 1,
                "date": "2026-09-10 10:00:00",
                "user": "Alice",
                "type": "request",
                "task": "Send the lab report",
                "requested_by": "Alice",
                "assigned_to": UNASSIGNED_VALUE,
                "is_commitment": False,
                "deadline": "Friday",
                "deadline_text": "Friday",
                "normalized_deadline": None,
                "deadline_status": "unresolved",
                "status": "pending",
                "priority": "medium",
                "confidence": 0.9,
                "is_important": True,
                "evidence": "Can someone send the lab report?",
            }
        ])

        overrides = {
            1: {
                "assigned_to": "Bob",
                "deadline_text": "2026-09-14",
                "normalized_deadline": "2026-09-14",
                "status": "completed",
            }
        }

        updated = apply_user_overrides(base_df, overrides_dict=overrides)
        row = updated.iloc[0]

        # Reflected overrides
        self.assertEqual(row["assigned_to"], "Bob")
        self.assertEqual(row["deadline_text"], "2026-09-14")
        self.assertEqual(row["normalized_deadline"], "2026-09-14")
        self.assertEqual(row["deadline_status"], "resolved")
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row["is_user_edited"])

        # Original AI values preserved separately
        self.assertEqual(row["ai_assigned_to"], UNASSIGNED_VALUE)
        self.assertEqual(row["ai_deadline_text"], "Friday")
        self.assertIsNone(row["ai_normalized_deadline"])
        self.assertEqual(row["ai_status"], "pending")
        self.assertEqual(row["evidence"], "Can someone send the lab report?")
        # Input base_df was not mutated
        self.assertEqual(base_df.iloc[0]["assigned_to"], UNASSIGNED_VALUE)

    def test_backward_compatibility_with_legacy_records_and_digest(self):
        legacy_df = pd.DataFrame([
            {
                "message_id": 2,
                "date": "2026-09-10 10:05:00",
                "user": "Bob",
                "message": "I will submit the lab report tomorrow.",
                "is_important": True,
                "type": "task",
                "task": "Submit the lab report",
                "deadline": "tomorrow",
                "priority": "high",
                "confidence": 0.95,
                "evidence": "I will submit the lab report tomorrow.",
            }
        ])

        cleaned = validate_ai_results(
            legacy_df,
            self.chat_df,
            reference_date=date(2026, 9, 10),
        )
        self.assertEqual(cleaned.iloc[0]["assigned_to"], UNASSIGNED_VALUE)
        self.assertEqual(cleaned.iloc[0]["normalized_deadline"], "2026-09-11")
        self.assertEqual(cleaned.iloc[0]["status"], "pending")

        with_overrides = apply_user_overrides(cleaned)
        digest = helper.generate_chat_digest(
            self.chat_df,
            actionable_df=with_overrides,
            unanswered_df=pd.DataFrame(),
        )
        self.assertIn("Submit the lab report", digest)
        self.assertIn("Assigned to: unassigned", digest)

    def test_pipeline_maps_new_extraction_schema_fields(self):
        candidates = pd.DataFrame([
            {
                "message_id": 2,
                "date": pd.Timestamp("2026-09-10 10:05:00"),
                "user": "Bob",
                "message": "I will submit the lab report tomorrow.",
                "candidate_score": 6,
                "candidate_reason": "action, deadline",
            }
        ])

        mock_batch_res = BatchExtractionResult(
            results=[
                ExtractionResult(
                    message_id=2,
                    is_important=True,
                    type="task",
                    task="Submit the lab report",
                    requested_by=None,
                    assigned_to="Bob",
                    is_commitment=True,
                    deadline="tomorrow",
                    deadline_text="tomorrow",
                    normalized_deadline="2026-09-11",
                    status="pending",
                    priority="high",
                    confidence=0.95,
                    evidence="I will submit the lab report tomorrow.",
                )
            ]
        )

        with patch("ai.pipeline.extract_batch_information", return_value=mock_batch_res):
            res_df = analyze_candidates(self.chat_df, candidates, delay=0)

        self.assertEqual(len(res_df), 1)
        row = res_df.iloc[0]
        self.assertEqual(row["assigned_to"], "Bob")
        self.assertTrue(row["is_commitment"])
        self.assertEqual(row["deadline_text"], "tomorrow")
        self.assertEqual(row["normalized_deadline"], "2026-09-11")
        self.assertEqual(row["status"], "pending")


if __name__ == "__main__":
    unittest.main()
