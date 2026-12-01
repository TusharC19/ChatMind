import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from ai.copilot import CopilotGroundedOutput, ClaimCitation, ask_copilot
from ai.semantic_search import SemanticSearch


def _build_keyword_only_search(df, ai_results=None):
    """Build SemanticSearch in deterministic keyword/fallback mode (no heavy model download)."""
    with patch("ai.semantic_search.get_shared_encoder", return_value=None):
        ss = SemanticSearch(window=1)
    ss.build_index(df, ai_results=ai_results)
    return ss


class TestGroundedCopilot(unittest.TestCase):
    def setUp(self):
        self.chat_df = pd.DataFrame([
            {
                "message_id": 1,
                "date": pd.Timestamp("2026-09-10 10:00:00"),
                "user": "Alice",
                "message": "Can someone submit the database schema report?",
            },
            {
                "message_id": 2,
                "date": pd.Timestamp("2026-09-10 10:03:00"),
                "user": "Bob",
                "message": "I will submit the database schema report tomorrow.",
            },
            {
                "message_id": 3,
                "date": pd.Timestamp("2026-09-15 15:00:00"),
                "user": "Charlie",
                "message": "Also remember we finalized PostgreSQL for deployment.",
            },
        ])
        self.actions_df = pd.DataFrame([
            {
                "message_id": 2,
                "date": pd.Timestamp("2026-09-10 10:03:00"),
                "user": "Bob",
                "type": "task",
                "task": "Submit the database schema report",
                "requested_by": None,
                "assigned_to": "Bob",
                "is_commitment": True,
                "deadline_text": "tomorrow",
                "normalized_deadline": "2026-09-11",
                "status": "pending",
                "priority": "high",
                "evidence": "I will submit the database schema report tomorrow.",
            }
        ])
        self.ss = _build_keyword_only_search(self.chat_df, ai_results=self.actions_df)

    def test_search_participant_and_date_constraints(self):
        all_hits = self.ss.search("database schema report", top_k=5)
        self.assertGreaterEqual(len(all_hits), 2)

        alice_hits = self.ss.search("database schema report", top_k=5, participant="Alice")
        self.assertEqual([h["message_id"] for h in alice_hits], [1])

        sept15_hits = self.ss.search(
            "PostgreSQL deployment",
            top_k=5,
            date_from="2026-09-12",
            date_to="2026-09-16",
        )
        self.assertEqual([h["message_id"] for h in sept15_hits], [3])

    def test_insufficient_evidence_for_unrelated_query(self):
        with patch("ai.copilot._is_network_available", return_value=False):
            res = ask_copilot(
                "What is the WiFi password of Mars base?",
                self.chat_df,
                self.ss,
                actionable_df=self.actions_df,
            )
        self.assertFalse(res["sufficient_evidence"])
        self.assertEqual(res["grounding_status"], "insufficient_evidence")
        self.assertEqual(res["citations"], [])
        self.assertIn("does not contain enough relevant information", res["answer"])

    def test_grounded_response_strips_hallucinated_ids_and_validates_claims(self):
        fake_json = CopilotGroundedOutput(
            sufficient_evidence=True,
            answer="Bob committed to submitting the database schema report [Msg #2] and not [Msg #999].",
            claims=[
                ClaimCitation(
                    statement="Bob committed to submitting the database schema report",
                    message_ids=[2],
                ),
                ClaimCitation(
                    statement="The budget was approved for 50000 dollars",
                    message_ids=[2],
                ),
            ],
            cited_message_ids=[2, 999],
        ).model_dump_json()

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=fake_json)

        with patch("ai.copilot._is_network_available", return_value=True), \
             patch("ai.copilot.get_gemini_client", return_value=mock_client):
            res = ask_copilot(
                "Who is submitting the database schema report?",
                self.chat_df,
                self.ss,
                actionable_df=self.actions_df,
            )

        self.assertTrue(res["sufficient_evidence"])
        self.assertEqual(res["grounding_status"], "grounded")
        # Hallucinated Msg #999 must be stripped
        self.assertNotIn("[Msg #999]", res["answer"])
        self.assertIn("[unverified ref removed]", res["answer"])

        # Claims checked individually
        self.assertTrue(res["claim_citations"][0]["supported"])
        self.assertFalse(res["claim_citations"][1]["supported"])
        self.assertIn("could not be fully verified", res["limitation_note"])

        # Citations distinguish cited_in_answer vs retrieved_context
        cited = [c for c in res["citations"] if c["cited_in_answer"]]
        self.assertEqual([c["message_id"] for c in cited], [2])

    def test_followup_question_retains_prior_turn_context_and_anchors(self):
        prior_history = [
            {"role": "user", "content": "What happened with the database schema report?"},
            {
                "role": "assistant",
                "content": "Alice asked for the report [Msg #1] and Bob accepted [Msg #2].",
                "citations": [{"message_id": 2, "user": "Bob", "message": "I will submit the database schema report tomorrow.", "date": "2026-09-10 10:03:00"}],
            },
        ]

        captured = {}

        def fake_generate_content(**kwargs):
            captured["contents"] = kwargs["contents"]
            return SimpleNamespace(
                text=CopilotGroundedOutput(
                    sufficient_evidence=True,
                    answer="Bob said it was due tomorrow (2026-09-11) [Msg #2].",
                    claims=[ClaimCitation(statement="Bob said it was due tomorrow", message_ids=[2])],
                    cited_message_ids=[2],
                ).model_dump_json()
            )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = fake_generate_content

        with patch("ai.copilot._is_network_available", return_value=True), \
             patch("ai.copilot.get_gemini_client", return_value=mock_client):
            res = ask_copilot(
                "When did they say it was due?",
                self.chat_df,
                self.ss,
                chat_history=prior_history,
                actionable_df=self.actions_df,
            )

        self.assertTrue(res["sufficient_evidence"])
        self.assertIn("[Msg #2]", captured["contents"])
        self.assertIn("2026-09-11", captured["contents"])
        self.assertIn("2026-09-11", res["answer"])

    def test_offline_quota_and_malformed_response_fallbacks(self):
        # 1. Offline mode
        with patch("ai.copilot._is_network_available", return_value=False):
            off_res = ask_copilot(
                "database schema report",
                self.chat_df,
                self.ss,
                actionable_df=self.actions_df,
            )
        self.assertEqual(off_res["grounding_status"], "offline_fallback")
        self.assertIn("Offline mode", off_res["answer"])
        self.assertTrue(all(c["cited_in_answer"] for c in off_res["citations"][:1]))

        # 2. Quota exhausted (429)
        mock_quota_client = MagicMock()
        mock_quota_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        with patch("ai.copilot._is_network_available", return_value=True), \
             patch("ai.copilot.get_gemini_client", return_value=mock_quota_client):
            q_res = ask_copilot(
                "database schema report",
                self.chat_df,
                self.ss,
                actionable_df=self.actions_df,
            )
        self.assertEqual(q_res["grounding_status"], "quota_fallback")
        self.assertIn("quota exhausted", q_res["answer"].lower())

        # 3. Malformed JSON without citations
        mock_bad_client = MagicMock()
        mock_bad_client.models.generate_content.return_value = SimpleNamespace(text="{not valid json")
        with patch("ai.copilot._is_network_available", return_value=True), \
             patch("ai.copilot.get_gemini_client", return_value=mock_bad_client):
            bad_res = ask_copilot(
                "database schema report",
                self.chat_df,
                self.ss,
                actionable_df=self.actions_df,
            )
        self.assertEqual(bad_res["grounding_status"], "error_fallback")
        self.assertIn("malformed output", bad_res["answer"].lower())


if __name__ == "__main__":
    unittest.main()
