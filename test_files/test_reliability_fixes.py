import unittest
import pandas as pd

import helper


class TestReliabilityFixes(unittest.TestCase):
    # ---------------------------------------------------------
    # PHASE 4A: UNANSWERED / UNCERTAIN / ANSWERED QUESTIONS
    # ---------------------------------------------------------

    def test_unrelated_reply_does_not_mark_question_answered(self):
        df = pd.DataFrame([
            {"message_id": 1, "date": "2026-10-12 10:00:00", "user": "Priya", "message": "Which dataset version are we submitting?"},
            {"message_id": 2, "date": "2026-10-12 10:02:00", "user": "Kabir", "message": "Haha nice lunch today!"},
        ])
        res = helper.detect_unanswered_questions(df)
        self.assertEqual(len(res), 1)
        row = res.iloc[0]
        self.assertEqual(row["status"], "Unanswered")
        self.assertFalse(row["is_answered"])
        self.assertTrue(len(row["status_reason"]) > 0)

    def test_acknowledgements_and_deferrals(self):
        df = pd.DataFrame([
            # Open Wh-question + generic ack -> Uncertain
            {"message_id": 1, "date": "2026-10-12 10:00:00", "user": "Aarav", "message": "Where is the lab manual saved?"},
            {"message_id": 2, "date": "2026-10-12 10:01:00", "user": "Rohan", "message": "ok"},
            # Deferral -> Uncertain
            {"message_id": 3, "date": "2026-10-12 10:10:00", "user": "Meera", "message": "What is the roll number limit?"},
            {"message_id": 4, "date": "2026-10-12 10:12:00", "user": "Kabir", "message": "dekh ke batata hu"},
            # Closed Yes/No question + explicit Yes -> Answered
            {"message_id": 5, "date": "2026-10-12 10:20:00", "user": "Priya", "message": "Did you submit the feedback form?"},
            {"message_id": 6, "date": "2026-10-12 10:21:00", "user": "Aarav", "message": "Haan kar diya"},
        ])
        res = helper.detect_unanswered_questions(df).set_index("message_id")
        self.assertEqual(res.loc[1, "status"], "Uncertain")
        self.assertFalse(res.loc[1, "is_answered"])
        self.assertEqual(int(res.loc[1, "response_message_id"]), 2)

        self.assertEqual(res.loc[3, "status"], "Uncertain")
        self.assertEqual(int(res.loc[3, "response_message_id"]), 4)

        self.assertEqual(res.loc[5, "status"], "Answered")
        self.assertTrue(res.loc[5, "is_answered"])
        self.assertEqual(int(res.loc[5, "response_message_id"]), 6)

    def test_delayed_reply_multiple_participants_and_hinglish(self):
        df = pd.DataFrame([
            {"message_id": 1, "date": "2026-10-12 18:00:00", "user": "Meera", "message": "Kab submit karna hai project report?"},
            {"message_id": 2, "date": "2026-10-12 18:05:00", "user": "Kabir", "message": "Dinner ready hai kya"},
            {"message_id": 3, "date": "2026-10-13 10:00:00", "user": "Rohan", "message": "Project report kal shaam tak submit karna hai"},
        ])
        res = helper.detect_unanswered_questions(df)
        q1 = res[res["message_id"] == 1].iloc[0]
        self.assertEqual(q1["status"], "Answered")
        self.assertTrue(q1["is_answered"])
        self.assertEqual(q1["answered_by"], "Rohan")
        self.assertEqual(int(q1["response_message_id"]), 3)
        self.assertAlmostEqual(float(q1["reply_gap_mins"]), 960.0)

    def test_media_and_links_handling(self):
        df = pd.DataFrame([
            # File/notes request + <Media omitted> -> Answered
            {"message_id": 1, "date": "2026-10-12 09:00:00", "user": "Aarav", "message": "Can you send the OS notes PDF?"},
            {"message_id": 2, "date": "2026-10-12 09:02:00", "user": "Priya", "message": "<Media omitted>"},
            # Non-file question + <Media omitted> -> Uncertain
            {"message_id": 3, "date": "2026-10-12 11:00:00", "user": "Meera", "message": "Why was the lecture cancelled?"},
            {"message_id": 4, "date": "2026-10-12 11:01:00", "user": "Kabir", "message": "<Media omitted>"},
        ])
        res = helper.detect_unanswered_questions(df).set_index("message_id")
        self.assertEqual(res.loc[1, "status"], "Answered")
        self.assertEqual(res.loc[3, "status"], "Uncertain")

    # ---------------------------------------------------------
    # PHASE 4B: CALENDAR DATE & ICS HANDLING
    # ---------------------------------------------------------

    def test_calendar_all_day_relative_and_explicit_dates(self):
        base = "2026-10-12 14:30:00"

        for wording, exp_start, exp_end in [
            ("today", "20261012", "20261013"),
            ("kal", "20261013", "20261014"),
            ("day after tomorrow", "20261014", "20261015"),
            ("2026-10-20", "20261020", "20261021"),
            ("25/10/2026", "20261025", "20261026"),
        ]:
            cal = helper.create_calendar_entry(
                title="Submit assignment, part 1; check",
                deadline_str=wording,
                base_date=base,
                evidence="Line 1\nLine 2; details, etc\\",
                user="Aarav",
            )
            self.assertTrue(cal["can_export"], f"Expected exportable for {wording}")
            self.assertFalse(cal["needs_confirmation"])
            self.assertTrue(cal["is_all_day"])
            self.assertEqual(cal["event_kind"], "deadline_reminder")
            self.assertTrue(cal["ics_valid"])
            self.assertIn(f"DTSTART;VALUE=DATE:{exp_start}\r\n", cal["ics_content"])
            self.assertIn(f"DTEND;VALUE=DATE:{exp_end}\r\n", cal["ics_content"])
            # Verify RFC 5545 escaping
            self.assertIn("SUMMARY:[Deadline Reminder] Submit assignment\\, part 1\\; check", cal["ics_content"])
            self.assertIn("Line 1\\nLine 2\\; details\\, etc\\\\", cal["ics_content"])

    def test_calendar_ambiguous_weekday_and_missing_dates_do_not_fabricate(self):
        base = "2026-10-12 14:30:00"
        for ambiguous in ["Friday", "Monday", "next week", "soon", "", None]:
            cal = helper.create_calendar_entry(
                title="Review slides",
                deadline_str=ambiguous,
                base_date=base,
            )
            self.assertFalse(cal["can_export"], f"Must not export ambiguous date: {ambiguous}")
            self.assertTrue(cal["needs_confirmation"])
            self.assertIsNone(cal["gcal_url"])
            self.assertIsNone(cal["ics_content"])
            self.assertIsNone(cal["normalized_deadline"])

    def test_calendar_timed_meeting_and_timezone_handling(self):
        cal_ist = helper.create_calendar_entry(
            title="Sprint sync meeting",
            deadline_str="tomorrow at 4:30 pm",
            base_date="2026-10-12 10:00:00",
            timezone_name="Asia/Kolkata",
        )
        self.assertTrue(cal_ist["can_export"])
        self.assertFalse(cal_ist["is_all_day"])
        self.assertEqual(cal_ist["event_kind"], "scheduled_meeting")
        self.assertTrue(cal_ist["ics_valid"])
        self.assertIn("DTSTART;TZID=Asia/Kolkata:20261013T163000\r\n", cal_ist["ics_content"])
        self.assertIn("DTEND;TZID=Asia/Kolkata:20261013T173000\r\n", cal_ist["ics_content"])
        self.assertIn("ctz=Asia%2FKolkata", cal_ist["gcal_url"])

        cal_utc = helper.create_calendar_entry(
            title="Submit final zip",
            deadline_str="2026-10-15 16:00",
            base_date="2026-10-12 10:00:00",
            timezone_name="UTC",
        )
        self.assertEqual(cal_utc["event_kind"], "deadline_reminder")
        self.assertIn("DTSTART:20261015T160000Z\r\n", cal_utc["ics_content"])
        # Deadline reminders use 30-min reminder window rather than 1-hr meeting
        self.assertIn("DTEND:20261015T163000Z\r\n", cal_utc["ics_content"])

    def test_validate_ics_rejects_malformed_data(self):
        self.assertFalse(helper.validate_ics_content("BEGIN:VCALENDAR\nEND:VCALENDAR"))
        self.assertFalse(helper.validate_ics_content(""))


if __name__ == "__main__":
    unittest.main()
