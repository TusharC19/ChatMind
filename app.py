import re
import streamlit as st
import pandas as pd
import preprocessor
import helper
import matplotlib.pyplot as plt
import seaborn as sns

from ai.analyzer import analyze_chat
from ai.commitment_utils import (
    UNASSIGNED_VALUE,
    VALID_STATUSES,
    apply_user_overrides,
    clean_optional_text,
    deduplicate_actions as _shared_deduplicate_actions,
    normalize_deadline_expression,
)
from ai.semantic_search import SemanticSearch
from ai.storyline_detector import detect_storylines, filter_storylines
from ai.copilot import ask_copilot, get_suggested_prompts
from ai.evaluation import (
    build_confusion_matrices_figure,
    build_metrics_charts_figure,
    format_evaluation_report,
    run_benchmark,
)
from ai.feedback import VALID_FEEDBACK_LABELS, load_feedback, save_feedback, summarize_feedback


def show_action_source(df, row):
    message_id = int(row["message_id"])

    matching = df.index[
        df["message_id"] == message_id
    ].tolist()

    if not matching:
        st.warning("Original message not found.")
        return

    current_index = matching[0]

    start = max(0, current_index - 2)
    end = min(len(df), current_index + 3)

    context_df = df.iloc[start:end]

    st.markdown("**Evidence:**")
    evidence = row.get("evidence")

    if evidence and not pd.isna(evidence):
        st.info(f'"{evidence}"')
    else:
        st.caption("No evidence available.")

    st.markdown("**Original conversation:**")

    for _, context_row in context_df.iterrows():
        prefix = "👉 " if int(context_row["message_id"]) == message_id else ""

        st.markdown(
            f"{prefix}**{context_row['user']}** "
            f"({context_row['date']})  \n"
            f"{context_row['message']}"
        )

    st.caption(f"Message ID: {message_id}")


def deduplicate_actions(actions_df):
    """
    Merge duplicate actions ONLY when task, deadline, assignee, requester,
    commitment status, and conversation context align.
    """
    return _shared_deduplicate_actions(actions_df)



def generate_grounded_answer(search_results):
    """
    Generate a grounded conversational answer from search results.
    Uses AI extraction insights when available, or extracts direct evidence from chat.
    """
    if not search_results:
        return None

    # First pass: check for structured AI results
    for result in search_results:
        ai_result = result.get("ai_result")
        if ai_result is None:
            continue

        result_type = ai_result.get("type")
        task = ai_result.get("task")
        deadline = ai_result.get("deadline")
        evidence = ai_result.get("evidence")

        if result_type == "deadline":
            if task and deadline:
                answer = f"You need to **{task}** by **{deadline}**."
            elif deadline:
                answer = f"The relevant deadline is **{deadline}**."
            else:
                answer = "A deadline was found in the conversation."
            return {"answer": answer, "result": result, "evidence": evidence}

        if result_type == "task":
            answer = f"The conversation indicates that you need to **{task}**." if task else "A task was identified in the conversation."
            return {"answer": answer, "result": result, "evidence": evidence}

        if result_type == "request":
            answer = f"There is a request related to **{task}**." if task else "A request was found in the conversation."
            return {"answer": answer, "result": result, "evidence": evidence}

        if result_type == "decision":
            answer = f"A decision was agreed upon: **{task}**." if task else "A decision was found in the conversation."
            return {"answer": answer, "result": result, "evidence": evidence}

    # Second pass: direct grounded quotation from top semantic match
    top_match = search_results[0]
    user = top_match.get("user", "Participant")
    msg = top_match.get("message", "")
    date = top_match.get("date", "")
    answer = f"Based on discussion from **{user}** ({date}):\n\n> \"{msg}\""
    return {"answer": answer, "result": top_match, "evidence": msg}


# ==================================================
# SESSION STATE
# ==================================================

if "ai_results" not in st.session_state:
    st.session_state.ai_results = None

if "show_analysis" not in st.session_state:
    st.session_state.show_analysis = False

if "semantic_search" not in st.session_state:
    st.session_state.semantic_search = None

if "uploaded_file_key" not in st.session_state:
    st.session_state.uploaded_file_key = None

if "action_status_dict" not in st.session_state:
    st.session_state.action_status_dict = {}

if "action_overrides" not in st.session_state:
    st.session_state.action_overrides = {}

if "resolved_questions_dict" not in st.session_state:
    st.session_state.resolved_questions_dict = {}


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("WhatsApp Chat Analyzer")

uploaded_file = st.sidebar.file_uploader(
    "Choose a file"
)


# ==================================================
# PROCESS UPLOADED CHAT
# ==================================================

if uploaded_file is not None:

    # --------------------------------------------------
    # Detect new uploaded file
    # --------------------------------------------------

    current_file_key = (
        uploaded_file.name,
        uploaded_file.size
    )

    if (
        st.session_state.uploaded_file_key
        != current_file_key
    ):

        st.session_state.uploaded_file_key = (
            current_file_key
        )

        st.session_state.ai_results = None
        st.session_state.semantic_search = None
        st.session_state.show_analysis = False
        st.session_state.storylines = None
        st.session_state.copilot_messages = []
        st.session_state.action_status_dict = {}
        st.session_state.action_overrides = {}
        st.session_state.resolved_questions_dict = {}


    # --------------------------------------------------
    # Read file
    # --------------------------------------------------

    bytes_data = uploaded_file.getvalue()

    data = bytes_data.decode("utf-8")


    # --------------------------------------------------
    # Preprocess chat
    # --------------------------------------------------

    df = preprocessor.preprocess(data)


    # ==================================================
    # USER SELECTION
    # ==================================================

    user_list = df["user"].unique().tolist()

    if "group_notification" in user_list:
        user_list.remove("group_notification")

    user_list.sort()
    user_list.insert(0, "Overall")

    selected_user = st.sidebar.selectbox(
        "Show analysis wrt",
        user_list
    )


    # ==================================================
    # SHOW ANALYSIS
    # ==================================================

    if st.sidebar.button("Show Analyze"):
        st.session_state.show_analysis = True


    # ==================================================
    # EXISTING CHAT ANALYTICS
    # ==================================================

    if st.session_state.show_analysis:

        # Default actionable_results if AI analysis has not been run yet
        actionable_results = (
            apply_user_overrides(
                deduplicate_actions(st.session_state.ai_results),
                overrides_dict=st.session_state.action_overrides,
                action_status_dict=st.session_state.action_status_dict,
            )
            if st.session_state.ai_results is not None
            else pd.DataFrame()
        )

        # ==================================================
        # INTERACTIVE CHAT ANALYTICS DASHBOARD
        # ==================================================
        st.header("Chat Analytics Dashboard")
        st.caption(f"Analyzing messages for: **{selected_user}**")

        # Global interactive date filter
        min_date = df["only_date"].min()
        max_date = df["only_date"].max()

        filter_col1, filter_col2 = st.columns([2, 1], vertical_alignment="bottom")
        with filter_col1:
            date_range = st.date_input(
                "Filter date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="analytics_date_filter"
            )

        with filter_col2:
            reset_dates = st.button("Reset date filter", key="reset_analytics_dates")
            if reset_dates:
                date_range = (min_date, max_date)

        # Apply date filtering
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_date, end_date = date_range
            active_df = helper.filter_by_date_range(df, start_date, end_date)
        else:
            active_df = df

        if active_df.empty:
            st.warning("No messages found in the selected date range.")
        else:
            # Interactive tabbed interface
            (
                tab_overview,
                tab_trends,
                tab_activity,
                tab_words,
                tab_emojis,
                tab_search,
            ) = st.tabs([
                "Overview",
                "Trends & Timelines",
                "Activity Patterns",
                "Words & Cloud",
                "Emojis & Participants",
                "Message Search",
            ])

            # --------------------------------------------------
            # TAB 1: OVERVIEW & KEY METRICS
            # --------------------------------------------------
            with tab_overview:
                detailed_stats = helper.fetch_detailed_stats(selected_user, active_df)

                # Responsive KPI Cards
                kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

                with kpi_col1:
                    with st.container(border=True):
                        st.metric(
                            "Total Messages",
                            f"{detailed_stats['num_messages']:,}",
                            help="Total number of messages sent in this scope"
                        )
                        st.caption(f"⚡ ~{detailed_stats['avg_msgs_per_day']} msgs / active day")

                with kpi_col2:
                    with st.container(border=True):
                        st.metric(
                            "Total Words",
                            f"{detailed_stats['total_words']:,}",
                            help="Total word count across all text messages"
                        )
                        st.caption(f"📝 ~{detailed_stats['avg_words_per_msg']} words / message")

                with kpi_col3:
                    with st.container(border=True):
                        st.metric(
                            "Media Shared",
                            f"{detailed_stats['num_media']:,}",
                            help="Photos, videos, and media files shared"
                        )
                        st.caption(f"🔗 {detailed_stats['num_links']} links shared")

                with kpi_col4:
                    with st.container(border=True):
                        st.metric(
                            "Active Days",
                            f"{detailed_stats['active_days']:,}",
                            help="Unique calendar days with conversation activity"
                        )
                        st.caption(f"📅 Busiest: {detailed_stats['busiest_date']}")

                # Highlights Summary Card
                with st.container(border=True):
                    st.markdown("**Conversation Highlights & Velocity**")
                    hl_col1, hl_col2, hl_col3, hl_col4 = st.columns(4)

                    with hl_col1:
                        st.markdown(f"🏆 **Peak Date:** {detailed_stats['busiest_date']}")
                        st.caption(f"{detailed_stats['busiest_date_count']} messages on this day")

                    with hl_col2:
                        st.markdown(f"⏰ **Peak Hour:** {detailed_stats['busiest_period']}")
                        st.caption(f"{detailed_stats['busiest_period_count']} messages in this window")

                    with hl_col3:
                        st.markdown(f"🔥 **Streak:** {detailed_stats['longest_streak']} Days")
                        st.caption(f"Active streak: {detailed_stats['current_streak']} days")

                    with hl_col4:
                        med_resp = detailed_stats['median_response_mins']
                        st.markdown(f"⚡ **Median Reply:** {med_resp}m" if med_resp > 0 else "⚡ **Reply:** Fast")
                        links_c = detailed_stats['num_links']
                        media_c = detailed_stats['num_media']
                        st.caption(f"{media_c} media & {links_c} links shared")

                # Conversational Tone & Mood Card
                with st.container(border=True):
                    st.markdown("**Conversational Mood & Tone Distribution**")
                    sentiment_df = helper.analyze_chat_sentiment(active_df, selected_user)
                    if not sentiment_df.empty:
                        sent_chart = helper.build_sentiment_chart(sentiment_df)
                        if sent_chart is not None:
                            st.altair_chart(sent_chart, width="stretch")
                    else:
                        st.caption("Not enough text data to determine conversation tone.")

            # --------------------------------------------------
            # TAB 2: TRENDS & TIMELINES
            # --------------------------------------------------
            with tab_trends:
                timeline_mode = st.segmented_control(
                    "Select timeline view",
                    options=["Monthly Timeline", "Daily Timeline"],
                    default="Monthly Timeline",
                    key="timeline_view_mode"
                )

                if timeline_mode == "Monthly Timeline":
                    st.subheader("Monthly Conversation Volume")
                    timeline_df = helper.monthly_timeline(selected_user, active_df)
                    if not timeline_df.empty:
                        timeline_chart = helper.build_timeline_chart(timeline_df, is_daily=False, color="#4F46E5")
                        if timeline_chart is not None:
                            st.altair_chart(timeline_chart, width="stretch")
                        else:
                            st.info("No timeline data to display.")
                    else:
                        st.info("No monthly timeline data available.")

                else:
                    st.subheader("Daily Message Activity")
                    daily_df = helper.daily_timeline(selected_user, active_df)
                    if not daily_df.empty:
                        daily_chart = helper.build_timeline_chart(daily_df, is_daily=True, color="#06B6D4")
                        if daily_chart is not None:
                            st.altair_chart(daily_chart, width="stretch")
                        else:
                            st.info("No daily data to display.")
                    else:
                        st.info("No daily timeline data available.")

            # --------------------------------------------------
            # TAB 3: ACTIVITY PATTERNS & HEATMAP
            # --------------------------------------------------
            with tab_activity:
                act_col1, act_col2 = st.columns(2)

                with act_col1:
                    with st.container(border=True):
                        st.markdown("**Busiest Days of the Week**")
                        busy_day = helper.week_activity_map(selected_user, active_df)
                        chart_day = helper.build_activity_bar_chart(
                            busy_day,
                            x_label="Day of Week",
                            color="#8B5CF6"
                        )
                        if chart_day is not None:
                            st.altair_chart(chart_day, width="stretch")
                        else:
                            st.info("No day activity data available.")

                with act_col2:
                    with st.container(border=True):
                        st.markdown("**Busiest Months of the Year**")
                        busy_month = helper.month_activity_map(selected_user, active_df)
                        chart_month = helper.build_activity_bar_chart(
                            busy_month,
                            x_label="Month",
                            color="#F59E0B"
                        )
                        if chart_month is not None:
                            st.altair_chart(chart_month, width="stretch")
                        else:
                            st.info("No month activity data available.")

                with st.container(border=True):
                    st.markdown("**Hourly Heatmap (Day of Week vs Time of Day)**")
                    st.caption("Hover over any cell to see the exact message count for that hour.")
                    heatmap_df = helper.activity_heatmap(selected_user, active_df)
                    heatmap_chart = helper.build_heatmap_chart(heatmap_df)
                    if heatmap_chart is not None:
                        st.altair_chart(heatmap_chart, width="stretch")
                    else:
                        st.info("No hourly heatmap data available.")

            # --------------------------------------------------
            # TAB 4: VOCABULARY & WORD CLOUD
            # --------------------------------------------------
            with tab_words:
                words_col1, words_col2 = st.columns([1, 1])

                with words_col1:
                    with st.container(border=True):
                        st.markdown("**Interactive Word Cloud**")
                        wc_bg = st.segmented_control(
                            "Background",
                            options=["White", "Dark"],
                            default="White",
                            key="wc_bg_select"
                        )
                        bg_color = "black" if wc_bg == "Dark" else "white"

                        df_wc = helper.create_wordcloud(
                            selected_user,
                            active_df,
                            background_color=bg_color
                        )

                        if df_wc is not None:
                            st.image(df_wc.to_array(), width="stretch")
                        else:
                            st.info("Not enough words to generate word cloud.")

                with words_col2:
                    with st.container(border=True):
                        st.markdown("**Most Common Words**")
                        top_words_count = st.slider(
                            "Number of words to display",
                            min_value=5,
                            max_value=40,
                            value=15,
                            step=5,
                            key="top_words_slider"
                        )

                        custom_ignore_raw = st.text_input(
                            "Exclude specific words (comma-separated)",
                            placeholder="e.g. ok, haha, bro",
                            key="custom_ignore_words"
                        )
                        custom_stops = [
                            w.strip().lower()
                            for w in custom_ignore_raw.split(",")
                            if w.strip()
                        ] if custom_ignore_raw else None

                        most_common_df = helper.most_common_words(
                            selected_user,
                            active_df,
                            top_n=top_words_count,
                            extra_stopwords=custom_stops
                        )

                        if not most_common_df.empty:
                            words_chart = helper.build_common_words_chart(
                                most_common_df,
                                top_n=top_words_count,
                                color="#10B981"
                            )
                            if words_chart is not None:
                                st.altair_chart(words_chart, width="stretch")

                            with st.expander("View words table"):
                                st.dataframe(
                                    most_common_df[["word", "count"]],
                                    hide_index=True,
                                    column_config={
                                        "word": st.column_config.TextColumn("Word"),
                                        "count": st.column_config.NumberColumn("Occurrences")
                                    }
                                )
                        else:
                            st.info("No common words found.")

            # --------------------------------------------------
            # TAB 5: EMOJIS & PARTICIPANTS
            # --------------------------------------------------
            with tab_emojis:
                part_col1, part_col2 = st.columns(2)

                with part_col1:
                    with st.container(border=True):
                        st.markdown("**Top Emojis Used**")
                        emoji_df = helper.emoji_helper(selected_user, active_df)

                        if not emoji_df.empty:
                            emoji_chart = helper.build_emoji_chart(
                                emoji_df,
                                top_n=10,
                                color="#EC4899"
                            )
                            if emoji_chart is not None:
                                st.altair_chart(emoji_chart, width="stretch")

                            with st.expander("View emoji table"):
                                st.dataframe(
                                    emoji_df[["emoji", "count", "percent"]].head(20),
                                    hide_index=True,
                                    column_config={
                                        "emoji": st.column_config.TextColumn("Emoji"),
                                        "count": st.column_config.NumberColumn("Count"),
                                        "percent": st.column_config.NumberColumn("Share (%)", format="%.1f%%")
                                    }
                                )
                        else:
                            st.info("No emojis detected in this chat.")

                with part_col2:
                    with st.container(border=True):
                        st.markdown("**Participant Contribution**")
                        if selected_user == "Overall":
                            _, user_perc_df = helper.fetch_most_busy_users(active_df, top_n=10)
                            if not user_perc_df.empty:
                                busy_chart = helper.build_busy_users_chart(
                                    user_perc_df,
                                    top_n=10,
                                    color="#6366F1"
                                )
                                if busy_chart is not None:
                                    st.altair_chart(busy_chart, width="stretch")

                                with st.expander("View participants table"):
                                    st.dataframe(
                                        user_perc_df[["name", "messages", "percent"]],
                                        hide_index=True,
                                        column_config={
                                            "name": st.column_config.TextColumn("User"),
                                            "messages": st.column_config.NumberColumn("Messages"),
                                            "percent": st.column_config.NumberColumn("Share (%)", format="%.1f%%")
                                        }
                                    )
                            else:
                                st.info("No participant data available.")
                        else:
                            st.info(f"Viewing individual analytics for **{selected_user}**.")
                            user_msgs = len(active_df[active_df["user"] == selected_user])
                            total_non_notif = len(active_df[active_df["user"] != helper.GROUP_NOTIFICATION])
                            user_share = round((user_msgs / total_non_notif * 100), 1) if total_non_notif > 0 else 0
                            st.metric("Contribution to Chat", f"{user_share}%", f"{user_msgs} messages")

                # Response Time Leaderboard
                with st.container(border=True):
                    st.markdown("**Response Speed Leaderboard (Who Replies Fastest?)**")
                    resp_df = helper.calculate_response_times(active_df)
                    if not resp_df.empty:
                        resp_chart = helper.build_response_time_chart(resp_df)
                        if resp_chart is not None:
                            st.altair_chart(resp_chart, width="stretch")
                        with st.expander("View response times table"):
                            st.dataframe(
                                resp_df[["user", "median_response_mins", "avg_response_mins", "replies_count"]],
                                hide_index=True,
                                column_config={
                                    "user": st.column_config.TextColumn("Participant"),
                                    "median_response_mins": st.column_config.NumberColumn("Median (mins)", format="%.1f min"),
                                    "avg_response_mins": st.column_config.NumberColumn("Average (mins)", format="%.1f min"),
                                    "replies_count": st.column_config.NumberColumn("Total Replies")
                                }
                            )
                    else:
                        st.caption("Not enough alternating message turns to calculate response speed.")

            # --------------------------------------------------
            # TAB 6: INTERACTIVE MESSAGE EXPLORER
            # --------------------------------------------------
            with tab_search:
                with st.container(border=True):
                    st.markdown("**Explore and Search Conversation**")
                    search_query = st.text_input(
                        "Search messages by keyword or phrase",
                        placeholder="Type to search (e.g. deadline, meet, assignment, party)...",
                        key="chat_msg_search"
                    )

                    search_results = helper.search_chat_messages(
                        active_df,
                        query=search_query,
                        selected_user=selected_user
                    )

                    st.caption(f"Showing **{len(search_results)}** matching messages")

                    if not search_results.empty:
                        st.dataframe(
                            search_results[["date", "user", "message"]],
                            hide_index=True,
                            column_config={
                                "date": st.column_config.DatetimeColumn("Timestamp", format="D MMM YYYY, h:mm a"),
                                "user": st.column_config.TextColumn("Sender", width="medium"),
                                "message": st.column_config.TextColumn("Message")
                            }
                        )
                    else:
                        st.info("No messages matched your query.")


        # ==================================================
        # AI CONVERSATION INTELLIGENCE
        # ==================================================

        st.title("🧠 Conversation Intelligence")

        st.write(
            "Extract actionable information from "
            "your WhatsApp conversations using AI."
        )


        # ==============================================
        # AI ANALYSIS BUTTON
        # ==============================================

        if st.button("🔍 Analyze Conversation with AI", key="run_ai_analysis_btn"):
            progress_bar = st.progress(0.0)
            status_msg = st.empty()
            status_msg.info("Starting AI conversation analysis... Preparing candidate messages.")

            def on_progress(batch_idx, total_batches, msg_ids):
                pct = float(batch_idx) / float(max(total_batches, 1))
                progress_bar.progress(min(pct, 1.0))
                status_msg.text(f"Analyzing batch {batch_idx}/{total_batches} (Message IDs: {msg_ids})...")

            try:
                ai_results = analyze_chat(
                    df,
                    window=2,
                    batch_size=5,
                    delay=1,
                    progress_callback=on_progress
                )
                progress_bar.progress(1.0)
                status_msg.empty()
                st.session_state.ai_results = ai_results
                st.session_state.action_overrides = {}
                st.session_state.action_status_dict = {}
                st.session_state.storylines = None

                # Sync with semantic search index
                if st.session_state.semantic_search is None:
                    ss = SemanticSearch()
                    ss.build_index(df, ai_results=ai_results)
                    st.session_state.semantic_search = ss
                else:
                    st.session_state.semantic_search.attach_ai_results(ai_results)

                st.success(f"Analysis complete! {len(ai_results)} messages extracted and indexed.")
            except Exception as error:
                status_msg.empty()
                st.error(f"AI analysis failed: {error}")


        # ==============================================
        # SYNTHETIC BENCHMARK & FEEDBACK REVIEW
        # ==============================================

        with st.expander("📊 Evaluation Benchmark & Local Feedback", expanded=False):
            eval_col, fb_col = st.columns(2)
            with eval_col:
                st.markdown("**Offline Synthetic Benchmark (0 API calls)**")
                st.caption(
                    "Measures Precision, Recall, F1, Evidence Support, and Retrieval "
                    "on the version-controlled synthetic benchmark dataset."
                )
                if st.button("▶ Run Synthetic Benchmark", key="run_synth_benchmark_btn"):
                    with st.spinner("Running offline evaluation suite..."):
                        st.session_state.last_eval_report = run_benchmark(mode="deterministic")

                eval_report = st.session_state.get("last_eval_report")
                if eval_report:
                    ext = eval_report["extraction"]
                    ov = ext["overall_actionable"]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Action F1", f"{ov['f1']:.2f}")
                    m2.metric("Evidence Support", f"{ext['evidence_support_rate']*100:.0f}%")
                    m3.metric("Retrieval Recall@3", f"{eval_report['retrieval']['recall_at_k']:.2f}")
                    st.code(format_evaluation_report(eval_report), language="text")

            with fb_col:
                st.markdown("**Local User Feedback Summary**")
                fb_records = load_feedback()
                fb_summary = summarize_feedback(fb_records)
                st.caption(f"Total local feedback entries: **{fb_summary['total']}** (stored locally in `feedback_logs/`)")
                if fb_summary["correct_rate"] is not None:
                    st.metric("Estimated Accuracy (from reviewed items)", f"{fb_summary['correct_rate']*100:.1f}%")
                fb_df = pd.DataFrame(
                    [{"Category": k, "Count": v} for k, v in fb_summary["counts"].items()]
                )
                st.dataframe(fb_df, hide_index=True, width="stretch")

            eval_report = st.session_state.get("last_eval_report")
            if eval_report:
                st.divider()
                chart_tab_cm, chart_tab_bars = st.tabs([
                    "🟦 Confusion Matrices",
                    "📈 Precision / Recall / F1 Charts",
                ])
                with chart_tab_cm:
                    cm_fig = build_confusion_matrices_figure(eval_report)
                    st.pyplot(cm_fig, clear_figure=True)
                    plt.close(cm_fig)
                with chart_tab_bars:
                    bars_fig = build_metrics_charts_figure(eval_report)
                    st.pyplot(bars_fig, clear_figure=True)
                    plt.close(bars_fig)


        # ==============================================
        # DISPLAY AI RESULTS
        # ==============================================

        if st.session_state.ai_results is not None:

            ai_results = (
                st.session_state.ai_results
            )

            base_actionable_results = deduplicate_actions(
                ai_results
            )
            actionable_results = apply_user_overrides(
                base_actionable_results,
                overrides_dict=st.session_state.action_overrides,
                action_status_dict=st.session_state.action_status_dict,
            )


            # ==========================================
            # AI SUMMARY
            # ==========================================

            st.subheader("📋 Extracted Insights")

            col1, col2, col3, col4 = st.columns(4)

            with col1:

                st.metric(
                    "AI Results",
                    len(ai_results)
                )

            with col2:

                task_count = len(
                    ai_results[
                        ai_results["type"] == "task"
                    ]
                )

                st.metric(
                    "Tasks",
                    task_count
                )

            with col3:

                request_count = len(
                    ai_results[
                        ai_results["type"] == "request"
                    ]
                )

                st.metric(
                    "Requests",
                    request_count
                )

            with col4:

                deadline_count = len(
                    ai_results[
                        ai_results["type"] == "deadline"
                    ]
                )

                st.metric(
                    "Deadlines",
                    deadline_count
                )


            # ==========================================
            # ACTIONABLE MESSAGES
            # ==========================================

            st.subheader(
                "Actionable Messages"
            )

            actionable = actionable_results[
                actionable_results["type"].isin(
                    [
                        "task",
                        "request",
                        "deadline",
                        "decision"
                    ]
                )
            ].copy()


            if not actionable.empty:

                desired_columns = [
                    "message_id",
                    "user",
                    "type",
                    "task",
                    "requested_by",
                    "assigned_to",
                    "is_commitment",
                    "deadline_text",
                    "normalized_deadline",
                    "status",
                    "priority",
                    "confidence",
                    "is_user_edited",
                    "evidence",
                ]
                display_columns = [c for c in desired_columns if c in actionable.columns]

                st.dataframe(
                    actionable[display_columns],
                    width="stretch"
                )

            else:

                st.info(
                    "No actionable information was found."
                )

            # ==================================================
            # ACTION DASHBOARD
            # ==================================================

            dash_header_col1, dash_header_col2 = st.columns([3, 1], vertical_alignment="bottom")
            with dash_header_col1:
                st.subheader("🎯 Action & Accountability Center")
            with dash_header_col2:
                if not actionable_results.empty:
                    csv_bytes = actionable_results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "📥 Export Actions (CSV)",
                        data=csv_bytes,
                        file_name="chatmind_actions.csv",
                        mime="text/csv",
                        key="download_actions_csv"
                    )

            if len(actionable_results) < len(ai_results):
                st.caption(
                    f"Showing {len(actionable_results)} unique actions "
                    f"from {len(ai_results)} AI results. "
                    "Similar actions across different AI types are merged."
                )

            st.write(
                "Track tasks, deadlines, unanswered questions, "
                "and generate handover summaries from your conversation."
            )

            if "action_status_dict" not in st.session_state:
                st.session_state.action_status_dict = {}
            if "resolved_questions_dict" not in st.session_state:
                st.session_state.resolved_questions_dict = {}

            act_tab_tasks, act_tab_questions, act_tab_digest = st.tabs([
                "🎯 Tasks & Deadlines",
                "❓ Unanswered Questions",
                "📋 Executive Handover Digest"
            ])

            @st.fragment
            def render_interactive_action_board(actions_data, full_chat_df, user_scope):
                if actions_data.empty:
                    st.info("No actionable tasks or deadlines found.")
                    return

                board_df = apply_user_overrides(
                    actions_data,
                    overrides_dict=st.session_state.action_overrides,
                    action_status_dict=st.session_state.action_status_dict,
                )

                participants = [
                    u for u in full_chat_df["user"].dropna().unique()
                    if u != "group_notification"
                ]

                total_items = len(board_df)
                completed_count = sum(
                    1 for _, r in board_df.iterrows()
                    if (
                        st.session_state.action_status_dict.get(int(r["message_id"]), False)
                        or str(r.get("status", "")).lower() == "completed"
                    )
                )

                # Interactive Progress Bar
                progress_ratio = completed_count / max(total_items, 1)
                st.markdown(f"**Task Completion Progress:** {completed_count}/{total_items} items done ({int(progress_ratio*100)}%)")
                st.progress(progress_ratio)

                # View Filter Tabs
                if user_scope != "Overall":
                    view_mode = st.segmented_control(
                        "Scope",
                        options=["All Actions", f"My To-Dos ({user_scope})", "Waiting on Others", "Unassigned", "Completed"],
                        default="All Actions",
                        key="action_scope_segmented"
                    )
                else:
                    view_mode = st.segmented_control(
                        "Scope",
                        options=["All Actions", "Commitments", "Requests", "Unassigned", "High Priority", "Overdue", "Completed"],
                        default="All Actions",
                        key="action_scope_segmented"
                    )

                # Filter items based on selected scope
                display_items = []
                for _, row in board_df.iterrows():
                    m_id = int(row["message_id"])
                    row_status = str(row.get("status") or "pending").strip().lower()
                    is_done = bool(st.session_state.action_status_dict.get(m_id, False)) or row_status == "completed"
                    row_user = str(row.get("user", "")).strip()
                    row_type = str(row.get("type", "")).strip().lower()
                    row_priority = str(row.get("priority", "")).strip().lower()
                    requested_by = clean_optional_text(row.get("requested_by"))
                    assigned_to = clean_optional_text(row.get("assigned_to")) or UNASSIGNED_VALUE
                    is_commitment = bool(row.get("is_commitment", False))

                    # Tag responsibility cleanly without conflating requester and assignee
                    if user_scope != "Overall":
                        if assigned_to == user_scope:
                            resp_tag = "🎯 Assigned to Me"
                        elif requested_by == user_scope and assigned_to != user_scope:
                            resp_tag = "⏳ Waiting on Others"
                        elif assigned_to == UNASSIGNED_VALUE:
                            resp_tag = "❓ Unassigned"
                        else:
                            resp_tag = f"👤 Owner: {assigned_to}"
                    else:
                        if assigned_to == UNASSIGNED_VALUE:
                            resp_tag = "❓ Unassigned"
                        else:
                            resp_tag = f"👤 Owner: {assigned_to}"

                    # Scope filtering
                    if view_mode == "Completed":
                        if not is_done:
                            continue
                    else:
                        if is_done and view_mode != "All Actions":
                            continue
                        if user_scope != "Overall":
                            if "My To-Dos" in str(view_mode) and assigned_to != user_scope:
                                continue
                            if view_mode == "Waiting on Others" and not (requested_by == user_scope and assigned_to != user_scope):
                                continue
                            if view_mode == "Unassigned" and assigned_to != UNASSIGNED_VALUE:
                                continue
                        else:
                            if view_mode == "Commitments" and not is_commitment:
                                continue
                            if view_mode == "Requests" and row_type != "request":
                                continue
                            if view_mode == "Unassigned" and assigned_to != UNASSIGNED_VALUE:
                                continue
                            if view_mode == "High Priority" and row_priority != "high":
                                continue
                            if view_mode == "Overdue" and row_status != "overdue":
                                continue

                    display_items.append((row, m_id, is_done, resp_tag, requested_by, assigned_to, row_status, is_commitment))

                if not display_items:
                    st.info(f"No items match the '{view_mode}' filter.")
                    return

                for row, m_id, is_done, resp_tag, requested_by, assigned_to, row_status, is_commitment in display_items:
                    task_title = row.get("task") or row.get("message")
                    dl_text = clean_optional_text(row.get("deadline_text")) or clean_optional_text(row.get("deadline"))
                    norm_dl = clean_optional_text(row.get("normalized_deadline"))
                    dl_status = str(row.get("deadline_status") or ("resolved" if norm_dl else ("unresolved" if dl_text else "none")))
                    priority = str(row.get("priority", "medium")).capitalize()
                    confidence_pct = int(round(float(row.get("confidence", 0.0)) * 100))
                    evidence = clean_optional_text(row.get("evidence")) or ""
                    is_edited = bool(row.get("is_user_edited", False))

                    if dl_text and norm_dl:
                        deadline_display = f"{dl_text} → **{norm_dl}**"
                    elif dl_text and dl_status == "unresolved":
                        deadline_display = f"{dl_text} *(⚠️ unresolved — confirm date)*"
                    elif dl_text:
                        deadline_display = dl_text
                    else:
                        deadline_display = "Not specified"

                    with st.container(border=True):
                        card_col1, card_col2 = st.columns([3, 1], vertical_alignment="top")

                        with card_col1:
                            checked = st.checkbox(
                                f"**{task_title}**" if not is_done else f"~~{task_title}~~",
                                value=is_done,
                                key=f"task_chk_{m_id}"
                            )
                            if checked != is_done:
                                st.session_state.action_status_dict[m_id] = checked
                                st.rerun()

                            p_color = "red" if priority.lower() == "high" else ("orange" if priority.lower() == "medium" else "blue")
                            s_color = (
                                "green" if row_status == "completed"
                                else ("red" if row_status == "overdue"
                                else ("gray" if row_status == "uncertain" else "orange"))
                            )
                            badges = [
                                f":{p_color}-badge[{priority}]",
                                f":gray-badge[{row.get('type', 'Action').capitalize()}]",
                                f":{s_color}-badge[Status: {row_status.capitalize()}]",
                                f":violet-badge[{resp_tag}]",
                                f":blue-badge[{confidence_pct}% conf]",
                            ]
                            if is_commitment:
                                badges.append(":green-badge[✅ Commitment]")
                            if is_edited:
                                badges.append(":yellow-badge[✏️ User Edited]")
                            st.markdown("  ".join(badges))

                            meta_parts = []
                            if requested_by:
                                meta_parts.append(f"**Requested by:** {requested_by}")
                            meta_parts.append(f"**Assigned to:** {assigned_to if assigned_to != UNASSIGNED_VALUE else 'Unassigned / Unknown'}")
                            meta_parts.append(f"⏱️ **Deadline:** {deadline_display}")
                            st.caption("  •  ".join(meta_parts))

                            if evidence:
                                st.caption(f"📌 **Evidence:** \"{evidence}\"")

                        with card_col2:
                            cal_deadline_arg = norm_dl or dl_text or ""
                            cal_data = helper.create_calendar_entry(
                                title=task_title,
                                deadline_str=cal_deadline_arg,
                                base_date=row.get("date"),
                                evidence=evidence,
                                user=assigned_to if assigned_to != UNASSIGNED_VALUE else row.get("user"),
                                item_type=row.get("type"),
                            )
                            if cal_data["can_export"]:
                                kind_lbl = "Meeting" if cal_data["event_kind"] == "scheduled_meeting" else "Reminder"
                                timing_lbl = "All-day" if cal_data["is_all_day"] else "Timed"
                                st.caption(f"🗓️ {kind_lbl} • {timing_lbl}")
                                st.link_button("📅 Google Cal", cal_data["gcal_url"])
                                st.download_button(
                                    "💾 Save .ics",
                                    data=cal_data["ics_content"],
                                    file_name=f"task_{m_id}.ics",
                                    mime="text/calendar",
                                    key=f"ics_btn_{m_id}"
                                )
                            else:
                                st.markdown(":orange-badge[📅 Confirm Date]")
                                st.caption(cal_data.get("confirmation_message") or "Set an exact date in ✏️ Correct to export.")

                        edit_col, fb_card_col, src_col = st.columns([1.2, 1.1, 1])
                        with edit_col:
                            with st.expander("✏️ Correct Assignee / Deadline / Status"):
                                assignee_options = [UNASSIGNED_VALUE] + participants
                                if assigned_to not in assignee_options:
                                    assignee_options.append(assigned_to)
                                new_assignee = st.selectbox(
                                    "Assigned to",
                                    options=assignee_options,
                                    index=assignee_options.index(assigned_to),
                                    key=f"edit_assignee_{m_id}"
                                )
                                new_dl_text = st.text_input(
                                    "Deadline wording",
                                    value=dl_text or "",
                                    placeholder="e.g., tomorrow, Friday, 2026-12-10",
                                    key=f"edit_dl_text_{m_id}"
                                )
                                new_norm_dl = st.text_input(
                                    "Normalized date (YYYY-MM-DD, optional)",
                                    value=norm_dl or "",
                                    placeholder="Leave blank to auto-resolve or keep unresolved",
                                    key=f"edit_norm_dl_{m_id}"
                                )
                                status_options = sorted(VALID_STATUSES)
                                new_status = st.selectbox(
                                    "Status",
                                    options=status_options,
                                    index=status_options.index(row_status if row_status in status_options else "pending"),
                                    key=f"edit_status_{m_id}"
                                )

                                btn_save, btn_reset = st.columns(2)
                                with btn_save:
                                    if st.button("Save Correction", key=f"save_corr_{m_id}"):
                                        override_payload = {
                                            "assigned_to": new_assignee,
                                            "deadline_text": new_dl_text,
                                            "status": new_status,
                                        }
                                        if new_norm_dl.strip():
                                            override_payload["normalized_deadline"] = new_norm_dl.strip()
                                        else:
                                            auto_dl = normalize_deadline_expression(new_dl_text, base_date=row.get("date"))
                                            override_payload["normalized_deadline"] = auto_dl["normalized_deadline"]
                                        st.session_state.action_overrides[m_id] = override_payload
                                        st.session_state.action_status_dict[m_id] = (new_status == "completed")
                                        st.rerun()
                                with btn_reset:
                                    if is_edited and st.button("Reset to AI", key=f"reset_corr_{m_id}"):
                                        st.session_state.action_overrides.pop(m_id, None)
                                        st.session_state.action_status_dict.pop(m_id, None)
                                        st.rerun()

                                if is_edited:
                                    st.caption(
                                        f"Original AI extraction — Assignee: `{row.get('ai_assigned_to')}`, "
                                        f"Deadline: `{row.get('ai_deadline_text')}`, "
                                        f"Status: `{row.get('ai_status')}`"
                                    )

                        with fb_card_col:
                            with st.expander("💬 Feedback"):
                                card_fb_options = [lbl for lbl in VALID_FEEDBACK_LABELS if lbl != "missing action"]
                                selected_fb = st.selectbox(
                                    "Rate extraction",
                                    options=card_fb_options,
                                    key=f"fb_sel_{m_id}",
                                )
                                fb_note = st.text_input(
                                    "Note (optional)",
                                    key=f"fb_note_{m_id}",
                                    placeholder="Why was this right/wrong?",
                                )
                                if st.button("Save Feedback", key=f"fb_btn_{m_id}"):
                                    save_feedback(
                                        label=selected_fb,
                                        target_type="action",
                                        message_id=m_id,
                                        predicted_type=row.get("type"),
                                        predicted_assigned_to=assigned_to,
                                        predicted_deadline=norm_dl or dl_text,
                                        note=fb_note,
                                    )
                                    st.success(f"Saved: {selected_fb}")

                        with src_col:
                            with st.expander(f"🔎 Source Context (Message {m_id})"):
                                show_action_source(full_chat_df, row)

                with st.expander("➕ Report Missing Action"):
                    miss_msg_id = st.number_input(
                        "Source Message ID (optional, 0 if unknown)",
                        min_value=0,
                        step=1,
                        value=0,
                        key="missing_action_msg_id",
                    )
                    miss_note = st.text_input(
                        "What action or commitment was missed?",
                        key="missing_action_note",
                        placeholder="Brief summary of missed commitment or deadline",
                    )
                    if st.button("Log Missing Action", key="save_missing_action_btn"):
                        save_feedback(
                            label="missing action",
                            target_type="missing_action",
                            message_id=int(miss_msg_id) if miss_msg_id > 0 else None,
                            note=miss_note or "User flagged missing action",
                        )
                        st.success("Missing action feedback saved locally.")

            @st.fragment
            def render_interactive_questions_board(full_chat_df, user_scope):
                q_df = helper.detect_unanswered_questions(full_chat_df, user_scope)
                if q_df.empty:
                    st.info("No questions or inquiries detected in this conversation scope.")
                    return

                total_q = len(q_df)
                unanswered_count = sum(
                    1 for _, r in q_df.iterrows()
                    if not r["is_answered"] and not st.session_state.resolved_questions_dict.get(int(r["message_id"]), False)
                )

                q_met1, q_met2, q_met3 = st.columns(3)
                with q_met1:
                    st.metric("Total Questions", total_q)
                with q_met2:
                    st.metric("Unanswered / Pending", unanswered_count, delta=f"-{unanswered_count}" if unanswered_count > 0 else "0", delta_color="inverse")
                with q_met3:
                    answered_items = q_df[q_df["is_answered"] & q_df["reply_gap_mins"].notna()]
                    avg_wait = answered_items["reply_gap_mins"].median() if not answered_items.empty else 0
                    st.metric("Median Reply Latency", f"{int(avg_wait)} mins" if avg_wait > 0 else "Instant")

                q_filter = st.segmented_control(
                    "Filter Questions",
                    options=["Unanswered / Uncertain", "Uncertain Only", "Slow Responses (> 1 hr)", "All Questions", "Resolved"],
                    default="Unanswered / Uncertain",
                    key="questions_filter_segmented"
                )

                display_qs = []
                for _, row in q_df.iterrows():
                    m_id = int(row["message_id"])
                    raw_status = str(row.get("status") or ("Answered" if row["is_answered"] else "Unanswered"))
                    is_user_resolved = st.session_state.resolved_questions_dict.get(m_id, False)
                    is_unresolved = (not row["is_answered"]) and (not is_user_resolved)
                    gap = row.get("reply_gap_mins") or 0.0

                    if q_filter == "Unanswered / Uncertain":
                        if not is_unresolved:
                            continue
                    elif q_filter == "Uncertain Only":
                        if not (raw_status == "Uncertain" and not is_user_resolved):
                            continue
                    elif q_filter == "Slow Responses (> 1 hr)":
                        if not (row["is_answered"] and gap >= 60):
                            continue
                    elif q_filter == "Resolved":
                        if not (row["is_answered"] or is_user_resolved):
                            continue

                    display_qs.append((row, m_id, raw_status, is_user_resolved, is_unresolved))

                if not display_qs:
                    st.success(f"No questions currently matching the '{q_filter}' filter! Everything is up to date.")
                    return

                for row, m_id, raw_status, is_user_resolved, is_unresolved in display_qs:
                    with st.container(border=True):
                        col_q, col_btn = st.columns([3, 1], vertical_alignment="top")
                        with col_q:
                            q_text = row["question"]
                            asker = row["asker"]
                            asked_date = row["asked_at"].strftime("%b %d, %H:%M") if hasattr(row["asked_at"], "strftime") else str(row["asked_at"])
                            checked = st.checkbox(
                                f"**{asker}:** \"{q_text}\"",
                                value=(row["is_answered"] or is_user_resolved),
                                key=f"q_chk_{m_id}",
                                help="Tick to mark this question as addressed/resolved"
                            )
                            if checked != (row["is_answered"] or is_user_resolved):
                                st.session_state.resolved_questions_dict[m_id] = checked
                                st.rerun(scope="fragment")

                            if is_unresolved and raw_status == "Uncertain":
                                cand_by = row.get("answered_by") or "Participant"
                                cand_id = row.get("response_message_id")
                                st.markdown(
                                    f":orange-badge[❔ Uncertain]  "
                                    f":gray-badge[Asked {asked_date}]  "
                                    f":blue-badge[Candidate reply by {cand_by}]"
                                )
                                if row.get("response_msg"):
                                    id_tag = f" [Msg #{int(cand_id)}]" if cand_id else ""
                                    st.caption(f"💬 **Candidate Reply{id_tag}:** _{row['response_msg']}_")
                            elif is_unresolved:
                                st.markdown(
                                    f":red-badge[⚠️ Unanswered]  "
                                    f":gray-badge[Asked {asked_date}]  "
                                    f":orange-badge[Awaiting Reply]"
                                )
                            else:
                                ans_by = row.get("answered_by") or "Resolved"
                                gap_text = f"in {int(row['reply_gap_mins'])}m" if row.get("reply_gap_mins") else ""
                                ans_id = row.get("response_message_id")
                                id_tag = f" [Msg #{int(ans_id)}]" if ans_id else ""
                                st.markdown(
                                    f":green-badge[✅ Answered]  "
                                    f":blue-badge[By: {ans_by} {gap_text}]  "
                                    f":gray-badge[Asked {asked_date}]"
                                )
                                if row.get("response_msg"):
                                    st.caption(f"💬 **Response{id_tag}:** _{row['response_msg']}_")

                            if row.get("status_reason"):
                                st.caption(f"ℹ️ **Why:** {row['status_reason']}")

                        with col_btn:
                            with st.expander(f"🔎 Context (#{m_id})"):
                                show_action_source(full_chat_df, row)

            @st.fragment
            def render_handover_digest(full_chat_df, actions_data, user_scope):
                q_df = helper.detect_unanswered_questions(full_chat_df, user_scope)
                digest_text = helper.generate_chat_digest(
                    df=full_chat_df,
                    actionable_df=actions_data,
                    unanswered_df=q_df,
                    action_status_dict=st.session_state.action_status_dict
                )
                st.markdown("**WhatsApp-Ready Handover Digest**")
                st.caption("Live-updating summary with completion status and pending questions. Ready to copy and paste directly into WhatsApp or Slack.")
                st.code(digest_text, language="markdown")

                dig_col1, dig_col2 = st.columns(2)
                with dig_col1:
                    st.download_button(
                        "📋 Download WhatsApp Digest (.txt)",
                        data=digest_text,
                        file_name="whatsapp_digest.txt",
                        mime="text/plain",
                        key="download_digest_txt"
                    )
                with dig_col2:
                    st.download_button(
                        "📄 Download Markdown Report (.md)",
                        data=digest_text,
                        file_name="chatmind_report.md",
                        mime="text/markdown",
                        key="download_digest_md"
                    )

            with act_tab_tasks:
                render_interactive_action_board(actionable_results, df, selected_user)

            with act_tab_questions:
                render_interactive_questions_board(df, selected_user)

            with act_tab_digest:
                render_handover_digest(df, actionable_results, selected_user)

        # ==================================================
        # STAGE 5: DISCUSSION STORYLINES & CHAPTERS
        # ==================================================

        st.divider()
        st.title("📖 Discussion Storylines & Chapters")
        st.write(
            "Auto-discovered conversation chapters and topics grouped across time and semantic focus."
        )

        if "storylines" not in st.session_state or st.session_state.storylines is None:
            q_for_story = helper.detect_unanswered_questions(df)
            act_for_story = actionable_results if not actionable_results.empty else None
            with st.spinner("Analyzing conversation sessions and topic threads..."):
                st.session_state.storylines = detect_storylines(
                    df,
                    gap_hours=4,
                    min_messages=4,
                    actionable_df=act_for_story,
                    questions_df=q_for_story
                )

        all_storylines = st.session_state.storylines or []

        if not all_storylines:
            st.info("No significant multi-message discussion threads discovered.")
        else:
            total_stories = len(all_storylines)
            avg_duration = int(sum(s["duration_mins"] for s in all_storylines) / max(total_stories, 1))
            total_story_msgs = sum(s["message_count"] for s in all_storylines)

            st_met1, st_met2, st_met3 = st.columns(3)
            with st_met1:
                st.metric("Discussion Chapters", total_stories)
            with st_met2:
                st.metric("Avg Thread Duration", f"{avg_duration} mins")
            with st_met3:
                st.metric("Messages in Threads", f"{total_story_msgs} / {len(df)}")

            story_search_col1, story_search_col2 = st.columns([2, 1])
            with story_search_col1:
                story_query = st.text_input(
                    "Filter storylines by keyword",
                    placeholder="e.g. formula, notes, pyq, test",
                    key="story_search_input"
                )
            with story_search_col2:
                story_part = st.selectbox(
                    "Participant",
                    options=["Overall"] + [u for u in df["user"].unique() if u != "group_notification"],
                    key="story_user_filter"
                )

            filtered_stories = filter_storylines(
                all_storylines,
                query=story_query,
                participant=story_part
            )

            if not filtered_stories:
                st.info("No storylines match your filter criteria.")
            else:
                st.caption(f"Showing {len(filtered_stories)} of {total_stories} chapters.")
                for s in filtered_stories[:15]:
                    with st.container(border=True):
                        s_col1, s_col2 = st.columns([3, 1], vertical_alignment="top")
                        with s_col1:
                            start_str = s["start_time"].strftime("%b %d, %Y (%H:%M)")
                            st.markdown(f"### 📌 {s['title']}")
                            badge_row = (
                                f":blue-badge[⏱️ {s['duration_mins']} mins]  "
                                f":gray-badge[📅 {start_str}]  "
                                f":violet-badge[👥 {s['participants'][0]}]  "
                                f":green-badge[💬 {s['message_count']} msgs]"
                            )
                            st.markdown(badge_row)

                            if s["keywords"]:
                                kw_str = " ".join([f":primary-badge[{kw}]" for kw in s["keywords"][:4]])
                                st.markdown(f"**Keywords:** {kw_str}")

                            if s["actions"]:
                                st.markdown(f":red-badge[🎯 {len(s['actions'])} Tasks / Deadlines Originated Here]")
                            if s["questions"]:
                                st.markdown(f":orange-badge[❓ {len(s['questions'])} Unanswered Questions In This Thread]")

                        with s_col2:
                            st.caption(f"Chapter #{s['storyline_id']}")

                        with st.expander(f"💬 Read Complete Thread ({s['message_count']} messages)"):
                            thread_messages = df[df["message_id"].isin(s["message_ids"])].sort_values("date")
                            for _, tm in thread_messages.iterrows():
                                tm_time = tm["date"].strftime("%H:%M") if hasattr(tm["date"], "strftime") else ""
                                st.markdown(f"**{tm['user']}** `[{tm_time}]`: {tm['message']}")

        # ==================================================
        # STAGE 6: CONVERSATIONAL RAG COPILOT
        # ==================================================

        st.divider()
        cop_head1, cop_head2 = st.columns([3, 1], vertical_alignment="bottom")
        with cop_head1:
            st.title("💬 ChatMind Conversational Copilot")
            st.caption("Multi-turn AI assistant grounded in retrieved conversation evidence and extracted commitments.")
        with cop_head2:
            if st.button("🗑️ Clear Chat History", key="clear_copilot_chat"):
                st.session_state.copilot_messages = []
                st.rerun()

        if "copilot_messages" not in st.session_state:
            st.session_state.copilot_messages = []

        if st.session_state.semantic_search is None:
            with st.spinner("Building conversation search index for instant queries..."):
                ss = SemanticSearch()
                ss.build_index(df, ai_results=st.session_state.ai_results)
                st.session_state.semantic_search = ss

        with st.expander("⚙️ Copilot Retrieval Scope (Optional)", expanded=False):
            cop_f1, cop_f2 = st.columns(2)
            with cop_f1:
                copilot_participant = st.selectbox(
                    "Filter by participant",
                    options=["Overall"] + [u for u in df["user"].unique() if u != "group_notification"],
                    key="copilot_participant_filter",
                )
            with cop_f2:
                cop_min_d = df["only_date"].min()
                cop_max_d = df["only_date"].max()
                copilot_dates = st.date_input(
                    "Filter date window",
                    value=(cop_min_d, cop_max_d),
                    min_value=cop_min_d,
                    max_value=cop_max_d,
                    key="copilot_date_filter",
                )

        cop_date_from = copilot_dates[0] if isinstance(copilot_dates, (tuple, list)) and len(copilot_dates) == 2 else None
        cop_date_to = copilot_dates[1] if isinstance(copilot_dates, (tuple, list)) and len(copilot_dates) == 2 else None

        def render_copilot_evidence(msg_data, key_prefix="msg"):
            g_status = msg_data.get("grounding_status")
            lim_note = msg_data.get("limitation_note")
            claims = msg_data.get("claim_citations") or []
            cits = msg_data.get("citations") or []

            status_badge_map = {
                "grounded": ":green-badge[Grounded in Cited Messages]",
                "insufficient_evidence": ":orange-badge[Insufficient Evidence in Export]",
                "offline_fallback": ":gray-badge[Offline / Excerpt Fallback]",
                "quota_fallback": ":orange-badge[Quota Fallback (Excerpts Only)]",
                "error_fallback": ":red-badge[AI Fallback (Excerpts Only)]",
            }
            if g_status in status_badge_map:
                st.markdown(status_badge_map[g_status])
            if lim_note:
                st.caption(f"ℹ️ {lim_note}")

            if claims:
                with st.expander(f"🔎 Claim-Level Evidence Check ({len(claims)} claim(s))"):
                    for cl in claims:
                        ok_icon = "✅" if cl.get("supported") else "⚠️ Unverified"
                        ids_str = ", ".join(f"Msg #{i}" for i in (cl.get("message_ids") or [])) or "No matching ID"
                        st.markdown(f"- {ok_icon} **{cl.get('statement')}** *(Sources: {ids_str})*")

            if cits:
                cited_list = [c for c in cits if c.get("cited_in_answer")]
                retrieved_only = [c for c in cits if not c.get("cited_in_answer")]
                label_count = len(cited_list) if cited_list else len(cits)
                expander_label = (
                    f"📚 Source Messages ({len(cited_list)} cited, {len(retrieved_only)} additional context)"
                    if cited_list
                    else f"📚 Retrieved Context Excerpts ({label_count} — inspect directly)"
                )
                with st.expander(expander_label):
                    if cited_list:
                        st.markdown("**Cited in Answer:**")
                        for c in cited_list:
                            st.markdown(
                                f"• **[Msg #{c['message_id']}] {c['user']}** ({c['date']})  \n"
                                f'> "{c["message"]}"'
                            )
                    if retrieved_only:
                        st.markdown("**Retrieved Context (Reference Only):**")
                        for c in retrieved_only:
                            c_rel = c.get("relevance", 0)
                            st.markdown(
                                f"• **[Msg #{c['message_id']}] {c['user']}** ({c['date']}) - "
                                f":blue-badge[{c_rel}% match]  \n"
                                f'> "{c["message"]}"'
                            )

            fb_c1, fb_c2, _ = st.columns([1, 1, 4])
            with fb_c1:
                if st.button("👍 Accurate", key=f"cop_fb_ok_{key_prefix}"):
                    save_feedback(label="correct", target_type="copilot", note=f"status={g_status}")
                    st.toast("Saved feedback: correct")
            with fb_c2:
                if st.button("👎 Inaccurate", key=f"cop_fb_bad_{key_prefix}"):
                    save_feedback(label="incorrect", target_type="copilot", note=f"status={g_status}")
                    st.toast("Saved feedback: incorrect")

        if not st.session_state.copilot_messages:
            st.write("💡 **Quick Questions to Ask:**")
            starters = get_suggested_prompts(df, actionable_results)
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                if st.button(f"🎯 {starters[0]}", key="starter_btn_0"):
                    st.session_state.copilot_pending_query = starters[0]
                    st.rerun()
                if len(starters) > 1 and st.button(f"❓ {starters[1]}", key="starter_btn_1"):
                    st.session_state.copilot_pending_query = starters[1]
                    st.rerun()
            with col_p2:
                if len(starters) > 2 and st.button(f"📝 {starters[2]}", key="starter_btn_2"):
                    st.session_state.copilot_pending_query = starters[2]
                    st.rerun()
                if len(starters) > 3 and st.button(f"👥 {starters[3]}", key="starter_btn_3"):
                    st.session_state.copilot_pending_query = starters[3]
                    st.rerun()

        for idx, msg in enumerate(st.session_state.copilot_messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_copilot_evidence(msg, key_prefix=f"hist_{idx}")

        pending_query = st.session_state.pop("copilot_pending_query", None)
        user_input = st.chat_input("Ask anything about your conversation export...", submit_mode="disable")
        active_query = pending_query or user_input

        if active_query:
            st.session_state.copilot_messages.append(
                {"role": "user", "content": active_query}
            )
            with st.chat_message("user"):
                st.markdown(active_query)

            with st.chat_message("assistant"):
                with st.status(":shimmer[Searching conversation index and validating evidence...]", type="compact") as status:
                    copilot_res = ask_copilot(
                        query=active_query,
                        df=df,
                        semantic_search=st.session_state.semantic_search,
                        chat_history=st.session_state.copilot_messages[:-1],
                        actionable_df=actionable_results if not actionable_results.empty else None,
                        participant=copilot_participant,
                        date_from=cop_date_from,
                        date_to=cop_date_to,
                    )
                    status.update(
                        label=(
                            "Answer grounded in source evidence"
                            if copilot_res.get("sufficient_evidence")
                            else "Completed evidence check (insufficient match)"
                        ),
                        state="complete",
                    )

                st.markdown(copilot_res["answer"])
                render_copilot_evidence(copilot_res, key_prefix=f"live_{len(st.session_state.copilot_messages)}")

            st.session_state.copilot_messages.append(
                {
                    "role": "assistant",
                    "content": copilot_res["answer"],
                    "citations": copilot_res.get("citations", []),
                    "claim_citations": copilot_res.get("claim_citations", []),
                    "grounding_status": copilot_res.get("grounding_status"),
                    "limitation_note": copilot_res.get("limitation_note"),
                }
            )
            st.rerun()
