from collections import Counter
from functools import lru_cache
import re
import pandas as pd
import numpy as np
import altair as alt
from wordcloud import WordCloud
import emoji


# ---------------------------------------------------------
# URL extractor (with resilient regex fallback)
# ---------------------------------------------------------

URL_REGEX = re.compile(
    r'(?:https?://|www\.)[^\s<>\"]+',
    re.IGNORECASE
)

try:
    from urlextract import URLExtract
    _extractor = URLExtract()
except Exception:
    _extractor = None


def extract_urls(text):
    """Safely extract all URLs from a text string."""
    if not text:
        return []

    text_str = str(text)

    if _extractor is not None:
        try:
            return _extractor.find_urls(text_str)
        except Exception:
            pass

    return URL_REGEX.findall(text_str)


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

MEDIA_MESSAGE = '<Media omitted>'
GROUP_NOTIFICATION = 'group_notification'

DAYS_ORDER = [
    'Monday',
    'Tuesday',
    'Wednesday',
    'Thursday',
    'Friday',
    'Saturday',
    'Sunday'
]

MONTHS_ORDER = [
    'January',
    'February',
    'March',
    'April',
    'May',
    'June',
    'July',
    'August',
    'September',
    'October',
    'November',
    'December'
]

POSITIVE_PATTERNS = [
    r"\b(thanks|thank you|thx|ty|shukriya|dhanyawad|badhiya|sahi|mast|great|awesome|good|nice|perfect|cool)\b",
    r"\b(haha|hehe|lol|rofl|lmao|kudos|congrats|congratulations)\b",
]

URGENT_PATTERNS = [
    r"\b(urgent|asap|jaldi|fast|emergency|immediately|important|zaruri|zaroori)\b",
]


# ---------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------

def filter_user(selected_user, df):
    """
    Return data for the selected user.
    If 'Overall' is selected, return the complete DataFrame.
    """
    if selected_user != 'Overall':
        return df[df['user'] == selected_user].copy()
    return df.copy()


def filter_by_date_range(df, start_date=None, end_date=None):
    """
    Filter DataFrame by a date range (start_date, end_date).
    Dates can be string, datetime, or date objects.
    """
    if df is None or df.empty:
        return df

    filtered_df = df.copy()

    if start_date is not None:
        start_d = pd.to_datetime(start_date).date()
        filtered_df = filtered_df[filtered_df['only_date'] >= start_d]

    if end_date is not None:
        end_d = pd.to_datetime(end_date).date()
        filtered_df = filtered_df[filtered_df['only_date'] <= end_d]

    return filtered_df


@lru_cache(maxsize=1)
def get_stop_words():
    """
    Load Hinglish stop words into an in-memory set (cached for speed).
    """
    try:
        with open('stop_hinglish.txt', 'r', encoding='utf-8') as f:
            return frozenset(
                word.strip().lower()
                for word in f
                if word.strip()
            )
    except FileNotFoundError:
        return frozenset()


# ---------------------------------------------------------
# BASIC & DETAILED CHAT STATISTICS
# ---------------------------------------------------------

def fetch_stats(selected_user, df):
    """
    Return basic chat statistics:
    (num_messages, total_words, num_media_messages, num_links)
    """
    df_filtered = filter_user(selected_user, df)

    num_messages = df_filtered.shape[0]

    words = []
    for message in df_filtered['message']:
        words.extend(str(message).split())

    num_media_messages = int(
        df_filtered['message']
        .astype(str)
        .str.strip()
        .eq(MEDIA_MESSAGE)
        .sum()
    )

    links = []
    for message in df_filtered['message']:
        links.extend(extract_urls(message))

    return (
        num_messages,
        len(words),
        num_media_messages,
        len(links)
    )


def calculate_chat_streaks(df):
    """
    Calculate the longest continuous chat streak (consecutive days)
    and current streak in days.
    """
    if df is None or df.empty or 'only_date' not in df.columns:
        return {'longest_streak': 0, 'current_streak': 0}

    dates = pd.to_datetime(pd.Series(sorted(df['only_date'].unique())))
    if len(dates) == 0:
        return {'longest_streak': 0, 'current_streak': 0}
    if len(dates) == 1:
        return {'longest_streak': 1, 'current_streak': 1}

    date_diffs = (dates - dates.shift(1)).dt.days
    streaks = []
    current = 1

    for diff in date_diffs.dropna():
        if diff == 1:
            current += 1
        else:
            streaks.append(current)
            current = 1
    streaks.append(current)

    longest = max(streaks) if streaks else 1
    return {
        'longest_streak': int(longest),
        'current_streak': int(streaks[-1])
    }


def calculate_response_times(df):
    """
    Calculate response latency (in minutes) when the speaker alternates.
    Returns DataFrame with user, median_response_mins, and response_count.
    """
    if df is None or df.empty or 'user' not in df.columns or 'date' not in df.columns:
        return pd.DataFrame()

    df_chat = df[df['user'] != GROUP_NOTIFICATION].sort_values('date').copy()
    if len(df_chat) < 2:
        return pd.DataFrame()

    df_chat['prev_user'] = df_chat['user'].shift(1)
    df_chat['prev_date'] = df_chat['date'].shift(1)

    # Filter to turns where speaker changed
    turns = df_chat[
        (df_chat['user'] != df_chat['prev_user']) &
        (df_chat['prev_user'].notna())
    ].copy()

    if turns.empty:
        return pd.DataFrame()

    turns['response_mins'] = (
        turns['date'] - turns['prev_date']
    ).dt.total_seconds() / 60.0

    # Filter realistic response windows (under 24 hours)
    valid_turns = turns[
        (turns['response_mins'] > 0) &
        (turns['response_mins'] <= 1440)
    ]

    if valid_turns.empty:
        return pd.DataFrame()

    resp_summary = valid_turns.groupby('user').agg(
        median_response_mins=('response_mins', 'median'),
        avg_response_mins=('response_mins', 'mean'),
        replies_count=('response_mins', 'count')
    ).reset_index()

    resp_summary['median_response_mins'] = resp_summary['median_response_mins'].round(1)
    resp_summary['avg_response_mins'] = resp_summary['avg_response_mins'].round(1)

    return resp_summary.sort_values('median_response_mins')


def analyze_chat_sentiment(df, selected_user='Overall'):
    """
    Perform heuristic tone and sentiment breakdown of conversation messages.
    Returns DataFrame with category, count, and percent.
    """
    df_filtered = filter_user(selected_user, df)
    df_filtered = df_filtered[df_filtered['user'] != GROUP_NOTIFICATION].copy()

    if df_filtered.empty:
        return pd.DataFrame()

    categories = {'Positive / Friendly': 0, 'Questions / Inquiries': 0, 'Urgent / Action': 0, 'Casual / General': 0}

    pos_re = re.compile('|'.join(POSITIVE_PATTERNS), re.IGNORECASE)
    urg_re = re.compile('|'.join(URGENT_PATTERNS), re.IGNORECASE)

    for msg in df_filtered['message']:
        msg_str = str(msg).strip()
        if pos_re.search(msg_str) or any(emoji.is_emoji(c) for c in msg_str):
            categories['Positive / Friendly'] += 1
        elif '?' in msg_str or any(w in msg_str.lower().split() for w in ['kya', 'kab', 'kaise', 'kaha', 'why', 'how', 'when']):
            categories['Questions / Inquiries'] += 1
        elif urg_re.search(msg_str):
            categories['Urgent / Action'] += 1
        else:
            categories['Casual / General'] += 1

    total = sum(categories.values())
    sentiment_data = [
        {'tone': k, 'count': v, 'percent': round((v / total * 100), 1) if total > 0 else 0}
        for k, v in categories.items()
        if v > 0
    ]

    return pd.DataFrame(sentiment_data)


def fetch_detailed_stats(selected_user, df):
    """
    Calculate extended KPIs for interactive dashboard cards:
    - total messages, words, media, links
    - average words per message
    - active conversation days
    - average messages per active day
    - busiest date and its message count
    - busiest time period (hour)
    - chat streak
    - median response time
    """
    df_filtered = filter_user(selected_user, df)
    num_messages = df_filtered.shape[0]

    words = []
    for message in df_filtered['message']:
        words.extend(str(message).split())
    total_words = len(words)

    avg_words_per_msg = round(total_words / num_messages, 1) if num_messages > 0 else 0.0

    num_media_messages = int(
        df_filtered['message']
        .astype(str)
        .str.strip()
        .eq(MEDIA_MESSAGE)
        .sum()
    )

    links = []
    for message in df_filtered['message']:
        links.extend(extract_urls(message))
    total_links = len(links)

    active_days = int(df_filtered['only_date'].nunique()) if not df_filtered.empty else 0
    avg_msgs_per_day = round(num_messages / active_days, 1) if active_days > 0 else 0.0

    # Streak
    streak_data = calculate_chat_streaks(df_filtered)

    # Peak date
    if not df_filtered.empty:
        date_counts = df_filtered['only_date'].value_counts()
        busiest_date_raw = date_counts.index[0]
        busiest_date = pd.to_datetime(busiest_date_raw).strftime('%d %b %Y')
        busiest_date_count = int(date_counts.iloc[0])
    else:
        busiest_date, busiest_date_count = "N/A", 0

    # Peak hour period
    if not df_filtered.empty and 'period' in df_filtered.columns:
        period_counts = df_filtered['period'].value_counts()
        busiest_period = str(period_counts.index[0])
        busiest_period_count = int(period_counts.iloc[0])
    else:
        busiest_period, busiest_period_count = "N/A", 0

    # Response time estimate
    resp_df = calculate_response_times(df_filtered)
    if not resp_df.empty:
        median_resp = float(resp_df['median_response_mins'].median())
    else:
        median_resp = 0.0

    return {
        'num_messages': num_messages,
        'total_words': total_words,
        'avg_words_per_msg': avg_words_per_msg,
        'num_media': num_media_messages,
        'num_links': total_links,
        'active_days': active_days,
        'avg_msgs_per_day': avg_msgs_per_day,
        'busiest_date': busiest_date,
        'busiest_date_count': busiest_date_count,
        'busiest_period': busiest_period,
        'busiest_period_count': busiest_period_count,
        'longest_streak': streak_data['longest_streak'],
        'current_streak': streak_data['current_streak'],
        'median_response_mins': median_resp
    }


# ---------------------------------------------------------
# MOST ACTIVE PARTICIPANTS
# ---------------------------------------------------------

def fetch_most_busy_users(df, top_n=5):
    """
    Return top active participants and contribution percentage DataFrame.
    """
    filtered_df = df[df['user'] != GROUP_NOTIFICATION].copy()

    counts = filtered_df['user'].value_counts()
    top_users = counts.head(top_n)

    user_percentage = (
        counts
        .mul(100)
        .div(len(filtered_df))
        .round(2)
        .reset_index()
    )
    user_percentage.columns = ['name', 'percent']
    user_percentage['messages'] = counts.values

    return top_users, user_percentage


# ---------------------------------------------------------
# WORD CLOUD
# ---------------------------------------------------------

def create_wordcloud(
    selected_user,
    df,
    background_color='white',
    max_words=200,
    extra_stop_words=None
):
    """
    Generate a WordCloud object from conversation text.
    Filters out media placeholders, notifications, and stop words.
    """
    df_filtered = filter_user(selected_user, df)

    temp = df_filtered[df_filtered['user'] != GROUP_NOTIFICATION].copy()
    temp = temp[temp['message'].astype(str).str.strip() != MEDIA_MESSAGE]

    if temp.empty:
        return None

    stop_words = set(get_stop_words())
    if extra_stop_words:
        stop_words = stop_words.union(
            {w.strip().lower() for w in extra_stop_words if w.strip()}
        )

    def remove_stopwords(message):
        clean_words = []
        for word in str(message).lower().split():
            clean = word.strip('.,!?;:"\'()[]{}<>-~`_')
            if clean and clean not in stop_words and not clean.isnumeric():
                clean_words.append(clean)
        return " ".join(clean_words)

    temp['clean_msg'] = temp['message'].apply(remove_stopwords)
    text = temp['clean_msg'].str.cat(sep=" ").strip()

    if not text:
        return None

    wc = WordCloud(
        width=850,
        height=450,
        background_color=background_color,
        max_words=max_words,
        colormap='viridis',
        contour_width=1,
        contour_color='#6366F1'
    )

    return wc.generate(text)


# ---------------------------------------------------------
# MOST COMMON WORDS
# ---------------------------------------------------------

def most_common_words(
    selected_user,
    df,
    top_n=20,
    extra_stopwords=None
):
    """
    Calculate top N most common words.
    Returns DataFrame with columns 'word' and 'count' (and indexed 0, 1 for backward compatibility).
    """
    df_filtered = filter_user(selected_user, df)

    temp = df_filtered[df_filtered['user'] != GROUP_NOTIFICATION].copy()
    temp = temp[temp['message'].astype(str).str.strip() != MEDIA_MESSAGE]

    stop_words = set(get_stop_words())
    if extra_stopwords:
        stop_words = stop_words.union(
            {w.strip().lower() for w in extra_stopwords if w.strip()}
        )

    words = []
    for message in temp['message']:
        for word in str(message).lower().split():
            clean_word = word.strip('.,!?;:"\'()[]{}<>-~`_')
            if (
                clean_word
                and clean_word not in stop_words
                and not clean_word.isnumeric()
                and len(clean_word) > 1
            ):
                words.append(clean_word)

    most_common = Counter(words).most_common(top_n)

    common_df = pd.DataFrame(
        most_common,
        columns=['word', 'count']
    )

    if not common_df.empty:
        # Backward compatibility aliases
        common_df[0] = common_df['word']
        common_df[1] = common_df['count']
    else:
        common_df = pd.DataFrame(columns=['word', 'count', 0, 1])

    return common_df


# ---------------------------------------------------------
# EMOJI ANALYSIS
# ---------------------------------------------------------

def emoji_helper(selected_user, df, top_n=None):
    """
    Extract emoji frequencies.
    Returns DataFrame with columns 'emoji', 'count', 'percent'
    (and indexed 0, 1 for backward compatibility).
    """
    df_filtered = filter_user(selected_user, df)

    emojis = []
    for message in df_filtered['message']:
        for character in str(message):
            if emoji.is_emoji(character):
                emojis.append(character)

    counts = Counter(emojis).most_common(top_n)
    emoji_df = pd.DataFrame(counts, columns=['emoji', 'count'])

    if not emoji_df.empty:
        emoji_df[0] = emoji_df['emoji']
        emoji_df[1] = emoji_df['count']
        total_emojis = emoji_df['count'].sum()
        emoji_df['percent'] = (emoji_df['count'] / total_emojis * 100).round(1)
    else:
        emoji_df = pd.DataFrame(columns=['emoji', 'count', 0, 1, 'percent'])

    return emoji_df


# ---------------------------------------------------------
# TIMELINES
# ---------------------------------------------------------

def monthly_timeline(selected_user, df):
    """
    Aggregate message counts per month chronologically.
    """
    df_filtered = filter_user(selected_user, df)

    timeline = (
        df_filtered.groupby(['year', 'month_num', 'month'])
        .count()['message']
        .reset_index()
    )

    timeline = timeline.sort_values(
        ['year', 'month_num']
    ).reset_index(drop=True)

    timeline['time'] = (
        timeline['month']
        + " "
        + timeline['year'].astype(str)
    )

    return timeline


def daily_timeline(selected_user, df):
    """
    Aggregate message counts per day chronologically.
    """
    df_filtered = filter_user(selected_user, df)

    daily = (
        df_filtered.groupby('only_date')
        .count()['message']
        .reset_index()
    )

    daily = daily.sort_values('only_date').reset_index(drop=True)
    daily['formatted_date'] = pd.to_datetime(daily['only_date']).dt.strftime('%b %d, %Y')

    return daily


# ---------------------------------------------------------
# ACTIVITY MAPS
# ---------------------------------------------------------

def week_activity_map(selected_user, df):
    """
    Count messages per day of the week, ordered Monday through Sunday.
    """
    df_filtered = filter_user(selected_user, df)
    counts = df_filtered['day_name'].value_counts()
    return counts.reindex(DAYS_ORDER).fillna(0).astype(int)


def month_activity_map(selected_user, df):
    """
    Count messages per calendar month, ordered January through December.
    """
    df_filtered = filter_user(selected_user, df)
    counts = df_filtered['month'].value_counts()
    present_months = [m for m in MONTHS_ORDER if m in counts.index]
    return counts.reindex(present_months).fillna(0).astype(int)


def activity_heatmap(selected_user, df):
    """
    Pivot table of message counts across day of week and 24h hourly period.
    Days are ordered Monday to Sunday, periods ordered 00-01 to 23-00.
    """
    df_filtered = filter_user(selected_user, df)

    user_heatmap = (
        df_filtered.pivot_table(
            index='day_name',
            columns='period',
            values='message',
            aggfunc='count'
        )
        .fillna(0)
    )

    existing_days = [d for d in DAYS_ORDER if d in user_heatmap.index]
    user_heatmap = user_heatmap.reindex(existing_days)

    sorted_cols = sorted(user_heatmap.columns)
    user_heatmap = user_heatmap[sorted_cols]

    return user_heatmap


# ---------------------------------------------------------
# INTERACTIVE ALTAIR CHART BUILDERS
# ---------------------------------------------------------

def build_timeline_chart(timeline_df, is_daily=False, color="#4F46E5"):
    """
    Build an interactive Altair timeline chart with hover tooltips and zoom/pan.
    """
    if timeline_df is None or timeline_df.empty:
        return None

    if is_daily:
        chart = (
            alt.Chart(timeline_df)
            .mark_area(
                line={'color': color, 'size': 2},
                color=alt.Gradient(
                    gradient='linear',
                    stops=[
                        alt.GradientStop(color=color, offset=0),
                        alt.GradientStop(color='rgba(255, 255, 255, 0.05)', offset=1)
                    ],
                    x1=1, x2=1, y1=1, y2=0
                ),
                opacity=0.65
            )
            .encode(
                x=alt.X(
                    'only_date:T',
                    title='Date',
                    axis=alt.Axis(format='%b %d, %Y', labelAngle=-30)
                ),
                y=alt.Y('message:Q', title='Message Count'),
                tooltip=[
                    alt.Tooltip('only_date:T', title='Date', format='%A, %b %d, %Y'),
                    alt.Tooltip('message:Q', title='Messages')
                ]
            )
            .properties(height=340)
            .interactive()
        )
    else:
        chart = (
            alt.Chart(timeline_df)
            .mark_area(
                line={'color': color, 'size': 2.5},
                color=alt.Gradient(
                    gradient='linear',
                    stops=[
                        alt.GradientStop(color=color, offset=0),
                        alt.GradientStop(color='rgba(255, 255, 255, 0.05)', offset=1)
                    ],
                    x1=1, x2=1, y1=1, y2=0
                ),
                opacity=0.65
            )
            .encode(
                x=alt.X(
                    'time:N',
                    title='Month',
                    sort=None,
                    axis=alt.Axis(labelAngle=-30)
                ),
                y=alt.Y('message:Q', title='Message Count'),
                tooltip=[
                    alt.Tooltip('time:N', title='Month'),
                    alt.Tooltip('message:Q', title='Messages')
                ]
            )
            .properties(height=340)
            .interactive()
        )

    return chart


def build_activity_bar_chart(series_data, x_label="", color="#3B82F6"):
    """
    Build an interactive Altair bar chart with tooltips for day or month activity.
    """
    if series_data is None or series_data.empty:
        return None

    df_chart = series_data.reset_index()
    df_chart.columns = ['category', 'count']

    chart = (
        alt.Chart(df_chart)
        .mark_bar(
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
            color=color
        )
        .encode(
            x=alt.X(
                'category:N',
                title=x_label,
                sort=None,
                axis=alt.Axis(labelAngle=-30)
            ),
            y=alt.Y('count:Q', title='Messages'),
            tooltip=[
                alt.Tooltip('category:N', title=x_label or 'Category'),
                alt.Tooltip('count:Q', title='Messages')
            ]
        )
        .properties(height=280)
        .interactive()
    )

    return chart


def build_heatmap_chart(heatmap_df):
    """
    Build an interactive Altair 2D heatmap with cell borders and hover tooltips.
    """
    if heatmap_df is None or heatmap_df.empty:
        return None

    melted = heatmap_df.reset_index().melt(
        id_vars='day_name',
        var_name='period',
        value_name='message_count'
    )

    days_order = [d for d in DAYS_ORDER if d in melted['day_name'].unique()]
    periods_order = sorted(melted['period'].unique())

    chart = (
        alt.Chart(melted)
        .mark_rect(stroke='rgba(255,255,255,0.2)', strokeWidth=0.8)
        .encode(
            x=alt.X(
                'period:O',
                title='Time Period',
                sort=periods_order,
                axis=alt.Axis(labelAngle=-45)
            ),
            y=alt.Y(
                'day_name:O',
                title='Day of Week',
                sort=days_order
            ),
            color=alt.Color(
                'message_count:Q',
                scale=alt.Scale(scheme='tealblues'),
                title='Messages'
            ),
            tooltip=[
                alt.Tooltip('day_name:O', title='Day'),
                alt.Tooltip('period:O', title='Time Period'),
                alt.Tooltip('message_count:Q', title='Messages')
            ]
        )
        .properties(height=290)
        .interactive()
    )

    return chart


def build_common_words_chart(common_df, top_n=20, color="#10B981"):
    """
    Build an interactive horizontal bar chart for most common words.
    """
    if common_df is None or common_df.empty:
        return None

    plot_df = common_df.head(top_n).copy()

    chart = (
        alt.Chart(plot_df)
        .mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5,
            color=color
        )
        .encode(
            y=alt.Y('word:N', sort='-x', title='Word'),
            x=alt.X('count:Q', title='Frequency'),
            tooltip=[
                alt.Tooltip('word:N', title='Word'),
                alt.Tooltip('count:Q', title='Count')
            ]
        )
        .properties(height=max(260, min(top_n * 20, 600)))
        .interactive()
    )

    return chart


def build_emoji_chart(emoji_df, top_n=10, color="#EC4899"):
    """
    Build an interactive horizontal bar chart for top emojis with frequency and share.
    """
    if emoji_df is None or emoji_df.empty:
        return None

    plot_df = emoji_df.head(top_n).copy()

    chart = (
        alt.Chart(plot_df)
        .mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5,
            color=color
        )
        .encode(
            y=alt.Y('emoji:N', sort='-x', title='Emoji'),
            x=alt.X('count:Q', title='Usage Count'),
            tooltip=[
                alt.Tooltip('emoji:N', title='Emoji'),
                alt.Tooltip('count:Q', title='Count'),
                alt.Tooltip('percent:Q', title='Share (%)')
            ]
        )
        .properties(height=max(220, top_n * 26))
        .interactive()
    )

    return chart


def build_busy_users_chart(user_percentage_df, top_n=10, color="#6366F1"):
    """
    Build an interactive horizontal bar chart for participant distribution.
    """
    if user_percentage_df is None or user_percentage_df.empty:
        return None

    plot_df = user_percentage_df.head(top_n).copy()

    chart = (
        alt.Chart(plot_df)
        .mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5,
            color=color
        )
        .encode(
            y=alt.Y('name:N', sort='-x', title='Participant'),
            x=alt.X('percent:Q', title='Contribution (%)'),
            tooltip=[
                alt.Tooltip('name:N', title='Participant'),
                alt.Tooltip('percent:Q', title='Contribution (%)'),
                alt.Tooltip('messages:Q', title='Total Messages')
            ]
        )
        .properties(height=max(220, min(top_n * 30, 500)))
        .interactive()
    )

    return chart


def build_response_time_chart(resp_df, color="#F59E0B"):
    """
    Build an interactive bar chart for median response time per participant.
    """
    if resp_df is None or resp_df.empty:
        return None

    chart = (
        alt.Chart(resp_df)
        .mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5,
            color=color
        )
        .encode(
            y=alt.Y('user:N', sort='x', title='Participant'),
            x=alt.X('median_response_mins:Q', title='Median Response Time (Minutes)'),
            tooltip=[
                alt.Tooltip('user:N', title='Participant'),
                alt.Tooltip('median_response_mins:Q', title='Median (mins)'),
                alt.Tooltip('replies_count:Q', title='Total Replies')
            ]
        )
        .properties(height=max(180, len(resp_df) * 35))
        .interactive()
    )
    return chart


def build_sentiment_chart(sentiment_df):
    """
    Build an interactive donut chart for conversation tone/sentiment.
    """
    if sentiment_df is None or sentiment_df.empty:
        return None

    color_scale = alt.Scale(
        domain=['Positive / Friendly', 'Questions / Inquiries', 'Urgent / Action', 'Casual / General'],
        range=['#10B981', '#3B82F6', '#EF4444', '#9CA3AF']
    )

    chart = (
        alt.Chart(sentiment_df)
        .mark_arc(innerRadius=45, stroke='#fff')
        .encode(
            theta=alt.Theta(field="count", type="quantitative"),
            color=alt.Color(field="tone", type="nominal", scale=color_scale, title="Tone Category"),
            tooltip=[
                alt.Tooltip('tone:N', title='Tone'),
                alt.Tooltip('count:Q', title='Messages'),
                alt.Tooltip('percent:Q', title='Share (%)')
            ]
        )
        .properties(height=260)
        .interactive()
    )
    return chart


# ---------------------------------------------------------
# INTERACTIVE MESSAGE EXPLORER
# ---------------------------------------------------------

def search_chat_messages(df, query="", selected_user="Overall"):
    """
    Search chat messages by keyword or phrase.
    Returns DataFrame of matching messages with ID, date, user, and text.
    """
    df_filtered = filter_user(selected_user, df)
    df_filtered = df_filtered[df_filtered['user'] != GROUP_NOTIFICATION].copy()

    if not query or not query.strip():
        return df_filtered[['message_id', 'date', 'user', 'message']].copy()

    pattern = re.escape(query.strip())
    matches = df_filtered[
        df_filtered['message'].str.contains(pattern, case=False, na=False)
    ]

    return matches[['message_id', 'date', 'user', 'message']].copy()


# ---------------------------------------------------------
# CALENDAR EVENT SYNCHRONIZATION
# ---------------------------------------------------------

def _escape_ics_text(value):
    """Escape text values per RFC 5545 (backslashes, semicolons, commas, newlines)."""
    text = str(value or "")
    text = text.replace("\\", "\\\\")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", "\\n")
    text = text.replace(";", "\\;")
    text = text.replace(",", "\\,")
    return text


def validate_ics_content(ics_text):
    """Validate basic RFC 5545 structural and CRLF requirements for generated .ics text."""
    if not isinstance(ics_text, str) or not ics_text.strip():
        return False
    if "\r\n" not in ics_text:
        return False
    required_markers = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "BEGIN:VEVENT",
        "UID:",
        "DTSTAMP:",
        "DTSTART",
        "DTEND",
        "SUMMARY:",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    if not all(marker in ics_text for marker in required_markers):
        return False

    # Ensure every non-empty line conforms to RFC 5545 property format (KEY[;PARAMS]:VALUE)
    for line in ics_text.split("\r\n"):
        if not line:
            continue
        if ":" not in line:
            return False
    return True


def _extract_explicit_time(deadline_text):
    """
    Extract explicit clock time (hour, minute) ONLY when unambiguous.
    Returns (hour, minute) or None.
    """
    if not deadline_text:
        return None
    text_lower = str(deadline_text).lower()

    # 12-hour format with explicit AM/PM: "4:30 pm", "9 am"
    m12 = re.search(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b", text_lower)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or 0)
        ampm = m12.group(3)
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        return hour, minute

    # 24-hour HH:MM format (excluding bare date separators): "16:30", "09:00"
    m24 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text_lower)
    if m24:
        return int(m24.group(1)), int(m24.group(2))

    # Hinglish "baje" ONLY when paired with morning/evening/night qualifier
    mbaje = re.search(r"\b(\d{1,2})\s*(?:baje|bje)\b", text_lower)
    if mbaje:
        h = int(mbaje.group(1))
        if 1 <= h <= 12:
            if any(q in text_lower for q in ["shaam", "evening", "raat", "night", "dopahar", "afternoon"]):
                if h < 12:
                    h += 12
                return h, 0
            if any(q in text_lower for q in ["subah", "morning"]):
                if h == 12:
                    h = 0
                return h, 0

    return None


def _classify_calendar_event_kind(title, evidence="", item_type=None):
    """Distinguish a scheduled meeting from a deadline reminder."""
    if item_type and str(item_type).strip().lower() == "meeting":
        return "scheduled_meeting"
    combined = f"{title or ''} {evidence or ''}".lower()
    meeting_cues = [
        "meeting", "call", "sync", "standup", "demo", "class",
        "lecture", "session", "interview", "zoom", "meet"
    ]
    if any(re.search(rf"\b{cue}\b", combined) for cue in meeting_cues):
        return "scheduled_meeting"
    return "deadline_reminder"


def create_calendar_entry(
    title,
    deadline_str=None,
    base_date=None,
    evidence="",
    user="",
    item_type=None,
    timezone_name=None,
):
    """
    Generate Google Calendar link and RFC 5545 .ics string ONLY when the
    deadline date can be resolved unambiguously.

    - Date-only deadlines produce an all-day event (no fabricated 1-hour timed slot).
    - Explicit date + time produce a timed event with optional timezone.
    - Ambiguous or missing dates return can_export=False and needs_confirmation=True.
    """
    import hashlib
    import urllib.parse
    from datetime import datetime, time as dt_time, timedelta, timezone
    from ai.commitment_utils import normalize_deadline_expression

    title_clean = str(title or "WhatsApp Action Item").strip()
    evidence_clean = str(evidence or "").strip()
    user_clean = str(user or "Unassigned").strip()
    event_kind = _classify_calendar_event_kind(title_clean, evidence_clean, item_type=item_type)

    dl_info = normalize_deadline_expression(deadline_str, base_date=base_date)
    deadline_text = dl_info["deadline_text"]
    norm_date_str = dl_info["normalized_deadline"]
    dl_status = dl_info["deadline_status"]

    if not norm_date_str:
        conf_msg = (
            f"Deadline '{deadline_text}' is ambiguous — please confirm an exact date before exporting."
            if deadline_text
            else "No deadline date specified — confirm a date before exporting."
        )
        return {
            "can_export": False,
            "needs_confirmation": True,
            "resolution_status": dl_status,
            "deadline_text": deadline_text,
            "normalized_deadline": None,
            "is_all_day": False,
            "event_kind": event_kind,
            "timezone": timezone_name,
            "gcal_url": None,
            "ics_content": None,
            "ics_valid": False,
            "confirmation_message": conf_msg,
        }

    resolved_date = datetime.strptime(norm_date_str, "%Y-%m-%d").date()
    explicit_time = _extract_explicit_time(deadline_text)

    kind_label = "Scheduled Meeting" if event_kind == "scheduled_meeting" else "Deadline Reminder"
    summary_text = f"[{kind_label}] {title_clean}"
    details_text = (
        f"Type: {kind_label}\n"
        f"Owner: {user_clean}\n"
        f"Original Deadline Wording: {deadline_text}\n"
        f"Evidence: \"{evidence_clean}\"\n"
        "Source: ChatMind"
    )

    tz_clean = str(timezone_name).strip() if timezone_name else None

    if explicit_time is None:
        # All-day event (RFC 5545 VALUE=DATE; end date is exclusive next day)
        is_all_day = True
        start_val = resolved_date.strftime("%Y%m%d")
        end_val = (resolved_date + timedelta(days=1)).strftime("%Y%m%d")
        gcal_dates = f"{start_val}/{end_val}"
        dtstart_line = f"DTSTART;VALUE=DATE:{start_val}"
        dtend_line = f"DTEND;VALUE=DATE:{end_val}"
    else:
        is_all_day = False
        hour, minute = explicit_time
        start_dt = datetime.combine(resolved_date, dt_time(hour, minute))
        duration = timedelta(hours=1) if event_kind == "scheduled_meeting" else timedelta(minutes=30)
        end_dt = start_dt + duration
        start_fmt = start_dt.strftime("%Y%m%dT%H%M00")
        end_fmt = end_dt.strftime("%Y%m%dT%H%M00")

        if tz_clean and tz_clean.upper() in {"UTC", "Z", "ETC/UTC"}:
            gcal_dates = f"{start_fmt}Z/{end_fmt}Z"
            dtstart_line = f"DTSTART:{start_fmt}Z"
            dtend_line = f"DTEND:{end_fmt}Z"
        elif tz_clean:
            gcal_dates = f"{start_fmt}/{end_fmt}"
            dtstart_line = f"DTSTART;TZID={tz_clean}:{start_fmt}"
            dtend_line = f"DTEND;TZID={tz_clean}:{end_fmt}"
        else:
            gcal_dates = f"{start_fmt}/{end_fmt}"
            dtstart_line = f"DTSTART:{start_fmt}"
            dtend_line = f"DTEND:{end_fmt}"

    gcal_params = {
        "action": "TEMPLATE",
        "text": summary_text,
        "dates": gcal_dates,
        "details": details_text,
    }
    if not is_all_day and tz_clean:
        gcal_params["ctz"] = tz_clean

    gcal_url = "https://calendar.google.com/calendar/render?" + urllib.parse.urlencode(gcal_params)

    uid_hash = hashlib.sha256(f"{title_clean}|{norm_date_str}|{user_clean}".encode("utf-8")).hexdigest()[:16]
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    category = "MEETING" if event_kind == "scheduled_meeting" else "DEADLINE"

    ics_lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//ChatMind//WhatsApp Action//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:chatmind-{uid_hash}@chatmind.local",
        f"DTSTAMP:{dtstamp}",
        dtstart_line,
        dtend_line,
        f"SUMMARY:{_escape_ics_text(summary_text)}",
        f"DESCRIPTION:{_escape_ics_text(details_text)}",
        f"CATEGORIES:{category}",
        "STATUS:CONFIRMED",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    ics_content = "\r\n".join(ics_lines) + "\r\n"
    ics_valid = validate_ics_content(ics_content)

    return {
        "can_export": True,
        "needs_confirmation": False,
        "resolution_status": "resolved",
        "deadline_text": deadline_text,
        "normalized_deadline": norm_date_str,
        "is_all_day": is_all_day,
        "event_kind": event_kind,
        "timezone": tz_clean,
        "gcal_url": gcal_url,
        "ics_content": ics_content,
        "ics_valid": ics_valid,
        "confirmation_message": None,
    }


# ---------------------------------------------------------
# UNANSWERED QUESTIONS & COMMITMENT TRACKING
# ---------------------------------------------------------

_Q_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "what",
    "when", "where", "who", "whom", "whose", "which", "were", "was", "are",
    "is", "am", "can", "could", "would", "should", "will", "did", "does",
    "do", "anyone", "someone", "please", "pls", "plz", "bhai", "yaar",
    "kya", "kab", "kaha", "kahan", "kidhar", "kaise", "kyu", "kyun",
    "kisne", "kaun", "konsa", "kaunsa", "kitna", "kitne", "hai", "hain",
    "ho", "ko", "ka", "ki", "ke", "me", "mein", "pe", "se", "par", "na",
}


def _question_topic_tokens(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", str(text or "").lower())
    return {t for t in tokens if len(t) >= 3 and t not in _Q_STOPWORDS}


def _evaluate_candidate_reply(q_msg, q_tokens, next_msg, is_open_wh, is_share_req):
    """
    Score a candidate reply message from another participant against a question.
    Returns (score, outcome_hint, reason).
    """
    clean_next = re.sub(r"https?://\S+|www\.\S+", "", str(next_msg or "")).strip()
    next_lower = clean_next.lower()
    has_url = bool(re.search(r"https?://|www\.", str(next_msg or ""), re.I))
    is_media = str(next_msg or "").strip() == "<Media omitted>"

    # 1. Explicit deferral / uncertainty expressions (when no substantive answer follows)
    deferral_pat = re.compile(
        r"\b(wait|hold\s+on|let\s+me\s+check|check\s+karke\s+batata|"
        r"dekh\s+ke\s+batata|dekh\s+ke\s+btata|baad\s+me\s+batata|pata\s+nahi|pta\s+nahi|"
        r"not\s+sure|idk|don'?t\s+know|shyad|shayad)\b",
        re.I,
    )
    if deferral_pat.search(next_lower) or re.fullmatch(r"i(?:'ll|\s+will)\s+check[.!]*", next_lower):
        return 0.6, "Uncertain", "Participant acknowledged or deferred checking; no confirmed answer yet."

    # 2. Pure follow-up question without substantive answer
    if "?" in clean_next and len(_question_topic_tokens(clean_next) & q_tokens) == 0:
        return 0.0, "Unanswered", "Follow-up message was another question without answering."

    # 3. Media or external URL response
    if is_media or has_url:
        if is_share_req:
            return 1.3, "Answered", "Media or link shared directly in response to a file/resource request."
        if len(clean_next.split()) <= 2:
            return 0.55, "Uncertain", "Media or link posted shortly after question; unclear if it directly answers."

    # 4. Topic / lexical overlap between question and reply (exact or 4+ char prefix stem)
    r_tokens = _question_topic_tokens(clean_next)
    exact_overlap = q_tokens & r_tokens
    stem_overlap = set()
    for qt in q_tokens:
        for rt in r_tokens:
            if len(qt) >= 4 and len(rt) >= 4 and (qt.startswith(rt[:4]) or rt.startswith(qt[:4])):
                stem_overlap.add(qt)
    all_overlap = exact_overlap | stem_overlap

    score = 0.0
    reasons = []

    if all_overlap:
        score += 0.7 * len(all_overlap)
        reasons.append(f"Matched topic terms ({', '.join(sorted(all_overlap)[:3])})")

    # 5. Expected entity alignment (time/date answers to when/time questions)
    q_lower = str(q_msg or "").lower()
    asks_when = bool(re.search(r"\b(when|what\s+time|kab|kitne\s+baje|deadline|date|schedule)\b", q_lower))
    has_time_entity = bool(re.search(
        r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|baje|bje)|today|tomorrow|tonight|kal|aaj|parso|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{4}-\d{2}-\d{2})\b",
        next_lower,
    ))
    if asks_when and has_time_entity:
        score += 1.0
        reasons.append("Provided time/date details for schedule question")

    # 6. Action/share confirmation words for requests ("sent", "bhej diya", "done", "attached")
    share_confirm_pat = re.compile(
        r"\b(sent|bhej\s+diya|bhej\s+rha|bhej\s+raha|shared|attached|uploaded|kar\s+diya|"
        r"i(?:'ll|\s+will)\s+(?:send|check|fix|upload|submit|do))\b",
        re.I,
    )
    if share_confirm_pat.search(next_lower) and (all_overlap or is_share_req):
        score += 0.9
        reasons.append("Explicit confirmation or commitment addressing the request")

    # 7. Affirmative / negative direct replies for Yes/No questions vs open Wh-questions
    yes_no_pat = re.compile(
        r"\b(yes|yeah|yep|yup|no|nope|haan|ha|haa|nahi|nahin|done|kar\s+diya|ho\s+gaya|already)\b",
        re.I,
    )
    generic_ack_pat = re.compile(r"^(ok|okay|okk|k|kk|hmm|hm|acha|accha|theek|thik|noted|seen|thanks|thank you)[.!]*$", re.I)

    if generic_ack_pat.fullmatch(next_lower):
        if not is_open_wh and not is_share_req:
            return 0.65, "Uncertain", f"Generic acknowledgment ('{clean_next}') without explicit details."
        return 0.65, "Uncertain", f"Generic acknowledgment ('{clean_next}') did not answer the open question."

    if yes_no_pat.search(next_lower):
        if not is_open_wh:
            score += 1.0
            reasons.append("Direct yes/no confirmation to closed question")
        elif len(clean_next.split()) <= 3:
            score += 0.5
            reasons.append("Brief yes/no reply to an open question; may be incomplete")

    if score >= 1.0:
        return score, "Answered", "; ".join(reasons) + "."
    if score >= 0.45:
        return score, "Uncertain", ("; ".join(reasons) if reasons else "Partial contextual overlap without conclusive answer") + "."

    return 0.0, "Unanswered", "Subsequent message(s) had low topical relevance to the question."


def detect_unanswered_questions(df, selected_user="Overall"):
    """
    Detect questions and requests in the chat and evaluate whether
    subsequent messages from other participants clearly answered them,
    left them unanswered, or gave an uncertain/partial reply.

    Returns DataFrame with columns:
    - message_id, asker, question, asked_at
    - status ('Answered' | 'Unanswered' | 'Uncertain')
    - is_answered (bool, True only when status == 'Answered')
    - answered_by, answered_at, reply_gap_mins, response_msg
    - response_message_id, status_reason
    """
    cols = [
        'message_id', 'asker', 'question', 'asked_at',
        'status', 'is_answered', 'answered_by', 'answered_at',
        'reply_gap_mins', 'response_msg', 'response_message_id', 'status_reason'
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    q_pattern = re.compile(
        r'(\?|\b(who|what|where|when|why|how|which|can\s+you|could\s+you|is\s+anyone|does\s+anyone|did\s+anyone|'
        r'any\s+update|pls\s+send|please\s+send|kab|kaha|kahan|kidhar|kaise|kyu|kyun|kisne|kaun|kya|konsa|kaunsa|'
        r'kitna|kitne|bhej\s+de|bhejo|kisi\s+ke\s+paas|koi\s+batayega|update\s+karo)\b)',
        re.I
    )

    open_wh_pattern = re.compile(
        r'\b(who|what|where|when|why|how|which|kab|kaha|kahan|kidhar|kaise|kyu|kyun|kisne|kaun|kya|konsa|kaunsa|kitna|kitne)\b',
        re.I,
    )
    share_req_pattern = re.compile(
        r'\b(send|share|upload|forward|bhej|bhejo|link|pdf|file|notes|photo|screenshot|doc)\b',
        re.I,
    )

    url_pattern = re.compile(r'https?://\S+|www\.\S+', re.I)

    working_df = df.copy()
    if 'message_id' not in working_df.columns:
        working_df['message_id'] = range(1, len(working_df) + 1)

    working_df['date_dt'] = pd.to_datetime(working_df['date'], errors='coerce')

    results = []
    n = len(working_df)

    for i in range(n):
        row = working_df.iloc[i]
        msg = str(row.get('message', '')).strip()
        user = str(row.get('user', '')).strip()

        if user == 'group_notification' or msg == '<Media omitted>' or len(msg) < 4:
            continue

        clean_text = url_pattern.sub('', msg).strip()
        if not clean_text or not q_pattern.search(clean_text):
            continue

        is_open_wh = bool(open_wh_pattern.search(clean_text))
        is_share_req = bool(share_req_pattern.search(clean_text))
        q_tokens = _question_topic_tokens(clean_text)

        curr_time = row['date_dt']
        best_candidate = None  # (score, outcome, reason, next_row, time_diff)

        # Look ahead up to 25 messages or 48 hours to allow delayed replies past unrelated chatter
        for j in range(i + 1, min(i + 25, n)):
            next_row = working_df.iloc[j]
            next_user = str(next_row.get('user', '')).strip()
            next_msg = str(next_row.get('message', '')).strip()
            next_time = next_row['date_dt']

            time_diff = 0.0
            if pd.notna(curr_time) and pd.notna(next_time):
                try:
                    time_diff = (next_time - curr_time).total_seconds() / 60.0
                except Exception:
                    time_diff = 0.0

            if time_diff > 48 * 60:
                break

            if next_user == user or next_user == 'group_notification' or not next_msg:
                continue

            score, outcome, reason = _evaluate_candidate_reply(
                clean_text, q_tokens, next_msg, is_open_wh, is_share_req
            )

            # For generic acknowledgements/deferrals without topic overlap,
            # prefer the closest reply rather than attributing a reply meant for a later question.
            if outcome == "Uncertain":
                score = max(0.01, score - 0.02 * (j - i - 1))

            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, outcome, reason, next_row, time_diff)

            # Stop early only on a clear, high-confidence answer
            if outcome == "Answered" and score >= 1.3:
                break

        if best_candidate is not None and best_candidate[1] in {"Answered", "Uncertain"}:
            _, status, reason, cand_row, cand_gap = best_candidate
            is_answered = status == "Answered"
            answered_by = str(cand_row.get('user', '')).strip()
            answered_time = cand_row.get('date')
            reply_gap_minutes = round(cand_gap, 1)
            response_msg = str(cand_row.get('message', '')).strip()
            response_msg_id = int(cand_row['message_id'])
        else:
            status = "Unanswered"
            is_answered = False
            answered_by = None
            answered_time = None
            reply_gap_minutes = None
            response_msg = None
            response_msg_id = None
            reason = (
                best_candidate[2]
                if best_candidate is not None
                else "No subsequent reply from other participants within the lookahead window."
            )

        results.append({
            'message_id': int(row['message_id']),
            'asker': user,
            'question': msg,
            'asked_at': row['date'],
            'status': status,
            'is_answered': is_answered,
            'answered_by': answered_by,
            'answered_at': answered_time,
            'reply_gap_mins': reply_gap_minutes,
            'response_msg': response_msg,
            'response_message_id': response_msg_id,
            'status_reason': reason,
        })

    res_df = pd.DataFrame(results)
    if res_df.empty:
        return pd.DataFrame(columns=cols)

    if selected_user != "Overall":
        res_df = res_df[res_df['asker'] == selected_user].reset_index(drop=True)

    return res_df


# ---------------------------------------------------------
# EXECUTIVE HANDOVER & WHATSAPP DIGEST
# ---------------------------------------------------------

def generate_chat_digest(df, actionable_df=None, unanswered_df=None, action_status_dict=None):
    """
    Generate a formatted WhatsApp-ready markdown digest containing
    conversation statistics, deliverables status, and open questions.
    """
    if df is None or df.empty:
        return "No chat data available."

    if action_status_dict is None:
        action_status_dict = {}

    start_date = pd.to_datetime(df['date']).min().strftime('%d %b %Y')
    end_date = pd.to_datetime(df['date']).max().strftime('%d %b %Y')
    total_msgs = len(df)
    users = [u for u in df['user'].unique() if u != 'group_notification']
    top_user = df[df['user'] != 'group_notification']['user'].value_counts().index[0] if users else "N/A"

    lines = []
    lines.append("📋 *CHATMINDS EXECUTIVE SUMMARY & ACTION PLAN*")
    lines.append(f"📅 *Period:* {start_date} – {end_date}")
    lines.append(f"👥 *Participants ({len(users)}):* {', '.join(users[:4])}{'...' if len(users) > 4 else ''}")
    lines.append(f"💬 *Total Messages:* {total_msgs} (Most active: {top_user})")
    lines.append("")

    # Action Items
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("🎯 *ACTION ITEMS & DELIVERABLES*")
    if actionable_df is not None and not actionable_df.empty:
        done_count = 0
        for _, row in actionable_df.iterrows():
            m_id = int(row.get('message_id', 0))
            row_status = str(row.get('status') or '').strip().lower()
            is_done = bool(action_status_dict.get(m_id, False)) or row_status == 'completed'
            if is_done:
                done_count += 1
            if is_done:
                status_icon = "✅ [DONE]"
            elif row_status == 'overdue':
                status_icon = "🔴 [OVERDUE]"
            elif row_status == 'uncertain':
                status_icon = "❔ [UNCERTAIN]"
            else:
                status_icon = "⏳ [PENDING]"

            task_name = row.get('task') or row.get('message')
            dl_text = row.get('deadline_text') or row.get('deadline')
            norm_dl = row.get('normalized_deadline')
            if dl_text and norm_dl and str(norm_dl) not in str(dl_text):
                deadline = f"{dl_text} ({norm_dl})"
            elif dl_text:
                deadline = f"{dl_text} (unresolved)" if row.get('deadline_status') == 'unresolved' else str(dl_text)
            else:
                deadline = 'Not specified'

            assigned_to = row.get('assigned_to')
            requested_by = row.get('requested_by')
            owner = assigned_to if assigned_to and str(assigned_to).lower() not in {'none', 'nan', ''} else 'unassigned'
            req_part = f"Requested by: {requested_by} | " if requested_by and str(requested_by).lower() not in {'none', 'nan', ''} else ""
            prio = str(row.get('priority', 'medium')).upper()
            lines.append(f"{status_icon} *{task_name}*")
            lines.append(f"   • {req_part}Assigned to: {owner} | Priority: {prio} | Due: {deadline}")
        lines.append(f"\n📊 *Completion Rate:* {done_count}/{len(actionable_df)} items completed")
    else:
        lines.append("• No explicit action items recorded.")
    lines.append("")

    # Unanswered & Uncertain Questions
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("❓ *OPEN & UNRESOLVED QUESTIONS*")
    if unanswered_df is not None and not unanswered_df.empty:
        pending_qs = unanswered_df[~unanswered_df['is_answered'].astype(bool)]
        if not pending_qs.empty:
            for _, q in pending_qs.iterrows():
                q_date = q['asked_at'].strftime('%d %b, %H:%M') if hasattr(q['asked_at'], 'strftime') else str(q['asked_at'])
                q_status = str(q.get('status') or 'Unanswered')
                tag = "[UNCERTAIN]" if q_status == "Uncertain" else "[UNANSWERED]"
                lines.append(f"• {tag} *{q['asker']}* ({q_date}):")
                lines.append(f"   \"{q['question']}\"")
                if q_status == "Uncertain" and q.get("response_msg"):
                    lines.append(f"   _Candidate reply (#{q.get('response_message_id', '?')}): {q['response_msg']}_")
        else:
            lines.append("• All identified questions have received clear responses! 🎉")
    else:
        lines.append("• No open questions detected.")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("_Generated automatically with ChatMind WhatsApp Intelligence_")

    return "\n".join(lines)
