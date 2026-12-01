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

def create_calendar_entry(title, deadline_str=None, base_date=None, evidence="", user=""):
    """
    Generate Google Calendar web link and standard .ics calendar string
    from an extracted task or deadline.
    """
    import urllib.parse
    from datetime import datetime, timedelta

    title_clean = str(title or "WhatsApp Action Item").strip()
    evidence_clean = str(evidence or "").strip()
    user_clean = str(user or "Chat Participant").strip()

    # Determine base datetime
    start_dt = None
    if base_date:
        try:
            start_dt = pd.to_datetime(base_date)
        except Exception:
            pass

    if start_dt is None or pd.isna(start_dt):
        start_dt = datetime.now()

    # Apply relative shifts in deadline
    d_lower = str(deadline_str or "").lower()
    if any(w in d_lower for w in ["kal", "tomorrow"]):
        start_dt = start_dt + timedelta(days=1)
    elif any(w in d_lower for w in ["parso", "day after tomorrow"]):
        start_dt = start_dt + timedelta(days=2)

    end_dt = start_dt + timedelta(hours=1)
    start_fmt = start_dt.strftime("%Y%m%dT%H%M00")
    end_fmt = end_dt.strftime("%Y%m%dT%H%M00")

    details_text = f"Action Item from WhatsApp Chat ({user_clean}).\nEvidence: \"{evidence_clean}\"\nSource: ChatMind"
    gcal_url = (
        "https://calendar.google.com/calendar/render?action=TEMPLATE&"
        f"text={urllib.parse.quote(title_clean)}&"
        f"dates={start_fmt}/{end_fmt}&"
        f"details={urllib.parse.quote(details_text)}"
    )

    ics_content = (
        "BEGIN:VCALENDAR\n"
        "VERSION:2.0\n"
        "PRODID:-//ChatMind//WhatsApp Task//EN\n"
        "BEGIN:VEVENT\n"
        f"SUMMARY:{title_clean}\n"
        f"DESCRIPTION:{details_text}\n"
        f"DTSTART:{start_fmt}\n"
        f"DTEND:{end_fmt}\n"
        "STATUS:CONFIRMED\n"
        "END:VEVENT\n"
        "END:VCALENDAR"
    )

    return {
        "gcal_url": gcal_url,
        "ics_content": ics_content
    }


# ---------------------------------------------------------
# UNANSWERED QUESTIONS & COMMITMENT TRACKING
# ---------------------------------------------------------

def detect_unanswered_questions(df, selected_user="Overall"):
    """
    Detect questions and requests in the chat and evaluate whether
    subsequent messages from other participants responded or if they were left unanswered.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed chat DataFrame.
    selected_user : str, optional
        Filter results by a specific participant, by default "Overall".

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - message_id
        - asker
        - question
        - asked_at
        - status ('Answered' or 'Unanswered')
        - is_answered (bool)
        - answered_by (str or None)
        - answered_at (datetime or None)
        - reply_gap_mins (float or None)
        - response_msg (str or None)
    """
    cols = [
        'message_id', 'asker', 'question', 'asked_at',
        'status', 'is_answered', 'answered_by', 'answered_at',
        'reply_gap_mins', 'response_msg'
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    q_pattern = re.compile(
        r'(\?|\b(who|what|where|when|why|how|can\s+you|could\s+you|is\s+anyone|does\s+anyone|'
        r'any\s+update|pls\s+send|please\s+send|kab|kaha|kidhar|kaise|kyu|kyun|kisne|kaun|kya|'
        r'bhej\s+de|bhejo|kisi\s+ke\s+paas|koi\s+batayega|update\s+karo)\b)',
        re.I
    )

    acknowledgment_pattern = re.compile(
        r'\b(ha|haa|haan|yes|yeah|yep|ok|okay|theek|thik|done|sent|bhej\s+diya|dekh|kal|aaj|'
        r'nahi|nahin|no|nope|wait|hold\s+on|let\s+me|check\s+karo|here|attached)\b',
        re.I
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

        answered = False
        answered_by = None
        answered_time = None
        reply_gap_minutes = None
        response_msg = None

        curr_time = row['date_dt']

        # Look ahead up to 12 messages or 12 hours
        for j in range(i + 1, min(i + 12, n)):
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

            if time_diff > 12 * 60:
                break

            if next_user != user and next_user != 'group_notification':
                clean_next = url_pattern.sub('', next_msg).strip()
                if (
                    acknowledgment_pattern.search(clean_next)
                    or next_msg == '<Media omitted>'
                    or 'http' in next_msg
                    or '?' not in clean_next
                ):
                    answered = True
                    answered_by = next_user
                    answered_time = next_row['date']
                    reply_gap_minutes = round(time_diff, 1)
                    response_msg = next_msg
                    break

        results.append({
            'message_id': int(row['message_id']),
            'asker': user,
            'question': msg,
            'asked_at': row['date'],
            'status': 'Answered' if answered else 'Unanswered',
            'is_answered': answered,
            'answered_by': answered_by,
            'answered_at': answered_time,
            'reply_gap_mins': reply_gap_minutes,
            'response_msg': response_msg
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

    # Unanswered Questions
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("❓ *OPEN & UNANSWERED QUESTIONS*")
    if unanswered_df is not None and not unanswered_df.empty:
        pending_qs = unanswered_df[~unanswered_df['is_answered']]
        if not pending_qs.empty:
            for _, q in pending_qs.iterrows():
                q_date = q['asked_at'].strftime('%d %b, %H:%M') if hasattr(q['asked_at'], 'strftime') else str(q['asked_at'])
                lines.append(f"• *{q['asker']}* ({q_date}):")
                lines.append(f"   \"{q['question']}\"")
        else:
            lines.append("• All identified questions have received responses! 🎉")
    else:
        lines.append("• No open questions detected.")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("_Generated automatically with ChatMind WhatsApp Intelligence_")

    return "\n".join(lines)
