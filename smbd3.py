import streamlit as st
import feedparser
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Social Media Trend Analyzer",
    page_icon="📊",
    layout="wide"
)


# -------------------------------------------------
# SIDEBAR – CONTROL PANEL
# -------------------------------------------------
st.sidebar.title("⚙️ Analysis Controls")

max_words = st.sidebar.slider(
    "Max Keywords in Analysis",
    min_value=500,
    max_value=5000,
    step=500,
    value=1500
)

bg_color = st.sidebar.selectbox(
    "Word Cloud Background",
    ["white", "black", "lightgrey"]
)

show_table = st.sidebar.checkbox("Show TF-IDF Table", True)


# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <h1 style='text-align:center;'>📊 Social Media Trend Analyzer</h1>
    <p style='text-align:center;color:gray;'>
    TF-IDF based topic mining using free public RSS feeds
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# -------------------------------------------------
# FUNCTIONS
# -------------------------------------------------
def fetch_titles(url):
    feed = feedparser.parse(url)
    titles = [entry.title for entry in feed.entries]
    return pd.DataFrame(titles, columns=["title"])


def run_analysis(df):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_words)
    tfidf_matrix = vectorizer.fit_transform(df["title"])

    scores = tfidf_matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()

    tfidf_df = pd.DataFrame({
        "Word": words,
        "Score": scores
    }).sort_values(by="Score", ascending=False)

    return tfidf_df


def show_wordcloud(tfidf_df):
    wc = WordCloud(
        width=1000,
        height=450,
        background_color=bg_color
    ).generate_from_frequencies(
        dict(zip(tfidf_df["Word"], tfidf_df["Score"]))
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)


# -------------------------------------------------
# TABS
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🐦 Twitter", "📘 Facebook", "👽 Reddit"])


# -------------------------------------------------
# TAB TEMPLATE
# -------------------------------------------------
def tab_layout(title, info, url):
    st.subheader(title)
    st.info(info)

    if st.button("🚀 Run Analysis"):
        with st.spinner("Fetching & analyzing data..."):
            df = fetch_titles(url)

        st.success(f"{len(df)} records fetched")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("📄 Sample Data")
            st.dataframe(df.head(20), use_container_width=True)

        with col2:
            tfidf_df = run_analysis(df)

            if show_table:
                st.subheader("📊 Top Keywords (TF-IDF)")
                st.dataframe(tfidf_df.head(30), use_container_width=True)

            st.subheader("☁️ Word Cloud")
            show_wordcloud(tfidf_df)


# -------------------------------------------------
# TAB CONTENT
# -------------------------------------------------
with tab1:
    tab_layout(
        "🐦 Twitter Trending Topics",
        "Simulated using Google News RSS (Free Source)",
        "https://news.google.com/rss/search?q=trending+on+twitter"
    )

with tab2:
    tab_layout(
        "📘 Facebook Trending Topics",
        "Simulated using Google News RSS (Free Source)",
        "https://news.google.com/rss/search?q=trending+on+facebook"
    )

with tab3:
    tab_layout(
        "👽 Reddit Trending Topics",
        "Real Reddit trending data via public RSS",
        "https://www.reddit.com/r/popular/.rss"
    )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.divider()
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with Streamlit • NLP • TF-IDF • WordCloud</p>",
    unsafe_allow_html=True
)
