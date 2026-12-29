
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import re
from collections import Counter
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from wordcloud import WordCloud

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hotel Intelligence | Review Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_FILE = "hotel_review_model.h5"
TOKENIZER_FILE = "tokenizer.pkl"
MAX_LEN = 100

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 8px 10px;
    border-radius: 8px;
}

.main-title {
    color: #102A43;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 2px;
}

.subtitle {
    color: #627D98;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #102A43;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E3EAF2;
    box-shadow: 0 3px 12px rgba(16,42,67,0.04);
}

.card-label {
    color: #627D98;
    font-size: 13px;
    font-weight: 600;
}

.card-value {
    color: #102A43;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.card-icon {
    font-size: 23px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E3EAF2;
    padding: 18px;
    border-radius: 12px;
}

.stButton button {
    background-color: #087E8B;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: 700;
}

.stButton button:hover {
    background-color: #066873;
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

hr {
    border-color: #DCE5EF;
}

@media (max-width: 768px) {
    .main-title { font-size: 26px; }
    .subtitle { font-size: 13px; }
    .info-card { padding: 16px; }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# REVIEW INSIGHT HELPERS (RULE-BASED; NO EXTERNAL AI API)
# --------------------------------------------------

STOP_WORDS = {
    "the", "is", "was", "are", "were", "a", "an", "and", "or", "but",
    "to", "of", "in", "on", "at", "for", "with", "it", "this", "that",
    "we", "they", "you", "your", "our", "very", "so", "as", "be", "been",
    "have", "has", "had", "not", "from", "hotel", "room", "stay", "there",
    "their", "them", "would", "could", "should", "can", "will", "one", "all",
    "about", "after", "before", "when", "what", "which", "who", "were", "than"
}

COMPLAINT_CATEGORIES = {
    "Cleanliness": ["dirty", "unclean", "dust", "stain", "smell", "odor", "bugs", "cockroach"],
    "Staff and Service": ["rude", "unhelpful", "staff", "service", "ignored", "slow", "unprofessional"],
    "Food and Dining": ["food", "breakfast", "dinner", "restaurant", "meal", "tasteless", "cold"],
    "Room and Facilities": ["broken", "noise", "noisy", "bed", "ac", "wifi", "shower", "maintenance"],
    "Price and Billing": ["expensive", "overpriced", "price", "refund", "charged", "billing", "payment"]
}

POSITIVE_TERMS = {"excellent", "great", "good", "amazing", "clean", "friendly", "comfortable", "helpful", "delicious", "perfect", "love", "wonderful", "best"}
NEGATIVE_TERMS = {"bad", "poor", "dirty", "rude", "worst", "terrible", "awful", "slow", "broken", "noisy", "disappointing", "unhelpful", "expensive"}


def get_top_keywords(review_series, limit=10):
    text = " ".join(review_series.dropna().astype(str)).lower()
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text)
    words = [word for word in words if word not in STOP_WORDS]
    return Counter(words).most_common(limit)


def create_review_summary(dataframe):
    if dataframe.empty:
        return "There are no reviews available for the current selection."
    total = len(dataframe)
    sentiments = dataframe["Sentiment"].fillna("Unknown").astype(str).str.strip().str.title().value_counts()
    impacts = dataframe["BusinessImpact"].fillna("Unknown").astype(str).str.strip().str.title().value_counts()
    main_sentiment = sentiments.index[0] if not sentiments.empty else "Unknown"
    main_impact = impacts.index[0] if not impacts.empty else "Unknown"
    return (f"The selected dataset contains {total:,} reviews. "
            f"The most common recorded sentiment is {main_sentiment} "
            f"({int(sentiments.iloc[0]) if not sentiments.empty else 0:,} reviews), "
            f"and the most common business-impact category is {main_impact} "
            f"({int(impacts.iloc[0]) if not impacts.empty else 0:,} reviews).")


def find_complaints(review_series):
    rows = []
    for category, terms in COMPLAINT_CATEGORIES.items():
        matched = review_series.fillna("").astype(str).apply(
            lambda value: any(term in value.lower() for term in terms)
        )
        count = int(matched.sum())
        if count:
            rows.append({"Complaint Area": category, "Matching Reviews": count})
    return pd.DataFrame(rows).sort_values("Matching Reviews", ascending=False) if rows else pd.DataFrame(columns=["Complaint Area", "Matching Reviews"])


def build_business_suggestions(dataframe, complaints):
    suggestions = []
    if not dataframe.empty:
        sentiment = dataframe["Sentiment"].fillna("").astype(str).str.lower()
        negative_count = int(sentiment.str.contains("negative", regex=False).sum())
        negative_pct = negative_count / len(dataframe) * 100
        if negative_pct >= 30:
            suggestions.append("Review negative feedback as a priority and create an action plan for the most frequently mentioned service issues.")
        elif negative_pct > 0:
            suggestions.append("Monitor negative feedback regularly and follow up on recurring customer concerns.")
        if "positive" in set(sentiment):
            suggestions.append("Identify what customers praise in positive reviews and make those service practices consistent.")
    if not complaints.empty:
        top_area = complaints.iloc[0]["Complaint Area"]
        suggestions.append(f"Prioritise improvements in {top_area}, the most frequently detected complaint area in this selection.")
    if not suggestions:
        suggestions.append("Collect more customer feedback and review the results periodically to identify reliable improvement opportunities.")
    return suggestions


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_prediction_model():

    if not os.path.exists(MODEL_FILE):
        return None, None

    if not os.path.exists(TOKENIZER_FILE):
        return None, None

    model = load_model(MODEL_FILE)

    with open(TOKENIZER_FILE, "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


try:
    model, tokenizer = load_prediction_model()
    model_error = None

except Exception as error:
    model, tokenizer = None, None
    model_error = str(error)


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

@st.cache_data
def load_default_dataset():

    for filename in ["hotel_reviews_1000.csv", "hotel_reviews.csv"]:

        if os.path.exists(filename):
            return pd.read_csv(filename)

    return None


# --------------------------------------------------
# DATASET-TRAINED SENTIMENT CLASSIFIER
# --------------------------------------------------

@st.cache_resource
def train_sentiment_classifier(review_values, sentiment_values):
    """Train a separate text classifier from the dataset's existing sentiment labels."""
    allowed_labels = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}
    training_reviews = []
    training_labels = []

    for review_text, raw_label in zip(review_values, sentiment_values):
        label = allowed_labels.get(str(raw_label).strip().lower())
        review_text = str(review_text).strip()
        if label and review_text:
            training_reviews.append(review_text)
            training_labels.append(label)

    if len(training_reviews) < 6 or len(set(training_labels)) < 2:
        return None, "At least 6 labelled reviews and 2 different sentiment classes are required."

    classifier = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])
    try:
        classifier.fit(training_reviews, training_labels)
    except ValueError as error:
        return None, f"Could not train the sentiment classifier from these reviews: {error}"
    return classifier, None


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🏨 HotelIQ")

    st.caption("INTELLIGENT REVIEW ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Review Analytics",
            "Predict Business Impact",
            "Predict Sentiment",
            "Model Performance Evaluation",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    if model is not None:
        st.success("AI Model Connected")
    else:
        st.error("AI Model Unavailable")

    st.markdown("---")

    st.caption("Hotel Review Analysis")
    st.caption("Powered by Deep Learning")


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

default_df = load_default_dataset()

if "analytics_dataset" not in st.session_state:
    st.session_state.analytics_dataset = None

if st.session_state.analytics_dataset is not None:
    df = st.session_state.analytics_dataset

else:
    df = default_df


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Hotel Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Understand customer feedback. '
    'Discover business insights. Make smarter decisions.</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("## 📊 Business Overview")

    if df is not None and {
        "Review", "Sentiment", "BusinessImpact"
    }.issubset(df.columns):

        total_reviews = len(df)
        total_sentiments = df["Sentiment"].value_counts()

        positive_count = int(
            total_sentiments.get("Positive", 0)
        )

        positive_percentage = (
            positive_count / total_reviews * 100
            if total_reviews > 0 else 0
        )

        high_impact = int(
            (df["BusinessImpact"].astype(str).str.lower() == "high").sum()
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Reviews",
                f"{total_reviews:,}",
                help="Total reviews in the selected dataset."
            )

        with col2:
            st.metric(
                "Positive Reviews",
                f"{positive_percentage:.1f}%"
            )

        with col3:
            st.metric(
                "High Impact Reviews",
                f"{high_impact:,}"
            )

        with col4:
            st.metric(
                "Model Architecture",
                "LSTM"
            )

    else:

        st.warning(
            "A valid dataset is not available. "
            "Upload a CSV containing Review, Sentiment "
            "and BusinessImpact columns in Review Analytics."
        )

    st.markdown("## ✨ Platform Highlights")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <div class="card-icon">📈</div>
            <h3 style="color:#102A43;">Review Analytics</h3>
            <p style="color:#627D98;">
            Explore customer sentiment, business impact,
            frequently used words and review data.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <div class="card-icon">🤖</div>
            <h3 style="color:#102A43;">AI Predictions</h3>
            <p style="color:#627D98;">
            Use a trained LSTM deep learning model
            to predict the business impact of reviews.
            </p>
        </div>
        """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:

        st.markdown("""
        <div class="info-card">
            <div class="card-icon">☁️</div>
            <h3 style="color:#102A43;">Word Cloud</h3>
            <p style="color:#627D98;">
            Discover frequently mentioned words
            from hotel customer reviews.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col4:

        st.markdown("""
        <div class="info-card">
            <div class="card-icon">📋</div>
            <h3 style="color:#102A43;">Prediction History</h3>
            <p style="color:#627D98;">
            Review previously generated predictions
            during your current session.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## 🧠 Deep Learning Architecture")

    st.markdown("""
    <div class="info-card">
        <p style="color:#087E8B;font-weight:700;">
        TEXT PROCESSING PIPELINE
        </p>
        <h4 style="color:#102A43;">
        Customer Review → Tokenization → Padding →
        Embedding → LSTM → Dense → Prediction
        </h4>
        <p style="color:#627D98;">
        The trained LSTM model classifies customer reviews
        into Low, Medium and High business impact categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if model is not None:
        st.success("Your trained model and tokenizer are ready.")

    elif model_error:
        st.error(f"Model loading error: {model_error}")

    else:
        st.warning("Model or tokenizer file is missing.")

    if os.path.exists("training_results.png"):

        st.markdown("## 📉 Model Training Performance")

        st.image(
            "training_results.png",
            caption="Training and validation accuracy and loss",
            width="stretch"
        )


# ==================================================
# PAGE 2: REVIEW ANALYTICS
# ==================================================

elif page == "Review Analytics":

    st.markdown("## 📊 Customer Review Analytics")

    st.write(
        "Explore customer feedback and understand "
        "the distribution of hotel reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload your hotel review CSV dataset",
        type=["csv"],
        key="analytics_csv"
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            st.session_state.analytics_dataset = uploaded_df
            df = uploaded_df

        except Exception as error:
            st.error(f"Could not read CSV: {error}")
            df = None

    if df is None:

        st.info("No dataset available. Upload a CSV file to continue.")

    elif not {
        "Review", "Sentiment", "BusinessImpact"
    }.issubset(df.columns):

        st.error(
            "Your CSV must contain these columns: "
            "Review, Sentiment and BusinessImpact."
        )

    else:

        st.success(f"Successfully loaded {len(df)} reviews.")

        sentiment_filter = st.selectbox(
            "Filter by Sentiment",
            ["All"] + sorted(
                df["Sentiment"].dropna().astype(str).unique().tolist()
            )
        )

        impact_filter = st.selectbox(
            "Filter by Business Impact",
            ["All"] + sorted(
                df["BusinessImpact"].dropna().astype(str).unique().tolist()
            )
        )

        rating_filter = "All"
        if "Rating" in df.columns:
            rating_values = df["Rating"].dropna().unique().tolist()
            try:
                rating_values = sorted(rating_values, key=lambda value: float(value))
            except (TypeError, ValueError):
                rating_values = sorted(rating_values, key=lambda value: str(value).lower())
            rating_options = ["All"] + rating_values
            rating_filter = st.selectbox("Filter by Rating", rating_options)

        filtered_df = df.copy()

        if sentiment_filter != "All":
            filtered_df = filtered_df[
                filtered_df["Sentiment"].astype(str) == sentiment_filter
            ]

        if impact_filter != "All":
            filtered_df = filtered_df[
                filtered_df["BusinessImpact"].astype(str) == impact_filter
            ]

        if rating_filter != "All" and "Rating" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["Rating"] == rating_filter]

        search_query = st.text_input(
            "Search reviews by keyword",
            placeholder="Type a word such as clean, food or staff..."
        )

        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["Review"].fillna("").astype(str).str.contains(
                    search_query.strip(), case=False, regex=False
                )
            ]

        if filtered_df.empty:
            st.warning(
                "No reviews found. Try another keyword or change your filters."
            )
        else:

            col1, col2, col3 = st.columns(3)

            col1.metric("Filtered Reviews", len(filtered_df))

            col2.metric(
                "Sentiment Categories",
                filtered_df["Sentiment"].nunique()
            )

            col3.metric(
                "Impact Categories",
                filtered_df["BusinessImpact"].nunique()
            )

            st.markdown("### Sentiment Distribution")

            col1, col2 = st.columns(2)

            with col1:

                sentiment_counts = filtered_df["Sentiment"].value_counts()

                if not sentiment_counts.empty:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sentiment_counts.plot.pie(
                        autopct="%1.1f%%", ax=ax, startangle=90
                    )
                    ax.set_ylabel("")
                    ax.set_title("Customer Sentiment")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("No sentiment values available for this selection.")

            with col2:

                impact_counts = filtered_df["BusinessImpact"].value_counts()

                if not impact_counts.empty:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    impact_counts.plot.bar(ax=ax, rot=0)
                    ax.set_xlabel("Business Impact")
                    ax.set_ylabel("Number of Reviews")
                    ax.set_title("Business Impact Distribution")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("No business impact values available for this selection.")

            st.markdown("### ☁️ Customer Review Word Cloud")

            review_text = " ".join(
                filtered_df["Review"].dropna().astype(str)
            )

            if review_text.strip():

                try:
                    wordcloud = WordCloud(
                        width=1000,
                        height=450,
                        background_color="white",
                        colormap="viridis"
                    ).generate(review_text)
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.imshow(wordcloud, interpolation="bilinear")
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)
                except ValueError:
                    st.info("There are not enough readable words to create a word cloud.")

            else:

                st.info("No review text available.")

            # --------------------------------------
            # TOP KEYWORDS ANALYSIS
            # --------------------------------------

            st.markdown("### 🔤 Top Keywords in Customer Reviews")

            top_keywords = get_top_keywords(filtered_df["Review"], limit=10)

            if top_keywords:
                keyword_df = pd.DataFrame(
                    top_keywords, columns=["Keyword", "Frequency"]
                )
                st.bar_chart(keyword_df.set_index("Keyword"), horizontal=True)
                st.dataframe(keyword_df, hide_index=True, width="stretch")
            else:
                st.info("No keywords available in the selected reviews.")

            # --------------------------------------
            # SENTIMENT AND BUSINESS IMPACT COMPARISON
            # --------------------------------------
            st.markdown("### ⚖️ Positive vs Negative Review Comparison")
            normalized_sentiment = filtered_df["Sentiment"].fillna("Unknown").astype(str).str.strip().str.title()
            positive_count = int((normalized_sentiment == "Positive").sum())
            negative_count = int((normalized_sentiment == "Negative").sum())
            neutral_count = int((normalized_sentiment == "Neutral").sum())
            comparison_cols = st.columns(3)
            comparison_cols[0].metric("Positive", f"{positive_count:,}")
            comparison_cols[1].metric("Negative", f"{negative_count:,}")
            comparison_cols[2].metric("Neutral", f"{neutral_count:,}")
            sentiment_compare = pd.DataFrame({"Sentiment": ["Positive", "Negative", "Neutral"], "Reviews": [positive_count, negative_count, neutral_count]})
            st.bar_chart(sentiment_compare.set_index("Sentiment"), horizontal=True)

            st.markdown("### 🏷️ Business Impact Breakdown")
            impact_summary = filtered_df["BusinessImpact"].fillna("Unknown").astype(str).str.strip().str.title().value_counts().rename_axis("Business Impact").reset_index(name="Reviews")
            if not impact_summary.empty:
                st.bar_chart(impact_summary.set_index("Business Impact"), horizontal=True)
                st.dataframe(impact_summary, hide_index=True, width="stretch")

            # --------------------------------------
            # AUTOMATIC REVIEW SUMMARY AND INSIGHTS
            # --------------------------------------
            st.markdown("### 🧠 Automatic Customer Feedback Summary")
            st.info(create_review_summary(filtered_df))
            sentiment_total = max(len(filtered_df), 1)
            positive_pct = positive_count / sentiment_total * 100
            negative_pct = negative_count / sentiment_total * 100
            if positive_pct > negative_pct:
                st.success(f"Positive feedback is more common in this selection ({positive_pct:.1f}% positive vs {negative_pct:.1f}% negative).")
            elif negative_pct > positive_pct:
                st.warning(f"Negative feedback is more common in this selection ({negative_pct:.1f}% negative vs {positive_pct:.1f}% positive). Review the complaint areas below.")
            else:
                st.info("Positive and negative feedback are currently balanced or unavailable in this selection.")

            st.markdown("### 🚩 Common Customer Complaints")
            complaint_df = find_complaints(filtered_df["Review"])
            if complaint_df.empty:
                st.success("No matching complaint themes were detected using the built-in keyword rules.")
            else:
                st.dataframe(complaint_df, hide_index=True, width="stretch")
                st.caption("Complaint detection uses a transparent keyword-matching approach; it may miss complaints expressed with different wording.")

            st.markdown("### 💡 Customer Feedback Insights and Business Suggestions")
            suggestions = build_business_suggestions(filtered_df, complaint_df)
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")

            # --------------------------------------
            # DOWNLOAD ANALYTICS REPORT
            # --------------------------------------
            st.markdown("### 📄 Download Analytics Report")
            report_lines = [
                "HOTEL REVIEW ANALYTICS REPORT",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Reviews analysed: {len(filtered_df)}",
                "",
                create_review_summary(filtered_df),
                f"Positive reviews: {positive_count}",
                f"Negative reviews: {negative_count}",
                f"Neutral reviews: {neutral_count}",
                "",
                "COMMON COMPLAINT AREAS"
            ]
            if complaint_df.empty:
                report_lines.append("No matching complaint themes detected.")
            else:
                report_lines.extend([f"{row['Complaint Area']}: {row['Matching Reviews']}" for _, row in complaint_df.iterrows()])
            report_lines.extend(["", "BUSINESS SUGGESTIONS"])
            report_lines.extend([f"- {item}" for item in suggestions])
            st.download_button(
                "⬇️ Download Summary Report (TXT)",
                data="\n".join(report_lines).encode("utf-8"),
                file_name="hotel_review_analytics_report.txt",
                mime="text/plain"
            )

            st.markdown("### 📝 Review Dataset")

            st.dataframe(
                filtered_df,
                width="stretch",
                hide_index=True
            )

            csv_data = filtered_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download Filtered Reviews",
                data=csv_data,
                file_name="hotel_review_analysis.csv",
                mime="text/csv"
            )


# ==================================================
# PAGE 3: BUSINESS IMPACT PREDICTION
# ==================================================

elif page == "Predict Business Impact":

    st.markdown("## 🤖 AI Business Impact Prediction")

    st.write(
        "Enter a hotel customer review and let the trained "
        "LSTM model predict its business impact."
    )

    sample_reviews = {
        "Select a sample review": "",
        "Positive experience": (
            "The hotel room was clean and the staff "
            "provided excellent service."
        ),
        "Average experience": (
            "The hotel was okay. The room was average "
            "and the service could be improved."
        ),
        "Negative experience": (
            "The room was dirty and the staff was "
            "rude. I had a very disappointing stay."
        )
    }

    selected_sample = st.selectbox(
        "Try a sample review",
        list(sample_reviews.keys())
    )

    default_review = sample_reviews[selected_sample]

    review = st.text_area(
        "Enter Hotel Review",
        value=default_review,
        placeholder="Write your hotel customer review here...",
        height=160,
        key="prediction_review"
    )

    if st.button("🔍 Predict Business Impact", type="primary"):

        if not review.strip():

            st.warning("Please enter a hotel review.")

        elif model is None or tokenizer is None:

            st.error(
                "The trained model could not be loaded. "
                "Check your model and tokenizer files."
            )

        else:

            try:

                sequence = tokenizer.texts_to_sequences([review])

                padded_sequence = pad_sequences(
                    sequence,
                    maxlen=MAX_LEN
                )

                prediction = model.predict(
                    padded_sequence,
                    verbose=0
                )

                if prediction.shape[1] != 3:
                    raise ValueError(
                        "Expected the model to return three classes."
                    )

                impact_index = int(np.argmax(prediction))

                impact_labels = [
                    "Low Business Impact",
                    "Medium Business Impact",
                    "High Business Impact"
                ]

                impact = impact_labels[impact_index]

                confidence = (
                    float(prediction[0][impact_index]) * 100
                )

                st.divider()

                st.markdown("## Prediction Result")

                col1, col2 = st.columns(2)

                with col1:

                    # Low impact = red, Medium = amber, High = green.
                    if impact_index == 0:
                        st.error(f"🔴 {impact}")

                    elif impact_index == 1:
                        st.warning(f"🟡 {impact}")

                    else:
                        st.success(f"🟢 {impact}")

                with col2:

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                    if confidence < 50:
                        st.caption(
                            "Low model confidence: treat this prediction as uncertain."
                        )

                st.markdown("### 📊 Class Probabilities")

                probability_data = pd.DataFrame({
                    "Business Impact": [
                        "Low",
                        "Medium",
                        "High"
                    ],
                    "Probability": prediction[0] * 100
                })

                st.bar_chart(
                    probability_data.set_index("Business Impact"),
                    x_label="Business Impact",
                    y_label="Probability (%)"
                )

                if "prediction_history" not in st.session_state:
                    st.session_state.prediction_history = []

                st.session_state.prediction_history.append({
                    "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Review": review,
                    "Predicted Impact": impact,
                    "Confidence": f"{confidence:.2f}%"
                })

                st.success("Prediction completed successfully!")

            except Exception as error:

                st.error(f"Prediction error: {error}")

    if (
        "prediction_history" in st.session_state
        and st.session_state.prediction_history
    ):

        st.divider()

        st.markdown("### 📋 Recent Prediction History")

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        history_csv = history_df.to_csv(index=False).encode("utf-8")

        history_col1, history_col2 = st.columns([1, 1])
        with history_col1:
            st.download_button(
                "⬇️ Download Prediction History",
                data=history_csv,
                file_name="hotel_prediction_history.csv",
                mime="text/csv"
            )
        with history_col2:
            if st.button("🗑️ Clear Prediction History"):
                st.session_state.prediction_history = []
                st.rerun()


# ==================================================
# PAGE 4: SENTIMENT PREDICTION
# ==================================================

elif page == "Predict Sentiment":

    st.markdown("## 💬 Customer Sentiment Prediction")
    st.write(
        "Predict whether a new review expresses Positive, Neutral or Negative "
        "sentiment using a separate text classifier trained from the dataset's "
        "existing Sentiment labels."
    )

    if df is None or not {"Review", "Sentiment"}.issubset(df.columns):
        st.warning(
            "A dataset with both Review and Sentiment columns is required. "
            "Load the CSV in Review Analytics first."
        )
    else:
        sentiment_reviews = tuple(df["Review"].fillna("").astype(str).tolist())
        sentiment_labels = tuple(df["Sentiment"].fillna("").astype(str).tolist())
        with st.spinner("Preparing the sentiment classifier from your dataset..."):
            sentiment_model, sentiment_error = train_sentiment_classifier(
                sentiment_reviews,
                sentiment_labels
            )

        if sentiment_model is None:
            st.error(sentiment_error)
        else:
            st.success(
                f"Sentiment classifier ready using {len(sentiment_reviews):,} "
                "rows from the selected dataset."
            )
            st.caption(
                "This is a separate TF-IDF + Logistic Regression classifier. "
                "It does not change or replace your original LSTM business-impact model."
            )

            sentiment_samples = {
                "Select a sample review": "",
                "Positive experience": "The room was spotless, breakfast was delicious and the staff were friendly.",
                "Neutral experience": "The room was average and the location was convenient.",
                "Negative experience": "The room was dirty, the staff were rude and the service was disappointing."
            }
            selected_sentiment_sample = st.selectbox(
                "Try a sample review",
                list(sentiment_samples.keys()),
                key="sentiment_sample"
            )
            sentiment_review = st.text_area(
                "Enter a customer review",
                value=sentiment_samples[selected_sentiment_sample],
                height=150,
                placeholder="Write or paste a hotel customer review...",
                key="sentiment_prediction_review"
            )

            if st.button("🔎 Predict Sentiment", type="primary"):
                if not sentiment_review.strip():
                    st.warning("Please enter a review.")
                else:
                    try:
                        sentiment_probabilities = sentiment_model.predict_proba(
                            [sentiment_review.strip()]
                        )[0]
                        sentiment_classes = sentiment_model.named_steps[
                            "classifier"
                        ].classes_
                        best_index = int(np.argmax(sentiment_probabilities))
                        predicted_sentiment = str(sentiment_classes[best_index])
                        sentiment_confidence = float(
                            sentiment_probabilities[best_index] * 100
                        )

                        st.divider()
                        result_col, confidence_col = st.columns(2)
                        with result_col:
                            if predicted_sentiment == "Positive":
                                st.success("😊 Positive Sentiment")
                            elif predicted_sentiment == "Negative":
                                st.error("☹️ Negative Sentiment")
                            else:
                                st.info("😐 Neutral Sentiment")
                        with confidence_col:
                            st.metric(
                                "Classifier Confidence",
                                f"{sentiment_confidence:.2f}%"
                            )

                        probability_df = pd.DataFrame({
                            "Sentiment": sentiment_classes,
                            "Probability": sentiment_probabilities * 100
                        })
                        st.markdown("### Sentiment Class Probabilities")
                        st.bar_chart(
                            probability_df.set_index("Sentiment"),
                            y_label="Probability (%)"
                        )

                        if "sentiment_prediction_history" not in st.session_state:
                            st.session_state.sentiment_prediction_history = []
                        st.session_state.sentiment_prediction_history.append({
                            "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Review": sentiment_review.strip(),
                            "Predicted Sentiment": predicted_sentiment,
                            "Confidence": f"{sentiment_confidence:.2f}%"
                        })
                    except Exception as error:
                        st.error(f"Sentiment prediction error: {error}")

            if st.session_state.get("sentiment_prediction_history"):
                st.markdown("### 📋 Sentiment Prediction History")
                sentiment_history_df = pd.DataFrame(
                    st.session_state.sentiment_prediction_history
                )
                st.dataframe(
                    sentiment_history_df,
                    width="stretch",
                    hide_index=True
                )
                history_col1, history_col2 = st.columns(2)
                with history_col1:
                    st.download_button(
                        "⬇️ Download Sentiment History",
                        data=sentiment_history_df.to_csv(index=False).encode("utf-8"),
                        file_name="hotel_sentiment_prediction_history.csv",
                        mime="text/csv"
                    )
                with history_col2:
                    if st.button("🗑️ Clear Sentiment History"):
                        st.session_state.sentiment_prediction_history = []
                        st.rerun()


# ==================================================
# PAGE 4: MODEL PERFORMANCE EVALUATION
# ==================================================

elif page == "Model Performance Evaluation":

    st.markdown("## 📈 Model Performance Evaluation")
    st.write("Compare the trained LSTM model predictions with the BusinessImpact labels in the selected dataset.")
    st.warning("Important: this evaluates the selected dataset as supplied. If it was also used to train the model, these scores are not independent test-set results and may overestimate real-world performance.")

    required_columns = {"Review", "BusinessImpact"}
    if df is None or not required_columns.issubset(df.columns):
        st.info("Load a dataset containing Review and BusinessImpact columns in Review Analytics first.")
    elif model is None or tokenizer is None:
        st.error("The trained model or tokenizer could not be loaded. Check the model files.")
    else:
        eval_df = df.dropna(subset=["Review", "BusinessImpact"]).copy()
        label_map = {"0": 0, "low": 0, "low business impact": 0,
                     "1": 1, "medium": 1, "medium business impact": 1,
                     "2": 2, "high": 2, "high business impact": 2}
        eval_df["true_label"] = eval_df["BusinessImpact"].astype(str).str.strip().str.lower().map(label_map)
        eval_df = eval_df.dropna(subset=["true_label"])
        if eval_df.empty:
            st.error("No recognised BusinessImpact labels found. Expected Low/Medium/High or 0/1/2.")
        else:
            try:
                eval_sequences = tokenizer.texts_to_sequences(eval_df["Review"].astype(str).tolist())
                eval_padded = pad_sequences(eval_sequences, maxlen=MAX_LEN)
                probabilities = model.predict(eval_padded, verbose=0)
                if probabilities.ndim != 2 or probabilities.shape[1] != 3:
                    raise ValueError("The model must output exactly three classes.")
                y_true = eval_df["true_label"].astype(int).to_numpy()
                y_pred = np.argmax(probabilities, axis=1)
                accuracy = accuracy_score(y_true, y_pred)
                metric_cols = st.columns(4)
                metric_cols[0].metric("Evaluated Reviews", f"{len(y_true):,}")
                metric_cols[1].metric("Accuracy", f"{accuracy * 100:.2f}%")
                metric_cols[2].metric(
                    "Weighted Precision",
                    f"{classification_report(y_true, y_pred, labels=[0, 1, 2], output_dict=True, zero_division=0)['weighted avg']['precision'] * 100:.2f}%"
                )
                metric_cols[3].metric(
                    "Weighted F1-score",
                    f"{classification_report(y_true, y_pred, labels=[0, 1, 2], output_dict=True, zero_division=0)['weighted avg']['f1-score'] * 100:.2f}%"
                )

                class_names = [
                    "Low Business Impact",
                    "Medium Business Impact",
                    "High Business Impact"
                ]

                st.markdown("### Confusion Matrix")
                matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
                fig, ax = plt.subplots(figsize=(7, 5))
                image = ax.imshow(matrix, interpolation="nearest")
                ax.set_title("Actual vs Predicted Business Impact")
                ax.set_xlabel("Predicted label")
                ax.set_ylabel("Actual label")
                ax.set_xticks(range(3), class_names, rotation=20, ha="right")
                ax.set_yticks(range(3), class_names)
                fig.colorbar(image, ax=ax, label="Number of reviews")
                threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
                for row_index in range(matrix.shape[0]):
                    for col_index in range(matrix.shape[1]):
                        ax.text(
                            col_index,
                            row_index,
                            str(matrix[row_index, col_index]),
                            ha="center",
                            va="center",
                            color="white" if matrix[row_index, col_index] > threshold else "black"
                        )
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.markdown("### Per-Class Performance")
                report = classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1, 2],
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0
                )
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.round(3), width="stretch")

                evaluation_results = eval_df[["Review", "BusinessImpact"]].copy()
                evaluation_results["Predicted Business Impact"] = [
                    class_names[index] for index in y_pred
                ]
                evaluation_results["Prediction Confidence"] = (
                    np.max(probabilities, axis=1) * 100
                ).round(2)
                st.download_button(
                    "⬇️ Download Model Evaluation Results",
                    data=evaluation_results.to_csv(index=False).encode("utf-8"),
                    file_name="hotel_model_evaluation_results.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Could not evaluate the model: {error}")
