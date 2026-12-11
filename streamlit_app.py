
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from wordcloud import WordCloud

# Page configuration
st.set_page_config(
    page_title="Hotel Review Analysis",
    page_icon="🏨",
    layout="wide"
)

# Project settings
MODEL_FILE = "hotel_review_model.h5"
TOKENIZER_FILE = "tokenizer.pkl"
MAX_LEN = 100

# Load trained model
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


# Load default dataset
def load_default_dataset():
    for filename in ["hotel_reviews_1000.csv", "hotel_reviews.csv"]:
        if os.path.exists(filename):
            return pd.read_csv(filename)
    return None


# Load model and tokenizer
try:
    model, tokenizer = load_prediction_model()
    model_error = None
except Exception as error:
    model, tokenizer = None, None
    model_error = str(error)


# Application title
st.title("🏨 Hotel Review Analysis")
st.subheader("Business Impact Prediction Using Deep Learning")

st.write(
    "Analyze hotel customer reviews, explore review analytics, "
    "and predict their business impact using an LSTM deep learning model."
)

st.divider()

# Navigation tabs
dashboard_tab, analytics_tab, prediction_tab = st.tabs(
    ["🏠 Dashboard", "📊 Review Analytics", "🔍 Predict Business Impact"]
)

# Dashboard
with dashboard_tab:

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Technology", "Deep Learning")
    col2.metric("Model", "LSTM")
    col3.metric("Classes", "3")

    st.markdown("### Project Features")

    st.write("""
    - Train a deep learning model using hotel review data.
    - Analyze customer sentiment and business impact.
    - Predict the business impact of new hotel reviews.
    - Visualize review distributions and frequently used words.
    """)

    st.markdown("### Model Architecture")

    st.write("""
    1. Text Tokenization
    2. Sequence Padding
    3. Embedding Layer
    4. LSTM Layer
    5. Dense Layer with Softmax Activation
    """)

    if model is not None:
        st.success("Trained model and tokenizer loaded successfully!")
    elif model_error:
        st.error(f"Could not load model: {model_error}")
    else:
        st.warning("Model or tokenizer file is missing.")

    if os.path.exists("training_results.png"):
        st.markdown("### Model Training Results")
        st.image("training_results.png", use_container_width=True)


# Review Analytics
with analytics_tab:

    st.header("Hotel Review Analytics")

    uploaded_file = st.file_uploader(
        "Upload a hotel review CSV file (optional)",
        type=["csv"],
        key="analytics_csv"
    )

    try:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        else:
            df = load_default_dataset()

        if df is None:
            st.warning("No dataset found. Upload a CSV file to view analytics.")

        elif not {"Review", "Sentiment", "BusinessImpact"}.issubset(df.columns):
            st.error(
                "Dataset must contain Review, Sentiment, and BusinessImpact columns."
            )

        else:
            st.success(f"Loaded {len(df)} hotel reviews.")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Sentiment Distribution")

                sentiment_counts = df["Sentiment"].value_counts()

                fig, ax = plt.subplots(figsize=(5, 4))
                sentiment_counts.plot.pie(
                    autopct="%1.1f%%",
                    ax=ax,
                    startangle=90
                )
                ax.set_ylabel("")
                st.pyplot(fig)
                plt.close(fig)

            with col2:
                st.markdown("### Business Impact Distribution")

                impact_counts = df["BusinessImpact"].value_counts()

                fig, ax = plt.subplots(figsize=(5, 4))
                impact_counts.plot.bar(ax=ax)
                ax.set_xlabel("Business Impact")
                ax.set_ylabel("Number of Reviews")
                ax.set_title("Business Impact")
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("### Word Cloud")

            review_text = " ".join(
                df["Review"].dropna().astype(str)
            )

            if review_text.strip():
                wordcloud = WordCloud(
                    width=900,
                    height=400,
                    background_color="white"
                ).generate(review_text)

                fig, ax = plt.subplots(figsize=(12, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No review text available for the word cloud.")

            st.markdown("### Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True)

    except Exception as error:
        st.error(f"Analytics error: {error}")


# Business Impact Prediction
with prediction_tab:

    st.header("Predict Hotel Review Business Impact")

    st.write(
        "Enter a customer review below to predict its business impact."
    )

    review = st.text_area(
        "Enter Hotel Review",
        placeholder="Example: The hotel room was clean and the staff provided excellent service.",
        height=150
    )

    if st.button("Predict Business Impact", type="primary"):

        if not review.strip():
            st.warning("Please enter a hotel review.")

        elif model is None or tokenizer is None:
            st.error(
                "The trained model could not be loaded. "
                "Check the model and tokenizer files."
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

                impact_index = int(np.argmax(prediction))

                impact_labels = [
                    "Low Business Impact",
                    "Medium Business Impact",
                    "High Business Impact"
                ]

                impact = impact_labels[impact_index]
                confidence = float(prediction[0][impact_index]) * 100

                st.divider()

                st.subheader("Prediction Result")

                if impact_index == 0:
                    st.info(f"Prediction: {impact}")
                elif impact_index == 1:
                    st.warning(f"Prediction: {impact}")
                else:
                    st.error(f"Prediction: {impact}")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.markdown("### Class Probabilities")

                probability_data = pd.DataFrame({
                    "Business Impact": [
                        "Low",
                        "Medium",
                        "High"
                    ],
                    "Probability": prediction[0] * 100
                })

                st.bar_chart(
                    probability_data.set_index("Business Impact")
                )

                if "prediction_history" not in st.session_state:
                    st.session_state.prediction_history = []

                st.session_state.prediction_history.append({
                    "Review": review,
                    "Predicted Impact": impact,
                    "Confidence": f"{confidence:.2f}%"
                })

            except Exception as error:
                st.error(f"Prediction error: {error}")

    if "prediction_history" in st.session_state:
        st.divider()
        st.subheader("Prediction History")

        st.dataframe(
            pd.DataFrame(st.session_state.prediction_history),
            use_container_width=True
        )

st.divider()

st.caption("Hotel Review Analysis | Deep Learning Project")
