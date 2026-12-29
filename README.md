# 🏨 Hotel Review Analysis Using Deep Learning

An intelligent hotel review analysis application built using **Python, Natural Language Processing (NLP), TensorFlow, LSTM, and Streamlit**.

The project analyses customer reviews, visualizes feedback patterns, identifies common complaints, and predicts the potential business impact of hotel reviews using a trained deep learning model.

## 🌐 Live Demo

**Streamlit Application:**  
https://hotel-review-analysis-using-deep-learning.streamlit.app

**GitHub Repository:**  
https://github.com/Harshithareddy3104/Hotel-Review-Analysis-Using-Deep-Learning

---

## 📌 Project Overview

Customer reviews play an important role in understanding hotel service quality and customer satisfaction.

This project uses Natural Language Processing and a Long Short-Term Memory (LSTM) neural network to analyse hotel customer feedback and predict its potential business impact.

The application provides an interactive dashboard where users can explore review analytics, identify customer complaints, discover important keywords, and generate predictions from new reviews.

## ✨ Features

### 1. 📊 Interactive Dashboard
- Displays total customer reviews.
- Shows positive review percentage.
- Highlights high-business-impact reviews.
- Provides an overview of the deep learning model.
- Displays model and dataset information.

### 2. 🔍 Advanced Review Analytics
- Upload a hotel review CSV dataset.
- Filter reviews by sentiment.
- Filter reviews by business impact.
- Search reviews using keywords.
- Visualize customer sentiment distribution.
- Analyse business impact distribution.
- Generate customer review word clouds.
- Identify the top 10 keywords in reviews.
- Compare positive, negative, and neutral feedback.

### 3. 🧠 Automatic Customer Feedback Insights
- Generates a summary of customer feedback.
- Identifies common customer complaint areas using keyword matching.
- Highlights positive and negative feedback patterns.
- Provides business improvement suggestions based on detected feedback themes.

### 4. 📄 Download Analytics Reports
- Download filtered customer reviews as CSV.
- Download customer feedback summaries as TXT.
- Export analytics and complaint insights.

### 5. 💬 Customer Sentiment Prediction
- Predict Positive, Neutral or Negative sentiment for a new review.
- Uses a separate saved TF-IDF + Logistic Regression model trained from the larger TripAdvisor hotel-review dataset, with sentiment labels derived from star ratings.
- Displays class probabilities and prediction confidence.
- Stores and exports sentiment prediction history during the current session.

### 6. 🤖 AI Business Impact Prediction
- Enter a new hotel customer review.
- Process the review using the trained LSTM model.
- Predict the potential business impact.
- Display prediction confidence and class probabilities.
- View recent prediction history.
- Download prediction history as CSV.

### 7. 🎨 Modern User Interface
- Interactive Streamlit dashboard.
- Clean and responsive layout.
- Sidebar navigation.
- Visual charts, metrics, and analytics sections.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Building and loading the LSTM model |
| LSTM | Business impact prediction |
| NLP | Processing customer review text |
| Pandas | Dataset processing and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| WordCloud | Visualizing frequently used words |
| Scikit-learn | Machine learning utilities |
| Streamlit | Interactive web application |
| Pickle | Saving and loading the tokenizer |

---

## 🧠 Deep Learning Model

The project uses a Long Short-Term Memory (LSTM) neural network to predict the business impact of hotel customer reviews.

### Model Architecture

1. Text Tokenization
2. Sequence Padding
3. Embedding Layer
4. LSTM Layer
5. Dense Layer
6. Softmax Classification

### Prediction Classes

- **Low Impact (0)**
- **


## Reliable sentiment-model setup

The original project CSV contains many repeated review sentences. It is suitable for demonstrating the dashboard, but it is too small and repetitive to train a reliable model for unseen reviews. The app therefore does not train a sentiment model from the dashboard CSV at runtime.

1. Download the TripAdvisor Hotel Reviews CSV from https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews.
2. Save the file in the repository root as `tripadvisor_hotel_reviews.csv`.
3. Create a Python 3.11 virtual environment and install the lightweight training packages with `pip install -r requirements-training.txt`.
4. Run `python train_sentiment_model.py`.
5. Review `sentiment_model_metrics.json`. It reports results on a held-out test split after duplicate-text cleaning.
6. Only if the held-out results are acceptable, add `sentiment_model.joblib` and `sentiment_model_metrics.json` to the safe branch. Then install the full app packages with `pip install -r requirements.txt`, test with `streamlit run streamlit_app.py`, and deploy that branch only after the local test passes.

Rating-derived labels are: 1–2 Negative, 3 Neutral, and 4–5 Positive. This is a practical proxy, not a manually annotated sentiment ground truth. Test performance is not a guarantee for every new review. The dataset is distributed under its stated Creative Commons BY-NC-SA 4.0 terms; follow its attribution and non-commercial/share-alike conditions.

The original LSTM and its tokenizer remain a separate Business Impact predictor (Low/Medium/High). Do not interpret those classes as Positive/Neutral/Negative.
