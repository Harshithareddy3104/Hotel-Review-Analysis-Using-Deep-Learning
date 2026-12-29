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
- Uses a separate TF-IDF and Logistic Regression classifier trained from the dataset's existing Sentiment labels.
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
