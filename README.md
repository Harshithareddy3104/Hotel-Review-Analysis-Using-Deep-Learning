# Hotel Review Analysis Using Deep Learning

## Project Overview

Hotel Review Analysis is a Python-based desktop application that uses Deep Learning and Natural Language Processing (NLP) to analyze hotel customer reviews and predict their business impact.

The application provides a graphical user interface built with Tkinter, allowing users to train a model, visualize review analytics, and predict the business impact of customer reviews.

## Features

- **Model Training:** Train an LSTM-based deep learning model using hotel review data.
- **Review Analysis:** Analyze customer reviews and their business impact.
- **Business Impact Prediction:** Classify reviews into Low, Medium, and High impact categories.
- **Data Visualization:** Display training accuracy, loss graphs, sentiment analysis, and word clouds.
- **Graphical User Interface:** Interact with the application through a Tkinter desktop interface.
- **Model Saving:** Save the trained model and tokenizer for future predictions.

## Technologies Used

- Python
- TensorFlow / Keras
- Natural Language Processing (NLP)
- LSTM (Long Short-Term Memory)
- Tkinter
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- WordCloud

## Project Structure

```text
hotel/
│
├── app.py
├── hotel_reviews.csv
├── hotel_reviews_1000.csv
├── hotel_review_model.h5
├── tokenizer.pkl
├── training_results.png
├── run.bat
├── README.md
└── doc/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Harshithareddy3104/Hotel-Review-Analysis-Using-Deep-Learning.git
```

### 2. Navigate to the Project Folder

```bash
cd hotel
```

### 3. Create a Virtual Environment

```bash
python -m venv env
```

### 4. Activate the Environment

For Windows:

```bash
env\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow wordcloud
```

### 6. Run the Application

```bash
python app.py
```

## Model Architecture

The project uses an LSTM-based neural network:

1. Tokenization of hotel review text.
2. Padding sequences to a fixed length.
3. Embedding layer for word representation.
4. LSTM layer for text sequence learning.
5. Dense output layer with Softmax activation.

The model predicts three business impact categories:

- Low
- Medium
- High

## Training Results

Training accuracy and loss graphs are saved as `training_results.png` after model training.

## Future Enhancements

- Improve prediction accuracy using larger datasets.
- Add more detailed review analytics.
- Develop a web-based version of the application.
- Improve the user interface and reporting features.

## Author

Developed as a Deep Learning and Natural Language Processing project.