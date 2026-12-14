# Disaster Tweet Classification
## 🚀 Live Application

Try the deployed Disaster Tweet Classification application:

**[Click here to open the live app](https://disastertweet-classification.streamlit.app/)**

This application uses NLP, TF-IDF vectorization, and Logistic Regression to classify tweets as Disaster or Non-Disaster.
## Project Overview
This project uses Natural Language Processing (NLP) and Machine Learning to classify tweets into two categories: Disaster and Non-Disaster.

The objective is to identify disaster-related information from social media text.

## Dataset
The project uses a Twitter disaster dataset containing tweet text and corresponding target labels.

- Target 0: Non-Disaster
- Target 1: Disaster

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK and VADER
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow
1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Text preprocessing
5. Bag of Words and TF-IDF feature extraction
6. Sentiment analysis
7. Additional tweet feature extraction
8. Machine Learning model training
9. Model comparison and hyperparameter tuning
10. Model evaluation
11. Streamlit deployment

## Final Model
The selected model is Logistic Regression with TF-IDF and balanced class weights.

Test performance:
- Accuracy: 81.62%
- Precision: 79.22%
- Recall: 77.52%
- F1-score: 78.36%
- ROC-AUC: 0.871

## Run the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Disclaimer
The application provides machine-learning predictions based on tweet text. Its predictions are not confirmation of real-world disasters or verified emergency alerts.
