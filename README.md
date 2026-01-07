# Climate_Change_Belief_Analysis_Using_Twitter_Sentiment_Classification

🌍 Climate Change Belief Analysis Using Twitter Sentiment Classification

This project develops a machine learning pipeline to automatically classify Twitter users’ beliefs about climate change into four categories: Pro, Anti, Neutral, and News. Using classical NLP techniques and supervised learning, the study analyzes political polarization and linguistic patterns in climate discourse on Twitter.

📌 Project Overview

Climate change discussions on social media are highly polarized and influential. Understanding public sentiment is crucial for policymakers, researchers, and sustainability organizations. This project investigates whether machine learning models can accurately classify climate change beliefs using tweet text alone.

Key Objectives:

Classify tweets into Pro / Anti / Neutral / News

Handle severe class imbalance

Compare multiple ML models

Identify linguistic and political patterns in climate discourse


📊 Dataset

Source: EDSA Climate Change Belief Analysis (Kaggle)

Time Period: April 2015 – February 2018

Training Tweets: 15,819

Test Tweets: 10,546

Language: English


Class Distribution

Class	Percentage

Pro	54%

News	24%

Neutral	15%

Anti	7%

⚠️ Dataset is highly imbalanced, motivating the use of class-weighted models and weighted evaluation metrics.


🧠 Methodology

1️⃣ Text Preprocessing

Lowercasing

Removal of URLs, mentions, hashtags, numbers, punctuation

Tokenization using NLTK

POS-aware WordNet lemmatization

Whitespace normalization


2️⃣ Feature Engineering

TF-IDF Vectorization

Unigrams + Bigrams

min_df=2, max_df=0.8

Hashtag extraction

Named Entity Recognition (NER) using spaCy (en_core_web_sm)


🤖 Models Evaluated

The following classifiers were trained and compared:

Random Forest

Naive Bayes

K-Nearest Neighbors (KNN)

Logistic Regression

Linear Support Vector Classifier (Linear SVC) ⭐

Best Model: Linear SVC

C = 0.3

class_weight = balanced

max_iter = 3000

TF-IDF with bigrams


📈 Results

Model Performance (Weighted F1-Score)

Model	F1 Score

Random Forest	0.55

Naive Bayes	0.63

KNN	0.69

Logistic Regression	0.71

Linear SVC	0.75

Confusion Matrix Insights

Pro tweets: 85% recall

News tweets: 82% recall

Anti tweets: 52% recall (often confused with Pro)

Neutral tweets: hardest to classify due to ambiguous language


Test Set Prediction Distribution

Pro: 53.3%

News: 23.8%

Neutral: 16.0%

Anti: 6.9%

This closely matches the training distribution, indicating good generalization.


🔍 Key Findings

Strong political polarization, with frequent references to Donald Trump and the Paris Agreement

Pro tweets emphasize science, urgency, belief

Anti tweets frequently use “hoax”, “scam”, “fake”

Bigrams (e.g., “climate hoax”) improved F1-score by ~2%

Linear models outperform tree-based models for high-dimensional sparse text


⚠️ Limitations

Minority class (Anti) recall remains low

Dataset limited to 2015–2018

English-only tweets

TF-IDF does not capture long-range context or sarcasm

No cross-validation due to computational constraints

Weighted F1 may hide minority-class weaknesses (Macro F1 ≈ 0.69)


🚀 Future Work

Apply Transformer models (BERT / RoBERTa) for expected 5–10% F1 improvement

Extend analysis to 2019–2024 tweets

Multilingual sentiment classification

Entity-aware and topic-aware modeling

Real-time sentiment monitoring dashboards

Ethical audits for bias and misinformation amplification


🛠️ Technologies Used

Python

scikit-learn

NLTK

spaCy

pandas, NumPy, matplotlib
TF-IDF Vectorization
Linear SVM
