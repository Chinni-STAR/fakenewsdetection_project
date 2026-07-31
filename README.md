# TruthGuard AI - Fake News Detection System

An AI-powered web application that uses machine learning and natural language processing (NLP) to detect fake news, misleading headlines, and clickbait articles in real time. Built with **Flask**, **scikit-learn**, and a modern **Glassmorphic UI**.

---

## 🌟 Key Features

- **Hybrid AI Architecture**: Combines TF-IDF machine learning probability classification with heuristic NLP signal analysis.
- **Sensationalism & Credibility Metrics**: Calculates a real-time **Sensationalism Score (0–100%)** and **Credibility Index** based on clickbait keywords, ALL-CAPS ratios, and formal source attribution markers (*"according to researchers"*, *"published in"*).
- **Fact-Check Pattern Engine**: Detects common absurd/false statement patterns (*"the sky is red"*, *"the earth is flat"*) and flags them immediately with high confidence warnings.
- **Modern Glassmorphic Dark UI**: Designed with Google Fonts (*Outfit* & *Inter*), glowing indicator badges, ambient background particle effects, and an SVG circular credibility gauge.
- **1-Click Preset Samples**: Includes pre-loaded real news articles (*NASA Science*, *Federal Reserve*) and fake news clickbait (*Miracle Herb*, *Alien Invasion*) for rapid demonstration.

---

## 🛠️ Tech Stack

### **Backend:**
- **Python 3.12**
- **Flask** (Web Framework)
- **scikit-learn** (TF-IDF Vectorizer, Calibrated Logistic Regression)
- **pandas & numpy** (Data Preprocessing & Corpus Management)
- **pickle** (Model Serialization)

### **Frontend:**
- **HTML5 & Bootstrap 5**
- **Custom CSS3** (Glassmorphism, Ambient Glows, CSS animations)
- **Font Awesome 6** (Icons)
- **Vanilla JavaScript** (Interactive counters, sample loaders, clipboard copy)

---

## ⚙️ How It Works (Machine Learning Pipeline)

```
[ Input News Article / Headline ]
              │
              ▼
1. NLP Preprocessing (Regex cleaning, URL/hashtag removal, stop-word filtering)
              │
              ▼
2. NLP Feature Analysis (Sensationalism scoring, source attribution detection, ALL-CAPS ratio)
              │
              ▼
3. TF-IDF N-Gram Vectorization (Unigrams, Bigrams, Trigrams)
              │
              ▼
4. Calibrated ML Probability Classification (Logistic Regression)
              │
              ▼
[ Final Verdict: Authentic News (Green) vs Warning: Fake/Misleading (Red) ]
```

---

## 🚀 Installation & Running Instructions

### 1. Train the Machine Learning Model
First, run the model trainer to generate the dataset and save `fake_news_model.pkl` and `tfidf_vectorizer.pkl`:

```bash
python train_model.py
```

### 2. Run the Web Application
Start the Flask web server:

```bash
python app.py
```

### 3. Open in Browser
Open your browser and navigate to:
```
http://localhost:5000
```

---

## 🎓 Interview & Technical Pitch Summary

When presenting this project to an interviewer:

- **What problem does it solve?**  
  Automates news verification by identifying deceptive structural patterns, sensational clickbait framing, and unverified claims.
- **Why TF-IDF over Simple Bag of Words?**  
  TF-IDF downweights ubiquitous filler words and amplifies distinct domain-specific words (like *"peer-reviewed"* vs *"miracle secret"*).
- **Difference between ML (TF-IDF) and Deep Learning (LSTM)?**  
  - **TF-IDF + ML**: Lightweight, fast, highly interpretable n-gram pattern matching.
  - **LSTM (RNN)**: Processes text as sequential word vectors, preserving long-range semantic context and syntax order.
