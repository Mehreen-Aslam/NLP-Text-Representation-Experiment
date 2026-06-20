    # A Comparative Study of Sparse Text Representation Techniques for Text Classification

**Author:** Mehreen Aslam  
**Major:** MSAI

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org/)

sd

A systematic empirical evaluation of **Bag-of-Words (BoW)**, **TF-IDF**, and **TF-IDF + Bigrams** across five classical machine learning classifiers (Naive Bayes, Logistic Regression, SVM, Random Forest, kNN) on three benchmark datasets: 20 Newsgroups, IMDB Movie Reviews, and SMS Spam Collection.

## Abstract

Text classification remains a foundational task in NLP. This study provides a comprehensive comparison of sparse representation methods paired with traditional ML models. Key finding: **TF-IDF + Logistic Regression** consistently delivers the best performance across diverse tasks, outperforming BoW by 3–8 percentage points while bigram augmentation offers minimal gains at high computational cost.

**Top Result:** 89.48% accuracy on IMDB sentiment classification using TF-IDF + Logistic Regression.

## Key Findings

- **TF-IDF** consistently outperforms **BoW** across all settings.
- **Logistic Regression** is the most reliable classifier for sparse text features.
- **Bigrams** provide <1% accuracy improvement at 2–3× training time.
- **kNN** suffers severely from the curse of dimensionality in high-dimensional sparse spaces.
- **Naive Bayes** offers excellent speed-accuracy trade-off.

## Table of Contents

- [Introduction](#introduction)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [Results](#results)
- [How to Reproduce](#how-to-reproduce)

## Introduction

This repository contains the code, data processing scripts, and analysis for the paper *"A Comparative Study of Sparse Text Representation Techniques for Text Classification Across Multiple Machine Learning Models"*.

The work evaluates classical sparse vectorization techniques under controlled conditions to provide practical guidance for practitioners.

## Datasets

| Dataset              | Task Type       | Classes | Size     | Characteristics          |
|----------------------|-----------------|---------|----------|--------------------------|
| 20 Newsgroups       | Multi-class     | 20      | ~18k     | Topical, varied length   |
| IMDB Movie Reviews  | Binary Sentiment| 2       | 50k      | Long reviews, balanced   |
| SMS Spam Collection | Binary Spam     | 2       | ~5.5k    | Short, noisy, imbalanced |

## Methodology

### Preprocessing
- Lowercasing, tokenization, stopword removal
- Porter stemming + WordNet lemmatization
- Punctuation stripping

### Feature Extraction
1. **Bag-of-Words** (raw counts)
2. **TF-IDF** (with sublinear TF scaling)
3. **TF-IDF + Bigrams**

### Classifiers (scikit-learn defaults unless noted)
- Multinomial Naive Bayes
- Logistic Regression (L2, LBFGS)
- Linear SVM
- Random Forest (100 estimators)
- kNN (k=5, cosine distance)

### Evaluation
- 80/20 stratified train-test split
- 5-fold stratified CV
- Metrics: Accuracy, Macro P/R/F1, Training Time

## Results

**Best Overall:** TF-IDF + Logistic Regression

**Highlights:**
- 20 Newsgroups: **72.97%** accuracy
- IMDB: **89.48%** accuracy
- SMS Spam: Strong performance despite imbalance and short texts

See the full paper (`paper.pdf` or `paper.md`) for detailed tables and discussion.

## How to Reproduce

### Installation

```bash
# Clone the repo
git clone URL
cd sparse-text-classification-comparison

# Create environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements (`requirements.txt`)

```txt
scikit-learn==1.3.*
nltk>=3.8
numpy
pandas
matplotlib
seaborn
jupyter
```

Download NLTK data:

```python
import nltk
nltk.download(['stopwords', 'wordnet', 'punkt'])
```

### Running Experiments

```bash
# Run full benchmark
python src/main.py

# Or use the Jupyter notebook
jupyter notebook notebooks/experiments.ipynb
```

Results will be saved to `results/` directory (CSV tables + plots).



## Contributing

Feel free to open issues or submit PRs for extensions (e.g., adding embeddings, hyperparameter tuning, new datasets).





---

**Made with ❤️ for reproducible NLP research.**  
If you find this work useful, please star the repository! 🌟