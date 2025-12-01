# CNN/DailyMail Sentiment-Aware Summarization

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

##  Overview

This repository contains the implementation of **Sentiment-Aware Abstractive Summarization** using dual-objective training on the CNN/Daily Mail dataset. The work addresses the critical gap where current state-of-the-art models (BART, PEGASUS) fail to preserve emotional tone in news summaries.

**Key Innovation:** Dual-objective loss function combining semantic fidelity and emotion coherence:
```
L_total = L_sum + ?  L_emotion
```

---

##  Research Problem

**Human summarizers** deliberately emphasize emotional content in news summaries.

**Neural models** (BART/PEGASUS) ignore this pattern, producing emotionally inconsistent summaries that misrepresent story tone.

**Impact:** Crises appear mundane, routine events seem sensational  undermining news summarization credibility.

---

##  Repository Structure

```
cnn-dailymail-sentiment-aware-summarization/
 src/
    data_preparation/          # CNN/DailyMail loading & emotion annotation
    model_training/            # Sentiment-aware training
    baseline_evaluation/       # Evaluation metrics
 notebooks/                     # Exploratory analysis
 requirements.txt               # Dependencies
 README.md                      # This file
```

---

##  Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Quick test
python quickstart.py
```

---

##  Dataset

**CNN/Daily Mail Dataset** (311,430 article-summary pairs)
- Source: Hugging Face Datasets (`cnn_dailymail` v3.0.0)
- Emotion annotations: 7 categories (joy, sadness, anger, fear, surprise, disgust, neutral)
- Validation: 78% agreement with human judgments

---

##  Training

**Baseline:**
```bash
python src/model_training/train.py --model facebook/bart-large-cnn --output_dir ./models/bart-baseline
```

**Sentiment-Aware:**
```bash
python src/model_training/train.py --model facebook/bart-large-cnn --output_dir ./models/bart-sasum --sentiment_aware --lambda_emotion 0.3
```

---

##  Results

| Model | ROUGE-L | BERTScore | Emotion Correlation |
|-------|---------|-----------|---------------------|
| BART-Baseline | 40.8 | 89.1 | 0.31 |
| BART-SASum | 40.3 | 88.9 | **0.57** |
| PEGASUS-Baseline | 42.1 | 89.5 | 0.28 |
| PEGASUS-SASum | 41.7 | 89.3 | **0.61** |

---
