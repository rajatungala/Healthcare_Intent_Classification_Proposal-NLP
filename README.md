# 🏥 Healthcare Intent Classification for Support Chatbots

> Multi-class NLP pipeline that classifies patient queries into 10 healthcare intents using fine-tuned Transformer models (DistilBERT & BERT-base), with multilingual support, out-of-scope detection, LIME explainability, and a live Gradio demo.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Intents](#intents)
- [Project Structure](#project-structure)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [Dataset](#dataset)
- [Experiments](#experiments)
- [References](#references)

---

## Overview

Healthcare chatbots need to understand what a patient wants before they can respond correctly. This project builds an **intent classification system** that maps short patient queries to one of 10 predefined healthcare intent categories.

**Example:**
```
Input:  "I need to book an appointment with a cardiologist."
Output: book_appointment  (confidence: 0.99)
```

The pipeline progresses from classical ML baselines to fine-tuned Transformers and includes production-ready extensions: multilingual translation, dual-layer out-of-scope (OOS) detection, zero-shot fallback inference, RAG-style response generation, and LIME word-level explanations — all wrapped in a live **Gradio web interface**.

---

## Demo

Launch the interactive Gradio demo after running the notebook:

```python
# Run Cell 32 in NLP_Project.ipynb
demo_adv.launch()
```

**Demo capabilities:**
- Type any healthcare query in English or another language
- Toggle multilingual translation, OOS detection, zero-shot suggestions, and LIME explanations
- See predicted intent, confidence scores, chatbot response, and word-level explanation in real time

---

## Intents

The model classifies queries into 10 healthcare intent categories:

| # | Intent | Example Query |
|---|--------|---------------|
| 1 | `BOOK_APPOINTMENT` | "I need to see a doctor next Monday" |
| 2 | `CANCEL_APPOINTMENT` | "Please cancel my visit tomorrow" |
| 3 | `RESCHEDULE_APPOINTMENT` | "Can I move my appointment to Friday?" |
| 4 | `MEDICATION_REFILL` | "I need a refill on my blood pressure medication" |
| 5 | `GENERAL_HEALTH_INFO` | "What should I do for a persistent headache?" |
| 6 | `TEST_RESULTS` | "Can I see my latest lab results?" |
| 7 | `INSURANCE_QUERY` | "Does my insurance cover this procedure?" |
| 8 | `BILLING_PAYMENT` | "I have a question about my last bill" |
| 9 | `CLINIC_HOURS_LOCATION` | "What are your clinic hours on weekends?" |
| 10 | `EMERGENCY` | "I have severe chest pain right now" |

---

## Project Structure

```
healthcare-intent-classification/
│
├── NLP_Project.ipynb              # Main notebook — full pipeline
├── README.md                      # This file
│
├── data/
│   ├── healthcare_intents_120k.csv   # Full dataset (120k samples)
│   └── metadata.json                 # Intent class names & metadata
│
├── distilbert-intent/
│   └── best/                      # Saved fine-tuned DistilBERT model
│       ├── config.json
│       ├── tokenizer_config.json
│       └── model weights
│
├── baselines/
│   ├── tfidf_vectorizer.joblib    # Saved TF-IDF vectorizer
│   ├── logreg_intents.joblib      # Saved Logistic Regression model
│   └── linearsvm_intents.joblib   # Saved Linear SVM model
│
├── label2id.json                  # Intent label → numeric ID mapping
├── id2label.json                  # Numeric ID → intent label mapping
│
└── requirements.txt               # Python dependencies
```

---

## Results

### Model Comparison

| Model | Accuracy | Macro F1 | Notes |
|-------|----------|----------|-------|
| Logistic Regression (TF-IDF) | 0.965 | 0.962 | Fast baseline |
| Linear SVM (TF-IDF) | 0.971 | 0.969 | Stronger baseline |
| DistilBERT (fine-tuned) | **0.993** | **0.993** | Best speed/accuracy tradeoff |
| BERT-base (fine-tuned) | 0.993+ | 0.993+ | Highest accuracy, slower |

### Ablation Study

| Training Strategy | Macro F1 |
|-------------------|----------|
| Head-only (encoder frozen) | ~0.83 |
| Full fine-tuning | **~0.993** |

> Full fine-tuning is essential — freezing the encoder drops macro F1 by ~17 points.

### Hyperparameter Sensitivity

Best configuration found via grid search (3 LRs × 3 sequence lengths):

| Parameter | Best Value |
|-----------|------------|
| Learning rate | `5e-5` |
| Max sequence length | `128` |
| Batch size | `16` |
| Warmup ratio | `0.1` |
| Weight decay | `0.01` |

---

## Installation

### Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for fine-tuning; CPU works for inference)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/healthcare-intent-classification.git
cd healthcare-intent-classification

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
transformers>=4.35.0
datasets>=2.14.0
accelerate>=0.24.0
evaluate>=0.4.0
scikit-learn>=1.3.0
torch>=2.0.0
sentence-transformers>=2.2.0
gradio>=4.0.0
lime>=0.2.0
langdetect>=1.0.9
faiss-cpu>=1.7.4
joblib>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## Usage

### Run the Full Notebook

Open and run `NLP_Project.ipynb` top to bottom in Google Colab or Jupyter.

```bash
jupyter notebook NLP_Project.ipynb
```

### Load Saved Model for Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json

# Load model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained("distilbert-intent/best")
tokenizer = AutoTokenizer.from_pretrained("distilbert-intent/best")

# Load label map
with open("id2label.json") as f:
    id2label = {int(k): v for k, v in json.load(f).items()}

# Predict intent
def predict(text, top_k=3):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    top = probs.argsort(descending=True)[:top_k]
    return [(id2label[i.item()], round(probs[i].item(), 4)) for i in top]

# Example
print(predict("I want to cancel my appointment for next Tuesday"))
# → [('CANCEL_APPOINTMENT', 0.9921), ('RESCHEDULE_APPOINTMENT', 0.0051), ...]
```

### Launch the Gradio Demo

Run Cell 32 in the notebook or:

```python
import gradio as gr
# (after loading model and defining infer_intent_advanced function)
demo_adv.launch(share=True)  # share=True generates a public URL
```

---

## Features

### Core Classification
- Fine-tuned **DistilBERT-base-uncased** and **BERT-base-uncased** for 10-class intent classification
- TF-IDF + Logistic Regression and Linear SVM baselines for comparison
- Stratified 70/15/15 train/validation/test split with balanced sampling

### Out-of-Scope (OOS) Detection
Two complementary detection layers:
1. **Confidence threshold** — if max softmax probability < 0.85, flag as OOS
2. **Embedding similarity** — if cosine similarity to healthcare domain examples < 0.55 (using `all-MiniLM-L6-v2`), flag as OOS

### Multilingual Support
- Automatic language detection via `langdetect`
- Translation to English using `Helsinki-NLP/opus-mt-{lang}-en` models before classification
- Supports any language with an available Helsinki-NLP translation model

### Zero-Shot Fallback
- Uses `facebook/bart-large-mnli` to suggest the closest healthcare intent for OOS queries
- Provides ranked suggestions without requiring retraining

### Explainability (LIME)
- Word-level explanations for every prediction
- Shows which tokens most influenced the model's decision
- Critical for building trust in healthcare AI systems

### RAG-Style Response Generation
- Knowledge base of curated response templates per intent
- Retrieves contextually appropriate responses after classification
- Special safety escalation for `EMERGENCY` intent

### Interactive Gradio Demo
- Full web interface with toggleable features
- Supports live multilingual queries, OOS testing, and LIME visualization

---

## Dataset

- **Source:** Healthcare Chatbot Dataset (Kaggle) + GPT-generated synthetic queries
- **Size:** ~120,000 samples (3,000 balanced subset used for training/evaluation)
- **Balance:** 300 samples per intent class, stratified splits
- **Format:** CSV with `text` and `intent` columns

**Query characteristics:**
- Average length: 6–12 words
- Short, command-like sentences typical of chatbot interactions
- Mix of formal and informal healthcare phrasing

---

## Experiments

### Experiment 1 — Baseline vs Transformer
TF-IDF + classical ML vs fine-tuned DistilBERT and BERT-base on the same data and evaluation protocol.

### Experiment 2 — Ablation: Head-Only vs Full Fine-Tuning
Freezing the DistilBERT encoder and training only the classification head vs updating all weights. Full fine-tuning wins by ~17 macro F1 points.

### Experiment 3 — Hyperparameter Grid Search
Grid search over learning rates {3e-5, 5e-5, 7e-5} × max sequence lengths {64, 128, 256}. Best: LR=5e-5, length=128.

### Experiment 4 — Robustness to Paraphrasing
Paired queries with the same intent but different surface forms tested for prediction consistency (e.g. "cancel my appointment" vs "please call off my visit").

### Experiment 5 — Error Analysis
Qualitative inspection of misclassified examples for both baseline and BERT models to identify systematic failure patterns.

---

## References

- Devlin, J. et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805). NAACL-HLT.
- Sanh, V. et al. (2020). [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108). arXiv.
- Casanueva, I. et al. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). ACL.
- Ribeiro, M. T. et al. (2016). ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938). KDD.
- Hugging Face Transformers Documentation. https://huggingface.co/docs/transformers
- Kaggle Healthcare Chatbot Dataset. https://www.kaggle.com

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

Built as part of an NLP course project. Special thanks to the Hugging Face team for the Transformers library and the open-source community for the healthcare chatbot dataset.
