# ICM AI Incident Assistant (POC)

A lightweight proof-of-concept for classifying incident descriptions (ICMs), surfacing similar past cases, and linking resolution resources. It ships with a trained scikit-learn model and a small demo script so you can run inference locally in minutes.

> **What this solves:** speeds up first-pass triage by predicting a category with confidence, showing similar examples, and pointing to relevant runbooks/TSGs.

---

## ✨ Features

- **Text classification** of new ICM descriptions into known categories (Logistic Regression + TF-IDF).
- **Confidence score** for the predicted category.
- **Similarity search** over the labeled dataset to surface closest examples.
- **TSG links** lookup per category (replace with your internal runbooks when ready).
- **Lists immediate resolution steps** that can potentially solve the issue.
---

## 📁 Project Structure

```

icm-ai-incident-assistant-poc/
│
├── icm\_classifier\_logreg.joblib     ← Trained classifier
├── icm\_tfidf\_vectorizer.joblib      ← Matching TF-IDF vectorizer
├── icm\_training\_dataset.csv         ← Labeled dataset used at build time
├── tsg\_map.json                     ← Category → runbook/TSG links (placeholder)
├── resolution\_steps.json            ← Curated resolution playbooks per category
├── infer\_icm\_demo.py                ← Quick local inference demo
├── icm\_chat\_intent.py               ← Streamlit chat UI (intent detection)
├── train\_icm\_model.py               ← Retrain classifier + TF-IDF vectorizer
├── train\_intent\_model.py            ← Retrain intent model for Streamlit UI
├── requirements.txt
└── README.md

````

---

## 🚀 Quick Start

### 1) Set up Python
- Python **3.9+** recommended.

```bash
# Create and activate a virtual environment
# Windows
py -m venv .venv
.\.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
````

### 2) Run a prediction

```bash
python infer_icm_demo.py "vCenter UI not loading, 503 errors, unable to sign in"
```

**Example output:**

```json
{
  "predicted_category": "Unable to access vCenter / vCenter down",
  "confidence": 0.292,
  "similar_count": 1,
  "top_similar_examples": [
    {"text": "issue:Access to vCenter UI is working intermittently", "similarity": 0.345},
    {"text": "Vcenter down", "similarity": 0.217},
    {"text": "Issue: vCenter is not available and Cluster is in 'U..., and CSS confirms that Customer can be able to login vCenter.", "similarity": 0.140}
  ],
  "tsg_links": [
    "https://www.google.com/search?q=Azure+VMware+Solution+Unable+to+access+vCenter+/+vCenter+down+TSG"
  ]
}
```

---

## 📊 Data Schema

The included `icm_training_dataset.csv` uses the following columns:

* **ICM Number**
* **ICM Description**
* **Category**

Only the **ICM Description** and **Category** columns are required during inference-time similarity lookups and for model training.

---

## 🔧 Optional Components

### A) Streamlit Chat UI

* `icm_chat_intent.py` – intent detection (count / resolve / classify) + interactive UI
* `intent_model.joblib` – intent router trained by `train_intent_model.py`

Run the UI:

```bash
streamlit run icm_chat_intent.py
```

### B) Training scripts

* `train_icm_model.py` – retrains classifier + TF-IDF vectorizer
* `train_intent_model.py` – retrains intent router

Retrain:

```bash
python train_icm_model.py --data icm_training_dataset.csv --outdir .
python train_intent_model.py
```

---

## ⚙️ Dependencies

* scikit-learn
* pandas
* joblib
* streamlit (for the optional UI)

Install them with:

```bash
pip install -r requirements.txt
```

---

## 🛠 Roadmap

* Add richer Streamlit chat features and intent router
* Expand `resolution_steps.json` with playbooks per category
* Replace placeholder TSG links with internal runbooks
* Improve classifier accuracy with more data and error analysis

---

## 🙌 Acknowledgments

This POC was built to explore AI-assisted incident triage workflows similar to those used at Aptly Technology Corporation for AVS/NSX/vCenter environments.



