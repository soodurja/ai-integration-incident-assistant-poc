
# icm_qa.py
# Answer-only CLI for your ICM POC.
# - "How many ..." / "number of ..." / "count ..." -> returns counts (total; supports 'last month' or 'last 30 days' if 'Created Date' exists)
# - "How to resolve ..." / "resolution steps ..." / "fix ..." -> returns resolution steps for a named category
# - Otherwise treats input as a new ICM description -> predicts category + prints steps
#
# Usage:
#   py -m pip install scikit-learn joblib pandas
#   py icm_qa.py "How many Ramdisk (var) is full ICMs last month?"
#   py icm_qa.py "How to resolve vSAN Network Misconfiguration Issue?"
#   py icm_qa.py "vCenter UI not loading, 503 error"
import sys, json, re
import joblib, pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "icm_classifier_logreg.joblib"
VECTORIZER_PATH = "icm_tfidf_vectorizer.joblib"
DATASET_CSV = "icm_training_dataset.csv"
RES_STEPS_JSON = "resolution_steps.json"

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()

def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    df = pd.read_csv(DATASET_CSV)
    df.columns = [c.strip() for c in df.columns]
    # Optional date parsing for volume queries
    if "Created Date" in df.columns:
        df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
    # Steps map (curated)
    steps_map = {}
    if Path(RES_STEPS_JSON).exists():
        steps_map = json.loads(Path(RES_STEPS_JSON).read_text(encoding="utf-8"))
    # Precompute embeddings of historical ICMs for similarity mining
    tfidf_matrix = vectorizer.transform(df["ICM Description"])
    categories = sorted(df["Category"].dropna().unique().tolist())
    return model, vectorizer, df, tfidf_matrix, steps_map, categories

def match_category(text: str, categories):
    t = _norm(text)
    # exact/substring match
    for c in categories:
        if _norm(c) in t:
            return c
    # simple aliases
    aliases = {
        "ramdisk var": "Ramdisk (var) is full",
        "vcenter down": "Unable to access vCenter / vCenter down",
        "unable to access vcenter": "Unable to access vCenter / vCenter down",
        "scale down failed": "Cluster Scale up/down failed",
        "scale-up failed": "Cluster Scale up/down failed",
        "scale up failed": "Cluster Scale up/down failed",
        "vsan network misconfiguration": "vSAN Network Misconfiguration Issue",
        "vsan object health": "vSAN Object Health Issue",
    }
    for k, v in aliases.items():
        if k in t:
            return v
    return None

def parse_intent(q, categories):
    qn = _norm(q)
    if "how many" in qn or "number of" in qn or qn.startswith("count"):
        cat = match_category(qn, categories)
        window = "last_month" if "last month" in qn else ("30d" if "last 30 days" in qn or "past 30 days" in qn else None)
        return ("count", {"category": cat, "window": window})
    if "how to resolve" in qn or "resolution steps" in qn or qn.startswith("fix "):
        cat = match_category(qn, categories)
        return ("resolve", {"category": cat})
    return ("classify", {"text": q})

def count_category(df, category, window=None):
    mask = (df["Category"] == category)
    if window and "Created Date" in df.columns:
        now = pd.Timestamp.utcnow()
        if window == "last_month":
            first_day_this = now.to_period("M").to_timestamp()
            first_day_last = (now.to_period("M") - 1).to_timestamp()
            mask &= (df["Created Date"] >= first_day_last) & (df["Created Date"] < first_day_this)
        elif window == "30d":
            mask &= (df["Created Date"] >= (now - pd.Timedelta(days=30)))
    return int(mask.sum())

def extract_steps(category, df, steps_map, vectorizer, tfidf_matrix, top_k=5):
    # 1) curated steps
    steps = steps_map.get(category, {}).get("steps", steps_map.get(category, []))
    if isinstance(steps, list) and steps:
        return steps[:top_k]
    # 2) fallback: mine "Fix:" or "Resolution:" from similar historical items
    mask = (df["Category"] == category).values
    if not mask.any():
        return []
    x_vec = vectorizer.transform([category])
    sims = cosine_similarity(x_vec, tfidf_matrix)[0][mask]
    texts = df.loc[mask, "ICM Description"].values
    idx = sims.argsort()[-(top_k*3):][::-1]
    mined = []
    for i in idx:
        t = str(texts[i])
        if "Fix:" in t:
            mined.append(t.split("Fix:", 1)[1].strip())
        elif "Resolution:" in t:
            mined.append(t.split("Resolution:", 1)[1].strip())
    # dedupe
    out, seen = [], set()
    for s in mined:
        s1 = s.strip()
        if s1 and s1 not in seen:
            seen.add(s1); out.append(s1)
        if len(out) >= top_k: break
    return out

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please provide a question or an ICM description."); sys.exit(0)
    query = sys.argv[1]
    model, vectorizer, df, tfidf_matrix, steps_map, categories = load_artifacts()
    intent, params = parse_intent(query, categories)

    if intent == "count":
        cat = params.get("category")
        if not cat:
            print("I couldn't detect which category to count."); sys.exit(0)
        n = count_category(df, cat, window=params.get("window"))
        if params.get("window") == "last_month":
            print(f"There were {n} '{cat}' ICMs last month.")
        elif params.get("window") == "30d":
            print(f"There were {n} '{cat}' ICMs in the last 30 days.")
        else:
            print(f"There are {n} '{cat}' ICMs in total.")
        sys.exit(0)

    if intent == "resolve":
        cat = params.get("category")
        if not cat:
            print("I couldn't detect which category to resolve."); sys.exit(0)
        steps = extract_steps(cat, df, steps_map, vectorizer, tfidf_matrix, top_k=5)
        if steps:
            print("To resolve the issue, follow these steps:")
            for i, s in enumerate(steps, 1):
                print(f"{i}. {s}")
        else:
            print("I couldn't find curated steps; try providing an incident description to mine steps from similar cases.")
        sys.exit(0)

    # classify fallback
    x_vec = vectorizer.transform([params["text"]])
    proba = model.predict_proba(x_vec)[0]
    classes = model.classes_
    best = proba.argmax()
    predicted, conf = classes[best], float(proba[best])
    steps = extract_steps(predicted, df, steps_map, vectorizer, tfidf_matrix, top_k=5)
    print(f"Category: {predicted} (confidence: {conf:.2f})")
    if steps:
        print("Recommended steps:")
        for i, s in enumerate(steps, 1):
            print(f"{i}. {s}")
