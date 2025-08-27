import re, json, joblib, pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
from difflib import get_close_matches

MODEL_PATH = "icm_classifier_logreg.joblib"
VECTORIZER_PATH = "icm_tfidf_vectorizer.joblib"
DATASET_CSV = "icm_training_dataset.csv"
RES_STEPS_JSON = "resolution_steps.json"
INTENT_PATH = "intent_model.joblib"

def norm(s): return re.sub(r"\s+", " ", (s or "")).strip().lower()

QUESTION_WORDS = [
    "how", "what", "please", "provide", "number", "many", "count",
    "give", "show", "resolve", "resolution", "steps", "fix", "issue",
    "icm", "icms", "tickets", "incidents", "for", "of", "the", "to"
]

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    intent_model = joblib.load(INTENT_PATH)

    df = pd.read_csv(DATASET_CSV)
    df.columns = [c.strip() for c in df.columns]
    if "Created Date" in df.columns:
        df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")

    res_steps = {}
    if Path(RES_STEPS_JSON).exists():
        res_steps = json.loads(Path(RES_STEPS_JSON).read_text(encoding="utf-8"))

    tfidf_matrix = vectorizer.transform(df["ICM Description"])
    categories = sorted(df["Category"].dropna().unique().tolist())
    return model, vectorizer, df, tfidf_matrix, res_steps, categories, intent_model

def simple_clean_query(q):
    # remove common question words to help prediction on full sentence
    tokens = [t for t in re.findall(r"[a-zA-Z0-9/()\-]+", q.lower()) if t not in QUESTION_WORDS]
    return " ".join(tokens)

def match_category(text, categories):
    t = norm(text)
    # direct substring
    for c in categories:
        if norm(c) in t:
            return c
    # aliases
    aliases = {
        "ramdisk var": "Ramdisk (var) is full",
        "ramdisk is full": "Ramdisk (var) is full",
        "var is full": "Ramdisk (var) is full",
        "cluster scale down": "Cluster Scale up/down failed",
        "cluster scaling": "Cluster Scale up/down failed",
        "scale down failed": "Cluster Scale up/down failed",
        "scale-up failed": "Cluster Scale up/down failed",
        "scale up failed": "Cluster Scale up/down failed",
        "vcenter down": "Unable to access vCenter / vCenter down",
        "unable to access vcenter": "Unable to access vCenter / vCenter down",
        "vcenter not accessible": "Unable to access vCenter / vCenter down",
        "vsan network misconfiguration": "vSAN Network Misconfiguration Issue",
        "vsan object health": "vSAN Object Health Issue",
        "object health issue": "vSAN Object Health Issue",
        "vcenter health below threshold": "vCenter health below threshold",
        "sddc failed state": "SDDC in failed state",
    }
    for k, v in aliases.items():
        if k in t:
            return v
    # fuzzy match on category labels
    m = get_close_matches(t, [norm(c) for c in categories], n=1, cutoff=0.55)
    if m:
        for c in categories:
            if norm(c) == m[0]:
                return c
    return None

def predict_category_from_text(text, model, vectorizer):
    cleaned = simple_clean_query(text)
    x_vec = vectorizer.transform([cleaned if cleaned else text])
    proba = model.predict_proba(x_vec)[0]
    idx = proba.argmax()
    return model.classes_[idx], float(proba[idx])

def extract_steps(category, df, res_steps, vectorizer, tfidf_matrix, top_k=5):
    steps = res_steps.get(category, {}).get("steps", res_steps.get(category, []))
    if isinstance(steps, list) and steps:
        return steps[:top_k]
    mask = (df["Category"] == category).values
    if not mask.any(): return []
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
    out, seen = [], set()
    for s in mined:
        s1 = s.strip()
        if s1 and s1 not in seen:
            seen.add(s1); out.append(s1)
        if len(out) >= top_k: break
    return out

def parse_window(qn):
    if "last month" in qn: return "last_month"
    if "last 30 days" in qn or "past 30 days" in qn: return "30d"
    if "last week" in qn or "past 7 days" in qn: return "7d"
    return None

def count_category(df, category, window=None):
    mask = (df["Category"] == category)
    if window and "Created Date" in df.columns:
        now = pd.Timestamp.utcnow()
        if window == "last_month":
            first_this = now.to_period("M").to_timestamp()
            first_last = (now.to_period("M") - 1).to_timestamp()
            mask &= (df["Created Date"] >= first_last) & (df["Created Date"] < first_this)
        elif window == "30d":
            mask &= (df["Created Date"] >= (now - pd.Timedelta(days=30)))
        elif window == "7d":
            mask &= (df["Created Date"] >= (now - pd.Timedelta(days=7)))
    return int(mask.sum())

st.set_page_config(page_title="ICM Assistant", page_icon="💬")
st.title("ICM Assistant")

(model, vectorizer, df, tfidf_matrix, res_steps, categories, intent_model) = load_artifacts()

if "chat" not in st.session_state:
    st.session_state.chat = []

user_msg = st.chat_input("Ask anything: 'How many Ramdisk ICMs last month?', 'How to resolve vCenter down?', or paste an incident description.")
if user_msg:
    st.session_state.chat.append(("user", user_msg))
    qn = norm(user_msg)
    intent = intent_model.predict([qn])[0]
    if ("how many" in qn or "number of" in qn or "count" in qn): intent = "count"
    if ("how to resolve" in qn or "resolution steps" in qn or qn.startswith("fix ")): intent = "resolve"

    if intent == "count":
        cat = match_category(qn, categories)
        if not cat:
            # fallback: predict category from query text itself
            cat, _ = predict_category_from_text(user_msg, model, vectorizer)
        win = parse_window(qn)
        n = count_category(df, cat, window=win)
        if win == "last_month":
            answer = f"There were **{n}** '{cat}' ICMs **last month**."
        elif win == "30d":
            answer = f"There were **{n}** '{cat}' ICMs in the **last 30 days**."
        elif win == "7d":
            answer = f"There were **{n}** '{cat}' ICMs in the **last 7 days**."
        else:
            answer = f"There are **{n}** '{cat}' ICMs in **total**."

    elif intent == "resolve":
        cat = match_category(qn, categories)
        if not cat:
            # fallback: predict from text
            cat, _ = predict_category_from_text(user_msg, model, vectorizer)
        steps = extract_steps(cat, df, res_steps, vectorizer, tfidf_matrix, top_k=5)
        if steps:
            bullet = "\n".join([f"{i}. {s}" for i, s in enumerate(steps, 1)])
            answer = f"**Resolution for {cat}:**\n{bullet}"
        else:
            answer = f"I couldn't find curated steps for **{cat}**."

    else:
        x_vec = vectorizer.transform([user_msg])
        proba = model.predict_proba(x_vec)[0]
        classes = model.classes_
        best = proba.argmax()
        predicted, conf = classes[best], float(proba[best])
        steps = extract_steps(predicted, df, res_steps, vectorizer, tfidf_matrix, top_k=5)
        if steps:
            bullet = "\n".join([f"{i}. {s}" for i, s in enumerate(steps, 1)])
            answer = f"**Category:** {predicted}  \n**Confidence:** {conf:.2f}\n\n**Recommended steps:**\n{bullet}"
        else:
            answer = f"**Category:** {predicted}  \n**Confidence:** {conf:.2f}"

    st.session_state.chat.append(("assistant", answer))

for role, msg in st.session_state.chat:
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(msg)
