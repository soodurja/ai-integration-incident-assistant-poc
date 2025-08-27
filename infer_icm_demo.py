import sys
import json
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "icm_classifier_logreg.joblib"
VECTORIZER_PATH = "icm_tfidf_vectorizer.joblib"
DATASET_CSV = "icm_training_dataset.csv"
TSG_MAP_JSON = "tsg_map.json"

def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    df = pd.read_csv(DATASET_CSV)
    with open(TSG_MAP_JSON, "r", encoding="utf-8") as f:
        tsg_map = json.load(f)
    # Build similarity matrix
    tfidf_matrix = vectorizer.transform(df["ICM Description"])
    return model, vectorizer, df, tfidf_matrix, tsg_map

def infer_icm(text, model, vectorizer, df, tfidf_matrix, tsg_map, top_k=3, sim_threshold=0.30):
    x_vec = vectorizer.transform([text])
    proba = model.predict_proba(x_vec)[0]
    classes = model.classes_
    best_idx = proba.argmax()
    predicted = classes[best_idx]
    confidence = float(proba[best_idx])

    sims = cosine_similarity(x_vec, tfidf_matrix)[0]
    mask = (df["Category"] == predicted).values
    sims_pred = sims[mask]
    texts_pred = df.loc[mask, "ICM Description"].values

    similar_count = int((sims_pred >= sim_threshold).sum())
    top_idx = sims_pred.argsort()[-top_k:][::-1]
    examples = [{"text": str(texts_pred[i]), "similarity": float(round(sims_pred[i], 3))} for i in top_idx]

    tsg_links = tsg_map.get(predicted, [])
    return {
        "predicted_category": predicted,
        "confidence": round(confidence, 3),
        "similar_count": similar_count,
        "top_similar_examples": examples,
        "tsg_links": tsg_links
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer_icm_demo.py \"<your ICM description text>\"")
        sys.exit(1)
    text = sys.argv[1]
    model, vectorizer, df, tfidf_matrix, tsg_map = load_artifacts()
    result = infer_icm(text, model, vectorizer, df, tfidf_matrix, tsg_map)
    print(json.dumps(result, indent=2))
