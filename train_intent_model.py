import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Sample training data: intent, text
training_data = [
    ("count", "How many Ramdisk issues are there?"),
    ("count", "Number of vCenter incidents last week"),
    ("count", "Give me the count of vSAN problems"),
    ("count", "Show total ICMs for NSX"),
    ("count", "What is the volume of Cluster failures?"),

    ("resolve", "How to resolve Ramdisk var is full?"),
    ("resolve", "Fix vCenter down issue"),
    ("resolve", "Resolution steps for HCX tunnel failure"),
    ("resolve", "How do I solve LDAP authentication error?"),
    ("resolve", "Steps to fix ESXi host replacement failed"),

    ("classify", "Ramdisk var is full"),
    ("classify", "vCenter is down and cannot login"),
    ("classify", "Cluster scale up failed"),
    ("classify", "Unable to access HCX"),
    ("classify", "Elastic SAN storage issue"),
]

df = pd.DataFrame(training_data, columns=["intent", "text"])

# Pipeline: TF-IDF over char n-grams + Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3,5))),
    ("clf", LogisticRegression(max_iter=200))
])

pipeline.fit(df["text"], df["intent"])
joblib.dump(pipeline, "intent_model.joblib")
print("Intent model trained and saved as intent_model.joblib")
