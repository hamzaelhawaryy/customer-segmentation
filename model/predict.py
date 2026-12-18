import os
import json
import joblib
import numpy as np
import pandas as pd

from model.preprocess import FEATURES, scale

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "Mall_Customers.csv")

_cache = {}


def load_artifacts():
    """Load the saved scaler, K-Means model and the segment descriptions (only once)."""
    if not _cache:
        _cache["scaler"] = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
        _cache["kmeans"] = joblib.load(os.path.join(BASE_DIR, "kmeans.pkl"))
        with open(os.path.join(BASE_DIR, "cluster_info.json"), encoding="utf-8") as f:
            _cache["info"] = json.load(f)
    return _cache["scaler"], _cache["kmeans"], _cache["info"]


def inference(data):
    """
    data: a dict (one customer) or a DataFrame (many customers) with the columns:
          Age, Annual Income (k$), Spending Score (1-100)
    returns: a list of dicts, one per customer.
    """
    scaler, kmeans, info = load_artifacts()

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    x = scale(data, scaler)
    labels = kmeans.predict(x)
    dist = kmeans.transform(x)  # distance from each customer to each cluster center

    # K-Means has no probabilities, so we turn distances into a simple "closeness %"
    closeness = (1 / (dist + 1e-9))
    closeness = closeness / closeness.sum(axis=1, keepdims=True) * 100

    results = []
    for i, label in enumerate(labels):
        c = info[str(label)]
        results.append({
            "cluster": int(label),
            "segment": c["name"],
            "description": c["description"],
            "action": c["action"],
            "confidence": float(closeness[i, label]),
            "all_scores": {info[str(j)]["name"]: float(closeness[i, j]) for j in range(len(info))},
        })
    return results


def get_clustered_data():
    """The original dataset with a 'Cluster' and 'Segment' column (used for the plots)."""
    df = pd.read_csv(DATA_PATH)
    res = inference(df)
    df["Cluster"] = [r["cluster"] for r in res]
    df["Segment"] = [r["segment"] for r in res]
    return df


def get_cluster_info():
    return load_artifacts()[2]
