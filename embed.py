"""Text -> 256-d unit vectors: TF-IDF, then SVD (together: LSA), then L2-normalize."""
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

MODEL_PATH = "data/embedder.joblib"


def fit(texts):
    """Fit the pipeline on the texts and save it, so queries can be embedded later."""
    model = make_pipeline(
        TfidfVectorizer(max_features=50_000, sublinear_tf=True, stop_words="english"),
        TruncatedSVD(n_components=256, random_state=0),
        Normalizer(),
    )
    model.fit(texts)
    joblib.dump(model, MODEL_PATH)
    return model


def load():
    return joblib.load(MODEL_PATH)


def embed(model, texts):
    """Texts -> float32 matrix, one unit vector per row."""
    return model.transform(texts).astype(np.float32)
