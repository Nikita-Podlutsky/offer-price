import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def predict(data, catboost, text_model):
    cat_scores = catboost.predict_proba(data["features"])[:, 1]
    text_scores = text_model.predict_proba(data["short_texts"])[:, 1]
    return 0.7 * cat_scores + 0.3 * text_scores


def train_baseline(train, val, test):
    catboost = CatBoostClassifier(
        iterations=550,
        depth=7,
        learning_rate=0.075,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    text_model = make_pipeline(
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=5,
            sublinear_tf=True,
            dtype=np.float32,
        ),
        LogisticRegression(C=20, solver="liblinear", max_iter=150, random_state=42),
    )
    catboost.fit(train["features"], train["labels"])
    text_model.fit(train["short_texts"], train["labels"])
    return predict(val, catboost, text_model), predict(test, catboost, text_model)
