from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from scipy.sparse import hstack

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "svm_model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "tfidf_vectorizer.pkl"
WEB_PAGE_PATH = PROJECT_ROOT / "frontend" / "index.html"

# Scores this close to 0 are reported as borderline
BORDERLINE_SCORE = 0.25

# How many words to list as signals in each direction
MAX_SIGNALS = 6

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
vocabulary = vectorizer.get_feature_names_out()

print("ML model loaded successfully!")
print("TF-IDF vectorizer loaded successfully!")

app = FastAPI(
    title="Fake Job Post Detection API",
    description="Fake job posting detection using TF-IDF and a linear SVM",
    version="1.1.0"
)

RequiredText = Annotated[str, StringConstraints(max_length=50_000, pattern=r"\S")]
OptionalText = Annotated[str, StringConstraints(max_length=50_000)]
YesNo = Annotated[int, Field(ge=0, le=1)]


class JobPosting(BaseModel):
    title: Annotated[str, StringConstraints(max_length=500, pattern=r"\S")]
    company_profile: OptionalText = ""
    description: RequiredText
    requirements: OptionalText = ""
    benefits: OptionalText = ""
    telecommuting: YesNo = 0
    has_company_logo: YesNo = 0
    has_questions: YesNo = 0


class Prediction(BaseModel):
    prediction: str
    prediction_code: int
    score: float
    borderline: bool
    fake_signals: list[str]
    real_signals: list[str]


def build_features(job: JobPosting):
    """Build the same columns, in the same order, as feature_engineering.py."""
    combined_text = " ".join([
        job.title,
        job.company_profile,
        job.description,
        job.requirements,
        job.benefits
    ])
    X_text = vectorizer.transform([combined_text])

    X_numeric = np.array([[
        len(job.title),
        len(job.description),
        len(job.requirements),
        len(job.benefits),
        len(job.company_profile),
        job.telecommuting,
        job.has_company_logo,
        job.has_questions,
        len(job.description.split()),
        len(job.title.split()),
        len(job.requirements.split()),
        len(job.benefits.split()),
        len(job.company_profile.split())
    ]], dtype=float)

    return hstack([X_text, X_numeric], format="csr")


def word_signals(X):
    """Return the words that pushed this post most towards fake and towards real."""
    X_text = X[:, :len(vocabulary)].tocoo()
    # The scaling step puts the numeric columns first, so the words come last
    word_weights = model[-1].coef_[0][-len(vocabulary):]
    pushes = sorted(
        (value * word_weights[column], vocabulary[column])
        for column, value in zip(X_text.col, X_text.data)
    )
    real = [str(word) for push, word in pushes[:MAX_SIGNALS] if push < 0]
    fake = [str(word) for push, word in reversed(pushes[-MAX_SIGNALS:]) if push > 0]
    return fake, real


@app.get("/", include_in_schema=False)
def web_page():
    return FileResponse(WEB_PAGE_PATH)


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict_job(job: JobPosting) -> Prediction:
    X = build_features(job)

    # Above 0 is fake, the same rule model.predict() uses
    score = float(model.decision_function(X)[0])
    is_fake = score > 0
    fake_signals, real_signals = word_signals(X)

    return Prediction(
        prediction="FAKE" if is_fake else "REAL",
        prediction_code=int(is_fake),
        score=round(score, 4),
        borderline=abs(score) < BORDERLINE_SCORE,
        fake_signals=fake_signals,
        real_signals=real_signals
    )
