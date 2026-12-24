# Fake Job Post Detection

Checks whether a job post looks real or fake. A linear SVM reads the text of the post (TF-IDF) along with text lengths and a few yes/no details, and a small web page lets you paste in a post and see the result.

## Set up

Needs Python 3.11. Create the environment outside OneDrive, because OneDrive can turn its thousands of files online-only and make Python extremely slow.

```powershell
python -m venv "$HOME\venvs\fake-job-detection"
& "$HOME\venvs\fake-job-detection\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

## Run the web page

From the project folder, with the environment activated:

```powershell
python -m uvicorn app.main:app --app-dir backend --port 8000
```

Open http://localhost:8000. The API documentation is at http://localhost:8000/docs.

## API

`POST /predict` needs `title` and `description`. `company_profile`, `requirements` and `benefits` are optional text, and `telecommuting`, `has_company_logo` and `has_questions` are 0 or 1.

| Response field | Meaning |
|---|---|
| `prediction` | `FAKE` or `REAL` |
| `prediction_code` | 1 for fake, 0 for real |
| `score` | Above 0 is fake. This is not a probability. |
| `borderline` | `true` when the score is within 0.25 of 0 |
| `fake_signals`, `real_signals` | Words that pushed the score most in each direction |

`GET /health` reports whether the server is up.

## Train the model again

Put the dataset at `data/fake_job_postings.csv`, then run these from the project folder:

```powershell
python clean_data.py
python eda.py
python feature_engineering.py
```

`eda.py` is optional and only prints analysis. `feature_engineering.py` trains three models and overwrites `svm_model.pkl` and `tfidf_vectorizer.pkl`. Restart the server afterwards.

## Results

The dataset has 17,880 posts, of which 866 (4.84%) are fake. Scores are for the fake class on a 20% test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.958 | 0.541 | 0.919 | 0.681 |
| Random Forest | 0.977 | 0.864 | 0.624 | 0.725 |
| **Linear SVM (used)** | 0.979 | 0.750 | 0.850 | **0.797** |

Accuracy says little here: calling every post real would already score about 95%.

Some posts appear more than once with identical text. All copies are kept on the same side of the split, so no test post has the same text as a training post. Across five different splits, the SVM averaged 0.749 precision, 0.850 recall and 0.796 F1 (F1 ranged from 0.790 to 0.803).

### Limitations

- About 1 in 4 posts flagged as fake are real, and about 15% of fake posts are missed. Treat the result as a hint, not proof.
- Only identical posts are grouped. Reworded copies of the same post can still be on both sides of the split, which may make the scores slightly optimistic.
- The SVM was chosen using the same test set it is scored on.

## Tests

```powershell
python -m unittest discover tests -v
```

## Files

| Path | Purpose |
|---|---|
| `inspect_data.py`, `clean_data.py`, `eda.py` | Look at, clean and analyse the dataset |
| `feature_engineering.py` | Build features, then train, compare and save the model |
| `backend/app/main.py` | API and web server |
| `frontend/index.html` | Web page |
| `tests/test_api.py` | Automated tests |
| `model_backup/` | The model files from before the training fixes |

## Author

Made by [patan-nafisa](https://github.com/patan-nafisa).
