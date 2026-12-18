# Salary Prediction

Two Jupyter notebooks that predict salary with scikit-learn:

1. **`salary_prediction_real_data.ipynb`**: real data. 607 data/AI job salaries (USD, 2020–2022) from the public [Data Science Job Salaries](https://huggingface.co/datasets/hugginglearners/data-science-job-salaries) dataset (ai-jobs.net, CC0).
2. **`salary_prediction.ipynb`**: synthetic data. Annual salary in PHP from job title, experience, education, location, company size, skills and certifications.

## What's inside

| Path | What it is |
|---|---|
| `notebooks/salary_prediction_real_data.ipynb` | Real-data notebook: explore → clean → compare models against a baseline → evaluate → explain → save → predict |
| `data/ds_salaries.csv` | Real dataset, 607 rows (CC0 1.0) |
| `models/salary_model_real.joblib` | Model trained on the real data |
| `notebooks/salary_prediction.ipynb` | The full workflow: explore → clean → compare 3 models → evaluate → explain → save → predict |
| `data/salaries.csv` | 2,000 rows of **synthetic** data (see below) |
| `scripts/generate_data.py` | Regenerates the synthetic dataset |
| `models/salary_model.joblib` | The trained model, ready to load |

## Results: real data

| Model | CV MAE | CV R² |
|---|---|---|
| Ridge (linear, log target) | $32,413 | 0.502 |
| Gradient Boosting | $34,210 | 0.462 |
| Random Forest | $34,687 | 0.450 |
| Baseline (always the median) | $53,068 | -0.030 |

Test set: R² 0.44, median error about 21%. Real salaries are noisy; country and experience level matter most.

## Results: synthetic data

| Model | CV MAE | CV R² |
|---|---|---|
| Ridge (linear, log target) | ₱120,954 | 0.930 |
| Gradient Boosting | ₱131,155 | 0.919 |
| Random Forest | ₱156,032 | 0.873 |

On the held-out test set, the best model gets R² = 0.91 with a median error of about 9%.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Use the saved model

```python
import joblib, pandas as pd

model = joblib.load("models/salary_model.joblib")
person = pd.DataFrame([{
    "job_title": "Software Engineer", "years_experience": 2, "education": "Bachelor's",
    "location": "Cebu", "company_size": "SME", "num_skills": 6, "certifications": 1,
}])
print(model.predict(person))  # annual salary in PHP
```

## About the data

**Real:** `data/ds_salaries.csv` comes from the Kaggle dataset `ruchi798/data-science-job-salaries`, mirrored on Hugging Face, collected by ai-jobs.net and released under CC0 1.0. It covers mostly US-based data/AI jobs from 2020–2022, so it is not a guide to Philippine salaries.

**Synthetic:** 
`data/salaries.csv` is made up. It follows simple rules (role, experience, location and so on, plus random noise) so the notebook runs with no download. **Its predictions are not real salary advice.** To train on real data, replace the CSV with one that has the same columns, or edit the column lists in section 3 of the notebook.
