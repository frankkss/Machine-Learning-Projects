# Salary Prediction

A Jupyter notebook that predicts annual salary (in PHP) from job title, years of experience, education, location, company size, number of skills and certifications.

## What's inside

| Path | What it is |
|---|---|
| `notebooks/salary_prediction.ipynb` | The full workflow: explore → clean → compare 3 models → evaluate → explain → save → predict |
| `data/salaries.csv` | 2,000 rows of **synthetic** data (see below) |
| `scripts/generate_data.py` | Regenerates the synthetic dataset |
| `models/salary_model.joblib` | The trained model, ready to load |

## Results (synthetic data)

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
jupyter notebook notebooks/salary_prediction.ipynb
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

`data/salaries.csv` is made up. It follows simple rules (role, experience, location and so on, plus random noise) so the notebook runs with no download. **Its predictions are not real salary advice.** To train on real data, replace the CSV with one that has the same columns, or edit the column lists in section 3 of the notebook.
