"""Generate a synthetic salary dataset for the notebook.

The data is made up: salaries follow simple, realistic-looking rules plus noise,
so the notebook runs end to end with no download. Swap in a real CSV with the
same columns (or edit the notebook's FEATURES list) to train on real data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 2000
OUT = Path(__file__).resolve().parents[1] / "data" / "salaries.csv"

JOB_TITLES = {  # base annual salary in PHP
    "Junior Developer": 360_000,
    "Software Engineer": 600_000,
    "Senior Software Engineer": 1_100_000,
    "Data Analyst": 480_000,
    "Data Scientist": 850_000,
    "ML Engineer": 1_000_000,
    "QA Engineer": 450_000,
    "DevOps Engineer": 900_000,
    "Product Manager": 1_200_000,
    "UI/UX Designer": 520_000,
}
EDUCATION = {"Vocational": 0.90, "Bachelor's": 1.00, "Master's": 1.12, "PhD": 1.22}
LOCATION = {"Metro Manila": 1.15, "Cebu": 1.00, "Davao": 0.92, "Naga": 0.85, "Remote (Foreign)": 1.60}
COMPANY_SIZE = {"Startup": 0.95, "SME": 1.00, "Enterprise": 1.12}


def main() -> None:
    rng = np.random.default_rng(SEED)
    titles = rng.choice(list(JOB_TITLES), N_ROWS)
    education = rng.choice(list(EDUCATION), N_ROWS, p=[0.10, 0.65, 0.20, 0.05])
    location = rng.choice(list(LOCATION), N_ROWS, p=[0.45, 0.20, 0.12, 0.08, 0.15])
    company = rng.choice(list(COMPANY_SIZE), N_ROWS, p=[0.30, 0.40, 0.30])

    years = rng.gamma(shape=2.0, scale=2.5, size=N_ROWS).clip(0, 25).round(1)
    junior = titles == "Junior Developer"
    years[junior] = rng.uniform(0, 2, junior.sum()).round(1)
    skills = (2 + years * 0.4 + rng.poisson(2, N_ROWS)).clip(1, 15).astype(int)
    certs = rng.poisson(0.3 + years / 10).clip(0, 6)

    base = np.array([JOB_TITLES[t] for t in titles], dtype=float)
    salary = (
        base
        * np.array([EDUCATION[e] for e in education])
        * np.array([LOCATION[l] for l in location])
        * np.array([COMPANY_SIZE[c] for c in company])
        * (1 + 0.06 * np.minimum(years, 15) + 0.01 * np.maximum(years - 15, 0))
        * (1 + 0.015 * skills + 0.02 * certs)
        * rng.lognormal(0, 0.12, N_ROWS)
    )

    df = pd.DataFrame({
        "job_title": titles,
        "years_experience": years,
        "education": education,
        "location": location,
        "company_size": company,
        "num_skills": skills,
        "certifications": certs,
        "annual_salary_php": (salary / 1000).round() * 1000,
    })
    # A few missing values so the cleaning step has something to do.
    for col in ["education", "num_skills"]:
        df.loc[rng.choice(N_ROWS, 30, replace=False), col] = np.nan

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()
