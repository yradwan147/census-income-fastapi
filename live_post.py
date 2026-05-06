"""POST a real census record to the running API.
Used as the live-API evidence the project rubric asks for.

Run locally:
    python live_post.py http://127.0.0.1:8000
Or against the deployed instance:
    python live_post.py https://<your-render-or-heroku-app>.onrender.com
"""
import sys

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

PAYLOAD = {
    "age": 52, "workclass": "Self-emp-inc", "fnlgt": 287927,
    "education": "HS-grad", "education-num": 9,
    "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Wife", "race": "White", "sex": "Female",
    "capital-gain": 15024, "capital-loss": 0, "hours-per-week": 40,
    "native-country": "United-States",
}

print(f"GET  {URL}/")
r = requests.get(f"{URL}/", timeout=15)
print(f"  {r.status_code}: {r.text}")

print(f"POST {URL}/predict")
r = requests.post(f"{URL}/predict", json=PAYLOAD, timeout=15)
print(f"  {r.status_code}: {r.text}")
