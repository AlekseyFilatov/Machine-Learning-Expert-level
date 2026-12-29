import json
import os
import urllib.parse
import urllib.request

PORT = os.getenv("PORT", "8000")
sample = {
    "age": 63,
    "sex": 1,
    "cp": 3,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 0,
    "ca": 0,
    "thal": 1,
}
query = urllib.parse.urlencode(sample)
url = f"http://127.0.0.1:{PORT}/predict?{query}"

with urllib.request.urlopen(url) as resp:
    print("Status:", resp.status)
    print(json.dumps(json.loads(resp.read().decode()), indent=2, ensure_ascii=False))
