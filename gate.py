"""Quality gate: stop the pipeline unless the new model is good enough to publish.

Run:  python sweep.py
      python gate.py

The new model (in model/) must:
  1. reach min_val_accuracy, set in params.yaml
  2. be better than the model in production, named in app/release.yaml
If it is not, this script ends with an error, and GitHub Actions stops before publishing anything.
"""

import json
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

import yaml

with open("model/metrics.json") as f:
    new = json.load(f)
with open("params.yaml") as f:
    params = yaml.safe_load(f)
with open("app/release.yaml") as f:
    release = yaml.safe_load(f)

# The results of the model in production, from the Hub
url = f"https://huggingface.co/{release['model_repo']}/resolve/{release['model_version']}/metrics.json"
try:
    production = json.load(urlopen(url))
except HTTPError:
    production = None  # nothing in production yet

print(f"New model:         val accuracy {new['val_accuracy']}")
print(f"Minimum required:  val accuracy {params['min_val_accuracy']}")
if production:
    print(f"In production:     val accuracy {production['val_accuracy']} (model {release['model_version']})")
else:
    print("In production:     nothing yet")

if new["val_accuracy"] < params["min_val_accuracy"]:
    sys.exit("FAILED: below the minimum. Not publishing.")
if production and new["val_accuracy"] <= production["val_accuracy"]:
    sys.exit("FAILED: not better than the model in production. Not publishing.")
print("PASSED: good enough to publish.")
