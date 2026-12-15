"""Rebuild a published model version from its own data and settings, and check the result is the same.

Run:  python reproduce.py v1
"""

import json
import sys

import yaml
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from train import train

version = sys.argv[1]
user = HfApi().whoami()["name"]
model_repo = f"{user}/sentiment-model"
data_repo = f"{user}/rotten-tomatoes-course"

# The settings and the results that were published with this model version
with open(hf_hub_download(model_repo, "params.yaml", revision=version)) as f:
    params = yaml.safe_load(f)
with open(hf_hub_download(model_repo, "metrics.json", revision=version)) as f:
    published = json.load(f)

# The exact data this model version was trained on, published with the same version number
data = load_dataset(data_repo, revision=version)

print(f"Rebuilding model {version} on data {version} ({len(data['train'])} training reviews) with C={params['C']}")
model, rebuilt = train(params, data)

print("Published:", published)
print("Rebuilt:  ", rebuilt)
if rebuilt == published:
    print(f"Same result: model {version} is reproducible.")
else:
    print("Different result!")
