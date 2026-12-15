"""Publish the trained model (the model/ folder) and the exact data it was trained on to your Hugging Face
account, as the next version (v1, v2, ...). Model v1 is trained on data v1, model v2 on data v2, and so on.

Run:  python sweep.py           (or python train.py)
      python push_to_hub.py
"""

import json

import yaml
from huggingface_hub import HfApi

from train import load_data

api = HfApi()
user = api.whoami()["name"]
model_repo = f"{user}/sentiment-model"
data_repo = f"{user}/rotten-tomatoes-course"
api.create_repo(model_repo, exist_ok=True)

# The next version number: v1, v2, v3, ...
version = f"v{len(api.list_repo_refs(model_repo).tags) + 1}"

with open("model/params.yaml") as f:
    params = yaml.safe_load(f)
with open("model/metrics.json") as f:
    metrics = json.load(f)

# 1. The data: publish exactly the data this model was trained on, with the same version number
data = load_data(params)
data.push_to_hub(data_repo, commit_message=f"Data {version}: {metrics['train_reviews']} training reviews")
api.create_tag(data_repo, tag=version, repo_type="dataset")
print(f"Published data {version}: https://huggingface.co/datasets/{data_repo}/tree/{version}")

# 2. The model card: the page people see on the Hub.
#    "datasets:" at the top links the model to its dataset on the Hub, in both directions.
card = f"""---
datasets:
- {data_repo}
---

# Sentiment model {version}

Says whether a movie review is positive or negative (TF-IDF + logistic regression).

| | |
|---|---|
| Trained on | [{data_repo}, version {version}](https://huggingface.co/datasets/{data_repo}/tree/{version}) ({metrics['train_reviews']} reviews) |
| C | {params['C']} |
| Validation accuracy | {metrics['val_accuracy']} |
| Test accuracy | {metrics['test_accuracy']} |

Rebuild this exact model: `python reproduce.py {version}`
"""
with open("model/README.md", "w") as f:
    f.write(card)

# 3. The model
api.upload_folder(folder_path="model", repo_id=model_repo, commit_message=f"Model {version}")
api.create_tag(model_repo, tag=version)
print(f"Published model {version}: https://huggingface.co/{model_repo}/tree/{version}")
