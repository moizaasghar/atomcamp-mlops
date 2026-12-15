"""Show every published model version side by side.

Run:  python compare_versions.py
"""

import json

import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

disable_progress_bars()  # no download bars, so the table stays readable

api = HfApi()
repo = f"{api.whoami()['name']}/sentiment-model"
count = len(api.list_repo_refs(repo).tags)

print(f"{'model':<8}{'training reviews':<18}{'C':<8}{'val acc':<10}{'test acc'}")
for number in range(1, count + 1):
    version = f"v{number}"
    with open(hf_hub_download(repo, "params.yaml", revision=version)) as f:
        params = yaml.safe_load(f)
    with open(hf_hub_download(repo, "metrics.json", revision=version)) as f:
        metrics = json.load(f)
    print(f"{version:<8}{metrics['train_reviews']:<18}{params['C']:<8}{metrics['val_accuracy']:<10}{metrics['test_accuracy']}")
