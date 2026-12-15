"""Train the model with each value of C listed in params.yaml (C_to_try), record every run in Trackio,
and keep the best one.

Run:  python sweep.py
Then: python push_to_hub.py      (publishes the best model)
"""

import yaml

from train import load_data, record_in_trackio, save, train

with open("params.yaml") as f:
    params = yaml.safe_load(f)
data = load_data(params)

best_metrics = None
for C in params["C_to_try"]:
    run_params = params.copy()
    run_params["C"] = C
    model, metrics = train(run_params, data)
    record_in_trackio(run_params, metrics)
    print(f"C={C:<6} val accuracy {metrics['val_accuracy']}   test accuracy {metrics['test_accuracy']}")

    # Choose by validation accuracy. The test set stays untouched until the very end.
    if best_metrics is None or metrics["val_accuracy"] > best_metrics["val_accuracy"]:
        best_model, best_params, best_metrics = model, run_params, metrics

save(best_model, best_params, best_metrics)
print(f"\nBest: C={best_params['C']} (val accuracy {best_metrics['val_accuracy']}). Saved to the model/ folder.")
print("Publish it with: python push_to_hub.py")
