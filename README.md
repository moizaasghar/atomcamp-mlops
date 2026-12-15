# atomcamp MLOps: Session 1

We train a small model that reads a movie review and says whether it is positive or negative. Then we make it
**reproducible**: anyone can rebuild exactly the same model, at any time.

The model is simple on purpose (it trains in a few seconds). The session is about everything around it.

| Step | Idea | Files |
|---|---|---|
| 1 | A notebook gives a different result every run; a script with fixed settings gives the same result | `notebooks/sentiment_baseline.ipynb`, `train.py`, `params.yaml` |
| 2 | Try several settings, record every run, keep the best | `sweep.py`, Trackio |
| 3 | Publish the model **and the data it was trained on**, as linked versions (v1, v2, …) | `push_to_hub.py` |
| 4 | Train on more data, publish v2, and compare the versions | `compare_versions.py` |
| 5 | Rebuild any model version and get exactly the same result | `reproduce.py` |

## Setup (once)

You need **Python 3.12**, **Git**, **VS Code** (with the Python and Jupyter extensions) and a free
[Hugging Face](https://huggingface.co/join) account.

**bash** (macOS, Linux, or Git Bash on Windows):

```bash
git clone <repo URL>
cd atomcamp-mlops
python3.12 -m venv .venv            # Git Bash on Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt
```

**Windows PowerShell:**

```powershell
git clone <repo URL>
cd atomcamp-mlops
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

Then connect to Hugging Face: create a token with **write** access at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), run `hf auth login`, and paste it.

All the other commands below are the same in bash and PowerShell.

## Step 1: from notebook to script

Open `notebooks/sentiment_baseline.ipynb` in VS Code and pick `.venv` as the kernel. Click **Run All** and note
the accuracy. Click **Restart**, then **Run All** again: the accuracy changes.

Why, and how `train.py` fixes it:

| The notebook | `train.py` |
|---|---|
| splits the data at random | uses the dataset's own fixed train / validation / test split |
| loads whatever data is on the Hub today | loads one exact version, set by `data_version` in `params.yaml` |
| installs whatever package versions are newest | `requirements.txt` pins the exact version of every package |
| keeps `C` in a cell and results in comments | keeps settings in `params.yaml`, and saves results next to the model |
| saves `model_final_v2.joblib` | saves the `model/` folder: the model, its settings and its results |

`train_fraction` in `params.yaml` sets how much of the training data to use. It starts at `0.5`: half of the
training reviews.

Run the script twice:

```bash
python train.py
python train.py
```

Both runs end with the same result:

```
Result:   {'train_reviews': 4265, 'val_accuracy': 0.7223, 'test_accuracy': 0.7402}
```

Same code + same settings + same data + same packages = same model.

> **Validation and test.** Use **validation** accuracy to choose settings. Look at **test** accuracy only at
> the end, as the honest score.

## Step 2: try several settings and keep the best (Trackio)

Every run is recorded by [Trackio](https://huggingface.co/docs/trackio), with its settings and results.
`sweep.py` does **hyperparameter tuning**: it trains the model once for each value of `C` listed under
`C_to_try` in `params.yaml` (`C` is how strongly the model trusts the training data), records each run, and
keeps the one with the best **validation** accuracy:

```bash
python sweep.py
```

```
C=0.01   val accuracy 0.6304   test accuracy 0.637
C=0.1    val accuracy 0.6848   test accuracy 0.7176
C=1.0    val accuracy 0.7223   test accuracy 0.7402
C=10.0   val accuracy 0.7364   test accuracy 0.7373

Best: C=10.0 (val accuracy 0.7364). Saved to the model/ folder.
```

Notice that `C=10.0` wins on validation, but `C=1.0` is a little better on test. That is normal noise, and it is
exactly why we choose with validation and do not peek at test.

Compare all the runs in the dashboard. It opens in your browser; press Ctrl+C in the terminal to stop it.

```bash
trackio show
```

Trackio keeps everything on your own computer. To try other values, edit `C_to_try` and run the sweep again.
The values grow 10 times at each step, because `C` has an effect only when it changes a lot.

## Step 3: publish the model and its data, as version v1

The Hugging Face Hub keeps the full history of every model and dataset, like git. A **version** (`v1`, `v2`, …)
is a name for one point in that history.

```bash
python push_to_hub.py
```

This publishes two things, with the same version number:

- **data v1**: exactly the reviews the model was trained on, in `<your-username>/rotten-tomatoes-course`
- **model v1**: the `model/` folder, in `<your-username>/sentiment-model`

Open the links it prints. On the model page, the model card says which data (with a link to data v1) and
which settings made this model, and how good it is. The Hub also shows the link both ways: "Dataset used to
train" on the model page, and the model on the dataset page.

## Step 4: train on more data, publish v2, compare

In `params.yaml`, change `train_fraction: 0.5` to `1.0` (all the training reviews), then:

```bash
python sweep.py          # best: C=1.0, val accuracy 0.7486
python push_to_hub.py    # data v2 + model v2
python compare_versions.py
```

```
model   training reviews  C       val acc   test acc
v1      4265              10.0    0.7364    0.7373
v2      8530              1.0     0.7486    0.7852
```

With twice the data, model v2 is better (test accuracy up by 4.8 points), and the sweep chose a different `C`.
Because every model records its data and its settings, you can see exactly what changed.

## Step 5: rebuild a model from its version

`params.yaml` now says `1.0`. Can we still get model `v1` back?

```bash
python reproduce.py v1
```

```
Rebuilding model v1 on data v1 (4265 training reviews) with C=10.0
Published: {'train_reviews': 4265, 'val_accuracy': 0.7364, 'test_accuracy': 0.7373}
Rebuilt:   {'train_reviews': 4265, 'val_accuracy': 0.7364, 'test_accuracy': 0.7373}
Same result: model v1 is reproducible.
```

It downloads data v1 and model v1's settings from the Hub (not what `params.yaml` says today), trains again,
and compares the results.

**A model is reproducible when you keep:** the code (git), the settings (`params.yaml`), the exact data (a data
version), and the package versions (`requirements.txt`).

## Files

```
notebooks/sentiment_baseline.ipynb   the "before" notebook
params.yaml                          the settings: which data, how much of it, C, and the values of C to try
train.py                             trains once, scores, saves to model/, records the run in Trackio
sweep.py                             trains with each value of C and keeps the best one
push_to_hub.py                       publishes the model and its data to the Hub as the next version
compare_versions.py                  shows all model versions side by side
reproduce.py                         rebuilds a model version from its data and settings, checks the result
requirements.txt                     the exact version of every package
```

## Free or paid Hugging Face account?

Everything here works on a **free** account. Your dataset copy is public, and on a free account the Hub's
Dataset Viewer only works for public datasets. The Hub also limits how often you can download, and anonymous
users share one limit per network, so log in with `hf auth login` (important when many people share one network).

The original dataset ([cornell-movie-review-data/rotten_tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes))
states no licence; use your copy for learning.

## Troubleshooting

| Problem | Fix |
|---|---|
| PowerShell: `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass`, then activate again |
| `.venv` is not in the notebook's kernel list | in VS Code, open the `atomcamp-mlops` folder itself (File → Open Folder) |
| A warning that your machine "does not support symlinks" (Windows) | harmless; ignore it |
| `LocalTokenNotFoundError` or "not logged in" | `hf auth login` |
| 401 or 403 when publishing | your token is read-only: create a **write** token and run `hf auth login` again |
| `push_to_hub.py`: `model/params.yaml` not found | run `python sweep.py` (or `python train.py`) first |
| `git status` shows the notebook as changed | VS Code saved its outputs: `git restore notebooks/sentiment_baseline.ipynb` |
