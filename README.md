# atomcamp MLOps

We train a small model that reads a movie review and says whether it is positive or negative. Session 1
makes it **reproducible**: anyone can rebuild exactly the same model, at any time. Session 2 **automates**
it: GitHub trains and checks every new model, and an API serves the version you release.

The model is simple on purpose (it trains in a few seconds). The course is about everything around it.

**Session 1: versioned, reproducible models**

| Step | Idea | Files |
|---|---|---|
| 1 | A notebook gives a different result every run; a script with fixed settings gives the same result | `notebooks/sentiment_baseline.ipynb`, `train.py`, `params.yaml` |
| 2 | Try several settings, record every run, keep the best | `sweep.py`, Trackio |
| 3 | Publish the model **and the data it was trained on**, as linked versions (v1, v2, …) | `push_to_hub.py` |
| 4 | Train on more data and publish v2 | `push_to_hub.py` |
| 5 | Rebuild any model version and get exactly the same result | `reproduce.py` |

**Session 2: a pipeline, an API, release and roll back**

| Step | Idea | Files |
|---|---|---|
| 6 | Serve one model version as an API | `app/main.py`, `app/release.yaml` |
| 7 | Put the API on the internet | Vercel |
| 8 | A quality gate: publish a model only if it is good enough | `gate.py` |
| 9 | A pipeline: GitHub trains, checks and publishes every change for you | `.github/workflows/pipeline.yml` |
| 10 | Release a new version, and roll back | `app/release.yaml` |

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

## Step 4: train on more data, publish v2

In `params.yaml`, change `train_fraction: 0.5` to `1.0` (all the training reviews), then:

```bash
python sweep.py          # best: C=1.0, val accuracy 0.7486
python push_to_hub.py    # data v2 + model v2
```

On the model page, switch between `v1` and `v2` in the branch dropdown. Each model card shows its data, its `C`
and its accuracy:

| model | training reviews | C | val acc | test acc |
|---|---|---|---|---|
| v1 | 4,265 | 10.0 | 0.7364 | 0.7373 |
| v2 | 8,530 | 1.0 | 0.7486 | 0.7852 |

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

## Step 6: serve one model version as an API

`app/main.py` is a small [FastAPI](https://fastapi.tiangolo.com) app. When it starts, it downloads the model
version named in `app/release.yaml` from the Hub, then answers requests with it. Put your username and the
version to serve in `app/release.yaml`:

```yaml
model_repo: <your-username>/sentiment-model
model_version: v2
```

Run it on your own computer:

```bash
cd app
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and try `/predict`, or open
[http://127.0.0.1:8000/predict?review=A warm, funny and moving film.](http://127.0.0.1:8000/predict?review=A%20warm,%20funny%20and%20moving%20film.):

```
{"review": "A warm, funny and moving film.", "sentiment": "positive", "confidence": 0.93, "model_version": "v2"}
```

Press Ctrl+C to stop it, then `cd ..` back to the project folder.

## Step 7: put the API on the internet (Vercel)

First put your copy of this project on GitHub: create an **empty** repository on github.com (no README, no
licence), then:

```bash
git add app/release.yaml
git commit -m "Serve model v2"
git remote set-url origin https://github.com/<your-github-user>/<your-repo>.git
git push -u origin main
```

Then:

1. Sign up at [vercel.com](https://vercel.com) with your GitHub account (the free **Hobby** plan).
2. **Add New → Project**, and import your repository.
3. Set **Root Directory** to `app`, then click **Deploy**.

Vercel gives you an address like `https://<your-project>.vercel.app`. Open it: it says which version it serves.
`/docs` and `/predict` work as on your computer. From now on, every push to GitHub updates it.

## Step 8: a quality gate

Before a model is published, `gate.py` checks that it is good enough: at least `min_val_accuracy` (in
`params.yaml`), and better than the model in production (named in `app/release.yaml`).

```bash
python sweep.py
python gate.py
```

```
New model:         val accuracy 0.7486
Minimum required:  val accuracy 0.73
In production:     val accuracy 0.7486 (model v2)
FAILED: not better than the model in production. Not publishing.
```

The same settings give the same model as v2, so there is nothing to publish.

## Step 9: a pipeline on GitHub

`.github/workflows/pipeline.yml` tells GitHub to do Session 1's steps for you, on GitHub's computers, every
time you push a change to the settings or the training code: install the packages, `sweep.py`, `gate.py`, and
`push_to_hub.py` only if the gate passes.

It needs your Hugging Face token to publish. On GitHub, open your repository's **Settings → Secrets and
variables → Actions → New repository secret**, name it `HF_TOKEN`, and paste a **write** token.

Now try values of `C` between 1 and 10. In `params.yaml`:

```yaml
train_fraction: 1.0
C_to_try: [1.0, 2.0, 5.0]
```

```bash
git commit -am "Try C between 1 and 10"
git push
```

Watch it in your repository's **Actions** tab. The sweep finds `C=2.0` (val accuracy 0.7523), the gate passes
(better than v2), and the pipeline publishes **data v3 + model v3**.

Now push a bad setting, `C_to_try: [0.01]`. The sweep's best is 0.7083, the gate fails ("below the minimum"),
the run turns red, and nothing is published. Production is not touched.

## Step 10: release and roll back

The pipeline publishes models; it does not put them in production. You decide that, in `app/release.yaml`.

**Release v3:** change `model_version: v2` to `v3`, then:

```bash
git commit -am "Release model v3"
git push
```

Vercel deploys the change in about a minute, and the API's address now says `v3`.

**Roll back:** v3 has a problem? Undo the last commit and push:

```bash
git revert HEAD --no-edit
git push
```

A minute later the API serves v2 again. The git history of `app/release.yaml` is the list of every release.

## Files

```
notebooks/sentiment_baseline.ipynb   the "before" notebook
params.yaml                          the settings: data, C, the values of C to try, the quality gate's minimum
train.py                             trains once, scores, saves to model/, records the run in Trackio
sweep.py                             trains with each value of C and keeps the best one
push_to_hub.py                       publishes the model and its data to the Hub as the next version
reproduce.py                         rebuilds a model version from its data and settings, checks the result
gate.py                              the quality gate: is the new model good enough to publish?
.github/workflows/pipeline.yml       the pipeline: train, gate and publish on GitHub, on every push
app/main.py                          the API
app/release.yaml                     which model version is in production
app/requirements.txt                 what Vercel installs to run the API
requirements.txt                     the exact version of every package
```

## Free or paid accounts?

Everything here works on free accounts.

- **Hugging Face:** your dataset copy is public, and on a free account the Hub's Dataset Viewer only works for
  public datasets. The Hub limits how often you can download, and anonymous users share one limit per network,
  so log in with `hf auth login`.
- **GitHub Actions:** free on public repositories. Private repositories on the Free plan get 2,000 minutes a
  month; one pipeline run takes a few minutes.
- **Vercel Hobby:** free for personal, non-commercial projects. It cannot deploy a *private* repository owned by
  a GitHub organization (a repository in your personal account is fine). Its one-click "Instant Rollback" only
  goes back to the previous deployment (Pro: any deployment); rolling back with git, as in Step 10, works on
  every plan.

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
| The API fails to start: `HTTP Error 401` or `404` | `app/release.yaml` names a model or version that does not exist on the Hub |
| The pipeline fails at "Publish": 401 | add the `HF_TOKEN` secret (Step 9), with a **write** token |
| The pipeline did not start | it runs only when `params.yaml`, `train.py` or `sweep.py` change; or use **Actions → Run workflow** |
| Vercel shows the old version | wait a minute after the push, or check the **Deployments** tab for a failed build |
