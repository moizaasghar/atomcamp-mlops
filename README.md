# atomcamp MLOps

A small, complete MLOps project. We train a model that reads a movie review and says whether it is
**positive** or **negative**. Then we do everything a team needs around that model: record every experiment,
version the data and the model, check quality automatically, serve the model as an API with a web page, and
release or roll back a version.

The model is simple on purpose (it trains in a few seconds on a laptop). The course is about everything
around it.

## What this repo is about

Training a model in a notebook works once. Then the questions start:

- Which data was it trained on? With which settings? How good was it?
- Can we build exactly the same model again?
- We tried ten settings. Which was best, and where is that model?
- How do people use the model? Which version are they using?
- A new model is worse. How do we stop it, or undo it quickly?

**MLOps** (machine learning operations) is the set of habits and tools that answers these questions. This repo
answers each one with a short script or file:

| Question | The answer in this repo |
|---|---|
| Which data and settings? | `params.yaml` names them, and every model is saved and published with them |
| The same model again? | a fixed data version + fixed settings + fixed package versions |
| Which experiment was best? | Trackio records every run; `sweep.py` keeps the best |
| Where are the models? | on the Hugging Face Hub, as versions v1, v2, v3, …, each linked to its data |
| Is a new model good enough? | `gate.py`, the quality gate |
| Who runs all of this? | GitHub Actions, on every change (`.github/workflows/pipeline.yml`) |
| How do people use it? | an API and a web page (`app/`), on Vercel |
| Which version is live, and how do we undo? | `app/release.yaml`: a release or a rollback is one git commit |

It is taught in two sessions:

- **Session 1: versioned, reproducible models** (Steps 1–4): from a notebook to a script, experiment
  tracking, and publishing linked versions of the data and the model.
- **Session 2: a pipeline, an API, release and roll back** (Steps 5–9).

## The big picture

```
 params.yaml       the settings: which data, how much of it, which values of C to try
      │
      ▼
 sweep.py          trains one model per value of C  ───────►  Trackio: every run is recorded
      │
      ▼
 model/            the best model, with its settings and its results
      │
      ▼
 gate.py           good enough to publish?  ── no ──►  stop: nothing is published
      │ yes
      ▼
 push_to_hub.py ─► Hugging Face Hub:   data vN  ◄── linked ──►  model vN
                                                                   │
 app/release.yaml  names the model version in production ──────────┤
                                                                   ▼
 app/main.py       the API: downloads that version, answers /predict  ◄──  app/index.html, the web page
      │
      ▼
 Vercel            runs the API and the web page on the internet
```

In Session 1 you run `sweep.py` and `push_to_hub.py` yourself. In Session 2, GitHub runs `sweep.py`,
`gate.py` and `push_to_hub.py` for you on every change, and you choose which version goes to production by
editing `app/release.yaml`.

## Where everything is kept

| What | Where | Versioned by |
|---|---|---|
| Code and settings | this git repository, on GitHub | git commits |
| Experiments (every training run) | Trackio, on your own computer | one entry per run |
| Data | the Hub dataset `<your-username>/rotten-tomatoes-course` | tags `v1`, `v2`, … |
| Models | the Hub model `<your-username>/sentiment-model` | tags `v1`, `v2`, … (model vN is trained on data vN) |
| Which model is in production | `app/release.yaml`, in git | git commits: the history of releases and rollbacks |
| The running API and web page | Vercel | one deployment per push to GitHub |

## Words you will see

**About the model**

| Word | What it means here |
|---|---|
| Sentiment analysis | deciding whether a text is positive or negative |
| Model | a program that learned from examples instead of being written by hand. Here it is one file, `model.joblib` |
| Training | showing the model examples with their answers (reviews marked positive or negative), so it learns the pattern |
| Dataset | the examples: 10,662 movie reviews from Rotten Tomatoes, half positive and half negative |
| Train, validation, test | three separate parts of the dataset (8,530, 1,066 and 1,066 reviews). The model learns from **train**. We compare settings on **validation**. **Test** is the final, honest score, used only at the end |
| Accuracy | the share of reviews the model gets right: 0.75 means 75% |
| Confidence | how sure the model is of one answer: from 0.5 (a coin toss) to 1 (certain) |
| TF-IDF | turns each review into numbers: which words (and pairs of words) it contains, with less weight for words that are everywhere, like "the" |
| Logistic regression | a simple model that gives each word a weight (up for positive words, down for negative ones) and adds them up |
| `C` | a setting of logistic regression: how strongly the model trusts the training data. A small `C` makes a cautious, simple model, which can **underfit** (miss real patterns). A large `C` follows the training data closely, which can **overfit** (learn noise). scikit-learn 1.10 calls `1/C` "alpha"; `train.py` converts it |
| Hyperparameter | a setting you choose before training, like `C`. The model learns its weights; you choose `C` |
| Hyperparameter tuning, sweep | training once for each candidate value of a setting, and keeping the best on validation. `sweep.py` does this |

**About MLOps**

| Word | What it means here |
|---|---|
| MLOps | the habits and tools to train, track, version, check, serve and update models reliably |
| Reproducible | the same code, settings, data and packages give exactly the same model, every time |
| Experiment tracking | recording the settings and results of every training run, so nothing is lost. Here: [Trackio](https://huggingface.co/docs/trackio) |
| Hugging Face Hub | a website ([huggingface.co](https://huggingface.co)) that stores models and datasets in git repositories |
| Version, tag | a name (`v1`, `v2`, …) for one exact point in a repository's history. A tag never moves |
| Model card | the model's page on the Hub (its `README.md`): what it is, which data and settings made it, and how good it is |
| Quality gate | an automatic check that stops a model that is not good enough. Here: `gate.py` |
| Pipeline, CI | steps that run automatically on every change. Here: GitHub Actions runs `.github/workflows/pipeline.yml` |
| Secret, token | a password for programs. The `HF_TOKEN` secret lets GitHub publish to your Hub account; GitHub keeps it hidden |
| API | a way for programs to use the model over the internet: send a review to an address, get the answer back |
| Endpoint | one address of the API, like `/predict` |
| GET, POST | two kinds of request. GET asks for something, and everything it sends is in the address (`/version`). POST sends data in the body of the request, here as JSON (`/predict`) |
| FastAPI, uvicorn | FastAPI is the Python library the API is written with. uvicorn runs it on your computer |
| Deploy | put a new version of an app on a server, so people can use it. Here: Vercel, on every push to GitHub |
| Production | the version that real users get |
| Release | putting a model version into production |
| Rollback | going back to the previous version because the new one has a problem |
| Pinned versions, lock file | `requirements.txt` lists the exact version of every package, so every computer installs the same ones |
| Virtual environment | the `.venv` folder: this project's own Python packages, kept apart from the rest of your computer |

## The files

```
atomcamp-mlops/
├── notebooks/sentiment_baseline.ipynb   the "before": a typical first notebook
├── params.yaml                          the settings
├── train.py                             trains one model
├── sweep.py                             trains one model per value of C, keeps the best
├── push_to_hub.py                       publishes the model and its data, as the next version
├── gate.py                              the quality gate
├── .github/workflows/pipeline.yml       the pipeline GitHub runs: sweep, gate, publish
├── app/
│   ├── main.py                          the API
│   ├── index.html                       the web page
│   ├── release.yaml                     which model version is in production, and when to answer neutral
│   ├── requirements.in, requirements.txt    the packages the API needs (what Vercel installs)
│   └── .python-version                  the Python version Vercel uses (3.12)
├── requirements.in, requirements.txt    the packages this project needs, and their exact versions
├── .gitignore                           what git does not keep
└── model/                               made by train.py or sweep.py (not in git)
```

### `params.yaml`: the settings

Every setting lives here, not in the code. Change a value, run the script again, and Trackio keeps both runs.

| Setting | What it does | Used by |
|---|---|---|
| `dataset` | the dataset on the Hub | `train.py` |
| `data_version` | one exact version (a commit) of that dataset, so the data cannot change under you | `train.py` |
| `train_fraction` | how much of the training data to use: `0.5` = half (4,265 reviews), `1.0` = all (8,530) | `train.py` |
| `C` | the value of `C` when you run `train.py` on its own | `train.py` |
| `C_to_try` | the values of `C` that the sweep tries | `sweep.py` |
| `min_val_accuracy` | the lowest validation accuracy the quality gate accepts | `gate.py` |

### `train.py`: train one model

Four functions, used in this order:

1. `load_data` downloads the exact dataset version and keeps `train_fraction` of the training reviews. It
   shuffles them with a fixed seed (42) first, so it picks the same reviews every time.
2. `train` builds the model (TF-IDF + logistic regression), trains it, and scores it on validation and test.
3. `record_in_trackio` records the run (its settings and results) in the Trackio project
   `atomcamp-mlops-sweep`.
4. `save` writes the `model/` folder: `model.joblib` (the model), `params.yaml` (its settings) and
   `metrics.json` (its results).

`python train.py` trains once, with the `C` in `params.yaml`. The other scripts reuse these functions.

### `sweep.py`: try several values of `C`, keep the best

Loads the data once. Then, for each value in `C_to_try`, it trains a model, records the run in Trackio, and
prints the results. It saves the model with the best **validation** accuracy to `model/`. It does not publish
anything.

### `push_to_hub.py`: publish the model and its data

Publishes what is in `model/` to your Hugging Face account, as the next version:

1. Names the two repositories after your Hub username: `<you>/sentiment-model` and
   `<you>/rotten-tomatoes-course`.
2. Finds the next version number: the number of tags the model already has, + 1 (`v1`, then `v2`, …).
3. **The data:** loads exactly the data the model was trained on (from the settings saved in
   `model/params.yaml`), uploads it to the dataset repository, and tags it with the version.
4. **The model card:** writes `model/README.md` with the data version (and a link to it), `C`, and the
   accuracy. Its `datasets:` header links the model and the dataset on the Hub, in both directions.
5. **The model:** uploads the `model/` folder and tags it with the same version.

So model v2 is always trained on data v2.

### `gate.py`: the quality gate

Reads the new model's results (`model/metrics.json`), and downloads the results of the model in production
(the version named in `app/release.yaml`) from the Hub. It passes only if the new model:

1. reaches `min_val_accuracy`, and
2. is better than the model in production (when there is one).

If not, it ends with an error. In the pipeline, that error stops everything before `push_to_hub.py`.

### `.github/workflows/pipeline.yml`: the pipeline

Instructions for GitHub Actions. When you push a change to `params.yaml`, `train.py` or `sweep.py` on `main`
(or click **Run workflow** in the **Actions** tab), GitHub starts a fresh Linux computer, and:

1. gets the code
2. installs Python 3.12
3. installs the exact packages in `requirements.txt`
4. runs `sweep.py`
5. runs `gate.py`
6. runs `push_to_hub.py`

When a step fails, the steps after it do not run. It publishes with the `HF_TOKEN` secret that you add to the
repository's settings (Step 8).

### `app/`: the API and the web page

Everything Vercel needs to run the API, and nothing for training. (In Vercel, the project's Root Directory is
`app`.)

- `release.yaml`: the model repository, and the version in production. A release or a rollback is a change to
  this file. `neutral_below` sets when the API answers "neutral" (see Step 5).
- `main.py`: when it starts, it downloads that model version from the Hub, once. Then it answers:

  | Address | What it returns |
  |---|---|
  | `/` | the web page (`index.html`) |
  | `/version` | which model version is in production |
  | `/predict` (POST) | send `{"review": "..."}`; get back positive, negative or neutral, how sure the model is, and which model version answered |
  | `/docs` | a page to try the API (FastAPI makes it) |

- `index.html`: the web page. It asks `/version` which model is live, and sends your review to `/predict` when
  you click **Classify**.
- `requirements.in`, `requirements.txt`: the packages the API needs. scikit-learn must be the same version that
  trained the model; otherwise the model may not load.
- `.python-version`: tells Vercel to use Python 3.12.

### `requirements.in` and `requirements.txt`: the packages

`requirements.in` lists the packages this project uses directly. `requirements.txt` is made from it, and pins
the exact version of every package, including the packages those packages need. So your computer, everyone
else's, and GitHub Actions all install the same versions. To change a package, edit `requirements.in`, then
make `requirements.txt` again with the command at the top of `requirements.in`.

### `notebooks/sentiment_baseline.ipynb`: the "before"

A typical first notebook. It works, but every run gives a different accuracy, and nobody could build its model
again. Step 1 compares it with `train.py`.

### `model/` (not in git)

Made by `train.py` or `sweep.py`: the model, its settings and its results. `push_to_hub.py` adds the model
card and publishes the folder. git does not keep it: models are kept on the Hub.

### `.gitignore`

The files git does not keep: `.venv/` (the packages), `model/` (published to the Hub instead), Python's
`__pycache__/`, models saved by the notebook, and `.env`.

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

## Session 1: versioned, reproducible models

| Step | Idea | Files |
|---|---|---|
| 1 | A notebook gives a different result every run; a script with fixed settings gives the same result | `notebooks/sentiment_baseline.ipynb`, `train.py`, `params.yaml` |
| 2 | Try several settings, record every run, keep the best | `sweep.py`, Trackio |
| 3 | Publish the model **and the data it was trained on**, as linked versions (v1, v2, …) | `push_to_hub.py` |
| 4 | Train on more data and publish v2 | `push_to_hub.py` |

### Step 1: from notebook to script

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

Both runs print the same result:

```
Result:   {'train_reviews': 4265, 'val_accuracy': 0.7223, 'test_accuracy': 0.7402}
```

Same code + same settings + same data + same packages = same model.

Trackio also prints a few lines that start with `*`; they say where it recorded the run.

> **Validation and test.** Use **validation** accuracy to choose settings. Look at **test** accuracy only at
> the end, as the honest score.

### Step 2: try several settings and keep the best (Trackio)

Every run is recorded by [Trackio](https://huggingface.co/docs/trackio), with its settings and results.
`sweep.py` does **hyperparameter tuning**: it trains the model once for each value of `C` listed under
`C_to_try` in `params.yaml`, records each run, and keeps the one with the best **validation** accuracy:

```bash
python sweep.py
```

```
C=0.01   val accuracy 0.6304   test accuracy 0.637
C=0.1    val accuracy 0.6848   test accuracy 0.7176
C=1.0    val accuracy 0.7223   test accuracy 0.7402
C=10.0   val accuracy 0.7364   test accuracy 0.7373

Best: C=10.0 (val accuracy 0.7364). Saved to the model/ folder.
Publish it with: python push_to_hub.py
```

Notice that `C=10.0` wins on validation, but `C=1.0` is a little better on test. That is normal noise, and it is
exactly why we choose with validation and do not peek at test.

Compare all the runs in the dashboard. It opens in your browser; press Ctrl+C in the terminal to stop it.

```bash
trackio show --project atomcamp-mlops-sweep
```

Trackio keeps everything on your own computer. To try other values, edit `C_to_try` and run the sweep again.
The values grow 10 times at each step, because `C` has an effect only when it changes a lot.

### Step 3: publish the model and its data, as version v1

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

### Step 4: train on more data, publish v2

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

**A model is reproducible when you keep:** the code (git), the settings (`params.yaml`, saved with each model),
the exact data (a data version), and the package versions (`requirements.txt`).

## Session 2: a pipeline, an API, release and roll back

| Step | Idea | Files |
|---|---|---|
| 5 | Serve one model version as an API, with a web page | `app/main.py`, `app/index.html`, `app/release.yaml` |
| 6 | Put the API on the internet | Vercel |
| 7 | A quality gate: publish a model only if it is good enough | `gate.py` |
| 8 | A pipeline: GitHub trains, checks and publishes every change for you | `.github/workflows/pipeline.yml` |
| 9 | Release a new version, and roll back | `app/release.yaml` |

### Step 5: serve one model version as an API

`app/main.py` is a small [FastAPI](https://fastapi.tiangolo.com) app with a web page (`app/index.html`). When it
starts, it downloads the model version named in `app/release.yaml` from the Hub, then answers requests with it.
Put your username and the version to serve in `app/release.yaml`:

```yaml
model_repo: <your-username>/sentiment-model
model_version: v2
neutral_below: 0.6
```

Run it on your own computer:

```bash
cd app
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000): the web page says "Model version: v2". Type a review and
click **Classify**: "A warm, funny and moving film." gives **positive (93% sure)**.

**Neutral.** The model only learned positive and negative, so it always picks one. When it is less sure than
`neutral_below` (0.6), the API answers **neutral** instead: "An average film, some good parts and some bad
parts." gives **neutral (not sure either way)** (the model was only 53% sure it is negative). It is a rule in
the API, not something the model learned: "not good not bad" still comes out negative (75% sure). Raise
`neutral_below` and more reviews become neutral; with 0.6, about a third of the test reviews would. Changing it
needs no new model: edit `app/release.yaml` and push.

The page calls the API, which you can also call yourself:

| Address | Method | You send | Answer |
|---|---|---|---|
| `/version` | GET | nothing | `{"model": "<your-username>/sentiment-model", "version": "v2"}` |
| `/predict` | POST | `{"review": "A warm, funny and moving film."}` | `{"review": "...", "sentiment": "positive", "confidence": 0.93, "model_version": "v2"}` |
| `/docs` | GET | nothing | a page to try the API: open **POST /predict**, click **Try it out**, edit the review, click **Execute** |

`/version` uses **GET**: you only ask for something, so it fits in the address. `/predict` uses **POST**: the
review travels in the body of the request, as JSON, not in the address. Long reviews fit, and what people type
does not end up in server logs or browser history. This is how prediction APIs are usually built.

**Watch the calls.** Each click on **Classify** adds a line like `POST /predict 200 OK` in the terminal. In the
browser, press **F12**, open **Network**, choose **Fetch/XHR**, and click **Classify**. Click the `predict` row:
**Payload** shows the JSON the page sent, and **Response** shows the API's answer.

Press Ctrl+C to stop it, then `cd ..` back to the project folder.

### Step 6: put the API on the internet (Vercel)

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

Vercel gives you an address like `https://<your-project>.vercel.app`. Open it: the same web page, now on the
internet. `/version`, `/predict` and `/docs` work as on your computer. From now on, every push to GitHub
updates it.

### Step 7: a quality gate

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

### Step 8: a pipeline on GitHub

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

### Step 9: release and roll back

The pipeline publishes models; it does not put them in production. You decide that, in `app/release.yaml`.

**Release v3:** change `model_version: v2` to `v3`, then:

```bash
git commit -am "Release model v3"
git push
```

Vercel deploys the change in about a minute. The web page now says "Model version: v3", and the same review
gives **positive (97% sure)**.

**Roll back:** v3 has a problem? Undo the last commit and push:

```bash
git revert HEAD --no-edit
git push
```

A minute later the page says v2 (93% sure) again. The git history of `app/release.yaml` is the list of every
release.

## Free or paid accounts?

Everything here works on free accounts.

- **Hugging Face:** your dataset copy is public, and on a free account the Hub's Dataset Viewer only works for
  public datasets. The Hub limits how often you can download, and anonymous users share one limit per network,
  so log in with `hf auth login`.
- **GitHub Actions:** free on public repositories. Private repositories on the Free plan get 2,000 minutes a
  month; one pipeline run takes a few minutes.
- **Vercel Hobby:** free for personal, non-commercial projects. It cannot deploy a *private* repository owned by
  a GitHub organization (a repository in your personal account is fine). Its one-click "Instant Rollback" only
  goes back to the previous deployment (Pro: any deployment); rolling back with git, as in Step 9, works on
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
| A file you deleted comes back | it is still open in VS Code, which saved it again: close its tab and choose **Don't Save** |
| The API fails to start: `HTTP Error 401` or `404` | `app/release.yaml` names a model or version that does not exist on the Hub |
| A red pipeline run right after the first push to a new repository | GitHub can run the pipeline once for a first push. It stops at the quality gate, or at "Publish" when there is no `HF_TOKEN` secret yet. Nothing is published |
| The pipeline fails at "Publish": 401 | add the `HF_TOKEN` secret (Step 8), with a **write** token |
| The pipeline did not start | it runs only when `params.yaml`, `train.py` or `sweep.py` change; or use **Actions → Run workflow** |
| Vercel shows the old version | wait a minute after the push, or check the **Deployments** tab for a failed build |
