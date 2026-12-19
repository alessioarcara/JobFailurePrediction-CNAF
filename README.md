# Zombie job prediction at INFN-CNAF

Bachelor's thesis in Computer Science for Management, University of Bologna, A.Y. 2022–2023.\
*Sperimentazione di tecniche di Machine Learning e Deep Learning per la previsione di Job Zombie in sistemi HTC*\
Alessio Arcara. Supervisor: Prof. Moreno Marzolla. Co-supervisor: Dr. Stefano Dal Pra (INFN-CNAF).

[Thesis (PDF, in Italian)](thesis/tesi-ARCARA-MM.pdf) · [Slides](https://alessioarcara.github.io/JobFailurePrediction-CNAF/)

---

## Overview

CNAF, the computing centre of the Italian National Institute for Nuclear Physics, runs a farm of
more than 46,000 cores on 960 hosts, used by particle physics and astrophysics experiments. Jobs
are scheduled by HTCondor. While a job runs, its RAM, swap and disk usage are sampled every three
minutes and stored in a database, next to the accounting record written when the job ends.

Some jobs that fail are **zombies**: they stop computing but keep their host until the timeout,
days later. This work asks whether a zombie can be recognised early, from how its resource usage
evolves, so that it can be removed while there is still something to save.

<div align="center">
  <img src="thesis/images/ram_utilization.png" alt="RAM usage over the first 24 hours of a sample of jobs" width="700"/>
  <p>RAM usage of a sample of jobs over their first 24 hours. In red, a zombie.</p>
</div>

The work has two parts, both in this repository:

1. **Internship** (data of 2021). Exploration of the database, then zombie prediction from the
   **first hour** of a job.
2. **Thesis** (data of 2023). Zombie prediction from the **first 24 hours**, comparing XGBoost
   with neural networks for time series (FCN, ResNet, CNN-LSTM, Transformer), an autoencoder for
   novelty detection, and a variational autoencoder to generate more zombies for training.

## Results

A job is labelled zombie when it failed after running longer than the limit of its type: 3 days
for grid jobs, 7 for local ones (the code labels local jobs once they enter their seventh day). Precision and recall are those of the zombie class; F1 is the
mean over the two classes. The numbers are those of chapter 4 and of the conclusions of the thesis.
The first row can be read in the outputs of notebook 02; the other two cannot be found in the
repository (see [Limits](#limits)).

| Input | Jobs | Test period | Model | Precision | Recall | F1 |
| --- | --- | --- | --- | :---: | :---: | :---: |
| First hour | ATLAS | 16–30 September 2021 | XGBoost | 0.72 | 0.53 | 0.80 |
| First 24 hours | All groups | 13–31 March 2023 | XGBoost | 0.57 | 0.42 | 0.74 |
| First 24 hours | All groups | 13–31 March 2023 | Transformer | 0.42 | 0.55 | 0.73 |

About one flagged job in two is a real zombie, enough to raise an alert or to queue the job for a
manual check. Watching a job for a day instead of an hour did not make the prediction more precise.

## Repository layout

```plain
jobzombie/     Python package behind the notebooks: SQL, data loading, preprocessing, evaluation
notebooks/     Five notebooks, numbered in the order the work was done (see notebooks/README.md)
models/        The first-hour XGBoost classifier and the decoder of the variational autoencoder
data/sample/   An anonymised hour and a half of batch-system snapshots, for the demo below
scripts/       How the sample was built
docs/          The database schema, and the notes of the internship
thesis/        LaTeX source and PDF of the thesis (Italian)
slides/        Quarto source and PDF of the presentation
```

## Installation

```bash
git clone https://github.com/alessioarcara/JobFailurePrediction-CNAF
cd JobFailurePrediction-CNAF
```

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync                     # the package and the demo
uv sync --extra notebooks   # also what the notebooks import (TensorFlow 2.11, Jupyter, ...)
```

With pip, on Python 3.9 or 3.10:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .            # or: pip install -e ".[notebooks]"
```

The Python version is pinned because the saved classifier was pickled with scikit-learn 1.0.2.

## Usage

### Try the zombie predictor

The one thing that runs without access to CNAF. The prototype reads a folder of batch-system
snapshots, keeps the jobs it has seen from their start for a whole hour, and asks the first-hour
XGBoost classifier which of them will become zombies:

```bash
uv run predict-zombies models/zombie_xgboost_first_hour.joblib data/sample/snapshots
```

It writes one `<job> <0|1>` line per job to `predictions.txt`. On the sample it scores 1168 jobs
and flags none of them.

### Read the notebooks

The notebooks are kept with the outputs of their last run, so the figures and the scores can be
read on GitHub without running anything. [notebooks/README.md](notebooks/README.md) says what each
one does and which part of the thesis it belongs to.

### Run the notebooks

Running them needs the CNAF database, which is reachable only from inside CNAF. With access, set
its URL and start Jupyter:

```bash
export JOBZOMBIE_DB_URL=postgresql://user:password@host:5432/htm
uv run --extra notebooks jupyter lab notebooks
```

`jobzombie.dataset.load_data` downloads the jobs of a period once and caches them as parquet in
`data/`, which is not tracked by git.

## Data

The data belongs to INFN-CNAF and is not distributed here. [docs/database.md](docs/database.md)
describes the tables the queries read and the format of the snapshots.

The sample in `data/sample/snapshots` covers 23 November 2022, 15:27–17:03 UTC, and holds only the
jobs that started in that window. Users and worker nodes are replaced by pseudonyms.

## Limits

- The notebooks are a record of the experiments, not a pipeline: they were run cell by cell over
  several months, and the older ones call earlier versions of the helpers in `jobzombie`. They
  were tidied without being run again.
- **The thesis is the reference for the 24-hour results.** The final configuration was never
  committed. Notebook 04 holds an earlier one: a Transformer with 2 heads, 2 blocks and 32 units
  where the thesis reports 4 heads, 1 block and 96 units, GRU layers where the thesis says LSTM,
  and a test set of 21–28 April 2023 where the thesis uses a holdout of 13–31 March. Its saved
  outputs therefore differ from the tables of the thesis.
- The code that ran the dummy classifier and the nested cross-validation behind the t-tests is
  not here: notebook 05 only holds the five F1 scores of September 2021, typed in.
- The LaTeX source does not compile as it is: four figures it includes (`nested_cv`,
  `periodical_retraining`, `sep2021_feature_importances`, `sep2021_reconstruction_error`) were
  never committed. The PDF is complete.
- Nothing can be retrained without the database.
- Only the first-hour XGBoost classifier is saved. The 24-hour models of the thesis are not.
- Notebook 01 uses RAPIDS (`cudf`) to count the words in the job names, which the `notebooks`
  extra does not install.
