<div align="center">

# Zombie job prediction at INFN-CNAF

**Can machine learning spot, within hours, a job that will hang for days?**

Bachelor's thesis in Computer Science for Management · University of Bologna · A.Y. 2022–2023\
Alessio Arcara · Supervisor: Prof. Moreno Marzolla · Co-supervisor: Dr. Stefano Dal Pra (INFN-CNAF)

[**Project page**](https://alessioarcara.github.io/JobFailurePrediction-CNAF/) · [**Thesis** (PDF, Italian)](thesis/main.pdf) · [**Slides**](https://alessioarcara.github.io/JobFailurePrediction-CNAF/slides.html) · [**Notebooks**](notebooks/README.md) · [**Try the demo**](#try-it)

<img src="thesis/images/ram_utilization.png" alt="RAM usage over the first 24 hours of a sample of jobs" width="760"/>

<sub>RAM usage of a sample of jobs over their first 24 hours. In red, a zombie: it climbs, then stalls.</sub>

</div>

## The problem

CNAF, the computing centre of the Italian National Institute for Nuclear Physics, runs a farm of
more than 46,000 cores on 960 hosts for particle physics and astrophysics experiments. Jobs are
scheduled by HTCondor, and while a job runs its RAM, swap and disk usage are sampled every three
minutes.

Some jobs that fail are **zombies**: they stop computing but keep their host until the timeout,
days later. Removing one early frees the most resources a single removal can free. This work
asks whether a zombie can be recognised from how its resource usage evolves in its first hour,
or its first day.

## The story in three steps

### 1. Zombies exist, and they are rare

<img src="assets/job_duration_days.png" alt="Distribution of job duration in days, log scale" width="560"/>

Most jobs end within a day (the scale is logarithmic). A few thousand are still running after
five days: among them, the jobs that stop only when they hit the timeout. Chapter 2 of the thesis and
[notebook 01](notebooks/01_exploratory_analysis.ipynb) explore the database.

### 2. Zombies look alike

<img src="thesis/images/tsne_zombiejobs.png" alt="t-SNE of the zombie jobs of 2021, coloured by queue" width="560"/>

A t-SNE projection of the zombie jobs of 2021, coloured by queue: they gather in a few clusters,
which suggests a model can learn their shape.
[Notebook 03](notebooks/03_timevae_data_augmentation.ipynb) trains a variational autoencoder on
these jobs to generate synthetic ones.

### 3. A classifier flags them early

```mermaid
flowchart LR
    A["HTCondor farm<br/>one sample every 3 min"] --> B[("Database<br/>hj · htjob")]
    B -- "SQL: one row per job,<br/>time series as arrays" --> C["Preprocessor<br/>label · clean · undersample<br/>15-min average · 96 steps"]
    C -- "columns" --> D["XGBoost"]
    C -- "tensor<br/>job × step × feature" --> E["FCN · ResNet<br/>CNN-GRU · Transformer"]
    D --> F{"zombie?"}
    E --> F
```

## Results

| Input | Jobs | Test period | Model | Precision | Recall | F1 |
| --- | --- | --- | --- | :---: | :---: | :---: |
| First hour | ATLAS | 16–30 September 2021 | XGBoost | 0.72 | 0.53 | 0.80 |
| First 24 hours | All groups | 13–31 March 2023 | XGBoost | 0.57 | 0.42 | 0.74 |
| First 24 hours | All groups | 13–31 March 2023 | Transformer | 0.42 | 0.55 | 0.73 |

About one flagged job in two is a real zombie: enough to raise an alert or to queue the job for a
manual check. Watching a job for a day instead of an hour did not make the prediction more precise.

<sub>Precision and recall are those of the zombie class; F1 is the mean over the two classes. A job
is labelled zombie when it failed after running longer than the limit of its type: 3 days for grid
jobs, 7 for local ones (the code labels local jobs once they enter their seventh day). The numbers
are those of chapter 4 of the thesis. The first row can be read in the outputs of notebook 02; the
other two cannot be found in the repository (see [Limits](#limits)).</sub>

## Where to start

| If you have | Open |
| --- | --- |
| 2 minutes | The [project page](https://alessioarcara.github.io/JobFailurePrediction-CNAF/) (Italian) |
| 5 minutes | The [slides](https://alessioarcara.github.io/JobFailurePrediction-CNAF/slides.html) |
| 15 minutes | [Notebook 02](notebooks/02_zombie_prediction_first_hour.ipynb): the first-hour experiment, start to finish, with its results |
| An hour | Chapters 2 to 4 of the [thesis](thesis/main.pdf), with the [notebooks](notebooks/README.md) next to it |
| A terminal | The [demo](#try-it) below: it runs on your machine in a minute |
| A question about the data | [docs/database.md](docs/database.md): tables, columns and the snapshot format |

## Try it

The one thing that runs without access to CNAF. The prototype reads a folder of batch-system
snapshots, keeps the jobs it has seen from their start for a whole hour, and asks the first-hour
XGBoost classifier which of them will become zombies.

```console
$ git clone https://github.com/alessioarcara/JobFailurePrediction-CNAF && cd JobFailurePrediction-CNAF
$ uv run predict-zombies models/zombie_xgboost_first_hour.joblib data/sample/snapshots
*** reading 33 snapshots from data/sample/snapshots ***
*** predicting 1168 running jobs ***
*** 0 flagged as zombie, predictions saved to predictions.txt ***
```

It writes one `<job> <0|1>` line per job. On this hour and a half of anonymised snapshots it
scores 1168 jobs and flags none of them.

## Repository layout

```plain
jobzombie/     Python package behind the notebooks: SQL, data loading, preprocessing, evaluation
notebooks/     Five notebooks, numbered in the order the work was done (see notebooks/README.md)
models/        The first-hour XGBoost classifier and the decoder of the variational autoencoder
data/sample/   An anonymised hour and a half of batch-system snapshots, for the demo below
scripts/       How the sample was built
docs/          The database schema and the notes of the internship (Italian)
assets/        Figures of this README
thesis/        LaTeX source and PDF of the thesis (Italian)
slides/        Quarto source and PDF of the presentation
site/          The project page, published on GitHub Pages by scripts/publish_site.sh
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

## Notebooks

The notebooks keep the outputs of their last run, so figures and scores can be read on GitHub
without running anything. [notebooks/README.md](notebooks/README.md) says what each one does and
where it differs from the thesis.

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
