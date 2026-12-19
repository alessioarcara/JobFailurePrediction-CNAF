"""Prototipo che segnala i job che probabilmente diventeranno zombie, dagli snapshot del batch system.

Ogni 3 minuti il batch system scrive uno snapshot ``jobs_<epoch>.gz`` con una riga per job
(colonne in ``COLUMN_NAMES``, descritte in docs/database.md). Data una cartella con almeno un'ora
di snapshot consecutivi, lo script tiene i job in esecuzione osservati dall'inizio per 20
campioni, media RAM, immagine di memoria e disco su quattro finestre da 15 minuti e interroga il
classificatore.

    python -m jobzombie.predictor models/zombie_xgboost_first_hour.joblib data/sample/snapshots
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from joblib import load

COLUMN_NAMES = [
    "job_id", "queue", "job_type", "hn",
    "just_started", "just_finished", "js", "nc",
    "hsj", "hsm", "cpt", "rt",
    "owner", "ram", "img",
    "ts", "sn", "disk"
]
CATEGORICAL_VARS = [*COLUMN_NAMES[1:3], *COLUMN_NAMES[4:6], "owner"]
STRING_VARS = ["job_id", "hn", "sn"]
AGG_COLUMNS = ['ram', 'img', 'disk']
LHC_QUEUES = ['alice', 'atlas', 'cms', 'lhcb']
RUNNING = 2
N_SAMPLES = 20  # un'ora, con uno snapshot ogni 3 minuti
WINDOWS = [(0, 5), (5, 10), (10, 15), (15, 20)]


class InvalidJobs(Exception):
    """Negli snapshot nessun job è stato osservato dall'inizio per un'ora intera."""


def preprocess(snapshot_dir):
    """Legge gli snapshot di una cartella e restituisce una riga di feature per ogni job valido."""
    files = sorted(glob.glob(os.path.join(snapshot_dir, "*.gz")))
    print(f"*** reading {len(files)} snapshots from {snapshot_dir} ***")
    # Gli snapshot sono letti in ordine di tempo: il filtro più sotto guarda il primo campione di ogni job.
    # L'id del job è letto come testo: come numero, <cluster>.10 diventerebbe <cluster>.1.
    data = pd.concat(
        pd.read_csv(f, sep=" ", names=COLUMN_NAMES, compression="gzip",
                    dtype={**{c: "category" for c in CATEGORICAL_VARS}, **{c: "string" for c in STRING_VARS}})
        for f in files
    )

    data.insert(0, 'job', data['job_id'] + "_" + data['sn'])
    data['job_work_type'] = (
        data['queue'].str.contains("|".join(LHC_QUEUES)).map({True: "lhc", False: "non-lhc"}).astype('category')
    )

    agg_data = data.groupby("job").agg({
        'rt': list,
        'ram': list,
        'img': list,
        'disk': list,
        'js': 'max',
        'job_type': 'first',
        'job_work_type': 'first'
    })

    filtered_agg_data = agg_data[
        (agg_data['rt'].apply(lambda x: x[0] <= 180)) &
        (agg_data['rt'].apply(lambda x: len(x) >= N_SAMPLES)) &
        (agg_data['js'] == RUNNING)
    ].drop(['rt', 'js'], axis=1).reset_index(drop=False)

    if len(filtered_agg_data) == 0:
        raise InvalidJobs

    for col in AGG_COLUMNS:
        filtered_agg_data[col] = filtered_agg_data[col].apply(
            lambda x: [np.mean(x[i:j]) for i, j in WINDOWS]
        )

    return pd.concat([
        filtered_agg_data[filtered_agg_data.columns.difference(AGG_COLUMNS)],
        pd.concat([pd.DataFrame(filtered_agg_data[col].tolist()).add_prefix(f"{col}_") for col in AGG_COLUMNS], axis=1)
    ], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", help="classificatore salvato con joblib")
    parser.add_argument("snapshots", help="cartella con gli snapshot jobs_<epoch>.gz")
    parser.add_argument("-o", "--output", default="predictions.txt", help="file in cui scrivere le righe '<job> <0|1>'")
    args = parser.parse_args()

    try:
        data = preprocess(args.snapshots)
    except InvalidJobs:
        raise SystemExit("Nessun job valido da predire: servono più snapshot.")

    model = load(args.model)
    print(f"*** predicting {len(data)} running jobs ***")
    predictions = model.predict(data)
    np.savetxt(args.output, np.c_[data['job'], predictions], fmt=('%s', '%d'))
    print(f"*** {int(predictions.sum())} flagged as zombie, predictions saved to {args.output} ***")


if __name__ == '__main__':
    main()
