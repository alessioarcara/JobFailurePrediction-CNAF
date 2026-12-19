"""Costruisce il campione anonimizzato di data/sample/snapshots dagli snapshot grezzi del CNAF.

Conservato per documentare com'è stato fatto il campione; gli snapshot grezzi non sono nella repository.

- Restano solo i job che iniziano dentro la finestra, gli unici che il predittore può usare.
- L'owner (utente unix) e il worker node sono sostituiti da pseudonimi, gli stessi in ogni file.
  La corrispondenza è mescolata a caso e non viene salvata. Il modello non legge nessuna delle due colonne.

    python scripts/make_sample_snapshots.py <raw snapshot folder> data/sample/snapshots
"""
import glob
import os
import random
import sys

import pandas as pd

from jobzombie.predictor import COLUMN_NAMES


def pseudonyms(values, prefix):
    values = sorted(set(values))
    random.shuffle(values)
    return {v: f"{prefix}{i:04d}" for i, v in enumerate(values, start=1)}


def main(src, dst):
    files = sorted(glob.glob(os.path.join(src, "*.gz")))
    frames = [pd.read_csv(f, sep=" ", names=COLUMN_NAMES, compression="gzip", dtype=str) for f in files]
    everything = pd.concat(frames)

    job = everything["job_id"] + "_" + everything["sn"]
    started_inside = set(job[everything["rt"].astype(float) <= 180])
    owners = pseudonyms(everything["owner"], "user")
    nodes = pseudonyms(everything["hn"], "wn")

    os.makedirs(dst, exist_ok=True)
    for path, frame in zip(files, frames):
        frame = frame[(frame["job_id"] + "_" + frame["sn"]).isin(started_inside)].copy()
        frame["owner"] = frame["owner"].map(owners)
        frame["hn"] = frame["hn"].map(nodes)
        frame.to_csv(os.path.join(dst, os.path.basename(path)), sep=" ", header=False, index=False, compression="gzip")
    print(f"{len(files)} snapshots, {len(started_inside)} jobs, {len(owners)} owners, {len(nodes)} nodes -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
