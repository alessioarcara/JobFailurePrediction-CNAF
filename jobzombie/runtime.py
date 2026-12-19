"""Suddivisione dei runtime dei job in classi."""
import pandas as pd

LABELS = ["short", "medium", "long"]


def bin_df(df, lower_bound, upper_bound):
    """Somma le righe di ``df`` in tre intervalli del suo indice: sotto, tra e sopra i due limiti."""
    return df.groupby(pd.cut(df.index, bins=[0, lower_bound, upper_bound, len(df)], right=False)).sum()


def bin_job_runtime(vect_runtime: pd.Series, lower_bound=6, upper_bound=30):
    """Etichetta ogni runtime, in secondi, come short, medium o long (limiti in ore)."""
    return pd.cut(
        vect_runtime / 3600.0,
        bins=[-float("inf"), lower_bound, upper_bound, len(vect_runtime)],
        right=False,
        labels=LABELS,
    )
