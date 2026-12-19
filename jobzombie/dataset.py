"""Download delle serie storiche dei job dal database del CNAF, con cache in parquet."""
import os

import pandas as pd

from jobzombie import queries

DB_URL_ENV = "JOBZOMBIE_DB_URL"


def connection_string():
    """Restituisce l'URL del database, letto dalla variabile d'ambiente ``JOBZOMBIE_DB_URL``.

    Il database è raggiungibile solo dalla rete del CNAF, quindi nella repository non ci sono
    né indirizzi né password. L'URL ha la forma ``postgresql://utente:password@host:porta/database``.
    """
    try:
        return os.environ[DB_URL_ENV]
    except KeyError:
        raise RuntimeError(
            f"Imposta {DB_URL_ENV} con l'URL del database del CNAF, "
            "ad esempio postgresql://utente:password@host:5432/htm"
        ) from None


def load_data(path, start_date, end_date, min_runtime, conn_string=None):
    """Carica i job terminati tra due date, una riga per job con le sue serie storiche.

    La prima chiamata esegue ``queries.jobs_from_date_to_date`` e salva il risultato in ``path``;
    le successive leggono il file parquet e non hanno bisogno del database.
    """
    if os.path.exists(path):
        print("CACHE")
        df = pd.read_parquet(path)
    else:
        print("DOWNLOAD")
        df = pd.read_sql(
            queries.jobs_from_date_to_date,
            conn_string or connection_string(),
            params=(start_date, min_runtime, end_date, min_runtime, start_date, end_date, min_runtime),
        )
        print("SAVING")
        df.to_parquet(path, compression="snappy")
    return df
