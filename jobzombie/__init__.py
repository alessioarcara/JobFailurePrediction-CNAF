"""Funzioni usate dai notebook della tesi sulla previsione dei job zombie all'INFN-CNAF.

- ``queries``: le query SQL sul database di accounting e monitoraggio.
- ``dataset``: download delle serie storiche dei job, con cache in parquet.
- ``preprocessing``: dalle serie storiche grezze ai tensori etichettati.
- ``evaluation``: metriche, intervalli di confidenza, nested cross-validation.
- ``plotting``: griglia di grafici usata dai notebook di analisi.
- ``runtime``: suddivisione dei runtime in classi.
- ``predictor``: prototipo a riga di comando che segnala i job zombie dagli snapshot del batch system.
"""
