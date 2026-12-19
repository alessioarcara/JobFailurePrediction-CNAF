"""Funzione di plotting condivisa dai notebook di analisi."""
from matplotlib import pyplot as plt


def plot_multiple_subplots(data, mainPlotCallback, nrows, ncols, figsize=None, plotTitle=None, remainingPlotsCallbacks=[]):
    """Disegna un grafico per ogni chiave di ``data``, poi uno per ogni callback aggiuntiva.

    Parameters
    ----------
    data : pandas DataFrame o dizionario di DataFrame
    mainPlotCallback : chiamata come ``mainPlotCallback(data, key, ax)`` per ogni chiave di ``data``.
    remainingPlotsCallbacks : callback chiamate come ``callback(ax)`` sugli assi rimasti liberi.
    """
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    flattened_axs = axs.ravel()
    plt.subplots_adjust(hspace=0.45)

    c = 0
    for key in data:
        mainPlotCallback(data, key, flattened_axs[c])
        c += 1
    for callback in remainingPlotsCallbacks:
        callback(flattened_axs[c])
        c += 1

    plt.suptitle(plotTitle, fontsize=16, y=1)
    plt.tight_layout()
    plt.show()
