"""Metriche, intervalli di confidenza e nested cross-validation per confrontare i modelli."""
import numpy as np
import pandas as pd
import scipy.stats as st
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate

random_state = 42


def nested_cross_validation(X, y, model_to_tune, space=dict(), scorer=make_scorer(fbeta_score, beta=0.5)):
    """Stima le prestazioni a regime di un modello: 5 fold esterni, random search su 5 fold interni."""
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    outer_cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(estimator=model_to_tune, param_distributions=space, scoring=scorer, cv=inner_cv)
    result = cross_validate(search, X, y, cv=outer_cv, scoring=scorer, return_estimator=True, n_jobs=-1, verbose=2)

    scores = result["test_score"]
    best_models = result["estimator"]

    for score, model in zip(scores, best_models):
        print(">est=%.3f, cfg=%s" % (score, model.best_params_))
    print("score: %.3f (%.3f)" % (np.mean(scores), np.std(scores)))


def confidence_interval(N, acc, alpha=0.05, verbose=False):
    """Intervallo di confidenza di Wilson per una proporzione ``acc`` misurata su ``N`` campioni."""
    if verbose:
        print(f"\n *** Calcolo intervallo di confidenza per alpha: {alpha}, N: {N} ***\n")

    Z = st.norm.ppf(1 - alpha / 2)
    denom = 2 * (N + Z**2)
    p_min = (2 * N * acc + Z**2 - Z * (Z**2 + 4 * N * acc - 4 * N * acc**2) ** 0.5) / denom
    p_max = (2 * N * acc + Z**2 + Z * (Z**2 + 4 * N * acc - 4 * N * acc**2) ** 0.5) / denom

    return p_min, p_max


def eval_model(X_or_pred, y, model, threshold=0.5, alpha=0.05, labels=[], verbose=False):
    """Valuta un classificatore binario e restituisce ``(accuracy, F1 medio tra le classi)``.

    Il primo argomento è l'insieme degli score del modello, uno per campione, oppure le feature:
    se ha più dimensioni di ``y`` viene prima passato a ``model.predict``. Gli score maggiori o
    uguali a ``threshold`` contano come classe positiva; con ``threshold=None`` si passano
    direttamente le classi predette. Con ``verbose`` mostra anche la matrice di confusione,
    precision, recall e F1 per classe e gli intervalli di confidenza di accuracy e F1.
    """
    y_pred = X_or_pred
    if np.ndim(X_or_pred) > np.ndim(y):
        y_pred = model.predict(X_or_pred)
    if threshold is not None:
        y_pred = (y_pred >= threshold).astype(int)

    metrics = ["precision", "recall", "f1_measure"]

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, average=None)
    recall = recall_score(y, y_pred, average=None)
    f1_measure = f1_score(y, y_pred, average=None)
    all_classes = pd.Series([precision.mean(), recall.mean(), f1_measure.mean()], index=metrics)

    if verbose:
        print("\n*** Confusion matrix ***\n")
        cf_matrix = confusion_matrix(y, y_pred)
        sns.heatmap(cf_matrix, annot=True, cmap="Blues", fmt="d", xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix")
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.show()

        print("\n*** Precision, Recall, F1-measure per classe e media ***\n")
        model_stats = pd.concat([pd.DataFrame([precision, recall, f1_measure], index=metrics), all_classes], axis=1)
        model_stats.columns = labels + ["all"]
        print(model_stats)

        n = y.shape[0]
        print(f"\n*** Calcolo intervallo di confidenza con Confidenza={1 - alpha} con N={n} per accuracy e f1-measure ***\n")
        print(f"accuracy: ({accuracy}), intervallo confidenza: {confidence_interval(n, accuracy, alpha)}")
        print(f"f1-measure: ({f1_measure.mean()}), intervallo confidenza: {confidence_interval(n, f1_measure.mean(), alpha)}")

    return (accuracy, f1_measure.mean())


def eval_difference_two_model(acc1, acc2, N1, N2, alpha=0.05, confidence_level=False):
    """Intervallo di confidenza della differenza tra i tassi di errore di due modelli."""
    print("\n*** Valutazione statistica differenza tra modello 1 e modello 2 ***")
    print(f"(acc: {acc1}, N: {N1}) (acc: {acc2}, N: {N2})\n")
    Z = st.norm.ppf(1 - alpha / 2)
    e1 = 1 - acc1
    e2 = 1 - acc2
    d = abs(e2 - e1)
    var_d = (e1 * (1 - e1)) / N1 + (e2 * (1 - e2)) / N2
    d_min = d - Z * var_d**0.5
    d_max = d + Z * var_d**0.5

    if confidence_level:
        print("\n*** Valutazione soglia confidenza che rende significativa la differenza tra i due modelli ***")
        print(f"a: {round(st.norm.sf(d / var_d**0.5) * 2, 2)}\n")

    return d_min, d_max
