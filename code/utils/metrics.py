import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


def get_confusionmatrix_fnd(preds, labels):
    # preds: hard labels (0/1)
    label_predicted = preds
    print(accuracy_score(labels, label_predicted))
    print(classification_report(
        labels, label_predicted,
        labels=[0.0, 1.0],
        target_names=['real', 'fake'],
        digits=4
    ))
    print(confusion_matrix(labels, label_predicted, labels=[0, 1]))


def metrics(y_true, y_pred, y_score=None):
    """
    y_true: list/np array of int labels
    y_pred: list/np array of hard predictions (int)
    y_score: (optional) probability / score for AUC
        - binary: shape [N] (e.g., prob of class 1)
        - multiclass: shape [N, C] probability matrix

    If y_score is provided -> compute standard ROC-AUC based on continuous scores.
    Else -> fallback to previous behavior (AUC computed on hard labels, not recommended).
    """
    out = {}

    y_true = np.array(y_true).astype(int)
    y_pred_arr = np.array(y_pred)

    # --- AUC ---
    auc_val = np.nan
    try:
        if y_score is not None:
            y_score_arr = np.array(y_score)
            # multiclass scores: [N, C]
            if y_score_arr.ndim == 2 and y_score_arr.shape[1] > 2:
                auc_val = roc_auc_score(y_true, y_score_arr, multi_class='ovr', average='macro')
            else:
                # binary scores: [N] or [N,2]
                if y_score_arr.ndim == 2 and y_score_arr.shape[1] == 2:
                    y_score_arr = y_score_arr[:, 1]
                auc_val = roc_auc_score(y_true, y_score_arr)
        else:
            # fallback (old behavior): using hard labels as score (NOT standard AUC)
            auc_val = roc_auc_score(y_true, y_pred_arr)
    except Exception:
        auc_val = np.nan

    out['auc'] = float(auc_val)

    # --- classification metrics on hard labels ---
    y_pred_hard = np.around(y_pred_arr).astype(int)
    out['f1'] = float(f1_score(y_true, y_pred_hard, average='macro'))
    out['recall'] = float(recall_score(y_true, y_pred_hard, average='macro'))
    out['precision'] = float(precision_score(y_true, y_pred_hard, average='macro'))
    out['acc'] = float(accuracy_score(y_true, y_pred_hard))

    return out
