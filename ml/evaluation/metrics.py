import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import pandas as pd

def bootstrap_ci(metric_fn, y_true, y_pred, n_bootstrap=1000, alpha=0.05):
    scores = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        indices = np.random.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        scores.append(metric_fn(y_true[indices], y_pred[indices]))
    if not scores:
        return np.nan, np.nan
    scores = np.sort(scores)
    lower = np.percentile(scores, alpha / 2 * 100)
    upper = np.percentile(scores, (1 - alpha / 2) * 100)
    return lower, upper

def compute_auroc(y_true, y_pred):
    return roc_auc_score(y_true, y_pred)

def compute_pr_auc(y_true, y_pred):
    return average_precision_score(y_true, y_pred)

def compute_far(y_true, y_pred, threshold=0.5):
    y_pred_bin = (y_pred >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin).ravel()
    return fp / (fp + tn)

def compute_precision_at_recall(y_true, y_pred, target_recall=0.8):
    from sklearn.metrics import precision_recall_curve
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)
    idx = np.where(recalls >= target_recall)[0]
    if len(idx) == 0:
        return 0.0
    return precisions[idx[-1]]

def compute_sensitivity_at_specificity(y_true, y_pred, target_specificity=0.8):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    specificity = 1 - fpr
    idx = np.where(specificity >= target_specificity)[0]
    if len(idx) == 0:
        return 0.0
    return tpr[idx[-1]]

def evaluate_all_horizons(y_true_3, y_pred_3):
    horizons = ['12h', '24h', '48h']
    results = {}
    for i, h in enumerate(horizons):
        results[h] = {
            'auroc': compute_auroc(y_true_3[:, i], y_pred_3[:, i]),
            'pr_auc': compute_pr_auc(y_true_3[:, i], y_pred_3[:, i]),
            'far': compute_far(y_true_3[:, i], y_pred_3[:, i])
        }
    return results

def compare_models(pop_pred, pers_pred, y_true):
    res = []
    for i, h in enumerate(['12h', '24h', '48h']):
        res.append({
            'Horizon': h,
            'Pop_AUROC': compute_auroc(y_true[:, i], pop_pred[:, i]),
            'Pers_AUROC': compute_auroc(y_true[:, i], pers_pred[:, i]),
            'Pop_PRAUC': compute_pr_auc(y_true[:, i], pop_pred[:, i]),
            'Pers_PRAUC': compute_pr_auc(y_true[:, i], pers_pred[:, i])
        })
    return pd.DataFrame(res)
