import pandas as pd
import matplotlib.pyplot as plt
from ml.evaluation.metrics import compute_auroc, compute_pr_auc, compute_far
from sklearn.metrics import precision_recall_curve

def horizon_analysis(y_true_3, y_pred_3, horizons=[12, 24, 48]):
    res = []
    for i, h in enumerate(horizons):
        res.append({
            'Horizon': h,
            'AUROC': compute_auroc(y_true_3[:, i], y_pred_3[:, i]),
            'PR_AUC': compute_pr_auc(y_true_3[:, i], y_pred_3[:, i]),
            'FAR': compute_far(y_true_3[:, i], y_pred_3[:, i])
        })
    return pd.DataFrame(res)

def plot_auroc_vs_horizon(df):
    plt.figure(figsize=(8, 5))
    plt.plot(df['Horizon'], df['AUROC'], marker='o', linestyle='-', color='b')
    plt.xlabel('Horizon (hours)')
    plt.ylabel('AUROC')
    plt.title('AUROC vs Forecast Horizon')
    plt.grid(True)
    plt.show()

def plot_prc_per_horizon(y_true_3, y_pred_3):
    plt.figure(figsize=(8, 6))
    horizons = ['12h', '24h', '48h']
    for i, h in enumerate(horizons):
        precision, recall, _ = precision_recall_curve(y_true_3[:, i], y_pred_3[:, i])
        plt.plot(recall, precision, label=f'Horizon {h}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve per Horizon')
    plt.legend()
    plt.grid(True)
    plt.show()
