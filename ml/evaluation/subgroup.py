import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from ml.evaluation.metrics import compute_auroc, compute_pr_auc

def subgroup_analysis(y_true, y_pred, metadata_df):
    res = []
    for col in ['severity_cluster', 'sex', 'onset_group']:
        if col in metadata_df.columns:
            for val in metadata_df[col].unique():
                idx = metadata_df[col] == val
                if idx.sum() > 0 and len(np.unique(y_true[idx])) > 1:
                    res.append({
                        'Group': col,
                        'Subgroup': val,
                        'N': idx.sum(),
                        'AUROC': compute_auroc(y_true[idx], y_pred[idx]),
                        'PR_AUC': compute_pr_auc(y_true[idx], y_pred[idx])
                    })
    return pd.DataFrame(res)

def flag_equity_gaps(subgroup_df, reference_auroc, threshold=0.05):
    underperforming = subgroup_df[subgroup_df['AUROC'] < (reference_auroc - threshold)]
    return underperforming['Subgroup'].tolist()

def plot_subgroup_bars(subgroup_df):
    df_plot = subgroup_df.set_index(['Group', 'Subgroup'])[['AUROC', 'PR_AUC']]
    df_plot.plot(kind='bar', figsize=(10, 6))
    plt.title('Performance by Subgroup')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
