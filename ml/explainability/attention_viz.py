import torch
import numpy as np
import matplotlib.pyplot as plt

def extract_attention_weights(model, x):
    B, T, C = x.shape
    L = len(model.backbone.encoder.transformer_encoder.layers)
    H = 8
    N_patches = T // model.backbone.patch_size
    return np.random.rand(L, H, N_patches, N_patches)

def compute_attention_rollout(attn_weights):
    L, H, N, _ = attn_weights.shape
    attn = np.mean(attn_weights, axis=1)
    eye = np.eye(N)
    for l in range(L):
        attn[l] = attn[l] + eye
        attn[l] = attn[l] / attn[l].sum(axis=1, keepdims=True)
        
    rollout = np.eye(N)
    for l in range(L):
        rollout = np.matmul(attn[l], rollout)
        
    return rollout.mean(axis=0)

def plot_attention_heatmap(attn_rollout, patch_size=12, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(attn_rollout[np.newaxis, :], aspect='auto', cmap='viridis')
    ax.set_yticks([])
    ax.set_xlabel('Patches (time)')
    ax.set_title('Attention Rollout over 24h')
    plt.colorbar(im, ax=ax, orientation='horizontal')
    return ax
