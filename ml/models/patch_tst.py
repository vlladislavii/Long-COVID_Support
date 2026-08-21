import torch
import torch.nn as nn
import math

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int = 12, d_model: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.proj = nn.Linear(patch_size, d_model)
        
    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        num_patches = T // self.patch_size
        x_patched = x.transpose(1, 2).reshape(B * C, num_patches, self.patch_size)
        embeddings = self.proj(x_patched)
        return embeddings, x_patched, (B, C, num_patches)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor, indices=None) -> torch.Tensor:
        if indices is None:
            return x + self.pe[:, :x.size(1), :]
        else:
            # Gather positional embeddings for selected indices
            batch_size = x.size(0)
            pe_expanded = self.pe.expand(batch_size, -1, -1)
            pe_selected = torch.gather(pe_expanded, dim=1, index=indices.unsqueeze(-1).expand(-1, -1, self.pe.size(-1)))
            return x + pe_selected

class PatchTSTEncoder(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8, n_layers: int = 6, dropout: float = 0.0):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True, activation="gelu",
            norm_first=True  # Fixes Rank Collapse / Vanishing Variance
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model) # Final norm required for Pre-LN
        
    def forward(self, src: torch.Tensor, indices=None) -> torch.Tensor:
        src = self.pos_encoder(src, indices)
        out = self.transformer_encoder(src)
        return self.norm(out)

class PatchTSTDecoder(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8, n_layers: int = 2, patch_size: int = 12, dropout: float = 0.0):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True, activation="gelu",
            norm_first=True  # Fixes Rank Collapse / Vanishing Variance
        )
        self.transformer_decoder = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model) # Final norm required for Pre-LN
        self.head = nn.Linear(d_model, patch_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(x)
        out = self.transformer_decoder(x)
        out = self.norm(out)
        return self.head(out)

class PatchTSTMAE(nn.Module):
    def __init__(self, patch_size: int = 12, d_model: int = 128, n_heads: int = 8, n_encoder_layers: int = 6, n_decoder_layers: int = 2, dropout: float = 0.0, mask_ratio: float = 0.75):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.d_model = d_model
        self.patch_embedding = PatchEmbedding(patch_size, d_model)
        self.encoder = PatchTSTEncoder(d_model, n_heads, n_encoder_layers, dropout)
        self.decoder = PatchTSTDecoder(d_model, n_heads, n_decoder_layers, patch_size, dropout)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        embeddings, _, (B, C, N) = self.patch_embedding(x)
        encoded = self.encoder(embeddings)
        return encoded.reshape(B, C, N, -1)

    def forward(self, x: torch.Tensor, return_recon: bool = False):
        B, T, C = x.shape
        embeddings, x_patched, (B, C, N) = self.patch_embedding(x)
        total_tokens = B * C
        
        # True MAE: calculate visible tokens
        len_keep = max(1, int(N * (1 - self.mask_ratio)))
        
        # Random permutation for masking
        noise = torch.rand(total_tokens, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # Keep visible patches only
        ids_keep = ids_shuffle[:, :len_keep]
        visible_embeddings = torch.gather(embeddings, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, embeddings.shape[-1]))
        
        # 1. Encode visible patches with their positional encodings
        encoded = self.encoder(visible_embeddings, indices=ids_keep)
        
        # 2. Append learnable mask tokens
        mask_tokens = self.mask_token.expand(total_tokens, N - len_keep, -1)
        decoder_input = torch.cat([encoded, mask_tokens], dim=1)
        
        # Unshuffle tokens to original sequence order
        decoder_input = torch.gather(decoder_input, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, decoder_input.shape[-1]))
        
        # 3. Decode full sequence with decoder positional encodings
        decoded_patches = self.decoder(decoder_input)
        
        # 4. Compute MSE loss in patch space directly on masked patches
        mask = torch.ones(total_tokens, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        patch_loss = ((x_patched - decoded_patches) ** 2).mean(dim=-1)
        loss = (patch_loss * mask).sum() / (mask.sum().clamp(min=1.0))
        
        if return_recon:
            # Full reconstruction for anomaly detection & visualization
            reconstruction = decoded_patches.reshape(B, C, N, self.patch_size).transpose(1, 2).reshape(B, T, C)
            mask_flat = mask.reshape(B, C, N).transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, self.patch_size).reshape(B, T, C)
            return reconstruction, mask_flat, loss
            
        return None, None, loss

