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
        x_patched = x.transpose(1, 2).reshape(B, C, num_patches, self.patch_size)
        x_patched = x_patched.reshape(B * C, num_patches, self.patch_size)
        embeddings = self.proj(x_patched)
        return embeddings, (B, C, num_patches)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return x

class PatchTSTEncoder(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8, n_layers: int = 6, dropout: float = 0.3):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src = src.transpose(0, 1)
        src = self.pos_encoder(src)
        src = src.transpose(0, 1)
        out = self.transformer_encoder(src)
        return out

class PatchTSTDecoder(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8, n_layers: int = 2, patch_size: int = 12, dropout: float = 0.3):
        super().__init__()
        decoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, patch_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.transformer_decoder(x)
        return self.head(out)

class PatchTSTMAE(nn.Module):
    def __init__(self, patch_size: int = 12, d_model: int = 128, n_heads: int = 8, n_encoder_layers: int = 6, n_decoder_layers: int = 2, dropout: float = 0.3, mask_ratio: float = 0.75):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.patch_embedding = PatchEmbedding(patch_size, d_model)
        self.encoder = PatchTSTEncoder(d_model, n_heads, n_encoder_layers, dropout)
        self.decoder = PatchTSTDecoder(d_model, n_heads, n_decoder_layers, patch_size, dropout)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        embeddings, (B, C, N) = self.patch_embedding(x)
        encoded = self.encoder(embeddings)
        return encoded.reshape(B, C, N, -1)

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        embeddings, (B, C, N) = self.patch_embedding(x)
        
        noise = torch.rand(B * C, N, device=x.device)
        mask = (noise < self.mask_ratio).float()
        
        masked_embeddings = embeddings.clone()
        mask_expanded = mask.unsqueeze(-1)
        masked_embeddings = masked_embeddings * (1 - mask_expanded) + self.mask_token * mask_expanded
        
        encoded = self.encoder(masked_embeddings)
        decoded = self.decoder(encoded)
        
        reconstruction = decoded.reshape(B, C, N, self.patch_size).transpose(1, 2)
        reconstruction = reconstruction.reshape(B, T, C)
        
        mask_flat = mask.reshape(B, C, N).transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, self.patch_size).reshape(B, T, C)
        loss = (((x - reconstruction) ** 2) * mask_flat).sum() / (mask_flat.sum() + 1e-8)
        
        return reconstruction, mask_flat, loss
