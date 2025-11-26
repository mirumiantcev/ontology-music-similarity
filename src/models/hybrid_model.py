import torch
import torch.nn as nn

from .audio_encoders import Wav2Vec2Encoder
from .text_encoders import TextEncoder
from .metadata_encoder import MetadataEncoder


class GatingNetwork(nn.Module):
    def __init__(self, context_dim: int, num_modalities: int):
        super().__init__()
        self.fc = nn.Linear(context_dim, num_modalities)

    def forward(self, context_features: torch.Tensor) -> torch.Tensor:
        logits = self.fc(context_features)   # (B, M)
        return torch.softmax(logits, dim=-1) # (B, M)


class MultimodalTransformer(nn.Module):
    """Transformer encoder over a short sequence of modality tokens."""

    def __init__(
            self,
            dim: int = 512,
            num_layers: int = 2,
            num_heads: int = 8,
            num_modalities: int = 3,
            context_dim: int = 16,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.modality_type_emb = nn.Embedding(num_modalities, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.gating = GatingNetwork(context_dim=context_dim, num_modalities=num_modalities)

    def forward(self, modality_embeddings, modality_ids, context_features):
        """
        modality_embeddings: list of (B, D)
        modality_ids: list[int]
        context_features: (B, C)
        """
        B = modality_embeddings[0].size(0)
        device = modality_embeddings[0].device

        gate_weights = self.gating(context_features)  # (B, M)
        fused_tokens = []
        for i, emb in enumerate(modality_embeddings):
            w = gate_weights[:, i].unsqueeze(-1)      # (B, 1)
            gated_emb = emb * w
            mod_id = torch.full((B,), modality_ids[i], device=device, dtype=torch.long)
            mod_emb = self.modality_type_emb(mod_id)
            fused_tokens.append(gated_emb + mod_emb)

        tokens = torch.stack(fused_tokens, dim=1)      # (B, M, D)
        cls = self.cls_token.expand(B, -1, -1)         # (B, 1, D)
        x = torch.cat([cls, tokens], dim=1)            # (B, 1+M, D)
        out = self.encoder(x)                          # (B, 1+M, D)
        cls_out = out[:, 0, :]
        return nn.functional.normalize(cls_out, dim=-1)


class HybridModel(nn.Module):
    """Top-level multimodal model used in the experiments."""

    def __init__(self, config: dict):
        super().__init__()
        proj_dim = config["model"]["proj_dim"]
        self.wav2vec = Wav2Vec2Encoder(
            model_name=config["model"]["wav2vec_model"],
            proj_dim=proj_dim,
            freeze_encoder=True,
        )
        self.text_enc = TextEncoder(
            model_name=config["model"]["text_model"],
            proj_dim=proj_dim,
            freeze_encoder=True,
        )
        self.meta_enc = MetadataEncoder(
            num_genres=config["model"]["num_genres"],
            num_moods=config["model"]["num_moods"],
            proj_dim=proj_dim,
        )
        self.mm_transformer = MultimodalTransformer(
            dim=proj_dim,
            num_layers=config["model"]["num_layers"],
            num_heads=config["model"]["num_heads"],
            num_modalities=config["model"]["num_modalities"],
            context_dim=config["model"]["context_dim"],
        )

    def forward(self, batch: dict) -> torch.Tensor:
        audio_emb = self.wav2vec(
            batch["audio_waveform"],
            attention_mask=batch.get("audio_mask", None),
        )
        text_emb = self.text_enc(batch["text_tokens"])
        meta_emb = self.meta_enc(
            batch["genre_ids"],
            batch["mood_ids"],
            batch["year_norm"],
            batch["popularity_norm"],
        )
        modality_embeddings = [audio_emb, text_emb, meta_emb]
        modality_ids = [0, 1, 2]
        context_features = batch["context_features"]
        song_emb = self.mm_transformer(
            modality_embeddings,
            modality_ids,
            context_features,
        )
        return song_emb
