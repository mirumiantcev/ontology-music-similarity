import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):
    """Simple encoder for categorical + numeric metadata."""

    def __init__(
            self,
            num_genres: int,
            num_moods: int,
            proj_dim: int = 512,
            hidden_dim: int = 256,
    ):
        super().__init__()
        self.genre_emb = nn.Embedding(num_genres, hidden_dim)
        self.mood_emb = nn.Embedding(num_moods, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(
            self,
            genre_ids: torch.Tensor,
            mood_ids: torch.Tensor,
            year_norm: torch.Tensor,
            popularity_norm: torch.Tensor,
    ) -> torch.Tensor:
        g = self.genre_emb(genre_ids)
        m = self.mood_emb(mood_ids)
        num_feats = torch.stack([year_norm, popularity_norm], dim=-1)
        x = torch.cat([g, m, num_feats], dim=-1)
        z = self.ffn(x)
        return nn.functional.normalize(z, dim=-1)
