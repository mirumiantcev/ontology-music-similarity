import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """Transformer-based text encoder.

    Assumes that tokenization is done outside; expects dict with
    'input_ids' and 'attention_mask'.
    """

    def __init__(
            self,
            model_name: str = "sentence-transformers/all-mpnet-base-v2",
            proj_dim: int = 512,
            freeze_encoder: bool = True,
    ):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        if freeze_encoder:
            for p in self.model.parameters():
                p.requires_grad = False
        hidden_size = self.model.config.hidden_size
        self.proj = nn.Linear(hidden_size, proj_dim)

    def forward(self, tokens: dict) -> torch.Tensor:
        out = self.model(**tokens)
        last_hidden = out.last_hidden_state           # (B, T, H)
        mask = tokens["attention_mask"].unsqueeze(-1) # (B, T, 1)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        z = self.proj(pooled)
        return nn.functional.normalize(z, dim=-1)
