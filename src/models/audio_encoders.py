import torch
import torch.nn as nn
from transformers import Wav2Vec2Model


class Wav2Vec2Encoder(nn.Module):
    """Wrapper around a pretrained Wav2Vec2 encoder.

    Produces a single L2-normalized embedding per audio segment.
    """

    def __init__(
            self,
            model_name: str = "facebook/wav2vec2-base-960h",
            proj_dim: int = 512,
            freeze_encoder: bool = True,
    ):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        if freeze_encoder:
            for p in self.model.parameters():
                p.requires_grad = False
        hidden_size = self.model.config.hidden_size
        self.proj = nn.Linear(hidden_size, proj_dim)

    def forward(
            self,
            audio_waveform: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        audio_waveform: (B, T)
        """
        out = self.model(audio_waveform, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # (B, T, H)
        pooled = hidden.mean(dim=1)
        z = self.proj(pooled)
        return nn.functional.normalize(z, dim=-1)
