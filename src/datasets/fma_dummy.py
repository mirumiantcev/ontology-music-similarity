import torch
from torch.utils.data import Dataset


class DummySimilarityDataset(Dataset):
    """Placeholder dataset for debugging the pipeline.

    TODO: eplace with a real FMA/MSD/GTZAN loader that returns
    (anchor, positive) pairs.
    """

    def __len__(self):
        return 100

    def __getitem__(self, idx):
        T = 16000
        audio = torch.randn(T)
        text_tokens = {
            "input_ids": torch.randint(0, 1000, (16,)),
            "attention_mask": torch.ones(16, dtype=torch.long),
        }
        sample = {
            "audio_waveform": audio,
            "text_tokens": text_tokens,
            "genre_ids": torch.tensor(0, dtype=torch.long),
            "mood_ids": torch.tensor(0, dtype=torch.long),
            "year_norm": torch.tensor(0.0),
            "popularity_norm": torch.tensor(0.0),
            "context_features": torch.zeros(16),
        }
        return {"anchor": sample, "positive": sample}
