import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models.hybrid_model import HybridModel
from .datasets.fma_dummy import DummySimilarityDataset


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.size(0)
        z = torch.cat([z_i, z_j], dim=0)           # (2B, D)
        sim = torch.matmul(z, z.t()) / self.temperature
        mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, -1e9)
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)
        loss = nn.CrossEntropyLoss()(sim, labels)
        return loss


def collate_fn(batch):
    # Очень простой collate; для реальных данных надо будет аккуратно паддить.
    def stack_items(key):
        return torch.stack([b["anchor"][key] for b in batch])

    audio = stack_items("audio_waveform")
    genre_ids = stack_items("genre_ids")
    mood_ids = stack_items("mood_ids")
    year_norm = stack_items("year_norm")
    pop_norm = stack_items("popularity_norm")
    ctx = stack_items("context_features")

    input_ids = torch.stack([b["anchor"]["text_tokens"]["input_ids"] for b in batch])
    attn_mask = torch.stack([b["anchor"]["text_tokens"]["attention_mask"] for b in batch])

    anchor = {
        "audio_waveform": audio,
        "text_tokens": {"input_ids": input_ids, "attention_mask": attn_mask},
        "genre_ids": genre_ids,
        "mood_ids": mood_ids,
        "year_norm": year_norm,
        "popularity_norm": pop_norm,
        "context_features": ctx,
    }
    pos = anchor  # заглушка, в реальном датасете здесь будут другие треки
    return {"anchor": anchor, "positive": pos}


def train_epoch(model, dataloader, optimizer, device, temperature: float):
    model.train()
    loss_fn = NTXentLoss(temperature=temperature)
    total_loss = 0.0
    n = 0
    for batch in dataloader:
        optimizer.zero_grad()

        def to_dev(x):
            if isinstance(x, torch.Tensor):
                return x.to(device)
            if isinstance(x, dict):
                return {kk: vv.to(device) for kk, vv in x.items()}
            return x

        anchor = {k: to_dev(v) for k, v in batch["anchor"].items()}
        positive = {k: to_dev(v) for k, v in batch["positive"].items()}

        z_anchor = model(anchor)
        z_pos = model(positive)
        loss = loss_fn(z_anchor, z_pos)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * z_anchor.size(0)
        n += z_anchor.size(0)

    return total_loss / max(n, 1)


def main(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(config["train"]["device"] if torch.cuda.is_available() else "cpu")
    model = HybridModel(config).to(device)
    dataset = DummySimilarityDataset()
    dataloader = DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )

    for epoch in range(config["train"]["epochs"]):
        loss = train_epoch(
            model,
            dataloader,
            optimizer,
            device,
            temperature=config["train"]["temperature"],
        )
        print(f"Epoch {epoch+1}: loss={loss:.4f}")

    torch.save(model.state_dict(), "hybrid_model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/example.yaml")
    args = parser.parse_args()
    main(args.config)
