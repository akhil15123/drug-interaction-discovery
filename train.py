"""
Training script for the DDI GNN model.

Usage:
    python train.py --data data/ddi_pairs.csv --epochs 50 --batch_size 32
"""

import argparse
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
import numpy as np
from pathlib import Path
from loguru import logger

from src.models.gnn import DDIPredictor
from src.data.dataset import DDIDataset, load_sample_data


def collate_pair(batch):
    """Custom collate: split packed drug-pair Data objects into two sub-batches."""
    from torch_geometric.data import Batch, Data

    list_a, list_b, ys, types = [], [], [], []
    for item in batch:
        list_a.append(Data(x=item.x_a, edge_index=item.edge_index_a, edge_attr=item.edge_attr_a))
        list_b.append(Data(x=item.x_b, edge_index=item.edge_index_b, edge_attr=item.edge_attr_b))
        ys.append(item.y)
        types.append(item.interaction_type)

    batch_a = Batch.from_data_list(list_a)
    batch_b = Batch.from_data_list(list_b)
    y = torch.cat(ys)
    t = torch.cat(types)
    return batch_a, batch_b, y, t


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for batch_a, batch_b, y, t in loader:
        batch_a, batch_b = batch_a.to(device), batch_b.to(device)
        y, t = y.to(device), t.to(device)

        optimizer.zero_grad()
        out = model(batch_a, batch_b)

        loss_bce = F.binary_cross_entropy(out["interaction_prob"], y)
        loss_type = F.cross_entropy(out["type_logits"], t)
        loss = loss_bce + 0.3 * loss_type

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0

    for batch_a, batch_b, y, t in loader:
        batch_a, batch_b = batch_a.to(device), batch_b.to(device)
        y, t = y.to(device), t.to(device)
        out = model(batch_a, batch_b)

        loss = F.binary_cross_entropy(out["interaction_prob"], y)
        total_loss += loss.item()
        all_probs.extend(out["interaction_prob"].cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    metrics = {"loss": total_loss / len(loader)}
    if all_labels.sum() > 0:
        metrics["auroc"] = roc_auc_score(all_labels, all_probs)
        metrics["auprc"] = average_precision_score(all_labels, all_probs)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to DDI CSV (omit to use sample data)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--out_dir", default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Data
    if args.data:
        dataset = DDIDataset(args.data)
    else:
        logger.warning("No data CSV provided — using tiny sample data")
        import pandas as pd, tempfile, os
        df = load_sample_data()
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        df.to_csv(tmp.name, index=False)
        dataset = DDIDataset(tmp.name)

    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
    train_ds = [dataset[i] for i in train_idx]
    val_ds = [dataset[i] for i in val_idx]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pair)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pair)

    # Model
    model = DDIPredictor(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_interaction_types=5,
    ).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    best_auroc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        auroc = val_metrics.get("auroc", 0)
        auprc = val_metrics.get("auprc", 0)
        logger.info(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"AUROC={auroc:.4f} AUPRC={auprc:.4f}"
        )

        if auroc > best_auroc:
            best_auroc = auroc
            ckpt_path = f"{args.out_dir}/best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "auroc": auroc,
                "args": vars(args),
            }, ckpt_path)
            logger.info(f"Saved best model → {ckpt_path} (AUROC={auroc:.4f})")

    logger.info(f"Training complete. Best AUROC: {best_auroc:.4f}")


if __name__ == "__main__":
    main()
