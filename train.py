import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score
from tqdm import tqdm

from data import make_loaders
from model import build_model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()                       # режим обучения
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


@torch.no_grad()                        
def evaluate(model, loader, criterion, device):
    model.eval()                        # режим оценки
    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        n += labels.size(0)
        all_preds += outputs.argmax(dim=1).tolist()
        all_labels += labels.tolist()
    correct = sum(p == t for p, t in zip(all_preds, all_labels))
    return {
        "loss": total_loss / n,
        "acc": correct / n,
        "precision": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall": recall_score(all_labels, all_preds, average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="имя запуска, например pretrained_adam")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda"
    out_dir = Path("runs/variant8") / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = make_loaders(batch_size=args.batch_size)
    model = build_model(pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_acc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        scheduler.step()

        val = evaluate(model, val_loader, criterion, device)

        record = {
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val["loss"], "val_acc": val["acc"],
            "val_precision": val["precision"], "val_recall": val["recall"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - start,
        }
        history.append(record)
        print(
            f"эпоха {epoch}/{args.epochs}: "
            f"train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val loss {val['loss']:.3f} acc {val['acc']:.3f} "
            f"P {val['precision']:.3f} R {val['recall']:.3f} | "
            f"{record['seconds']:.0f} c"
        )

        if val["acc"] > best_acc:       # сохраняем веса лучшей по валидации модели
            best_acc = val["acc"]
            torch.save(model.state_dict(), out_dir / "best.pth")

        with open(out_dir / "history.json", "w") as f:
            json.dump({"args": vars(args), "history": history}, f, indent=2)

    print("лучшая точность на валидации:", round(best_acc, 4))


if __name__ == "__main__":
    main()