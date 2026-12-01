import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)

from data import make_loaders
from model import build_model

RUNS = {
    "pretrained_adam": "Предобученная + Adam",
    "pretrained_adamw": "Предобученная + AdamW",
    "scratch_adam": "С нуля + Adam",
}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, confs = [], []
    for images, _ in loader:
        outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)   # оценки -> вероятности (в сумме 1)
        pred = outputs.argmax(dim=1)
        preds += pred.tolist()
        confs += probs.max(dim=1).values.tolist()
    return np.array(preds), np.array(confs)


def main():
    device = "cuda"
    out = Path("report/variant8")
    out.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv("splits/test.csv")
    y_true = test_df["label"].to_numpy()
    classes = (test_df.drop_duplicates("label").sort_values("label")["breed"].tolist())
    _, _, test_loader = make_loaders()

    all_metrics = {}
    for run, title in RUNS.items():
        model = build_model(pretrained=False).to(device)
        model.load_state_dict(torch.load(Path("runs/variant8") / run / "best.pth"))
        y_pred, conf = predict(model, test_loader, device)

        # 1. Метрики
        m = {"accuracy": accuracy_score(y_true, y_pred)}
        for avg in ["macro", "weighted"]:
            m[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
            m[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        all_metrics[run] = m
        print(f"\n{title}")
        for k, v in m.items():
            print(f"  {k}: {v:.4f}")

        # 2. Precision и Recall по каждой породе
        rep = classification_report(y_true, y_pred, target_names=classes,
                                    output_dict=True, zero_division=0)
        per_class = pd.DataFrame(rep).T.iloc[:len(classes)]
        per_class.to_csv(out / f"per_class_{run}.csv")
        worst = per_class.sort_values("recall").head(5)
        print("  хуже всего распознаются:",
              ", ".join(f"{b} ({r:.2f})" for b, r in worst["recall"].items()))

        # 3. Матрица ошибок
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, cmap="viridis")
        ax.set_title(f"Матрица ошибок: {title}")
        ax.set_xlabel("предсказанный класс")
        ax.set_ylabel("истинный класс")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{run}.png", dpi=130)
        plt.close(fig)

        # 4. Какие породы путает чаще всего
        off = cm.copy()
        np.fill_diagonal(off, 0)
        pairs = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:10], off.shape))[0]
        lines = [f"{classes[t]} -> {classes[p]}: {off[t, p]}" for t, p in pairs]
        (out / f"top_confusions_{run}.txt").write_text("\n".join(lines), encoding="utf-8")
        print("  чаще всего путает:", "; ".join(lines[:3]))

        # 5. Примеры: 4 верных и 4 ошибочных
        rng = np.random.default_rng(42)
        right = rng.choice(np.where(y_pred == y_true)[0], 4, replace=False)
        wrong = rng.choice(np.where(y_pred != y_true)[0], 4, replace=False)
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
        for ax, i in zip(axes.flat, list(right) + list(wrong)):
            ax.imshow(Image.open(test_df["path"][i]).convert("RGB"))
            ok = y_pred[i] == y_true[i]
            ax.set_title(f"истина: {classes[y_true[i]]}\nответ: {classes[y_pred[i]]} ({conf[i]:.0%})",
                         color="green" if ok else "red", fontsize=10)
            ax.axis("off")
        fig.suptitle(f"{title}: верхний ряд — верно, нижний — ошибки")
        fig.tight_layout()
        fig.savefig(out / f"examples_{run}.png", dpi=130)
        plt.close(fig)

    with open(out / "test_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nвсё сохранено в папку report/variant8/")


if __name__ == "__main__":
    main()