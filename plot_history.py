import json
from pathlib import Path

import matplotlib.pyplot as plt

RUNS = {
    "pretrained_adam": "Предобученная + Adam",
    "pretrained_adamw": "Предобученная + AdamW",
    "scratch_adam": "С нуля + Adam",
}
METRICS = [
    ("loss", "Функция потерь"),
    ("acc", "Accuracy"),
]

out = Path("report/variant8")
out.mkdir(parents=True, exist_ok=True)

for run, title in RUNS.items():
    path = Path("runs/variant8") / run / "history.json"
    if not path.exists():
        print("пропускаю, нет файла:", path)
        continue
    hist = json.loads(path.read_text())["history"]
    epochs = [h["epoch"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, name) in zip(axes, METRICS):
        ax.plot(epochs, [h[f"train_{key}"] for h in hist], label="train")
        ax.plot(epochs, [h[f"val_{key}"] for h in hist], label="val")
        ax.set_title(name)
        ax.set_xlabel("эпоха")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[2].plot(epochs, [h["val_precision"] for h in hist], label="val precision (macro)")
    axes[2].plot(epochs, [h["val_recall"] for h in hist], label="val recall (macro)")
    axes[2].set_title("Precision и Recall")
    axes[2].set_xlabel("эпоха")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / f"curves_{run}.png", dpi=130)
    plt.close(fig)
    print("сохранено:", out / f"curves_{run}.png")