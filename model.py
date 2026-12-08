"""ConvNeXt-Tiny, собранная вручную из слоёв PyTorch.

Архитектура по статье Liu Z. et al. "A ConvNet for the 2020s" (CVPR 2022),
https://arxiv.org/abs/2201.03545.

Имена параметров совпадают с torchvision.models.convnext_tiny, поэтому
в эту сеть можно загрузить официальные веса ImageNet-1K (файл весов,
без импорта готовой модели), а также уже обученные best.pth.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 120

# Веса ImageNet-1K для ConvNeXt-Tiny (те же, что ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
IMAGENET_WEIGHTS_URL = "https://download.pytorch.org/models/convnext_tiny-983f1562.pth"

# Конфигурация Tiny: число каналов и число блоков на каждой из 4 стадий
DIMS = [96, 192, 384, 768]
DEPTHS = [3, 3, 9, 3]
DROP_PATH_RATE = 0.1   # максимальная вероятность stochastic depth


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm по каналам для тензора формы (N, C, H, W)."""

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)                       # (N, H, W, C)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)                    # обратно (N, C, H, W)


class Permute(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class StochasticDepth(nn.Module):
    """Случайно «выключает» остаточную ветвь блока для части примеров батча.

    Работает только при обучении; при оценке ничего не меняет.
    """

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype).bernoulli_(keep)
        return x * mask / keep


class CNBlock(nn.Module):
    """Блок ConvNeXt:
    DW-свёртка 7x7 -> LayerNorm -> Linear(C, 4C) -> GELU -> Linear(4C, C)
    -> умножение на layer scale -> stochastic depth -> + вход (остаточная связь).
    """

    def __init__(self, dim: int, drop_path: float, layer_scale: float = 1e-6):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True),  # 0: depthwise
            Permute([0, 2, 3, 1]),                                               # 1: (N,H,W,C)
            nn.LayerNorm(dim, eps=1e-6),                                         # 2
            nn.Linear(dim, 4 * dim),                                             # 3: pointwise, расширение
            nn.GELU(),                                                           # 4
            nn.Linear(4 * dim, dim),                                             # 5: pointwise, сжатие
            Permute([0, 3, 1, 2]),                                               # 6: (N,C,H,W)
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)
        self.stochastic_depth = StochasticDepth(drop_path)

    def forward(self, x):
        out = self.layer_scale * self.block(x)
        return x + self.stochastic_depth(out)


class ConvNeXtTiny(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        layers = []

        # Stem: «нарезка» изображения на патчи 4x4 (224x224 -> 56x56)
        layers.append(nn.Sequential(
            nn.Conv2d(3, DIMS[0], kernel_size=4, stride=4, bias=True),
            LayerNorm2d(DIMS[0], eps=1e-6),
        ))

        total_blocks = sum(DEPTHS)
        block_id = 0
        for stage, (dim, depth) in enumerate(zip(DIMS, DEPTHS)):
            blocks = []
            for _ in range(depth):
                # вероятность stochastic depth растёт линейно от 0 до DROP_PATH_RATE
                p = DROP_PATH_RATE * block_id / (total_blocks - 1.0)
                blocks.append(CNBlock(dim, p))
                block_id += 1
            layers.append(nn.Sequential(*blocks))

            # Downsampling между стадиями: размер /2, каналы x2
            if stage < len(DIMS) - 1:
                layers.append(nn.Sequential(
                    LayerNorm2d(dim, eps=1e-6),
                    nn.Conv2d(dim, DIMS[stage + 1], kernel_size=2, stride=2),
                ))

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            LayerNorm2d(DIMS[-1], eps=1e-6),
            nn.Flatten(1),
            nn.Linear(DIMS[-1], num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        # Инициализация как в статье: усечённое нормальное распределение, std = 0.02
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)      # (N, 768, 7, 7)
        x = self.avgpool(x)       # (N, 768, 1, 1)
        return self.classifier(x)  # (N, num_classes)


def build_model(pretrained: bool):
    model = ConvNeXtTiny(num_classes=1000)
    if pretrained:
        # Загружаем только веса (тензоры), архитектура — наша
        state = torch.hub.load_state_dict_from_url(IMAGENET_WEIGHTS_URL, progress=True)
        model.load_state_dict(state, strict=True)

    # Новый классификационный слой под 120 пород
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


if __name__ == "__main__":
    model = build_model(pretrained=False)
    print("последний слой:", model.classifier[-1])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"параметров: {n_params / 1e6:.1f} млн")
    x = torch.randn(4, 3, 224, 224)
    print("выход сети:", model(x).shape)