import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Среднее и стандартное отклонение каналов RGB по ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Для обучения: случайные аугментации
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


class DogsDataset(Dataset):
    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), int(row["label"])


def make_loaders(batch_size=32, num_workers=4):
    train_ds = DogsDataset("splits/train.csv", train_tf)
    val_ds = DogsDataset("splits/val.csv", eval_tf)
    test_ds = DogsDataset("splits/test.csv", eval_tf)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, **common)  
    val_loader = DataLoader(val_ds, shuffle=False, **common)      
    test_loader = DataLoader(test_ds, shuffle=False, **common)    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = make_loaders()
    images, labels = next(iter(train_loader))
    print("батч картинок:", images.shape)
    print("батч меток:", labels.shape, labels[:8])
    print("батчей в train/val/test:", len(train_loader), len(val_loader), len(test_loader))