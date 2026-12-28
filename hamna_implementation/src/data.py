from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from .common import CLASSES, CLASS_TO_IDX

class HistologyDataset(Dataset):
    def __init__(self, frame, train=False, conventional_aug=False):
        self.frame = frame.reset_index(drop=True).copy()
        self.train = train
        ops = [transforms.Resize((224, 224))]
        if train and conventional_aug:
            ops += [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(90),
            ]
        ops += [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))
        ]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.path) as im:
            image = im.convert("RGB")
        x = self.transform(image)
        y = CLASS_TO_IDX[row.label]
        return x, y

def read_manifest(path):
    frame = pd.read_csv(path)
    required = {"path", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain columns: {required}")
    frame = frame[frame.label.isin(CLASSES)].copy()
    missing = [p for p in frame.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image paths missing; first: {missing[0]}")
    return frame
