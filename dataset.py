import pandas as pd
import albumentations as A
import cv2
import os
import torch

from torch.utils.data import Dataset
from albumentations.pytorch import ToTensorV2


class SkinLesionDataset(Dataset):
    def __init__(self, csv_file, root_dir, is_train=True):
        self.data = pd.read_csv(csv_file, header=None)
        self.root_dir = root_dir
        self.is_train = is_train

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        target_size = (224, 224)

        self.train_transfrom = A.Compose([
            A.Resize(*target_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

        self.test_transfrom = A.Compose([
            A.Resize(*target_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_name = self.data.iloc[index, 0]
        img_path = os.path.join(self.root_dir, f"{img_name}.jpg")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.is_train:
            augmented = self.train_transfrom(image=img)
        else:
            augmented = self.test_transfrom(image=img)
        img = augmented["image"]

        label = self.data.iloc[index, 1]
        label = {"benign": 0, "malignant": 1, 0.0: 0, 1.0: 1}[label]
        label = torch.tensor(label)

        return img, label

        





