import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from .config import Config


class ColorizationDataset(Dataset):
    def __init__(self, data_dir, image_size=Config.IMAGE_SIZE, transform=None):
        self.data_dir = data_dir
        self.image_size = image_size
        self.transform = transform
        self.image_files = self._get_image_files()
        
    def _get_image_files(self):
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        image_files = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    image_files.append(os.path.join(root, file))
        return image_files
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        img_rgb = cv2.resize(img_rgb, (self.image_size, self.image_size), 
                              interpolation=cv2.INTER_AREA)
        
        img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        
        img_lab = img_lab.astype(np.float32)
        
        L = img_lab[:, :, 0]
        ab = img_lab[:, :, 1:]
        
        L = self._normalize_L(L)
        ab = self._normalize_ab(ab)
        
        L = np.expand_dims(L, axis=0)
        ab = ab.transpose(2, 0, 1)
        
        L_tensor = torch.from_numpy(L).float()
        ab_tensor = torch.from_numpy(ab).float()
        
        return L_tensor, ab_tensor
    
    def _normalize_L(self, L):
        L = L / 100.0
        return L
    
    def _normalize_ab(self, ab):
        ab = (ab + 128.0) / 255.0
        return ab
    
    def _denormalize_L(self, L):
        L = L * 100.0
        return L
    
    def _denormalize_ab(self, ab):
        ab = ab * 255.0 - 128.0
        return ab


def get_data_loader(data_dir, batch_size=Config.BATCH_SIZE, 
                    image_size=Config.IMAGE_SIZE, shuffle=True, 
                    num_workers=0):
    dataset = ColorizationDataset(
        data_dir=data_dir,
        image_size=image_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader, dataset


def load_image_for_inference(image_path, image_size=Config.IMAGE_SIZE):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    original_size = img_rgb.shape[:2]
    
    img_rgb_resized = cv2.resize(img_rgb, (image_size, image_size), 
                                  interpolation=cv2.INTER_AREA)
    
    img_lab = cv2.cvtColor(img_rgb_resized, cv2.COLOR_RGB2LAB)
    img_lab = img_lab.astype(np.float32)
    
    L = img_lab[:, :, 0]
    L = L / 100.0
    L = np.expand_dims(L, axis=0)
    L = np.expand_dims(L, axis=0)
    
    L_tensor = torch.from_numpy(L).float()
    
    return L_tensor, original_size, img_rgb


def tensor_to_numpy(tensor):
    if tensor.is_cuda:
        tensor = tensor.cpu()
    return tensor.numpy()


def numpy_to_tensor(array):
    return torch.from_numpy(array).float()
