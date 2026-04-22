import cv2
import numpy as np
import torch


def rgb_to_lab(rgb_image):
    if rgb_image.dtype != np.float32:
        rgb_image = rgb_image.astype(np.float32)
    
    if rgb_image.max() > 1.0:
        rgb_image = rgb_image / 255.0
    
    lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    return lab_image


def lab_to_rgb(lab_image):
    if lab_image.dtype != np.float32:
        lab_image = lab_image.astype(np.float32)
    
    rgb_image = cv2.cvtColor(lab_image, cv2.COLOR_LAB2RGB)
    
    rgb_image = np.clip(rgb_image, 0.0, 1.0)
    rgb_image = (rgb_image * 255).astype(np.uint8)
    
    return rgb_image


def denormalize_L(L_normalized):
    if isinstance(L_normalized, torch.Tensor):
        L = L_normalized * 100.0
    else:
        L = L_normalized * 100.0
    return L


def denormalize_ab(ab_normalized):
    if isinstance(ab_normalized, torch.Tensor):
        ab = ab_normalized * 255.0 - 128.0
    else:
        ab = ab_normalized * 255.0 - 128.0
    return ab


def normalize_L(L):
    if isinstance(L, torch.Tensor):
        L_normalized = L / 100.0
    else:
        L_normalized = L / 100.0
    return L_normalized


def normalize_ab(ab):
    if isinstance(ab, torch.Tensor):
        ab_normalized = (ab + 128.0) / 255.0
    else:
        ab_normalized = (ab + 128.0) / 255.0
    return ab_normalized


def combine_l_ab_to_lab(L, ab):
    if isinstance(L, torch.Tensor):
        L = L.cpu().numpy() if L.is_cuda else L.numpy()
    if isinstance(ab, torch.Tensor):
        ab = ab.cpu().numpy() if ab.is_cuda else ab.numpy()
    
    if L.ndim == 4:
        L = L.squeeze(0).squeeze(0)
    elif L.ndim == 3:
        L = L.squeeze(0)
    
    if ab.ndim == 4:
        ab = ab.squeeze(0)
        ab = ab.transpose(1, 2, 0)
    elif ab.ndim == 3:
        ab = ab.transpose(1, 2, 0)
    
    lab = np.zeros((L.shape[0], L.shape[1], 3), dtype=np.float32)
    lab[:, :, 0] = L
    lab[:, :, 1:] = ab
    
    return lab


def lab_to_rgb_from_tensors(L_tensor, ab_tensor, denormalize=True):
    if denormalize:
        L = denormalize_L(L_tensor)
        ab = denormalize_ab(ab_tensor)
    else:
        L = L_tensor
        ab = ab_tensor
    
    lab_image = combine_l_ab_to_lab(L, ab)
    rgb_image = lab_to_rgb(lab_image)
    
    return rgb_image


def get_l_channel_from_rgb(rgb_image, normalize=True):
    lab_image = rgb_to_lab(rgb_image)
    L = lab_image[:, :, 0]
    
    if normalize:
        L = normalize_L(L)
    
    return L


def get_ab_channels_from_rgb(rgb_image, normalize=True):
    lab_image = rgb_to_lab(rgb_image)
    ab = lab_image[:, :, 1:]
    
    if normalize:
        ab = normalize_ab(ab)
    
    return ab


def create_gray_image_from_lab(lab_image):
    L = lab_image[:, :, 0]
    L_normalized = L / 100.0
    gray_image = np.stack([L_normalized, L_normalized, L_normalized], axis=2)
    gray_image = (gray_image * 255).astype(np.uint8)
    return gray_image


def resize_image(image, size, interpolation=cv2.INTER_AREA):
    if isinstance(size, int):
        size = (size, size)
    return cv2.resize(image, size, interpolation=interpolation)


def tensor_to_numpy_image(tensor):
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    
    if tensor.ndim == 3:
        if tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        else:
            tensor = tensor.permute(1, 2, 0)
    
    if isinstance(tensor, torch.Tensor):
        if tensor.is_cuda:
            tensor = tensor.cpu()
        numpy_image = tensor.numpy()
    else:
        numpy_image = tensor
    
    return numpy_image


def numpy_to_tensor_image(numpy_image, add_batch_dim=True):
    if numpy_image.ndim == 2:
        numpy_image = np.expand_dims(numpy_image, axis=0)
    elif numpy_image.ndim == 3:
        numpy_image = numpy_image.transpose(2, 0, 1)
    
    tensor = torch.from_numpy(numpy_image).float()
    
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    
    return tensor
