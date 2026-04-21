import torch
import gc
import os
import cv2
import numpy as np
from typing import Optional


def validate_and_get_device(requested_device=None) -> torch.device:
    if requested_device is None:
        if torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')
    
    if isinstance(requested_device, torch.device):
        device_str = requested_device.type
        device_index = requested_device.index
    else:
        device_str = str(requested_device).lower()
        device_index = None
        if ':' in device_str:
            parts = device_str.split(':')
            device_str = parts[0]
            if len(parts) > 1 and parts[1].isdigit():
                device_index = int(parts[1])
    
    if device_str in ['cuda', 'gpu']:
        if torch.cuda.is_available():
            if device_index is not None:
                if device_index < torch.cuda.device_count():
                    return torch.device(f'cuda:{device_index}')
                else:
                    print(f"警告: CUDA 设备 {device_index} 不可用，可用设备数: {torch.cuda.device_count()}")
                    print("自动回退到 cuda:0")
                    return torch.device('cuda:0')
            return torch.device('cuda')
        else:
            print("警告: CUDA 不可用，自动回退到 CPU")
            return torch.device('cpu')
    
    elif device_str == 'cpu':
        return torch.device('cpu')
    
    else:
        print(f"警告: 未知设备类型 '{device_str}'，自动回退到 {'cuda' if torch.cuda.is_available() else 'cpu'}")
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def cleanup_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cleanup_memory(*objects):
    for obj in objects:
        if obj is not None:
            del obj
    gc.collect()
    cleanup_cuda_cache()


def is_valid_image_file(filepath: str) -> bool:
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    return filepath.lower().endswith(valid_extensions)


def get_device_info(device: torch.device) -> dict:
    info = {
        'device': device,
        'type': device.type,
        'cuda_available': torch.cuda.is_available(),
    }
    
    if device.type == 'cuda' and torch.cuda.is_available():
        device_idx = device.index if device.index is not None else 0
        info['device_name'] = torch.cuda.get_device_name(device_idx)
        info['device_count'] = torch.cuda.device_count()
        info['current_device'] = torch.cuda.current_device()
        
        try:
            total_memory = torch.cuda.get_device_properties(device_idx).total_memory
            allocated_memory = torch.cuda.memory_allocated(device_idx)
            reserved_memory = torch.cuda.memory_reserved(device_idx)
            
            info['total_memory_gb'] = round(total_memory / (1024**3), 2)
            info['allocated_memory_gb'] = round(allocated_memory / (1024**3), 2)
            info['reserved_memory_gb'] = round(reserved_memory / (1024**3), 2)
        except Exception:
            pass
    
    return info


def print_device_info(device: torch.device):
    info = get_device_info(device)
    print(f"设备信息:")
    print(f"  类型: {info['type']}")
    if 'device_name' in info:
        print(f"  名称: {info['device_name']}")
        print(f"  总显存: {info['total_memory_gb']} GB")
        print(f"  已分配: {info['allocated_memory_gb']} GB")
