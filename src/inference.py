import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional
import matplotlib.pyplot as plt

from .config import Config
from .model import get_model, load_checkpoint
from .color_space import (
    denormalize_L, denormalize_ab, combine_l_ab_to_lab,
    lab_to_rgb, create_gray_image_from_lab, resize_image
)


class Colorizer:
    def __init__(
        self,
        model_path: str,
        model_type: str = 'unet',
        device: Optional[torch.device] = None,
        image_size: int = Config.IMAGE_SIZE
    ):
        self.image_size = image_size
        
        if device is None:
            self.device = torch.device(
                Config.DEVICE if torch.cuda.is_available() else 'cpu'
            )
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")
        
        print(f"加载模型: {model_type}")
        self.model = get_model(model_type=model_type, device=self.device)
        
        print(f"加载权重: {model_path}")
        self.model, self.checkpoint = load_checkpoint(
            self.model, model_path, self.device
        )
        
        self.model.eval()
        print(f"模型加载完成，Epoch: {self.checkpoint.get('epoch', '未知')}")
    
    def _preprocess(self, image_path: str) -> Tuple[torch.Tensor, Tuple[int, int], np.ndarray]:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        original_size = img_rgb.shape[:2]
        
        img_rgb_resized = cv2.resize(
            img_rgb, (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )
        
        img_lab = cv2.cvtColor(img_rgb_resized, cv2.COLOR_RGB2LAB)
        img_lab = img_lab.astype(np.float32)
        
        L = img_lab[:, :, 0]
        L_normalized = L / 100.0
        
        L_tensor = torch.from_numpy(L_normalized).float()
        L_tensor = L_tensor.unsqueeze(0).unsqueeze(0)
        L_tensor = L_tensor.to(self.device)
        
        return L_tensor, original_size, img_rgb
    
    def _postprocess(
        self,
        L_tensor: torch.Tensor,
        ab_tensor: torch.Tensor,
        original_size: Tuple[int, int]
    ) -> np.ndarray:
        L = denormalize_L(L_tensor)
        ab = denormalize_ab(ab_tensor)
        
        lab_image = combine_l_ab_to_lab(L, ab)
        
        rgb_image = lab_to_rgb(lab_image)
        
        if original_size[0] != self.image_size or original_size[1] != self.image_size:
            rgb_image = cv2.resize(
                rgb_image, (original_size[1], original_size[0]),
                interpolation=cv2.INTER_LANCZOS4
            )
        
        return rgb_image
    
    def colorize(self, image_path: str, return_original: bool = False):
        L_tensor, original_size, original_rgb = self._preprocess(image_path)
        
        with torch.no_grad():
            ab_pred = self.model(L_tensor)
        
        colorized_rgb = self._postprocess(L_tensor, ab_pred, original_size)
        
        if return_original:
            return colorized_rgb, original_rgb
        return colorized_rgb
    
    def colorize_from_array(self, rgb_array: np.ndarray):
        original_size = rgb_array.shape[:2]
        
        img_rgb_resized = cv2.resize(
            rgb_array, (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )
        
        img_lab = cv2.cvtColor(img_rgb_resized, cv2.COLOR_RGB2LAB)
        img_lab = img_lab.astype(np.float32)
        
        L = img_lab[:, :, 0]
        L_normalized = L / 100.0
        
        L_tensor = torch.from_numpy(L_normalized).float()
        L_tensor = L_tensor.unsqueeze(0).unsqueeze(0)
        L_tensor = L_tensor.to(self.device)
        
        with torch.no_grad():
            ab_pred = self.model(L_tensor)
        
        colorized_rgb = self._postprocess(L_tensor, ab_pred, original_size)
        
        return colorized_rgb
    
    def save_result(self, colorized_image: np.ndarray, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        bgr_image = cv2.cvtColor(colorized_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, bgr_image)
        print(f"结果已保存到: {save_path}")


def create_comparison_plot(
    original_gray: np.ndarray,
    colorized: np.ndarray,
    original_color: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    if original_color is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_gray)
        axes[0].set_title('输入 (黑白)', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(colorized)
        axes[1].set_title('模型上色结果', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(original_color)
        axes[2].set_title('原始彩色 (Ground Truth)', fontsize=12)
        axes[2].axis('off')
        
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        axes[0].imshow(original_gray)
        axes[0].set_title('输入 (黑白)', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(colorized)
        axes[1].set_title('模型上色结果', fontsize=12)
        axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def colorize_single_image(
    image_path: str,
    model_path: str,
    model_type: str = 'unet',
    save_path: Optional[str] = None,
    show_comparison: bool = True,
    device: Optional[torch.device] = None
):
    colorizer = Colorizer(
        model_path=model_path,
        model_type=model_type,
        device=device
    )
    
    print(f"\n处理图像: {image_path}")
    colorized_rgb, original_rgb = colorizer.colorize(image_path, return_original=True)
    
    original_lab = cv2.cvtColor(original_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    original_gray = create_gray_image_from_lab(original_lab)
    
    if save_path:
        colorizer.save_result(colorized_rgb, save_path)
        
        comparison_path = os.path.join(
            os.path.dirname(save_path),
            'comparison_' + os.path.basename(save_path)
        )
        create_comparison_plot(
            original_gray=original_gray,
            colorized=colorized_rgb,
            original_color=original_rgb,
            save_path=comparison_path,
            show=show_comparison
        )
    elif show_comparison:
        create_comparison_plot(
            original_gray=original_gray,
            colorized=colorized_rgb,
            original_color=original_rgb,
            show=True
        )
    
    return colorized_rgb, original_rgb, original_gray


def colorize_directory(
    input_dir: str,
    output_dir: str,
    model_path: str,
    model_type: str = 'unet',
    device: Optional[torch.device] = None
):
    os.makedirs(output_dir, exist_ok=True)
    
    colorizer = Colorizer(
        model_path=model_path,
        model_type=model_type,
        device=device
    )
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(valid_extensions)
    ]
    
    print(f"找到 {len(image_files)} 张图像待处理\n")
    
    for idx, filename in enumerate(image_files, 1):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f'colorized_{filename}')
        comparison_path = os.path.join(output_dir, f'comparison_{filename}')
        
        print(f"[{idx}/{len(image_files)}] 处理: {filename}")
        
        try:
            colorized_rgb, original_rgb = colorizer.colorize(input_path, return_original=True)
            
            original_lab = cv2.cvtColor(original_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            original_gray = create_gray_image_from_lab(original_lab)
            
            colorizer.save_result(colorized_rgb, output_path)
            
            create_comparison_plot(
                original_gray=original_gray,
                colorized=colorized_rgb,
                original_color=original_rgb,
                save_path=comparison_path,
                show=False
            )
            
        except Exception as e:
            print(f"处理失败: {filename} - {str(e)}")
            continue
    
    print(f"\n处理完成！结果保存在: {output_dir}")
