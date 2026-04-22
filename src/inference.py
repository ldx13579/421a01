import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, List
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gc
import traceback

from .config import Config
from .model import get_model, load_checkpoint
from .utils import validate_and_get_device, cleanup_cuda_cache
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
        self.device = validate_and_get_device(device)
        self.model = None
        self.checkpoint = None
        
        print(f"使用设备: {self.device}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        print(f"加载模型: {model_type}")
        try:
            self.model = get_model(model_type=model_type, device=self.device)
        except Exception as e:
            raise RuntimeError(f"创建模型失败: {str(e)}")
        
        print(f"加载权重: {model_path}")
        try:
            self.model, self.checkpoint = load_checkpoint(
                self.model, model_path, self.device
            )
        except Exception as e:
            self._cleanup_model()
            raise RuntimeError(f"加载模型权重失败: {str(e)}")
        
        self.model.eval()
        print(f"模型加载完成，Epoch: {self.checkpoint.get('epoch', '未知')}")
    
    def _cleanup_model(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.checkpoint is not None:
            del self.checkpoint
            self.checkpoint = None
        if self.device.type == 'cuda':
            cleanup_cuda_cache()
        gc.collect()
    
    def __del__(self):
        self._cleanup_model()
    
    def _preprocess(self, image_path: str) -> Tuple[Optional[torch.Tensor], Tuple[int, int], Optional[np.ndarray], List]:
        img_bgr = None
        img_rgb = None
        img_rgb_resized = None
        img_lab = None
        L = None
        L_normalized = None
        L_tensor = None
        original_size = (0, 0)
        
        cleanup_list = []
        
        try:
            print(f"  [1/5] 读取图像: {image_path}")
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                raise ValueError(f"cv2.imread 无法读取图像，文件可能损坏或格式不支持")
            cleanup_list.append(('img_bgr', img_bgr))
            
            print(f"  [2/5] 色彩空间转换: BGR -> RGB")
            try:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                cleanup_list.append(('img_rgb', img_rgb))
            except Exception as e:
                raise RuntimeError(f"BGR 转 RGB 失败: {str(e)}")
            
            original_size = img_rgb.shape[:2]
            print(f"  [3/5] 图像尺寸调整: {original_size} -> ({self.image_size}, {self.image_size})")
            try:
                img_rgb_resized = cv2.resize(
                    img_rgb, (self.image_size, self.image_size),
                    interpolation=cv2.INTER_AREA
                )
                cleanup_list.append(('img_rgb_resized', img_rgb_resized))
            except Exception as e:
                raise RuntimeError(f"图像 resize 失败: {str(e)}")
            
            print(f"  [4/5] 色彩空间转换: RGB -> LAB")
            try:
                img_lab = cv2.cvtColor(img_rgb_resized, cv2.COLOR_RGB2LAB)
                img_lab = img_lab.astype(np.float32)
                cleanup_list.append(('img_lab', img_lab))
            except Exception as e:
                raise RuntimeError(f"RGB 转 LAB 失败: {str(e)}")
            
            print(f"  [5/5] 提取 L 通道并归一化")
            try:
                L = img_lab[:, :, 0]
                L_normalized = L / 100.0
                cleanup_list.append(('L', L))
                cleanup_list.append(('L_normalized', L_normalized))
                
                L_tensor = torch.from_numpy(L_normalized).float()
                L_tensor = L_tensor.unsqueeze(0).unsqueeze(0)
                L_tensor = L_tensor.to(self.device)
            except Exception as e:
                raise RuntimeError(f"Tensor 创建或转移到设备失败: {str(e)}")
            
            return L_tensor, original_size, img_rgb, cleanup_list
            
        except Exception as e:
            for name, var in cleanup_list:
                try:
                    del var
                except:
                    pass
            if L_tensor is not None:
                del L_tensor
            gc.collect()
            if self.device.type == 'cuda':
                cleanup_cuda_cache()
            raise
    
    def _postprocess(
        self,
        L_tensor: torch.Tensor,
        ab_tensor: torch.Tensor,
        original_size: Tuple[int, int]
    ) -> np.ndarray:
        L = None
        ab = None
        lab_image = None
        rgb_image = None
        rgb_resized = None
        
        try:
            print(f"  [后处理 1/4] 反归一化 L 和 ab 通道")
            try:
                L = denormalize_L(L_tensor)
                ab = denormalize_ab(ab_tensor)
            except Exception as e:
                raise RuntimeError(f"通道反归一化失败: {str(e)}")
            
            print(f"  [后处理 2/4] 合并 LAB 通道")
            try:
                lab_image = combine_l_ab_to_lab(L, ab)
            except Exception as e:
                raise RuntimeError(f"LAB 通道合并失败: {str(e)}")
            
            print(f"  [后处理 3/4] 色彩空间转换: LAB -> RGB")
            try:
                rgb_image = lab_to_rgb(lab_image)
            except Exception as e:
                raise RuntimeError(f"LAB 转 RGB 失败: {str(e)}")
            
            if original_size[0] != self.image_size or original_size[1] != self.image_size:
                print(f"  [后处理 4/4] 恢复原始尺寸: ({self.image_size}, {self.image_size}) -> {original_size}")
                try:
                    rgb_resized = cv2.resize(
                        rgb_image, (original_size[1], original_size[0]),
                        interpolation=cv2.INTER_LANCZOS4
                    )
                    result = rgb_resized
                except Exception as e:
                    raise RuntimeError(f"恢复原始尺寸失败: {str(e)}")
            else:
                result = rgb_image
            
            return result
            
        finally:
            for var in [L, ab, lab_image, rgb_image, rgb_resized]:
                if var is not None:
                    try:
                        del var
                    except:
                        pass
            gc.collect()
    
    def _model_forward(self, L_tensor: torch.Tensor) -> torch.Tensor:
        ab_pred = None
        
        try:
            print(f"  [模型推理] 执行前向传播...")
            
            if L_tensor is None:
                raise ValueError("输入张量为空")
            
            if not isinstance(L_tensor, torch.Tensor):
                raise TypeError(f"输入类型错误，期望 Tensor，实际 {type(L_tensor)}")
            
            if self.model is None:
                raise RuntimeError("模型未初始化")
            
            with torch.no_grad():
                try:
                    ab_pred = self.model(L_tensor)
                except Exception as e:
                    raise RuntimeError(f"模型前向传播失败: {str(e)}")
            
            if ab_pred is None:
                raise RuntimeError("模型输出为空")
            
            expected_shape = (1, 2, self.image_size, self.image_size)
            actual_shape = tuple(ab_pred.shape)
            if actual_shape != expected_shape:
                print(f"  警告: 输出形状 {actual_shape} 与期望 {expected_shape} 不一致")
            
            return ab_pred
            
        except Exception as e:
            if ab_pred is not None:
                del ab_pred
            if self.device.type == 'cuda':
                cleanup_cuda_cache()
            gc.collect()
            raise
    
    def colorize(self, image_path: str, return_original: bool = False):
        L_tensor = None
        ab_pred = None
        original_rgb = None
        colorized_rgb = None
        cleanup_list = []
        
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图像文件不存在: {image_path}")
            
            print(f"\n开始处理图像: {image_path}")
            
            print("\n=== 预处理阶段 ===")
            try:
                L_tensor, original_size, original_rgb, cleanup_list = self._preprocess(image_path)
            except Exception as e:
                raise RuntimeError(f"预处理失败: {str(e)}")
            
            if L_tensor is None:
                raise RuntimeError("预处理返回空张量")
            
            print("\n=== 模型推理阶段 ===")
            try:
                ab_pred = self._model_forward(L_tensor)
            except Exception as e:
                raise RuntimeError(f"模型推理失败: {str(e)}")
            
            print("\n=== 后处理阶段 ===")
            try:
                colorized_rgb = self._postprocess(L_tensor, ab_pred, original_size)
            except Exception as e:
                raise RuntimeError(f"后处理失败: {str(e)}")
            
            print("\n处理完成！")
            
            if return_original:
                if original_rgb is not None:
                    result = (colorized_rgb.copy(), original_rgb.copy())
                else:
                    result = (colorized_rgb.copy(), None)
            else:
                result = colorized_rgb.copy()
            
            return result
            
        except Exception as e:
            print(f"\n错误: {str(e)}")
            traceback.print_exc()
            raise RuntimeError(f"图像上色失败: {str(e)}")
            
        finally:
            print("\n[内存清理] 释放临时变量...")
            
            for name, var in cleanup_list:
                try:
                    del var
                except:
                    pass
            
            for var in [L_tensor, ab_pred]:
                if var is not None:
                    try:
                        if isinstance(var, torch.Tensor) and var.is_cuda:
                            var.cpu()
                        del var
                    except:
                        pass
            
            if colorized_rgb is not None:
                try:
                    del colorized_rgb
                except:
                    pass
            
            gc.collect()
            
            if self.device.type == 'cuda':
                cleanup_cuda_cache()
                print(f"[内存清理] CUDA 缓存已清理")
            
            print("[内存清理] 完成")
    
    def colorize_from_array(self, rgb_array: np.ndarray):
        img_rgb_resized = None
        img_lab = None
        L = None
        L_normalized = None
        L_tensor = None
        ab_pred = None
        colorized_rgb = None
        
        try:
            if rgb_array is None:
                raise ValueError("输入数组为空")
            
            if not isinstance(rgb_array, np.ndarray):
                raise TypeError(f"输入类型错误，期望 ndarray，实际 {type(rgb_array)}")
            
            if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
                raise ValueError(f"输入形状错误，期望 (H, W, 3)，实际 {rgb_array.shape}")
            
            original_size = rgb_array.shape[:2]
            print(f"\n开始处理数组，尺寸: {original_size}")
            
            print(f"  调整尺寸: {original_size} -> ({self.image_size}, {self.image_size})")
            try:
                img_rgb_resized = cv2.resize(
                    rgb_array, (self.image_size, self.image_size),
                    interpolation=cv2.INTER_AREA
                )
            except Exception as e:
                raise RuntimeError(f"数组 resize 失败: {str(e)}")
            
            print(f"  RGB -> LAB 转换")
            try:
                img_lab = cv2.cvtColor(img_rgb_resized, cv2.COLOR_RGB2LAB)
                img_lab = img_lab.astype(np.float32)
            except Exception as e:
                raise RuntimeError(f"RGB 转 LAB 失败: {str(e)}")
            
            print(f"  提取 L 通道")
            try:
                L = img_lab[:, :, 0]
                L_normalized = L / 100.0
                
                L_tensor = torch.from_numpy(L_normalized).float()
                L_tensor = L_tensor.unsqueeze(0).unsqueeze(0)
                L_tensor = L_tensor.to(self.device)
            except Exception as e:
                raise RuntimeError(f"Tensor 创建失败: {str(e)}")
            
            print(f"  模型推理")
            try:
                with torch.no_grad():
                    ab_pred = self.model(L_tensor)
            except Exception as e:
                raise RuntimeError(f"模型推理失败: {str(e)}")
            
            print(f"  后处理")
            try:
                colorized_rgb = self._postprocess(L_tensor, ab_pred, original_size)
            except Exception as e:
                raise RuntimeError(f"后处理失败: {str(e)}")
            
            return colorized_rgb.copy()
            
        except Exception as e:
            print(f"\n错误: {str(e)}")
            traceback.print_exc()
            raise RuntimeError(f"数组上色失败: {str(e)}")
            
        finally:
            for var in [img_rgb_resized, img_lab, L, L_normalized, L_tensor, ab_pred, colorized_rgb]:
                if var is not None:
                    try:
                        if isinstance(var, torch.Tensor) and var.is_cuda:
                            var.cpu()
                        del var
                    except:
                        pass
            gc.collect()
            if self.device.type == 'cuda':
                cleanup_cuda_cache()
    
    def save_result(self, colorized_image: np.ndarray, save_path: str):
        try:
            if colorized_image is None:
                raise ValueError("图像为空，无法保存")
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            print(f"  保存结果到: {save_path}")
            
            bgr_image = cv2.cvtColor(colorized_image, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(save_path, bgr_image)
            
            if not success:
                raise RuntimeError(f"cv2.imwrite 保存失败")
            
            print(f"结果已保存到: {save_path}")
            
            del bgr_image
            gc.collect()
            
        except Exception as e:
            raise RuntimeError(f"保存图像失败: {str(e)}")


def create_comparison_plot(
    original_gray: np.ndarray,
    colorized: np.ndarray,
    original_color: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    fig = None
    axes = None
    
    try:
        print(f"  [绘图] 创建对比图")
        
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
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"对比图已保存到: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
            fig = None
            axes = None
            
    except Exception as e:
        print(f"绘图警告: {str(e)}")
        
    finally:
        if fig is not None:
            plt.close(fig)
        del fig, axes
        gc.collect()


def colorize_single_image(
    image_path: str,
    model_path: str,
    model_type: str = 'unet',
    save_path: Optional[str] = None,
    show_comparison: bool = True,
    device: Optional[torch.device] = None
):
    colorizer = None
    colorized_rgb = None
    original_rgb = None
    original_gray = None
    original_lab = None
    comparison_path = None
    
    try:
        print("=" * 60)
        print("单张图像推理")
        print("=" * 60)
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"输入图像不存在: {image_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        print(f"\n[步骤 1] 初始化 Colorizer")
        try:
            colorizer = Colorizer(
                model_path=model_path,
                model_type=model_type,
                device=device
            )
        except Exception as e:
            raise RuntimeError(f"Colorizer 初始化失败: {str(e)}")
        
        print(f"\n[步骤 2] 执行上色")
        try:
            colorized_rgb, original_rgb = colorizer.colorize(image_path, return_original=True)
        except Exception as e:
            raise RuntimeError(f"上色过程失败: {str(e)}")
        
        if colorized_rgb is None:
            raise RuntimeError("上色结果为空")
        
        print(f"\n[步骤 3] 准备对比图")
        try:
            if original_rgb is not None:
                original_lab = cv2.cvtColor(original_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                original_gray = create_gray_image_from_lab(original_lab)
            else:
                original_gray = None
        except Exception as e:
            print(f"  警告: 灰度图创建失败: {str(e)}")
            original_gray = None
        
        if save_path:
            print(f"\n[步骤 4] 保存结果")
            try:
                colorizer.save_result(colorized_rgb, save_path)
                
                if original_gray is not None:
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
            except Exception as e:
                print(f"  警告: 保存结果时出错: {str(e)}")
        
        elif show_comparison and original_gray is not None:
            create_comparison_plot(
                original_gray=original_gray,
                colorized=colorized_rgb,
                original_color=original_rgb,
                show=True
            )
        
        result_colorized = colorized_rgb.copy() if colorized_rgb is not None else None
        result_original = original_rgb.copy() if original_rgb is not None else None
        result_gray = original_gray.copy() if original_gray is not None else None
        
        return result_colorized, result_original, result_gray
        
    except Exception as e:
        print(f"\n[错误] 单张图像推理失败: {str(e)}")
        traceback.print_exc()
        raise RuntimeError(f"推理失败: {str(e)}")
        
    finally:
        print(f"\n[最终清理] 释放所有资源...")
        
        for var in [colorized_rgb, original_rgb, original_gray, original_lab]:
            if var is not None:
                try:
                    del var
                except:
                    pass
        
        if colorizer is not None:
            colorizer._cleanup_model()
            del colorizer
        
        gc.collect()
        if validate_and_get_device(device).type == 'cuda':
            cleanup_cuda_cache()
        
        print("[最终清理] 完成")


def colorize_directory(
    input_dir: str,
    output_dir: str,
    model_path: str,
    model_type: str = 'unet',
    device: Optional[torch.device] = None,
    cleanup_interval: int = 5
):
    colorizer = None
    success_count = 0
    fail_count = 0
    image_files = []
    
    try:
        print("=" * 60)
        print("批量图像推理")
        print("=" * 60)
        
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"输入目录不存在: {input_dir}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n[步骤 1] 扫描图像文件")
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        image_files = [
            f for f in os.listdir(input_dir)
            if f.lower().endswith(valid_extensions)
        ]
        
        if len(image_files) == 0:
            print(f"警告: 目录 {input_dir} 中未找到有效图像文件")
            return
        
        print(f"找到 {len(image_files)} 张图像待处理")
        
        print(f"\n[步骤 2] 初始化 Colorizer")
        try:
            colorizer = Colorizer(
                model_path=model_path,
                model_type=model_type,
                device=device
            )
        except Exception as e:
            raise RuntimeError(f"Colorizer 初始化失败: {str(e)}")
        
        print(f"\n[步骤 3] 开始批量处理 (每 {cleanup_interval} 张清理一次内存)")
        print("-" * 60)
        
        for idx, filename in enumerate(image_files, 1):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, f'colorized_{filename}')
            comparison_path = os.path.join(output_dir, f'comparison_{filename}')
            
            colorized_rgb = None
            original_rgb = None
            original_gray = None
            original_lab = None
            
            print(f"\n[{idx}/{len(image_files)}] 处理: {filename}")
            
            try:
                colorized_rgb, original_rgb = colorizer.colorize(input_path, return_original=True)
                
                if colorized_rgb is None:
                    raise RuntimeError("上色结果为空")
                
                if original_rgb is not None:
                    original_lab = cv2.cvtColor(original_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                    original_gray = create_gray_image_from_lab(original_lab)
                
                colorizer.save_result(colorized_rgb, output_path)
                
                if original_gray is not None:
                    create_comparison_plot(
                        original_gray=original_gray,
                        colorized=colorized_rgb,
                        original_color=original_rgb,
                        save_path=comparison_path,
                        show=False
                    )
                
                success_count += 1
                print(f"  状态: 成功 ✓")
                
            except Exception as e:
                fail_count += 1
                print(f"  状态: 失败 ✗ - {str(e)}")
                continue
            
            finally:
                for var in [colorized_rgb, original_rgb, original_gray, original_lab]:
                    if var is not None:
                        try:
                            del var
                        except:
                            pass
                
                if idx % cleanup_interval == 0:
                    print(f"\n[周期性清理] 释放内存 (第 {idx} 张)...")
                    gc.collect()
                    if colorizer.device.type == 'cuda':
                        cleanup_cuda_cache()
                    print(f"[周期性清理] 完成")
        
        print("\n" + "-" * 60)
        print(f"处理完成！成功: {success_count}, 失败: {fail_count}")
        print(f"结果保存在: {output_dir}")
        
    except Exception as e:
        print(f"\n[错误] 批量处理出错: {str(e)}")
        traceback.print_exc()
        raise RuntimeError(f"批量推理失败: {str(e)}")
    
    finally:
        print(f"\n[最终清理] 释放所有资源...")
        
        if colorizer is not None:
            colorizer._cleanup_model()
            del colorizer
        
        gc.collect()
        if validate_and_get_device(device).type == 'cuda':
            cleanup_cuda_cache()
        
        print("[最终清理] 完成")
