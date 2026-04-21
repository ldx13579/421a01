import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.utils import validate_and_get_device, get_device_info
from src.color_space import (
    rgb_to_lab, lab_to_rgb,
    normalize_L, normalize_ab,
    denormalize_L, denormalize_ab,
    combine_l_ab_to_lab
)
from src.model import get_model, count_parameters
from src.data_loader import ColorizationDataset


def create_test_image(size=256, save_path=None):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    
    for i in range(size):
        for j in range(size):
            if i < size // 2 and j < size // 2:
                image[i, j] = [255, 0, 0]
            elif i < size // 2 and j >= size // 2:
                image[i, j] = [0, 255, 0]
            elif i >= size // 2 and j < size // 2:
                image[i, j] = [0, 0, 255]
            else:
                image[i, j] = [255, 255, 0]
    
    if save_path:
        cv2.imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"测试图像已保存到: {save_path}")
    
    return image


def test_color_space():
    print("\n" + "=" * 50)
    print("测试色彩空间转换模块")
    print("=" * 50)
    
    test_rgb = create_test_image(size=64)
    print(f"输入RGB图像形状: {test_rgb.shape}, 类型: {test_rgb.dtype}")
    
    lab_image = rgb_to_lab(test_rgb)
    print(f"转换为LAB: 形状 {lab_image.shape}, L范围 [{lab_image[:,:,0].min():.1f}, {lab_image[:,:,0].max():.1f}]")
    print(f"a通道范围 [{lab_image[:,:,1].min():.1f}, {lab_image[:,:,1].max():.1f}]")
    print(f"b通道范围 [{lab_image[:,:,2].min():.1f}, {lab_image[:,:,2].max():.1f}]")
    
    L = lab_image[:, :, 0]
    ab = lab_image[:, :, 1:]
    
    L_norm = normalize_L(L)
    ab_norm = normalize_ab(ab)
    print(f"\n归一化后: L范围 [{L_norm.min():.4f}, {L_norm.max():.4f}]")
    print(f"ab范围 [{ab_norm.min():.4f}, {ab_norm.max():.4f}]")
    
    L_denorm = denormalize_L(L_norm)
    ab_denorm = denormalize_ab(ab_norm)
    print(f"\n反归一化后: L范围 [{L_denorm.min():.1f}, {L_denorm.max():.1f}]")
    print(f"ab范围 [{ab_denorm.min():.1f}, {ab_denorm.max():.1f}]")
    
    lab_combined = combine_l_ab_to_lab(
        torch.tensor(L_denorm).unsqueeze(0).unsqueeze(0),
        torch.tensor(ab_denorm.transpose(2, 0, 1)).unsqueeze(0)
    )
    
    rgb_reconstructed = lab_to_rgb(lab_combined)
    
    diff = np.abs(test_rgb.astype(np.float32) - rgb_reconstructed.astype(np.float32)).mean()
    print(f"\n重建后RGB与原始RGB的平均差异: {diff:.4f}")
    
    if diff < 1.0:
        print("色彩空间转换测试: 通过 [OK]")
    else:
        print("色彩空间转换测试: 警告 - 差异较大")
    
    return diff < 5.0


def test_model():
    print("\n" + "=" * 50)
    print("测试模型模块")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    print("\n测试 UNet 模型:")
    unet_model = get_model(model_type='unet', device=device)
    unet_params = count_parameters(unet_model)
    print(f"UNet 参数量: {unet_params:,}")
    
    batch_size = 2
    image_size = 64
    dummy_input = torch.randn(batch_size, 1, image_size, image_size).to(device)
    
    with torch.no_grad():
        output = unet_model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    expected_shape = (batch_size, 2, image_size, image_size)
    if output.shape == expected_shape:
        print("UNet 输出形状测试: 通过 [OK]")
    else:
        print(f"UNet 输出形状测试: 失败 (期望 {expected_shape}, 实际 {output.shape})")
        return False
    
    print("\n测试 Simple CNN 模型:")
    simple_model = get_model(model_type='simple', device=device)
    simple_params = count_parameters(simple_model)
    print(f"Simple CNN 参数量: {simple_params:,}")
    
    with torch.no_grad():
        output = simple_model(dummy_input)
    
    print(f"输出形状: {output.shape}")
    
    if output.shape == expected_shape:
        print("Simple CNN 输出形状测试: 通过 [OK]")
    else:
        print(f"Simple CNN 输出形状测试: 失败 (期望 {expected_shape}, 实际 {output.shape})")
        return False
    
    print(f"\n输出值范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
    if 0 <= output.min().item() and output.max().item() <= 1:
        print("输出范围在 [0, 1] 内 (符合Sigmoid激活): 通过 [OK]")
    else:
        print("输出范围警告: 应在 [0, 1] 之间")
    
    return True


def test_data_loader():
    print("\n" + "=" * 50)
    print("测试数据加载模块")
    print("=" * 50)
    
    test_dir = "data/test"
    os.makedirs(test_dir, exist_ok=True)
    
    for i in range(3):
        test_image = create_test_image(size=Config.IMAGE_SIZE)
        save_path = os.path.join(test_dir, f"test_image_{i}.png")
        cv2.imwrite(save_path, cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
        print(f"创建测试图像: {save_path}")
    
    dataset = ColorizationDataset(data_dir=test_dir, image_size=64)
    print(f"\n数据集大小: {len(dataset)}")
    
    if len(dataset) == 0:
        print("数据集为空: 失败 [FAIL]")
        return False
    
    L_tensor, ab_tensor = dataset[0]
    print(f"\n单个样本:")
    print(f"  L通道形状: {L_tensor.shape}")
    print(f"  ab通道形状: {ab_tensor.shape}")
    print(f"  L范围: [{L_tensor.min().item():.4f}, {L_tensor.max().item():.4f}]")
    print(f"  ab范围: [{ab_tensor.min().item():.4f}, {ab_tensor.max().item():.4f}]")
    
    expected_L_shape = (1, 64, 64)
    expected_ab_shape = (2, 64, 64)
    
    if L_tensor.shape == expected_L_shape and ab_tensor.shape == expected_ab_shape:
        print("数据形状测试: 通过 [OK]")
    else:
        print(f"数据形状测试: 失败")
        return False
    
    if 0 <= L_tensor.min().item() and L_tensor.max().item() <= 1:
        print("L通道归一化测试: 通过 [OK]")
    else:
        print("L通道归一化测试: 警告")
    
    if 0 <= ab_tensor.min().item() and ab_tensor.max().item() <= 1:
        print("ab通道归一化测试: 通过 [OK]")
    else:
        print("ab通道归一化测试: 警告")
    
    for i in range(3):
        img_path = os.path.join(test_dir, f"test_image_{i}.png")
        if os.path.exists(img_path):
            os.remove(img_path)
    
    return True


def test_utils():
    print("\n" + "=" * 50)
    print("测试工具模块 (utils)")
    print("=" * 50)
    
    print("\n测试设备验证:")
    device_auto = validate_and_get_device(None)
    print(f"自动选择设备: {device_auto}")
    
    device_cpu = validate_and_get_device('cpu')
    print(f"指定 CPU: {device_cpu}")
    assert device_cpu.type == 'cpu', "CPU 设备验证失败"
    
    if torch.cuda.is_available():
        device_cuda = validate_and_get_device('cuda')
        print(f"指定 CUDA: {device_cuda}")
        assert device_cuda.type == 'cuda', "CUDA 设备验证失败"
    else:
        print("测试 CUDA 不可用回退:")
        device_cuda_fallback = validate_and_get_device('cuda')
        print(f"指定 CUDA 但不可用时回退到: {device_cuda_fallback}")
        assert device_cuda_fallback.type == 'cpu', "CUDA 回退失败"
    
    print("\n测试无效设备回退:")
    device_invalid = validate_and_get_device('invalid_device')
    print(f"无效设备回退到: {device_invalid}")
    
    print("\n测试设备信息获取:")
    info = get_device_info(device_cpu)
    print(f"CPU 设备信息: 类型={info['type']}, CUDA可用={info['cuda_available']}")
    
    print("工具模块测试: 通过 [OK]")
    return True


def run_all_tests():
    print("=" * 60)
    print("开始运行所有模块测试")
    print("=" * 60)
    
    results = {}
    
    results['utils'] = test_utils()
    
    results['color_space'] = test_color_space()
    
    results['model'] = test_model()
    
    results['data_loader'] = test_data_loader()
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    all_passed = True
    for module_name, passed in results.items():
        status = "通过 [OK]" if passed else "失败 [FAIL]"
        print(f"  {module_name}: {status}")
        if not passed:
            all_passed = False
    
    print("-" * 60)
    if all_passed:
        print("所有测试通过！ [OK]")
    else:
        print("部分测试失败，请检查上述错误信息")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    run_all_tests()
