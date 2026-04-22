import argparse
import os
import torch
import gc
import sys
import traceback
from datetime import datetime

from src.config import Config
from src.train import train_model, resume_training
from src.inference import colorize_single_image, colorize_directory
from src.utils import validate_and_get_device, cleanup_memory, cleanup_cuda_cache


def print_warning_box(message):
    border = "=" * 60
    print(f"\n{border}")
    print("  警告 (WARNING)")
    print(border)
    for line in message.split('\n'):
        print(f"  {line}")
    print(f"{border}\n")


def print_error_with_traceback(e, prefix="错误"):
    print(f"\n{'=' * 60}")
    print(f"  {prefix}: {str(e)}")
    print(f"{'=' * 60}")
    print("\n  完整堆栈信息:")
    print("  " + "-" * 56)
    traceback.print_exc()
    print(f"{'=' * 60}\n")


def generate_unique_path(base_path):
    if not os.path.exists(base_path):
        return base_path
    
    directory = os.path.dirname(base_path)
    filename = os.path.basename(base_path)
    name, ext = os.path.splitext(filename)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_filename = f"{name}_{timestamp}{ext}"
    
    if directory:
        return os.path.join(directory, new_filename)
    return new_filename


def check_output_path(output_path, auto_rename=True):
    if os.path.exists(output_path):
        if auto_rename:
            new_path = generate_unique_path(output_path)
            print_warning_box(
                f"输出路径已存在: {output_path}\n"
                f"将自动重命名为: {new_path}"
            )
            return new_path, True
        else:
            print_warning_box(
                f"输出路径已存在: {output_path}\n"
                f"将被覆盖！"
            )
            return output_path, False
    return output_path, False


def parse_args():
    parser = argparse.ArgumentParser(
        description='基于深度学习的图像上色算法 - 主入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  训练模式:
    python main.py --mode train --train_dir data/train --val_dir data/val --epochs 50
    python main.py --mode train --train_dir data/train --epochs 50 --no-save_best_only
    
  推理模式:
    python main.py --mode inference --model_path models/best_model.pth --input_path test.jpg
    python main.py --mode inference --model_path models/best_model.pth --input_path test.jpg --overwrite
    python main.py --mode inference --model_path models/best_model.pth --input_dir data/test --output_dir results
        '''
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'inference'],
        help='运行模式: train (训练) 或 inference (推理)'
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default='unet',
        choices=['unet', 'simple'],
        help='模型类型: unet (U-Net结构) 或 simple (简单CNN)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='计算设备: cuda 或 cpu (默认自动选择)'
    )
    
    train_group = parser.add_argument_group('训练参数')
    train_group.add_argument(
        '--train_dir',
        type=str,
        default=Config.DATA_TRAIN_DIR,
        help=f'训练数据目录 (默认: {Config.DATA_TRAIN_DIR})'
    )
    train_group.add_argument(
        '--val_dir',
        type=str,
        default=None,
        help='验证数据目录 (默认: 无验证，强烈建议提供验证集)'
    )
    train_group.add_argument(
        '--epochs',
        type=int,
        default=Config.EPOCHS,
        help=f'训练轮数 (默认: {Config.EPOCHS})'
    )
    train_group.add_argument(
        '--batch_size',
        type=int,
        default=Config.BATCH_SIZE,
        help=f'批次大小 (默认: {Config.BATCH_SIZE})'
    )
    train_group.add_argument(
        '--image_size',
        type=int,
        default=Config.IMAGE_SIZE,
        help=f'图像尺寸 (默认: {Config.IMAGE_SIZE})'
    )
    train_group.add_argument(
        '--lr',
        type=float,
        default=Config.LEARNING_RATE,
        help=f'学习率 (默认: {Config.LEARNING_RATE})'
    )
    train_group.add_argument(
        '--resume',
        type=str,
        default=None,
        help='恢复训练的检查点路径 (默认: 不恢复)'
    )
    
    save_group = train_group.add_mutually_exclusive_group()
    save_group.add_argument(
        '--save_best_only',
        action='store_true',
        dest='save_best_only',
        help='只保存最佳模型 (默认行为)'
    )
    save_group.add_argument(
        '--no-save_best_only',
        action='store_false',
        dest='save_best_only',
        help='保存所有 epoch 的模型'
    )
    parser.set_defaults(save_best_only=True)
    
    inference_group = parser.add_argument_group('推理参数')
    inference_group.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='训练好的模型路径 (推理模式必需)'
    )
    inference_group.add_argument(
        '--input_path',
        type=str,
        default=None,
        help='单张输入图像路径'
    )
    inference_group.add_argument(
        '--input_dir',
        type=str,
        default=None,
        help='输入图像目录 (批量处理)'
    )
    inference_group.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='单张输出图像路径 (默认: results/colorized_xxx)'
    )
    inference_group.add_argument(
        '--output_dir',
        type=str,
        default=Config.RESULTS_DIR,
        help=f'输出目录 (默认: {Config.RESULTS_DIR})'
    )
    inference_group.add_argument(
        '--show',
        action='store_true',
        default=False,
        help='显示对比图 (默认: False，仅保存)'
    )
    inference_group.add_argument(
        '--overwrite',
        action='store_true',
        default=False,
        help='允许覆盖已存在的输出文件 (默认: 自动重命名)'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    device = validate_and_get_device(args.device)
    
    print("=" * 60)
    print("基于深度学习的图像上色算法")
    print("=" * 60)
    print(f"运行模式: {args.mode}")
    print(f"模型类型: {args.model_type}")
    print(f"计算设备: {device}")
    print("-" * 60)
    
    if args.mode == 'train':
        if args.resume:
            if not os.path.exists(args.resume):
                raise FileNotFoundError(f"检查点文件不存在: {args.resume}")
            
            print(f"恢复训练，检查点: {args.resume}")
            resume_training(
                checkpoint_path=args.resume,
                train_data_dir=args.train_dir,
                val_data_dir=args.val_dir,
                model_type=args.model_type,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                image_size=args.image_size,
                learning_rate=args.lr,
                device=device
            )
        else:
            if not os.path.exists(args.train_dir):
                raise FileNotFoundError(f"训练数据目录不存在: {args.train_dir}")
            
            print(f"训练数据目录: {args.train_dir}")
            
            if args.val_dir:
                if not os.path.exists(args.val_dir):
                    print_warning_box(
                        f"验证数据目录不存在: {args.val_dir}\n"
                        f"\n"
                        f"⚠️  警告：没有验证集会导致以下问题：\n"
                        f"   1. 无法检测过拟合\n"
                        f"   2. 只能根据训练损失选择模型\n"
                        f"   3. 模型泛化能力无法保证\n"
                        f"\n"
                        f"程序将继续运行，但强烈建议准备验证集。"
                    )
                    user_input = input("是否继续训练？(yes/no): ").strip().lower()
                    if user_input != 'yes':
                        print("用户取消训练。")
                        return
                    args.val_dir = None
                else:
                    print(f"验证数据目录: {args.val_dir}")
            else:
                print_warning_box(
                    f"未指定验证集 (--val_dir)\n"
                    f"\n"
                    f"⚠️  警告：没有验证集会导致以下问题：\n"
                    f"   1. 无法检测过拟合\n"
                    f"   2. 只能根据训练损失选择模型\n"
                    f"   3. 模型泛化能力无法保证\n"
                    f"\n"
                    f"程序将继续运行，但强烈建议准备验证集。"
                )
            
            print(f"训练轮数: {args.epochs}")
            print(f"批次大小: {args.batch_size}")
            print(f"图像尺寸: {args.image_size}")
            print(f"学习率: {args.lr}")
            print(f"只保存最佳模型: {args.save_best_only}")
            print("-" * 60)
            
            train_model(
                train_data_dir=args.train_dir,
                val_data_dir=args.val_dir,
                model_type=args.model_type,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                image_size=args.image_size,
                learning_rate=args.lr,
                device=device,
                save_best_only=args.save_best_only
            )
    
    elif args.mode == 'inference':
        if not args.model_path:
            raise ValueError("推理模式必需指定 --model_path")
        
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"模型文件不存在: {args.model_path}")
        
        if args.input_dir:
            if not os.path.exists(args.input_dir):
                raise FileNotFoundError(f"输入目录不存在: {args.input_dir}")
            
            print(f"输入目录: {args.input_dir}")
            print(f"输出目录: {args.output_dir}")
            print(f"允许覆盖: {args.overwrite}")
            print("-" * 60)
            
            colorize_directory(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                model_path=args.model_path,
                model_type=args.model_type,
                device=device
            )
        
        elif args.input_path:
            if not os.path.exists(args.input_path):
                raise FileNotFoundError(f"输入图像不存在: {args.input_path}")
            
            print(f"输入图像: {args.input_path}")
            
            if args.output_path:
                final_output_path, was_renamed = check_output_path(
                    args.output_path, 
                    auto_rename=not args.overwrite
                )
                if was_renamed:
                    print(f"输出路径已自动重命名: {final_output_path}")
                else:
                    print(f"输出路径: {final_output_path}")
            else:
                os.makedirs(args.output_dir, exist_ok=True)
                filename = os.path.basename(args.input_path)
                tentative_output_path = os.path.join(args.output_dir, f'colorized_{filename}')
                final_output_path, was_renamed = check_output_path(
                    tentative_output_path,
                    auto_rename=not args.overwrite
                )
                if was_renamed:
                    print(f"输出路径已自动重命名: {final_output_path}")
                else:
                    print(f"输出路径: {final_output_path}")
            
            print("-" * 60)
            
            colorize_single_image(
                image_path=args.input_path,
                model_path=args.model_path,
                model_type=args.model_type,
                save_path=final_output_path,
                show_comparison=args.show,
                device=device
            )
        
        else:
            raise ValueError("推理模式必需指定 --input_path 或 --input_dir")
    
    print("\n" + "=" * 60)
    print("任务完成！")
    print("=" * 60)


def safe_main():
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断操作")
        sys.exit(0)
    except FileNotFoundError as e:
        print_error_with_traceback(e, "文件未找到")
        sys.exit(1)
    except ValueError as e:
        print_error_with_traceback(e, "参数错误")
        sys.exit(1)
    except RuntimeError as e:
        print_error_with_traceback(e, "运行时错误")
        sys.exit(1)
    except Exception as e:
        print_error_with_traceback(e, "未知错误")
        sys.exit(1)
    finally:
        print("\n[清理] 释放资源...")
        gc.collect()
        if torch.cuda.is_available():
            cleanup_cuda_cache()
            print("[清理] CUDA 缓存已清理")
        print("[清理] 完成")


if __name__ == '__main__':
    safe_main()
