import argparse
import os
import torch
import gc

from src.config import Config
from src.train import train_model, resume_training
from src.inference import colorize_single_image, colorize_directory
from src.utils import validate_and_get_device, cleanup_memory, cleanup_cuda_cache


def parse_args():
    parser = argparse.ArgumentParser(
        description='基于深度学习的图像上色算法 - 主入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  训练模式:
    python main.py --mode train --train_dir data/train --val_dir data/val --epochs 50
    
  推理模式:
    python main.py --mode inference --model_path models/best_model.pth --input_path test.jpg
    
  批量推理:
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
        help='训练数据目录 (默认: data/train)'
    )
    train_group.add_argument(
        '--val_dir',
        type=str,
        default=None,
        help='验证数据目录 (默认: 无验证)'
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
    train_group.add_argument(
        '--save_best_only',
        action='store_true',
        default=True,
        help='只保存最佳模型 (默认: True)'
    )
    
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
        help='显示对比图 (默认: False)'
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
                    print(f"警告: 验证数据目录不存在: {args.val_dir}，将不使用验证")
                    args.val_dir = None
                else:
                    print(f"验证数据目录: {args.val_dir}")
            
            print(f"训练轮数: {args.epochs}")
            print(f"批次大小: {args.batch_size}")
            print(f"图像尺寸: {args.image_size}")
            print(f"学习率: {args.lr}")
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
                print(f"输出路径: {args.output_path}")
            else:
                os.makedirs(args.output_dir, exist_ok=True)
                filename = os.path.basename(args.input_path)
                args.output_path = os.path.join(args.output_dir, f'colorized_{filename}')
                print(f"输出路径: {args.output_path}")
            print("-" * 60)
            
            colorize_single_image(
                image_path=args.input_path,
                model_path=args.model_path,
                model_type=args.model_type,
                save_path=args.output_path,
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
    except Exception as e:
        print(f"\n程序出错: {str(e)}")
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    safe_main()
