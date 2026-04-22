import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import gc
import traceback

from .config import Config
from .utils import validate_and_get_device, cleanup_cuda_cache
from .data_loader import get_data_loader
from .model import get_model, save_checkpoint
from .color_space import lab_to_rgb_from_tensors


def print_warning_box(message):
    border = "=" * 60
    print(f"\n{border}")
    print("  警告 (WARNING)")
    print(border)
    for line in message.split('\n'):
        print(f"  {line}")
    print(f"{border}\n")


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        learning_rate: float = Config.LEARNING_RATE,
        weight_decay: float = Config.WEIGHT_DECAY,
        model_save_dir: str = Config.MODEL_SAVE_DIR,
        results_dir: str = Config.RESULTS_DIR,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = validate_and_get_device(device)
        
        self.model = self.model.to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self._has_val_set = self.val_loader is not None
        
        if self._has_val_set:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
            )
            print("[初始化] 使用验证损失选择最佳模型")
        else:
            self.scheduler = None
            print_warning_box(
                f"未提供验证集 (val_loader 为 None)\n"
                f"\n"
                f"⚠️  严重警告：没有验证集会导致以下问题：\n"
                f"\n"
                f"   1. 无法使用学习率调度器 (ReduceLROnPlateau)\n"
                f"   2. 无法检测过拟合\n"
                f"   3. 训练损失通常一直下降，无法判断何时停止\n"
                f"\n"
                f"⚠️  关于模型保存：\n"
                f"   - 没有验证集时，'最佳模型'的概念不存在\n"
                f"   - 用训练损失选择模型会导致严重过拟合\n"
                f"\n"
                f"建议方案：\n"
                f"   1. 准备验证集（强烈推荐）\n"
                f"   2. 保存所有 epoch，后期手动选择\n"
                f"   3. 固定训练轮数，只保存最后一个模型"
            )
        
        self.model_save_dir = model_save_dir
        self.results_dir = results_dir
        os.makedirs(self.model_save_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.best_loss = float('inf')
        self.best_epoch = -1
        
        self._cleanup_interval = 5
        self._batch_count = 0
    
    def _cleanup_memory(self, force=False):
        self._batch_count += 1
        
        if force or self._batch_count % self._cleanup_interval == 0:
            gc.collect()
            if self.device.type == 'cuda':
                cleanup_cuda_cache()
    
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"训练 Epoch {epoch+1}")
        for batch_idx, (L, ab) in enumerate(pbar):
            try:
                L = L.to(self.device, non_blocking=True)
                ab = ab.to(self.device, non_blocking=True)
                
                self.optimizer.zero_grad(set_to_none=True)
                
                outputs = self.model(L)
                loss = self.criterion(outputs, ab)
                
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                
                pbar.set_postfix({'损失': f'{loss.item():.6f}'})
                
            except Exception as e:
                print(f"\n[错误] Epoch {epoch+1}, Batch {batch_idx}: {str(e)}")
                traceback.print_exc()
                raise
            finally:
                del L, ab, outputs, loss
                self._cleanup_memory()
        
        avg_loss = running_loss / num_batches
        return avg_loss
    
    def validate(self, epoch: int) -> float:
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        running_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"验证 Epoch {epoch+1}")
            for batch_idx, (L, ab) in enumerate(pbar):
                try:
                    L = L.to(self.device, non_blocking=True)
                    ab = ab.to(self.device, non_blocking=True)
                    
                    outputs = self.model(L)
                    loss = self.criterion(outputs, ab)
                    
                    running_loss += loss.item()
                    pbar.set_postfix({'损失': f'{loss.item():.6f}'})
                    
                except Exception as e:
                    print(f"\n[错误] 验证 Epoch {epoch+1}, Batch {batch_idx}: {str(e)}")
                    traceback.print_exc()
                    raise
                finally:
                    del L, ab, outputs, loss
            
            self._cleanup_memory(force=True)
        
        avg_loss = running_loss / num_batches
        return avg_loss
    
    def _should_save_best(self, train_loss: float, val_loss: Optional[float]) -> Tuple[bool, Optional[float], Optional[str]]:
        if self._has_val_set and val_loss is not None:
            current_loss = val_loss
            is_best = val_loss < self.best_loss
            loss_type = "验证"
            return is_best, current_loss, loss_type
        else:
            return False, None, None
    
    def _handle_no_val_set_config(self, save_best_only: bool) -> str:
        print_warning_box(
            f"检测到：无验证集 + save_best_only=True\n"
            f"\n"
            f"❌  严重问题：\n"
            f"   没有验证集时，无法判断哪个模型泛化能力最好\n"
            f"   训练损失通常一直下降，不能用来选择最佳模型\n"
            f"   强行用训练损失选模型会导致严重过拟合\n"
            f"\n"
            f"请选择一个方案：\n"
            f"   1) 保存最后一个 epoch 的模型 (推荐，简单直接)\n"
            f"   2) 保存所有 epoch 的模型 (方便后期手动选择)\n"
            f"   3) 取消训练，准备验证集后再试\n"
        )
        
        while True:
            choice = input("\n请输入选择 (1/2/3): ").strip()
            if choice == '1':
                print("\n选择: 只保存最后一个 epoch 的模型")
                return 'save_last'
            elif choice == '2':
                print("\n选择: 保存所有 epoch 的模型")
                return 'save_all'
            elif choice == '3':
                print("\n选择: 取消训练")
                return 'cancel'
            else:
                print("无效输入，请输入 1, 2, 或 3")
    
    def _save_epoch_model(self, epoch: int, train_loss: float, val_loss: Optional[float]):
        model_path = os.path.join(
            self.model_save_dir, f'model_epoch_{epoch+1}.pth'
        )
        extra_info = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        save_checkpoint(
            self.model, self.optimizer, epoch, 
            val_loss if val_loss is not None else train_loss, 
            model_path, self.scheduler, extra_info
        )
        return model_path
    
    def train(
        self,
        num_epochs: int = Config.EPOCHS,
        save_best_only: bool = True,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        print(f"开始训练，共 {num_epochs} 个 epoch")
        print(f"设备: {self.device}")
        print(f"训练样本数: {len(self.train_loader.dataset)}")
        
        save_mode = 'best_only' if self._has_val_set else 'unknown'
        
        if self._has_val_set:
            print(f"验证样本数: {len(self.val_loader.dataset)}")
            print(f"保存模式: 基于验证损失保存最佳模型 (save_best_only={save_best_only})")
        else:
            if save_best_only:
                save_mode = self._handle_no_val_set_config(save_best_only)
                if save_mode == 'cancel':
                    print("训练已取消。")
                    return {'train_losses': [], 'val_losses': []}
            else:
                print(f"保存模式: 保存所有 epoch 的模型 (save_best_only=False)")
                save_mode = 'save_all'
        
        print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            try:
                train_loss = self.train_epoch(epoch)
                self.train_losses.append(train_loss)
                
                val_loss = None
                if self._has_val_set:
                    val_loss = self.validate(epoch)
                    self.val_losses.append(val_loss)
                    
                    if self.scheduler is not None:
                        self.scheduler.step(val_loss)
                
                if self._has_val_set:
                    is_best, current_loss, loss_type = self._should_save_best(train_loss, val_loss)
                    
                    if is_best:
                        self.best_loss = current_loss
                        self.best_epoch = epoch
                        
                        best_model_path = os.path.join(
                            self.model_save_dir, 'best_model.pth'
                        )
                        
                        extra_info = {
                            'train_loss': train_loss,
                            'val_loss': val_loss,
                            'loss_type': loss_type,
                            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                        }
                        
                        save_checkpoint(
                            self.model, self.optimizer, epoch, current_loss, 
                            best_model_path, self.scheduler, extra_info
                        )
                        
                        if verbose:
                            print(f"保存最佳模型，{loss_type}损失: {current_loss:.6f}")
                    
                    if not save_best_only:
                        self._save_epoch_model(epoch, train_loss, val_loss)
                
                else:
                    if save_mode == 'save_all':
                        saved_path = self._save_epoch_model(epoch, train_loss, val_loss)
                        if verbose:
                            print(f"保存模型: {saved_path}")
                    
                    elif save_mode == 'save_last':
                        if epoch == num_epochs - 1:
                            final_model_path = os.path.join(
                                self.model_save_dir, 'final_model.pth'
                            )
                            extra_info = {
                                'train_loss': train_loss,
                                'val_loss': None,
                                'save_mode': 'save_last',
                                'total_epochs': num_epochs,
                                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                            }
                            save_checkpoint(
                                self.model, self.optimizer, epoch, train_loss,
                                final_model_path, self.scheduler, extra_info
                            )
                            print(f"保存最终模型: {final_model_path}")
                
                if verbose:
                    if self._has_val_set and val_loss is not None:
                        print(f"Epoch {epoch+1}/{num_epochs} - "
                              f"训练损失: {train_loss:.6f}, "
                              f"验证损失: {val_loss:.6f}")
                    else:
                        print(f"Epoch {epoch+1}/{num_epochs} - "
                              f"训练损失: {train_loss:.6f}")
                
                print("-" * 50)
                
                self._cleanup_memory(force=True)
                
            except Exception as e:
                print(f"\n[严重错误] Epoch {epoch+1} 训练失败: {str(e)}")
                traceback.print_exc()
                
                emergency_path = os.path.join(
                    self.model_save_dir, f'emergency_epoch_{epoch+1}.pth'
                )
                print(f"保存紧急检查点: {emergency_path}")
                try:
                    save_checkpoint(
                        self.model, self.optimizer, epoch, 
                        train_loss if 'train_loss' in dir() else float('inf'),
                        emergency_path, self.scheduler
                    )
                except Exception as save_err:
                    print(f"保存紧急检查点失败: {save_err}")
                
                raise
        
        total_time = time.time() - start_time
        print(f"训练完成！总耗时: {total_time:.2f} 秒")
        
        if self._has_val_set:
            if self.best_epoch >= 0:
                print(f"最佳模型在 Epoch {self.best_epoch+1}，验证损失: {self.best_loss:.6f}")
            else:
                print("警告: 未保存任何最佳模型")
        else:
            if save_mode == 'save_last':
                print_warning_box(
                    f"无验证集训练完成\n"
                    f"\n"
                    f"已保存最终模型: final_model.pth\n"
                    f"\n"
                    f"⚠️  注意：\n"
                    f"   没有验证集，无法判断模型泛化能力\n"
                    f"   建议：\n"
                    f"   1. 准备验证集重新训练\n"
                    f"   2. 或者使用保存所有 epoch 的模式手动选择"
                )
            elif save_mode == 'save_all':
                print_warning_box(
                    f"无验证集训练完成\n"
                    f"\n"
                    f"已保存所有 epoch 的模型: model_epoch_X.pth\n"
                    f"\n"
                    f"下一步：\n"
                    f"   请手动检查这些模型，选择效果最好的一个\n"
                    f"   或者准备验证集重新训练以获得更好的结果"
                )
        
        self._plot_loss_curves()
        
        self._cleanup_memory(force=True)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def _plot_loss_curves(self):
        try:
            plt.figure(figsize=(10, 6))
            epochs = range(1, len(self.train_losses) + 1)
            
            plt.plot(epochs, self.train_losses, 'b-', label='训练损失', linewidth=2)
            if self.val_losses:
                plt.plot(epochs, self.val_losses, 'r-', label='验证损失', linewidth=2)
            
            if self.best_epoch >= 0:
                best_x = self.best_epoch + 1
                best_y = self.best_loss
                plt.axvline(x=best_x, color='g', linestyle='--', alpha=0.5, label=f'最佳模型 (Epoch {best_x})')
                plt.scatter([best_x], [best_y], color='g', s=100, zorder=5)
            
            plt.title('训练和验证损失曲线', fontsize=14, fontweight='bold')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('损失 (MSE)', fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3, linestyle='--')
            
            plot_path = os.path.join(self.results_dir, 'loss_curves.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"损失曲线已保存到: {plot_path}")
            
        except Exception as e:
            print(f"绘制损失曲线失败: {str(e)}")
            traceback.print_exc()
        finally:
            gc.collect()


def train_model(
    train_data_dir: str = Config.DATA_TRAIN_DIR,
    val_data_dir: Optional[str] = None,
    model_type: str = 'unet',
    num_epochs: int = Config.EPOCHS,
    batch_size: int = Config.BATCH_SIZE,
    image_size: int = Config.IMAGE_SIZE,
    learning_rate: float = Config.LEARNING_RATE,
    device: Optional[torch.device] = None,
    save_best_only: bool = True
) -> Trainer:
    device = validate_and_get_device(device)
    
    print("加载训练数据...")
    train_loader, train_dataset = get_data_loader(
        data_dir=train_data_dir,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True
    )
    print(f"训练数据加载完成，共 {len(train_dataset)} 张图片")
    
    val_loader = None
    if val_data_dir and os.path.exists(val_data_dir):
        print("加载验证数据...")
        val_loader, val_dataset = get_data_loader(
            data_dir=val_data_dir,
            batch_size=batch_size,
            image_size=image_size,
            shuffle=False
        )
        print(f"验证数据加载完成，共 {len(val_dataset)} 张图片")
    elif val_data_dir:
        print_warning_box(
            f"验证数据目录不存在: {val_data_dir}\n"
            f"将不使用验证集"
        )
    
    print(f"\n创建模型: {model_type}")
    model = get_model(model_type=model_type, device=device)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=learning_rate
    )
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("\n开始训练...\n")
    
    trainer.train(
        num_epochs=num_epochs,
        save_best_only=save_best_only
    )
    
    return trainer


def resume_training(
    checkpoint_path: str,
    train_data_dir: str = Config.DATA_TRAIN_DIR,
    val_data_dir: Optional[str] = None,
    model_type: str = 'unet',
    num_epochs: int = Config.EPOCHS,
    batch_size: int = Config.BATCH_SIZE,
    image_size: int = Config.IMAGE_SIZE,
    learning_rate: float = Config.LEARNING_RATE,
    device: Optional[torch.device] = None
) -> Trainer:
    from .model import load_checkpoint
    
    device = validate_and_get_device(device)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
    
    print(f"加载检查点: {checkpoint_path}")
    model = get_model(model_type=model_type, device=device)
    model, checkpoint = load_checkpoint(model, checkpoint_path, device)
    
    start_epoch = checkpoint['epoch'] + 1
    print(f"从 Epoch {start_epoch} 继续训练")
    
    if 'scheduler_state_dict' in checkpoint:
        print(f"  检测到 scheduler 状态，将恢复...")
    else:
        print(f"  警告: 检查点中没有 scheduler 状态")
    
    if 'extra_info' in checkpoint:
        extra = checkpoint['extra_info']
        print(f"  检查点额外信息: {extra}")
    
    print("加载训练数据...")
    train_loader, train_dataset = get_data_loader(
        data_dir=train_data_dir,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True
    )
    
    val_loader = None
    if val_data_dir and os.path.exists(val_data_dir):
        print("加载验证数据...")
        val_loader, val_dataset = get_data_loader(
            data_dir=val_data_dir,
            batch_size=batch_size,
            image_size=image_size,
            shuffle=False
        )
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=Config.WEIGHT_DECAY
    )
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"  优化器状态已恢复")
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=learning_rate
    )
    trainer.optimizer = optimizer
    trainer.best_loss = checkpoint['loss']
    
    if trainer.scheduler is not None and 'scheduler_state_dict' in checkpoint:
        try:
            trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"  Scheduler 状态已恢复")
        except Exception as e:
            print_warning_box(
                f"恢复 scheduler 状态失败: {str(e)}\n"
                f"将使用新的 scheduler"
            )
    
    remaining_epochs = num_epochs - start_epoch
    if remaining_epochs > 0:
        print(f"还需训练 {remaining_epochs} 个 epoch")
        trainer.train(num_epochs=remaining_epochs)
    else:
        print("已达到目标 epoch 数，无需继续训练")
    
    return trainer
