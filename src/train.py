import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple

from .config import Config
from .data_loader import get_data_loader
from .model import get_model, save_checkpoint
from .color_space import lab_to_rgb_from_tensors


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
        self.device = device if device else torch.device(
            Config.DEVICE if torch.cuda.is_available() else 'cpu'
        )
        
        self.model = self.model.to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        self.model_save_dir = model_save_dir
        self.results_dir = results_dir
        os.makedirs(self.model_save_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"训练 Epoch {epoch+1}")
        for batch_idx, (L, ab) in enumerate(pbar):
            L = L.to(self.device)
            ab = ab.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(L)
            loss = self.criterion(outputs, ab)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            
            pbar.set_postfix({'损失': f'{loss.item():.6f}'})
        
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
                L = L.to(self.device)
                ab = ab.to(self.device)
                
                outputs = self.model(L)
                loss = self.criterion(outputs, ab)
                
                running_loss += loss.item()
                pbar.set_postfix({'损失': f'{loss.item():.6f}'})
        
        avg_loss = running_loss / num_batches
        return avg_loss
    
    def train(
        self,
        num_epochs: int = Config.EPOCHS,
        save_best_only: bool = True,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        print(f"开始训练，共 {num_epochs} 个 epoch")
        print(f"设备: {self.device}")
        print(f"训练样本数: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"验证样本数: {len(self.val_loader.dataset)}")
        print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            if self.val_loader:
                val_loss = self.validate(epoch)
                self.val_losses.append(val_loss)
                self.scheduler.step(val_loss)
                
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    
                    best_model_path = os.path.join(
                        self.model_save_dir, 'best_model.pth'
                    )
                    save_checkpoint(
                        self.model, self.optimizer, epoch, val_loss, best_model_path
                    )
                    if verbose:
                        print(f"保存最佳模型，验证损失: {val_loss:.6f}")
                
                if verbose:
                    print(f"Epoch {epoch+1}/{num_epochs} - "
                          f"训练损失: {train_loss:.6f}, "
                          f"验证损失: {val_loss:.6f}")
            else:
                if train_loss < self.best_val_loss:
                    self.best_val_loss = train_loss
                    self.best_epoch = epoch
                    
                    best_model_path = os.path.join(
                        self.model_save_dir, 'best_model.pth'
                    )
                    save_checkpoint(
                        self.model, self.optimizer, epoch, train_loss, best_model_path
                    )
                
                if verbose:
                    print(f"Epoch {epoch+1}/{num_epochs} - "
                          f"训练损失: {train_loss:.6f}")
            
            if not save_best_only:
                model_path = os.path.join(
                    self.model_save_dir, f'model_epoch_{epoch+1}.pth'
                )
                save_checkpoint(
                    self.model, self.optimizer, epoch, 
                    val_loss if self.val_loader else train_loss, 
                    model_path
                )
            
            print("-" * 50)
        
        total_time = time.time() - start_time
        print(f"训练完成！总耗时: {total_time:.2f} 秒")
        print(f"最佳模型在 Epoch {self.best_epoch+1}，损失: {self.best_val_loss:.6f}")
        
        self._plot_loss_curves()
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def _plot_loss_curves(self):
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(self.train_losses) + 1)
        
        plt.plot(epochs, self.train_losses, 'b-', label='训练损失')
        if self.val_losses:
            plt.plot(epochs, self.val_losses, 'r-', label='验证损失')
        
        plt.title('训练和验证损失曲线')
        plt.xlabel('Epoch')
        plt.ylabel('损失 (MSE)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(self.results_dir, 'loss_curves.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"损失曲线已保存到: {plot_path}")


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
    if device is None:
        device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    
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
    
    if device is None:
        device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    print(f"加载检查点: {checkpoint_path}")
    model = get_model(model_type=model_type, device=device)
    model, checkpoint = load_checkpoint(model, checkpoint_path, device)
    
    start_epoch = checkpoint['epoch'] + 1
    print(f"从 Epoch {start_epoch} 继续训练")
    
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
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=learning_rate
    )
    trainer.optimizer = optimizer
    trainer.best_val_loss = checkpoint['loss']
    
    remaining_epochs = num_epochs - start_epoch
    if remaining_epochs > 0:
        print(f"还需训练 {remaining_epochs} 个 epoch")
        trainer.train(num_epochs=remaining_epochs)
    else:
        print("已达到目标 epoch 数，无需继续训练")
    
    return trainer
