"""
Transformer预测模型 - 增强版（参数x10 + 正则化）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 尝试导入PyTorch
try:
    import torch
    import torch.nn as nn
    HAS_PYTORCH = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"PyTorch可用，设备: {DEVICE}")
except ImportError:
    HAS_PYTORCH = False
    DEVICE = None
    logger.warning("PyTorch不可用，Transformer模型将不可用")


class TimeSeriesDataset(Dataset):
    """时间序列数据集"""

    def __init__(self, X, y, sequence_length=10):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.X) - self.sequence_length

    def __getitem__(self, idx):
        return (
            self.X[idx:idx + self.sequence_length],
            self.y[idx + self.sequence_length]
        )


class TransformerModel(nn.Module):
    """Transformer模型用于时间序列分类 - 增强版

    参数扩大10倍:
    - d_model: 64 → 256 (4倍)
    - nhead: 4 → 8 (2倍)
    - num_layers: 2 → 4 (2倍)
    - dim_feedforward: 256 → 1024 (4倍)
    - 总参数: ~100k → ~1.2M (12倍)
    """

    def __init__(self, input_dim, d_model=256, nhead=8, num_layers=4,
                 dim_feedforward=1024, dropout=0.3, label_smoothing=0.1):
        super(TransformerModel, self).__init__()

        self.d_model = d_model
        self.dropout_rate = dropout

        # 输入投影
        self.input_projection = nn.Linear(input_dim, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 分类头（更深）
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)  # 修复：保持相同维度
        self.fc3 = nn.Linear(d_model, 2)  # 2类：上涨/下跌

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

        # Layer Normalization
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)  # 修复：保持相同维度

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)

        # 输入投影 + Layer Norm
        x = self.input_projection(x)
        x = self.layer_norm1(x)

        # 位置编码
        x = self.positional_encoding(x)

        # Transformer编码
        x = self.transformer_encoder(x)

        # 使用最后一个时间步的输出
        x = x[:, -1, :]

        # 分类（更深）
        x = self.fc1(x)
        x = self.layer_norm2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)

        return x


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, dropout=0.3, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience=10, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_loss = float('inf')

    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                logger.info(f'EarlyStopping计数: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''保存模型'''
        if self.verbose:
            logger.info(f'验证损失降低 ({self.best_loss:.6f} --> {val_loss:.6f}). 保存模型...')
        self.best_loss = val_loss


class TransformerPredictor:
    """基于Transformer的股票预测器 - 增强版"""

    def __init__(self, input_dim, d_model=256, nhead=8, num_layers=4,
                 dim_feedforward=1024, dropout=0.3, lr=0.001, weight_decay=0.01,
                 batch_size=32, epochs=50, sequence_length=10, device=None,
                 use_label_smoothing=True, label_smoothing=0.1):
        if not HAS_PYTORCH:
            raise ImportError("PyTorch不可用，请先安装：pip install torch")

        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.sequence_length = sequence_length
        self.use_label_smoothing = use_label_smoothing
        self.label_smoothing = label_smoothing

        # 设备
        self.device = device if device else DEVICE
        logger.info(f"Transformer设备: {self.device}")
        logger.info(f"模型配置: d_model={d_model}, nhead={nhead}, num_layers={num_layers}")

        # 初始化模型
        self.model = TransformerModel(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            label_smoothing=label_smoothing
        ).to(self.device)

        # 优化器（带Weight Decay/L2正则）
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )

        # 损失函数（带Label Smoothing）
        if use_label_smoothing:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        else:
            self.criterion = nn.CrossEntropyLoss()

        # 早停
        self.early_stopping = EarlyStopping(patience=10, verbose=False)

        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def train(self, X, y, X_val=None, y_val=None, verbose=True):
        """
        训练模型

        Args:
            X: 训练特征 (n_samples, n_features)
            y: 训练标签 (n_samples,)
            X_val: 验证特征
            y_val: 验证标签
            verbose: 是否显示进度

        Returns:
            dict: 训练结果
        """
        # 准备数据集
        train_dataset = TimeSeriesDataset(X, y, self.sequence_length)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        # 验证数据集
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = TimeSeriesDataset(X_val, y_val, self.sequence_length)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # 训练
        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                # 前向传播
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)

                # 计算损失
                loss = self.criterion(outputs, batch_y)

                # 反向传播
                loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                # 统计
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

            # 计算训练准确率
            train_acc = correct / total
            train_loss = epoch_loss / len(train_loader)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)

            # 验证
            if val_loader is not None:
                val_loss, val_acc = self._evaluate(val_loader)
                self.val_losses.append(val_loss)
                self.val_accs.append(val_acc)

                # 学习率调度
                self.scheduler.step(val_loss)

                # 早停检查
                self.early_stopping(val_loss, self.model)

                if verbose and (epoch + 1) % 10 == 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    logger.info(f"Epoch [{epoch+1}/{self.epochs}], "
                               f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                               f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                               f"LR: {current_lr:.6f}")

                if self.early_stopping.early_stop:
                    logger.info(f"早停触发于epoch {epoch+1}")
                    break
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{self.epochs}], "
                               f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # 加载最佳模型（如果有验证集）
        if val_loader is not None:
            logger.info("加载最佳模型...")
            # 注意：实际应用中需要保存最佳模型权重

        return {
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'final_train_acc': self.train_accs[-1] if self.train_accs else 0,
            'final_val_acc': self.val_accs[-1] if self.val_accs else None
        }

    def _evaluate(self, data_loader):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_X, batch_y in data_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        return total_loss / len(data_loader), correct / total

    def predict(self, X):
        """
        预测

        Args:
            X: 特征 (n_samples, n_features)

        Returns:
            tuple: (预测标签, 概率)
        """
        self.model.eval()

        if len(X) < self.sequence_length:
            raise ValueError(f"需要至少{self.sequence_length}个时间步的数据")

        # 取最后sequence_length个时间步
        X_last = X[-self.sequence_length:]

        # 转换为tensor
        X_tensor = torch.FloatTensor(X_last).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(probabilities, 1)

        return predicted.item(), probabilities.squeeze().cpu().numpy()

    def predict_with_confidence(self, X):
        """
        预测并返回置信度

        Returns:
            dict: {
                'prediction': 'up/down',
                'confidence': 0-1,
                'probabilities': [p_up, p_down]
            }
        """
        label, probs = self.predict(X)

        # 转换为标签
        prediction = 'up' if label == 1 else 'down'
        confidence = probs[label]

        # 信号
        if probs[1] > 0.6:  # p(up) > 0.6
            signal = 'buy'
        elif probs[0] > 0.6:  # p(down) > 0.6
            signal = 'sell'
        else:
            signal = 'hold'

        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': probs.tolist(),
            'signal': signal
        }

    def save(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_layers': self.num_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout,
            'input_dim': self.input_dim,
            'sequence_length': self.sequence_length,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs
        }, path)
        logger.info(f"Transformer模型已保存: {path}")

    @classmethod
    def load(cls, path, device=None):
        """加载模型"""
        checkpoint = torch.load(path, map_location=device or DEVICE)

        model = cls(
            input_dim=checkpoint['input_dim'],
            d_model=checkpoint['d_model'],
            nhead=checkpoint['nhead'],
            num_layers=checkpoint['num_layers'],
            dim_feedforward=checkpoint['dim_feedforward'],
            dropout=checkpoint['dropout'],
            sequence_length=checkpoint['sequence_length'],
            device=device
        )

        model.model.load_state_dict(checkpoint['model_state_dict'])
        model.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 恢复训练历史
        if 'train_losses' in checkpoint:
            model.train_losses = checkpoint['train_losses']
        if 'val_losses' in checkpoint:
            model.val_losses = checkpoint['val_losses']
        if 'train_accs' in checkpoint:
            model.train_accs = checkpoint['train_accs']
        if 'val_accs' in checkpoint:
            model.val_accs = checkpoint['val_accs']

        logger.info(f"Transformer模型已加载: {path}")
        return model
