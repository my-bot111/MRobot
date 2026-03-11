"""
多任务Transformer模型 - 同时预测价格、波动率、趋势强度
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 自动选择设备
try:
    import torch
    HAS_PYTORCH = True
    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
    elif torch.backends.mps.is_available():
        DEVICE = torch.device('mps')
    else:
        DEVICE = torch.device('cpu')
    logger.info(f"PyTorch可用，设备: {DEVICE}")
except ImportError:
    HAS_PYTORCH = False
    DEVICE = None
    logger.warning("PyTorch不可用")


class TimeSeriesDatasetMTL(Dataset):
    """多任务学习的时间序列数据集"""

    def __init__(self, X, y_price, y_volatility, y_trend, sequence_length=10):
        self.X = torch.FloatTensor(X)
        self.y_price = torch.LongTensor(y_price)
        self.y_volatility = torch.LongTensor(y_volatility)
        self.y_trend = torch.LongTensor(y_trend)
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.X) - self.sequence_length

    def __getitem__(self, idx):
        return (
            self.X[idx:idx + self.sequence_length],
            self.y_price[idx + self.sequence_length],
            self.y_volatility[idx + self.sequence_length],
            self.y_trend[idx + self.sequence_length]
        )


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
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


class MultiTaskTransformerModel(nn.Module):
    """多任务Transformer模型"""

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=256, dropout=0.1, hidden_dim=32):
        super(MultiTaskTransformerModel, self).__init__()

        self.d_model = d_model

        # 共享层：输入投影
        self.input_projection = nn.Linear(input_dim, d_model)

        # 共享层：位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # 共享层：Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 任务特定层：共享特征
        self.shared_features = nn.Linear(d_model, hidden_dim)

        # 任务1：价格预测（涨/跌）
        self.price_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # 2类：上涨/下跌
        )

        # 任务2：波动率预测（高/低）
        self.volatility_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # 2类：高波动/低波动
        )

        # 任务3：趋势强度（强/弱）
        self.trend_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # 2类：强趋势/弱趋势
        )

    def forward(self, x):
        # 共享特征提取
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)

        # 使用最后一个时间步的输出
        x = x[:, -1, :]

        # 共享特征
        shared = self.shared_features(x)

        # 多任务输出
        price_out = self.price_head(shared)
        volatility_out = self.volatility_head(shared)
        trend_out = self.trend_head(shared)

        return {
            'price': price_out,
            'volatility': volatility_out,
            'trend': trend_out
        }


class MultiTaskTransformerPredictor:
    """多任务Transformer预测器"""

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=256, dropout=0.1, hidden_dim=32,
                 lr=0.001, batch_size=32, epochs=50, sequence_length=10,
                 task_weights={'price': 1.0, 'volatility': 0.5, 'trend': 0.5},
                 device=None):
        if not HAS_PYTORCH:
            raise ImportError("PyTorch不可用，请先安装")

        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.sequence_length = sequence_length
        self.task_weights = task_weights

        # 设备
        self.device = device if device else DEVICE
        logger.info(f"多任务Transformer设备: {self.device}")

        # 初始化模型
        self.model = MultiTaskTransformerModel(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            hidden_dim=hidden_dim
        ).to(self.device)

        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # 损失函数
        self.price_criterion = nn.CrossEntropyLoss()
        self.volatility_criterion = nn.CrossEntropyLoss()
        self.trend_criterion = nn.CrossEntropyLoss()

        # 训练历史
        self.train_losses = []
        self.train_accs = []

    def _prepare_labels(self, df, sequence_length=10):
        """
        准备多任务标签

        Returns:
            y_price: 涨跌标签 (1=涨, 0=跌)
            y_volatility: 波动率标签 (1=高, 0=低)
            y_trend: 趋势强度标签 (1=强, 0=弱)
        """
        # 任务1：价格涨跌
        df['future_return'] = df['close'].pct_change(1).shift(-1)
        y_price = (df['future_return'] > 0).astype(int)

        # 任务2：波动率高低（使用ATR）
        df['atr'] = df['high'] - df['low']
        df['volatility'] = df['atr'] / df['close']
        volatility_median = df['volatility'].median()
        y_volatility = (df['volatility'] > volatility_median).astype(int)

        # 任务3：趋势强度（使用累计收益的绝对值）
        df['cumulative_return'] = df['close'].pct_change(5).abs()  # 5日累计收益绝对值
        trend_median = df['cumulative_return'].median()
        y_trend = (df['cumulative_return'] > trend_median).astype(int)

        return y_price, y_volatility, y_trend

    def train(self, X, y_price, y_volatility, y_trend,
              X_val=None, y_price_val=None, y_volatility_val=None, y_trend_val=None,
              verbose=True):
        """
        训练多任务模型

        Args:
            X: 训练特征
            y_price: 价格标签
            y_volatility: 波动率标签
            y_trend: 趋势强度标签
            X_val, y_*_val: 验证数据

        Returns:
            dict: 训练结果
        """
        # 准备数据集
        train_dataset = TimeSeriesDatasetMTL(
            X, y_price, y_volatility, y_trend, self.sequence_length
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

        # 验证数据集
        val_loader = None
        if X_val is not None and y_price_val is not None:
            val_dataset = TimeSeriesDatasetMTL(
                X_val, y_price_val, y_volatility_val, y_trend_val, self.sequence_length
            )
            val_loader = DataLoader(
                val_dataset, batch_size=self.batch_size, shuffle=False
            )

        # 训练
        best_val_loss = float('inf')
        best_model_state = None

        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            correct_price = 0
            correct_vol = 0
            correct_trend = 0
            total = 0

            for batch_X, batch_y_price, batch_y_vol, batch_y_trend in train_loader:
                # 移动到设备
                batch_X = batch_X.to(self.device)
                batch_y_price = batch_y_price.to(self.device)
                batch_y_vol = batch_y_vol.to(self.device)
                batch_y_trend = batch_y_trend.to(self.device)

                # 前向传播
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)

                # 多任务损失
                loss_price = self.price_criterion(outputs['price'], batch_y_price)
                loss_volatility = self.volatility_criterion(outputs['volatility'], batch_y_vol)
                loss_trend = self.trend_criterion(outputs['trend'], batch_y_trend)

                # 加权总损失
                total_loss = (self.task_weights['price'] * loss_price +
                             self.task_weights['volatility'] * loss_volatility +
                             self.task_weights['trend'] * loss_trend)

                # 反向传播
                total_loss.backward()
                self.optimizer.step()

                # 统计
                epoch_loss += total_loss.item()

                _, predicted_price = torch.max(outputs['price'].data, 1)
                _, predicted_vol = torch.max(outputs['volatility'].data, 1)
                _, predicted_trend = torch.max(outputs['trend'].data, 1)

                total += batch_y_price.size(0)
                correct_price += (predicted_price == batch_y_price).sum().item()
                correct_vol += (predicted_vol == batch_y_vol).sum().item()
                correct_trend += (predicted_trend == batch_y_trend).sum().item()

            # 计算准确率
            train_acc = (correct_price + correct_vol + correct_trend) / (3 * total)
            train_loss = epoch_loss / len(train_loader)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)

            # 验证
            if val_loader is not None:
                val_loss, val_acc = self._evaluate(val_loader)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = self.model.state_dict().copy()

                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{self.epochs}], "
                               f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                               f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{self.epochs}], "
                               f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # 加载最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return {
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'final_train_acc': self.train_accs[-1] if self.train_accs else 0
        }

    def _evaluate(self, data_loader):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        correct_price = 0
        correct_vol = 0
        correct_trend = 0
        total = 0

        with torch.no_grad():
            for batch_X, batch_y_price, batch_y_vol, batch_y_trend in data_loader:
                batch_X = batch_X.to(self.device)
                batch_y_price = batch_y_price.to(self.device)
                batch_y_vol = batch_y_vol.to(self.device)
                batch_y_trend = batch_y_trend.to(self.device)

                outputs = self.model(batch_X)

                loss_price = self.price_criterion(outputs['price'], batch_y_price)
                loss_volatility = self.volatility_criterion(outputs['volatility'], batch_y_vol)
                loss_trend = self.trend_criterion(outputs['trend'], batch_y_trend)

                total_loss += (self.task_weights['price'] * loss_price +
                              self.task_weights['volatility'] * loss_volatility +
                              self.task_weights['trend'] * loss_trend).item()

                _, predicted_price = torch.max(outputs['price'].data, 1)
                _, predicted_vol = torch.max(outputs['volatility'].data, 1)
                _, predicted_trend = torch.max(outputs['trend'].data, 1)

                total += batch_y_price.size(0)
                correct_price += (predicted_price == batch_y_price).sum().item()
                correct_vol += (predicted_vol == batch_y_vol).sum().item()
                correct_trend += (predicted_trend == batch_y_trend).sum().item()

        return total_loss / len(data_loader), (correct_price + correct_vol + correct_trend) / (3 * total)

    def predict(self, X):
        """
        多任务预测

        Returns:
            dict: {
                'price': {'prediction': 'up/down', 'confidence': float},
                'volatility': {'prediction': 'high/low', 'confidence': float},
                'trend': {'prediction': 'strong/weak', 'confidence': float}
            }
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

        # 处理每个任务
        results = {}

        # 价格预测
        probs_price = torch.softmax(outputs['price'], dim=1).squeeze().cpu().numpy()
        pred_price = 'up' if probs_price[1] > probs_price[0] else 'down'
        results['price'] = {
            'prediction': pred_price,
            'confidence': max(probs_price),
            'probabilities': probs_price.tolist()
        }

        # 波动率预测
        probs_vol = torch.softmax(outputs['volatility'], dim=1).squeeze().cpu().numpy()
        pred_vol = 'high' if probs_vol[1] > probs_vol[0] else 'low'
        results['volatility'] = {
            'prediction': pred_vol,
            'confidence': max(probs_vol),
            'probabilities': probs_vol.tolist()
        }

        # 趋势强度预测
        probs_trend = torch.softmax(outputs['trend'], dim=1).squeeze().cpu().numpy()
        pred_trend = 'strong' if probs_trend[1] > probs_trend[0] else 'weak'
        results['trend'] = {
            'prediction': pred_trend,
            'confidence': max(probs_trend),
            'probabilities': probs_trend.tolist()
        }

        return results

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_dim': self.input_dim,
                'd_model': self.d_model,
                'nhead': self.nhead,
                'num_layers': self.num_layers,
                'dim_feedforward': self.dim_feedforward,
                'dropout': self.dropout,
                'hidden_dim': self.hidden_dim,
                'lr': self.lr,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'sequence_length': self.sequence_length,
                'task_weights': self.task_weights
            }
        }, path)
        logger.info(f"模型已保存到: {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"模型已从 {path} 加载")
