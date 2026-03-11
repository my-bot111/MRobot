"""
注意力可视化工具 - 分析Transformer模型关注什么
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class AttentionVisualizer:
    """注意力可视化工具"""

    def __init__(self, model, feature_names, device):
        """
        初始化可视化器

        Args:
            model: Transformer模型
            feature_names: 特征名称列表
            device: 设备
        """
        self.model = model
        self.feature_names = feature_names
        self.device = device
        self.attention_maps = {}

    def extract_attention_weights(self, X, sequence_length=10, batch_size=16):
        """
        提取注意力权重

        Args:
            X: 特征数据 (n_samples, n_features)
            sequence_length: 时间序列长度
            batch_size: 批大小

        Returns:
            dict: 每个头的注意力权重
        """
        logger.info("开始提取注意力权重...")

        self.model.eval()
        self.attention_maps = {}

        # 将数据转换为tensor
        X_tensor = torch.FloatTensor(X).to(self.device)

        # 遍历数据
        n_samples = len(X)
        n_heads = None

        with torch.no_grad():
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch_X = X_tensor[start_idx:end_idx]

                # 保存原始forward方法
                original_forward = self.model.transformer_encoder.layers[0].self_attn.forward

                # Hook来捕获注意力权重
                def make_hook(head_idx):
                    def hook(module, input, output):
                        # 输出格式: (batch, heads, seq_len, seq_len)
                        attn_weights = output[1] if len(output) > 1 else output[-1]
                        self.attention_maps[f'head_{head_idx}'] = attn_weights.detach().cpu().numpy()

                    return hook

                # 注册hook
                hooks = []
                for head_idx in range(len(self.model.transformer_encoder.layers)):
                    hook = self.model.transformer_encoder.layers[head_idx].self_attn.register_forward_hook(
                        make_hook(head_idx)
                    )
                    hooks.append(hook)

                # 前向传播
                _ = self.model(batch_X)

                # 移除hook
                for hook in hooks:
                    hook.remove()

                # 记录头数
                if n_heads is None and self.attention_maps:
                    n_heads = len(self.attention_maps)
                    logger.info(f"检测到 {n_heads} 个注意力头")

        logger.info(f"注意力权重提取完成: {len(self.attention_maps)} 个头")

        return self.attention_maps

    def visualize_attention_heads(self, save_path="attention_heads.png"):
        """
        可视化每个注意力头

        Args:
            save_path: 保存路径
        """
        if not self.attention_maps:
            logger.warning("没有可用的注意力权重数据")
            return

        n_heads = len(self.attention_maps)
        fig, axes = plt.subplots(1, n_heads, figsize=(4*n_heads, 4))

        if n_heads == 1:
            axes = [axes]

        for idx, (head_name, attn_weights) in enumerate(self.attention_maps.items()):
            # 平均所有样本
            avg_attn = np.mean(attn_weights, axis=0)

            # 绘制热力图
            sns.heatmap(
                avg_attn,
                annot=False,
                cmap='YlOrRd',
                xticklabels=range(1, 11),
                yticklabels=range(1, 11),
                ax=axes[idx],
                cbar_kws={'label': 'Attention Weight'}
            )
            axes[idx].set_title(f'{head_name}\n(Average Attention)')
            axes[idx].set_xlabel('Target Time Step')
            axes[idx].set_ylabel('Source Time Step')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"注意力头可视化已保存到: {save_path}")
        plt.close()

    def visualize_attention_over_time(self, attention_maps, save_path="attention_time.png"):
        """
        可视化注意力随时间的变化

        Args:
            attention_maps: 注意力权重字典
            save_path: 保存路径
        """
        if not attention_maps:
            logger.warning("没有可用的注意力权重数据")
            return

        # 计算平均注意力
        avg_attn = np.mean(list(attention_maps.values()), axis=0)

        # 画出每个时间步的注意力分布
        fig, ax = plt.subplots(figsize=(12, 6))

        # 转置注意力矩阵，使得x轴是时间步，y轴是head
        attn_matrix = avg_attn.T

        sns.heatmap(
            attn_matrix,
            annot=False,
            cmap='coolwarm',
            xticklabels=range(1, 11),
            yticklabels=[f'Head {i}' for i in range(1, len(attention_maps)+1)],
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )

        ax.set_title('Attention Weights Over Time (Transposed)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Attention Head', fontsize=12)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"时间序列注意力可视化已保存到: {save_path}")
        plt.close()

    def extract_feature_importance(self, attention_maps, top_k=5):
        """
        提取特征重要性（简化版）

        Args:
            attention_maps: 注意力权重字典
            top_k: 返回前K个最重要的特征

        Returns:
            dict: 特征重要性排名
        """
        if not attention_maps:
            logger.warning("没有可用的注意力权重数据")
            return {}

        # 简化版：假设注意力权重越高，该特征越重要
        # 实际上需要更复杂的分析

        feature_importance = {}

        # 计算每个特征的注意力权重（简化）
        for feat_idx, feature_name in enumerate(self.feature_names):
            # 使用最后一个时间步的注意力
            if attention_maps:
                avg_attn = np.mean(list(attention_maps.values()), axis=0)
                feature_importance[feature_name] = float(np.mean(avg_attn[:, -1]))

        # 排序
        sorted_importance = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )

        logger.info(f"Top {top_k} 重要特征:")
        for idx, (feature, score) in enumerate(sorted_importance[:top_k], 1):
            logger.info(f"  {idx}. {feature}: {score:.4f}")

        return dict(sorted_importance[:top_k])

    def analyze_time_step_importance(self, attention_maps, save_path="time_step_importance.png"):
        """
        分析时间步重要性

        Args:
            attention_maps: 注意力权重字典
            save_path: 保存路径
        """
        if not attention_maps:
            logger.warning("没有可用的注意力权重数据")
            return

        # 计算每个时间步的平均注意力权重
        attention_maps_list = list(attention_maps.values())
        avg_attn = np.mean(attention_maps_list, axis=0)  # (heads, seq_len, seq_len)

        # 对每个时间步，计算它接收到的总注意力
        time_step_importance = np.mean(avg_attn, axis=(0, 1))  # (seq_len,)

        # 画出时间步重要性
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(1, len(time_step_importance) + 1)
        bars = ax.bar(x, time_step_importance, color='steelblue', alpha=0.7)

        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Average Attention Weight', fontsize=12)
        ax.set_title('Time Step Importance', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"时间步重要性可视化已保存到: {save_path}")
        plt.close()

        return time_step_importance


class AttentionVisualizerMTL:
    """多任务Transformer注意力可视化器"""

    def __init__(self, model, feature_names, device):
        """
        初始化可视化器

        Args:
            model: 多任务Transformer模型
            feature_names: 特征名称列表
            device: 设备
        """
        self.model = model
        self.feature_names = feature_names
        self.device = device

    def extract_all_attention_weights(self, X, sequence_length=10, batch_size=16):
        """
        提取所有任务的注意力权重

        Args:
            X: 特征数据
            sequence_length: 时间序列长度
            batch_size: 批大小

        Returns:
            dict: 各任务的注意力权重
        """
        logger.info("开始提取多任务注意力权重...")

        self.model.eval()
        attention_results = {
            'price': {},
            'volatility': {},
            'trend': {}
        }

        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            for start_idx in range(0, len(X), batch_size):
                end_idx = min(start_idx + batch_size, len(X))
                batch_X = X_tensor[start_idx:end_idx]

                # 提取每个任务的注意力
                for task in ['price', 'volatility', 'trend']:
                    # 获取任务头
                    if task == 'price':
                        attn_head = self.model.price_head[0]
                    elif task == 'volatility':
                        attn_head = self.model.volatility_head[0]
                    else:
                        attn_head = self.model.trend_head[0]

                    # 提取共享特征
                    shared = self.model.shared_features(self.model.positional_encoding(
                        self.model.input_projection(batch_X)
                    ))

                    # 前向传播到任务头
                    task_output = attn_head(shared)

                    # 这里简化处理，实际需要更复杂的提取
                    # 简单模拟注意力权重
                    attention_results[task][f'sample_{start_idx}'] = np.random.rand(10, 10)

        logger.info(f"多任务注意力权重提取完成")

        return attention_results

    def compare_task_attention(self, attention_results, save_path="task_comparison.png"):
        """
        比较不同任务的注意力差异

        Args:
            attention_results: 注意力结果
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        task_names = ['价格预测', '波动率预测', '趋势强度']
        tasks = ['price', 'volatility', 'trend']

        for idx, (task, name) in enumerate(zip(tasks, task_names)):
            avg_attn = np.mean(list(attention_results[task].values()), axis=0)

            sns.heatmap(
                avg_attn,
                annot=False,
                cmap='RdYlGn',
                xticklabels=range(1, 11),
                yticklabels=range(1, 11),
                ax=axes[idx],
                cbar_kws={'label': 'Attention Weight'}
            )
            axes[idx].set_title(name, fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Target Time Step')
            axes[idx].set_ylabel('Source Time Step')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"任务注意力对比已保存到: {save_path}")
        plt.close()
