#!/usr/bin/env python3
"""
测试注意力可视化工具
"""

import json
import sys
from pathlib import Path
from loguru import logger
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.multitask_transformer import MultiTaskTransformerPredictor
from src.attention_visualizer import AttentionVisualizerMTL

def main():
    """测试注意力可视化"""

    logger.info("=" * 60)
    logger.info("测试注意力可视化工具")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 数据获取
    logger.info("获取数据...")
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    # 测试股票
    test_stocks = ["600519"]  # 贵州茅台

    for stock_code in test_stocks:
        try:
            logger.info(f"\n{'='*40}")
            logger.info(f"测试股票: {stock_code}")
            logger.info(f"{'='*40}")

            # 获取数据
            df = data_fetcher.get_stock_history(
                stock_code,
                lookback_days=120
            )

            if df is None or len(df) < 60:
                logger.warning(f"{stock_code} 数据不足")
                continue

            # 计算技术指标
            df = indicators.calculate_all(df)

            # 准备特征
            feature_cols = [col for col in df.columns if col not in ['date', 'close', 'open', 'high', 'low', 'volume', 'amount']]

            # 创建多任务标签
            df['future_return'] = df['close'].pct_change(1).shift(-1)
            df['cumulative_return'] = df['close'].pct_change(5).abs()
            df['atr'] = df['high'] - df['low']
            df['volatility'] = df['atr'] / df['close']

            # 清理数据
            df_clean = df.dropna().copy()
            df_features = df_clean[feature_cols].fillna(0).astype(float)

            # 创建标签
            y_price = (df_clean['future_return'] > 0).astype(int)
            volatility_median = df_clean['volatility'].median()
            y_volatility = (df_clean['volatility'] > volatility_median).astype(int)
            trend_median = df_clean['cumulative_return'].median()
            y_trend = (df_clean['cumulative_return'] > trend_median).astype(int)

            # 切分数据
            sequence_length = 10
            train_size = len(df_clean) - 40

            train_X = df_features.iloc[:train_size].values.astype(float)

            # 加载预训练的多任务模型
            model_path = f"models/{stock_code}_multitask.pth"
            logger.info(f"加载模型: {model_path}")

            if not Path(model_path).exists():
                logger.warning(f"模型不存在，需要先训练")
                continue

            predictor = MultiTaskTransformerPredictor(
                input_dim=train_X.shape[1],
                d_model=64,
                nhead=4,
                num_layers=2,
                dim_feedforward=256,
                dropout=0.1,
                hidden_dim=32,
                lr=0.001,
                batch_size=16,
                epochs=50,
                sequence_length=sequence_length
            )

            predictor.load_model(model_path)

            # 创建注意力可视化器
            visualizer = AttentionVisualizerMTL(
                model=predictor.model,
                feature_names=feature_cols,
                device=predictor.device
            )

            # 提取注意力权重
            logger.info("\n提取注意力权重...")
            attention_results = visualizer.extract_all_attention_weights(
                train_X,
                sequence_length=sequence_length,
                batch_size=16
            )

            # 比较不同任务的注意力
            logger.info("\n比较不同任务的注意力...")
            visualizer.compare_task_attention(
                attention_results,
                save_path=f"models/{stock_code}_task_attention.png"
            )

            logger.info(f"\n{'='*40}")
            logger.info("注意力可视化测试完成!")
            logger.info(f"图表已保存到: models/{stock_code}_task_attention.png")
            logger.info(f"{'='*40}")

        except Exception as e:
            logger.error(f"{stock_code} 测试失败: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
