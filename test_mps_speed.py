#!/usr/bin/env python3
"""
测试MPS加速效果
"""

import json
import sys
import time
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.transformer_predictor import TransformerPredictor

def main():
    """测试MPS加速效果"""

    logger.info("=" * 60)
    logger.info("测试MPS加速效果")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 数据获取
    logger.info("获取数据...")
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    # 测试股票（只用1只快速测试）
    test_stocks = ["600519"]  # 贵州茅台

    results = []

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

            # 创建标签
            df['future_return'] = df['close'].pct_change(1).shift(-1)
            df['label'] = (df['future_return'] > 0).astype(int)
            df_clean = df.dropna().copy()

            # 获取特征（在dropna之后）
            df_features = df_clean[feature_cols].fillna(0).astype(float)

            # 切分数据（确保验证集足够大）
            sequence_length = 10
            train_size = len(df_clean) - 40  # 保留足够数据给验证集（至少sequence_length+1）

            # 确保使用相同的数据索引
            train_X = df_features.iloc[:train_size].values.astype(float)
            train_y = df_clean['label'].iloc[:train_size].values.astype(int)

            val_X = df_features.iloc[train_size:].values.astype(float)
            val_y = df_clean['label'].iloc[train_size:].values.astype(int)

            logger.info(f"原始数据大小: {len(df)}")
            logger.info(f"清理后数据大小: {len(df_clean)}")
            logger.info(f"训练集大小: {len(train_X)}, 验证集大小: {len(val_X)}")
            logger.info(f"训练集y大小: {len(train_y)}, 验证集y大小: {len(val_y)}")
            logger.info(f"最小验证集要求: {sequence_length + 1}")

            # 创建预测器
            logger.info(f"初始化Transformer预测器...")
            predictor = TransformerPredictor(
                input_dim=train_X.shape[1],
                d_model=64,
                nhead=4,
                num_layers=2,
                dim_feedforward=256,
                dropout=0.1,
                lr=0.001,
                batch_size=16,  # 减小batch_size以适应验证集
                epochs=50,
                sequence_length=sequence_length
            )

            # 训练并计时
            logger.info(f"开始训练（MPS加速）...")
            start_time = time.time()

            # 检查验证集是否足够大
            if len(val_X) > sequence_length:
                train_result = predictor.train(
                    train_X, train_y,
                    X_val=val_X, y_val=val_y,
                    verbose=False
                )
            else:
                # 如果验证集太小，只用训练集
                logger.warning(f"验证集太小({len(val_X)} <= {sequence_length})，只用训练集训练")
                train_result = predictor.train(
                    train_X, train_y,
                    verbose=False
                )

            elapsed_time = time.time() - start_time

            logger.info(f"训练完成!")
            logger.info(f"训练准确率: {train_result['final_train_acc']:.4f}")
            logger.info(f"训练时间: {elapsed_time:.2f}秒")
            logger.info(f"设备: {predictor.device}")

            # 预测
            logger.info(f"预测...")
            pred_result = predictor.predict_with_confidence(train_X[-10:])
            logger.info(f"预测结果: {pred_result['prediction']} (置信度: {pred_result['confidence']:.2%})")

            results.append({
                'stock_code': stock_code,
                'accuracy': train_result['final_train_acc'],
                'training_time': elapsed_time,
                'device': str(predictor.device)
            })

        except Exception as e:
            logger.error(f"{stock_code} 测试失败: {e}")
            import traceback
            traceback.print_exc()

    # 汇总结果
    logger.info("\n" + "=" * 60)
    logger.info("测试结果汇总")
    logger.info("=" * 60)
    for result in results:
        logger.info(f"{result['stock_code']}: 准确率={result['accuracy']:.4f}, "
                   f"时间={result['training_time']:.2f}秒, "
                   f"设备={result['device']}")

if __name__ == "__main__":
    main()
