#!/usr/bin/env python3
"""
测试多任务Transformer模型
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.multitask_transformer import MultiTaskTransformerPredictor

def main():
    """测试多任务Transformer模型"""

    logger.info("=" * 60)
    logger.info("测试多任务Transformer模型")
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

            # 创建多任务标签
            df['future_return'] = df['close'].pct_change(1).shift(-1)
            df['cumulative_return'] = df['close'].pct_change(5).abs()
            df['atr'] = df['high'] - df['low']
            df['volatility'] = df['atr'] / df['close']

            # 清理数据
            df_clean = df.dropna().copy()

            # 准备特征和标签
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
            train_y_price = y_price.iloc[:train_size].values.astype(int)
            train_y_vol = y_volatility.iloc[:train_size].values.astype(int)
            train_y_trend = y_trend.iloc[:train_size].values.astype(int)

            val_X = df_features.iloc[train_size:].values.astype(float)
            val_y_price = y_price.iloc[train_size:].values.astype(int)
            val_y_vol = y_volatility.iloc[train_size:].values.astype(int)
            val_y_trend = y_trend.iloc[train_size:].values.astype(int)

            logger.info(f"原始数据大小: {len(df)}")
            logger.info(f"清理后数据大小: {len(df_clean)}")
            logger.info(f"训练集大小: {len(train_X)}, 验证集大小: {len(val_X)}")

            # 创建多任务预测器
            logger.info(f"初始化多任务Transformer预测器...")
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
                sequence_length=sequence_length,
                task_weights={'price': 1.0, 'volatility': 0.5, 'trend': 0.5}
            )

            # 训练
            logger.info(f"开始训练多任务模型...")
            start_time = datetime.now()

            train_result = predictor.train(
                train_X, train_y_price, train_y_vol, train_y_trend,
                X_val=val_X, y_price_val=val_y_price,
                y_volatility_val=val_y_vol, y_trend_val=val_y_trend,
                verbose=True
            )

            elapsed_time = (datetime.now() - start_time).total_seconds()

            logger.info(f"\n{'='*40}")
            logger.info(f"训练完成!")
            logger.info(f"训练准确率: {train_result['final_train_acc']:.4f}")
            logger.info(f"训练时间: {elapsed_time:.2f}秒")
            logger.info(f"设备: {predictor.device}")
            logger.info(f"{'='*40}")

            # 预测
            logger.info(f"\n预测...")
            pred_result = predictor.predict(train_X[-10:])

            logger.info(f"\n{'='*40}")
            logger.info(f"多任务预测结果:")
            logger.info(f"{'='*40}")
            logger.info(f"1. 价格预测: {pred_result['price']['prediction']} "
                       f"(置信度: {pred_result['price']['confidence']:.2%})")
            logger.info(f"2. 波动率预测: {pred_result['volatility']['prediction']} "
                       f"(置信度: {pred_result['volatility']['confidence']:.2%})")
            logger.info(f"3. 趋势强度: {pred_result['trend']['prediction']} "
                       f"(置信度: {pred_result['trend']['confidence']:.2%})")

            # 保存模型
            model_path = f"models/{stock_code}_multitask.pth"
            predictor.save_model(model_path)

            # 综合信号
            price_signal = "买入" if pred_result['price']['prediction'] == 'up' else "卖出"
            vol_signal = "高波动" if pred_result['volatility']['prediction'] == 'high' else "低波动"
            trend_signal = "强趋势" if pred_result['trend']['prediction'] == 'strong' else "弱趋势"

            logger.info(f"\n综合信号: {price_signal} | {vol_signal} | {trend_signal}")

            results.append({
                'stock_code': stock_code,
                'accuracy': train_result['final_train_acc'],
                'training_time': elapsed_time,
                'device': str(predictor.device),
                'predictions': pred_result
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
