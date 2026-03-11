#!/usr/bin/env python3
"""
测试Transformer预测模型
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.predictor import StockPredictor


def main():
    """测试Transformer模型"""

    logger.info("=" * 60)
    logger.info("测试Transformer预测模型")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 使用Transformer模型
    predictor = StockPredictor(
        model_dir="models",
        model_type="transformer"  # 使用Transformer
    )

    # 数据获取
    logger.info("获取数据...")
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    # 测试股票
    test_stocks = ["600519", "000858", "002594"]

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

            # 训练模型
            logger.info(f"训练 {stock_code} Transformer模型...")
            train_result = predictor.train(df, lookback_days=90)

            if 'error' in train_result:
                logger.error(f"{stock_code} 训练失败: {train_result.get('message', 'Unknown')}")
                continue

            logger.info(f"训练完成: {train_result['accuracy']:.4f}")

            # 保存模型
            predictor.save_model(stock_code)

            # 预测
            logger.info(f"预测 {stock_code} 未来走势...")
            prediction = predictor.predict(df)

            if 'error' in prediction:
                logger.error(f"{stock_code} 预测失败: {prediction.get('message', 'Unknown')}")
                continue

            logger.info(f"预测结果: {prediction['prediction']}, 置信度: {prediction['confidence']:.2%}")

            # 记录结果
            results.append({
                'stock_code': stock_code,
                'current_price': df['close'].iloc[-1],
                'prediction': prediction['prediction'],
                'confidence': prediction['confidence'],
                'signal': prediction['signal'],
                'train_accuracy': train_result['accuracy']
            })

        except Exception as e:
            logger.error(f"{stock_code} 测试失败: {e}", exc_info=True)
            continue

    # 输出汇总
    if results:
        logger.info("\n" + "=" * 60)
        logger.info("测试结果汇总")
        logger.info("=" * 60)

        for result in results:
            logger.info(f"{result['stock_code']}: {result['prediction']} ({result['confidence']:.2%})")
            logger.info(f"  当前价: {result['current_price']:.2f}")
            logger.info(f"  信号: {result['signal']}")
            logger.info(f"  训练准确率: {result['train_accuracy']:.4f}")
            logger.info("")

    return results


if __name__ == "__main__":
    results = main()
    sys.exit(0 if results else 1)
