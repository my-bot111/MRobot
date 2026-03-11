#!/usr/bin/env python3
"""
测试Transformer预测模型 V2（长期数据 + 参数x10）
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
    """测试Transformer模型V2"""

    logger.info("=" * 60)
    logger.info("测试Transformer预测模型 V2（增强版）")
    logger.info("=" * 60)
    logger.info("新特性:")
    logger.info("  1. 20年历史数据（2006-2026）")
    logger.info("  2. 参数量扩大10倍（100k → 1.2M）")
    logger.info("  3. 正则化增强（Dropout 0.1 → 0.3）")
    logger.info("  4. 早停机制")
    logger.info("  5. 学习率调度")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 使用Transformer V2模型
    predictor = StockPredictor(
        model_dir="models_v2",
        model_type="transformer"  # 使用Transformer
    )

    # 数据获取
    logger.info("\n获取数据（长期模式）...")
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    # 测试股票
    test_stocks = ["600519", "000858"]

    results = []

    for stock_code in test_stocks:
        try:
            logger.info(f"\n{'='*40}")
            logger.info(f"测试股票: {stock_code}")
            logger.info(f"{'='*40}")

            # 获取长期数据（20年）
            df = data_fetcher.get_stock_history(
                stock_code,
                long_term=True  # 启用长期数据
            )

            if df is None or len(df) < 100:
                logger.warning(f"{stock_code} 数据不足")
                continue

            logger.info(f"获取到 {len(df)} 天数据（~{len(df)/240:.1f}年）")

            # 计算技术指标
            df = indicators.calculate_all(df)

            # 训练模型（使用前90%训练，后10%验证）
            logger.info(f"训练 {stock_code} Transformer模型...")
            train_result = predictor.train(df, lookback_days=None, test_size=0.1)

            if 'error' in train_result:
                logger.error(f"{stock_code} 训练失败: {train_result.get('message', 'Unknown')}")
                continue

            # 显示训练结果
            logger.info(f"\n训练结果:")
            logger.info(f"  训练准确率: {train_result['accuracy']:.2%}")
            if 'final_val_acc' in train_result and train_result['final_val_acc']:
                logger.info(f"  验证准确率: {train_result['final_val_acc']:.2%}")
                logger.info(f"  泛化能力: {'强' if train_result['final_val_acc'] >= 0.7 else '中等' if train_result['final_val_acc'] >= 0.6 else '弱'}")

            # 保存模型
            predictor.save_model(stock_code)

            # 预测
            logger.info(f"\n预测 {stock_code} 未来走势...")
            prediction = predictor.predict(df)

            if 'error' in prediction:
                logger.error(f"{stock_code} 预测失败: {prediction.get('message', 'Unknown')}")
                continue

            logger.info(f"\n预测结果:")
            logger.info(f"  预测方向: {prediction['prediction']}")
            logger.info(f"  置信度: {prediction['confidence']:.2%}")
            logger.info(f"  信号: {prediction['signal']}")

            # 记录结果
            results.append({
                'stock_code': stock_code,
                'data_days': len(df),
                'current_price': df['close'].iloc[-1],
                'prediction': prediction['prediction'],
                'confidence': prediction['confidence'],
                'signal': prediction['signal'],
                'train_accuracy': train_result['accuracy'],
                'val_accuracy': train_result.get('final_val_acc', None),
                'overfitting': train_result['accuracy'] - train_result.get('final_val_acc', train_result['accuracy'])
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
            logger.info(f"\n{result['stock_code']}:")
            logger.info(f"  数据量: {result['data_days']}天")
            logger.info(f"  当前价: {result['current_price']:.2f}")
            logger.info(f"  预测: {result['prediction']} ({result['confidence']:.2%})")
            logger.info(f"  信号: {result['signal']}")
            logger.info(f"  训练准确率: {result['train_accuracy']:.2%}")
            if result['val_accuracy']:
                logger.info(f"  验证准确率: {result['val_accuracy']:.2%}")
                logger.info(f"  过拟合程度: {result['overfitting']:.2%}")

        # 统计
        avg_train_acc = sum(r['train_accuracy'] for r in results) / len(results)
        avg_val_acc = sum(r['val_accuracy'] for r in results if r['val_accuracy']) / len([r for r in results if r['val_accuracy']])

        logger.info(f"\n平均准确率:")
        logger.info(f"  训练: {avg_train_acc:.2%}")
        logger.info(f"  验证: {avg_val_acc:.2%}")
        logger.info(f"  过拟合: {avg_train_acc - avg_val_acc:.2%}")

    return results


if __name__ == "__main__":
    results = main()
    sys.exit(0 if results else 1)
