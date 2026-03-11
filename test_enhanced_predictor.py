#!/usr/bin/env python3
"""
测试增强版预测器 - 半年数据+1月预测+政策因素
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.enhanced_predictor import EnhancedStockPredictor
from src.policy_analyzer import PolicyAnalyzer
from loguru import logger


def main():
    """测试增强版预测器"""
    logger.info("=" * 60)
    logger.info("测试MRobot增强版预测器")
    logger.info("半年数据 + 1月预测 + 政策因素")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    lookback_days = config['predictor'].get('lookback_days', 180)
    prediction_days = config['predictor'].get('prediction_days', 20)
    include_policy = config['predictor'].get('include_policy', True)
    model_type = config['predictor'].get('model_type', 'sklearn')

    logger.info(f"配置信息:")
    logger.info(f"  回看周期: {lookback_days}天")
    logger.info(f"  预测周期: {prediction_days}天")
    logger.info(f"  政策因素: {include_policy}")
    logger.info(f"  模型类型: {model_type}")
    logger.info("")

    # 测试股票（选择低价股）
    test_stocks = [
        "600887",  # 伊利股份 - 低价
        "600036",  # 招商银行
        "000651",  # 格力电器 - 低价
    ]

    logger.info(f"测试股票: {test_stocks}\n")

    # 获取真实数据
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    logger.info(f"获取真实行情数据（需要{lookback_days + prediction_days}天）...")
    stocks_data = data_fetcher.batch_fetch_history(
        test_stocks,
        lookback_days=lookback_days + 50  # 多获取50天作为缓冲
    )
    logger.info(f"成功获取 {len(stocks_data)} 只股票数据\n")

    if not stocks_data:
        logger.error("没有获取到任何股票数据")
        return

    # 计算技术指标
    logger.info("计算技术指标...")
    for code, df in stocks_data.items():
        stocks_data[code] = indicators.calculate_all(df)
        logger.info(f"  {code}: {len(df)} 行数据")

    logger.info("")

    # 测试政策分析
    if include_policy:
        logger.info("=" * 60)
        logger.info("测试政策分析")
        logger.info("=" * 60)
        policy_analyzer = PolicyAnalyzer()

        for code in test_stocks:
            df = stocks_data.get(code)
            if df is not None and len(df) > 0:
                stock_name = df.iloc[-1].get('name', f'股票{code}')
                policy_impact = policy_analyzer.analyze_stock_policy_impact(code, stock_name)

                logger.info(f"\n{code} {stock_name}:")
                logger.info(f"  政策影响: {policy_impact['type']}")
                logger.info(f"  影响评分: {policy_impact['score']:.2%}")
                logger.info(f"  相关政策: {len(policy_impact['policies'])}")

                for policy in policy_impact['policies']:
                    logger.info(f"    - {policy['keyword']}: {policy['reason']}")

    # 创建增强版预测器
    logger.info("\n" + "=" * 60)
    logger.info("创建增强版预测器")
    logger.info("=" * 60)

    predictor = EnhancedStockPredictor(
        model_dir="models",
        model_type=model_type,
        include_policy=include_policy
    )

    # 测试训练和预测
    for stock_code in test_stocks:
        df = stocks_data.get(stock_code)

        if df is not None and len(df) > lookback_days + prediction_days:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"训练模型: {stock_code}")
            logger.info(f"{'=' * 60}")

            stock_name = df.iloc[-1].get('name', f'股票{stock_code}')

            # 训练
            train_result = predictor.train(
                df,
                stock_code=stock_code,
                stock_name=stock_name,
                lookback_days=lookback_days,
                prediction_days=prediction_days
            )

            if 'error' not in train_result:
                logger.info(f"✓ 训练成功")
                logger.info(f"  模型类型: {train_result['model_type']}")
                logger.info(f"  准确率: {train_result['accuracy']:.2%}")
                logger.info(f"  交叉验证: {train_result['cv_mean']:.2%}")
                logger.info(f"  特征数: {train_result['feature_count']}")
                logger.info(f"  回看天数: {train_result['lookback_days']}")
                logger.info(f"  预测天数: {train_result['prediction_days']}")
                logger.info(f"  政策因素: {train_result['include_policy']}")

                # 保存模型
                predictor.save_model(stock_code)
                logger.info(f"✓ 模型已保存")

                # 预测
                logger.info(f"\n{'=' * 60}")
                logger.info(f"预测: {stock_code}")
                logger.info(f"{'=' * 60}")

                prediction = predictor.predict(
                    df,
                    stock_code=stock_code,
                    stock_name=stock_name
                )

                if 'error' not in prediction:
                    logger.info(f"✓ 预测成功")
                    logger.info(f"  预测方向: {prediction['prediction']}")
                    logger.info(f"  置信度: {prediction['confidence']:.2%}")
                    logger.info(f"  交易信号: {prediction['signal']}")
                    logger.info(f"  预测周期: {prediction['prediction_days']}天")

                    model_info = prediction.get('model_info', {})
                    logger.info(f"  模型配置: {model_info}")
                else:
                    logger.error(f"✗ 预测失败: {prediction.get('message', 'Unknown')}")
            else:
                logger.error(f"✗ 训练失败: {train_result.get('message', 'Unknown')}")
        else:
            logger.warning(f"  {stock_code} 数据不足({len(df)}行)，跳过")

    logger.info("\n" + "=" * 60)
    logger.info("测试完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
