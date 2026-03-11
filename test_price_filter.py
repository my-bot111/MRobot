#!/usr/bin/env python3
"""
测试价格过滤功能
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.screener_enhanced import StockScreenerEnhanced
from loguru import logger


def main():
    """测试价格过滤功能"""
    logger.info("=" * 60)
    logger.info("测试MRobot价格过滤功能")
    logger.info("=" * 60)

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 检查价格限制配置
    price_max = config['screener']['filters'].get('price_max', float('inf'))
    logger.info(f"价格限制: {price_max} 元以内")
    logger.info("")

    # 测试股票池（包含高价位和低价位股票）
    test_stocks = [
        "600519",  # 贵州茅台 - 高价股
        "000858",  # 五粮液 - 高价股
        "600036",  # 招商银行 - 中价股
        "002594",  # 比亚迪 - 中高价股
        "300750",  # 宁德时代 - 中价股
        "000651",  # 格力电器 - 低价股
        "600887",  # 伊利股份 - 中价股
    ]

    logger.info(f"测试股票池: {test_stocks}")

    # 获取真实数据
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()

    logger.info("\n获取真实行情数据...")
    stocks_data = data_fetcher.batch_fetch_history(test_stocks, lookback_days=60)
    logger.info(f"成功获取 {len(stocks_data)} 只股票数据\n")

    # 计算技术指标
    logger.info("计算技术指标...")
    for code, df in stocks_data.items():
        stocks_data[code] = indicators.calculate_all(df)

    # 显示每只股票的当前价格和是否会被过滤
    logger.info("=" * 60)
    logger.info("股票价格检查")
    logger.info("=" * 60)
    for code in test_stocks:
        df = stocks_data.get(code)
        if df is not None and len(df) > 0:
            current_price = df.iloc[-1]['close']
            will_filter = current_price > price_max
            filter_status = "❌ 会被过滤" if will_filter else "✅ 通过筛选"
            logger.info(f"{code}: {current_price:.2f} 元 - {filter_status}")

    logger.info("=" * 60)

    # 使用筛选器进行筛选
    screener = StockScreenerEnhanced(config)

    logger.info("\n运行筛选器...")
    recommendations = screener.screen_stocks(stocks_data)

    logger.info(f"\n筛选结果: {len(recommendations)} 只股票通过筛选")

    if recommendations:
        logger.info("\n推荐股票:")
        for rec in recommendations:
            logger.info(f"  {rec['stock_code']}: {rec['current_price']:.2f} 元, 评分: {rec['score']:.2f}")
    else:
        logger.info("\n没有股票通过筛选")

    logger.info("\n" + "=" * 60)
    logger.info("测试完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
