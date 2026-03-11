#!/usr/bin/env python3
"""
测试数据获取功能
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_fetcher import DataFetcher
from src.indicators import TechnicalIndicators
import pandas as pd
from loguru import logger

def test_data_fetch():
    """测试数据获取"""
    logger.info("=" * 60)
    logger.info("测试数据获取")
    logger.info("=" * 60)

    fetcher = DataFetcher()

    # 1. 测试股票列表
    logger.info("1. 测试获取股票列表...")
    stock_list = fetcher.get_stock_list()
    if not stock_list.empty:
        logger.info(f"✓ 股票列表获取成功: {len(stock_list)} 只")
        print(stock_list.head())
    else:
        logger.error("✗ 股票列表获取失败")
        return False

    # 2. 测试获取历史数据（不指定日期，使用默认）
    logger.info("\n2. 测试获取历史数据...")
    test_code = "600519"  # 茅台
    try:
        df = fetcher.get_stock_history(test_code, lookback_days=None, start_date=None, end_date=None)
        if df is not None and not df.empty:
            logger.info(f"✓ 历史数据获取成功: {len(df)} 行")
            print(df.tail())
        else:
            logger.warning(f"✗ 历史数据为空，尝试其他接口...")
            # 尝试不使用日期参数
            df = ak.stock_zh_a_hist(symbol='sh600519', period='daily', adjust='qfq')
            logger.info(f"接口返回: {len(df)} 行")
    except Exception as e:
        logger.error(f"✗ 历史数据获取失败: {e}")
        import traceback
        traceback.print_exc()

    # 3. 测试实时数据
    logger.info("\n3. 测试获取实时数据...")
    try:
        import akshare as ak
        # 只获取前10行测试
        df_realtime = ak.stock_zh_a_spot_em()
        if not df_realtime.empty:
            logger.info(f"✓ 实时数据获取成功: {len(df_realtime)} 行")
            # 查找测试股票
            stock = df_realtime[df_realtime['代码'] == '600519']
            if not stock.empty:
                print(f"找到600519: {stock.iloc[0]['最新价']}")
        else:
            logger.warning("✗ 实时数据为空")
    except Exception as e:
        logger.error(f"✗ 实时数据获取失败: {e}")

    return True

def test_indicators():
    """测试技术指标"""
    logger.info("\n" + "=" * 60)
    logger.info("测试技术指标计算")
    logger.info("=" * 60)

    # 创建模拟数据
    import numpy as np
    dates = pd.date_range('2025-01-01', periods=100)
    np.random.seed(42)

    data = {
        '日期': dates,
        '开盘': 100 + np.random.randn(100).cumsum(),
        '收盘': 100 + np.random.randn(100).cumsum() + 5,
        '最高': 100 + np.random.randn(100).cumsum() + 10,
        '最低': 100 + np.random.randn(100).cumsum(),
        '成交量': np.random.randint(1000000, 10000000, 100)
    }
    df = pd.DataFrame(data)

    indicators = TechnicalIndicators()
    df_with_indicators = indicators.calculate_all(df)

    logger.info(f"✓ 技术指标计算完成")
    logger.info(f"  原始列: {len(df.columns)}")
    logger.info(f"  添加列: {len(df_with_indicators.columns)}")
    logger.info(f"  新增指标: {set(df_with_indicators.columns) - set(df.columns)}")

    print(df_with_indicators.tail())

    return True

if __name__ == "__main__":
    import akshare

    print(f"AkShare版本: {akshare.__version__}")
    print("")

    try:
        # 先测试指标（不依赖外部数据）
        test_indicators()

        # 测试数据获取（可能受网络影响）
        test_data_fetch()

        logger.info("\n" + "=" * 60)
        logger.info("测试完成")
        logger.info("=" * 60)

    except KeyboardInterrupt:
        logger.info("测试被中断")
    except Exception as e:
        logger.error(f"测试异常: {e}", exc_info=True)
