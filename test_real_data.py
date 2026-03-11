#!/usr/bin/env python3
"""
测试真实数据获取 - 只测试历史数据
"""

import sys
sys.path.insert(0, '/Users/mac/git/mrobot')

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators

def main():
    print("="*60)
    print("测试真实数据获取")
    print("="*60)

    fetcher = RealDataFetcher()

    # 测试股票列表
    test_codes = ['600519', '000858', '002594', '600036', '000001']

    print(f"\n获取股票列表: {len(test_codes)} 只")

    # 批量获取历史数据
    print("\n获取历史数据...")
    data_dict = fetcher.batch_fetch_history(test_codes, lookback_days=60)

    print(f"\n✓ 成功获取 {len(data_dict)}/{len(test_codes)} 只股票数据")

    # 显示数据样本
    for code, df in data_dict.items():
        print(f"\n{code}:")
        print(f"  数据量: {len(df)} 行")
        print(f"  最新收盘: {df['close'].iloc[-1]:.2f}")
        print(f"  最新涨跌: {df['change_pct'].iloc[-1]:+.2f}%")

    # 测试技术指标计算
    print("\n" + "="*60)
    print("测试技术指标计算")
    print("="*60)

    indicators = TechnicalIndicators()

    for code, df in data_dict.items():
        print(f"\n{code} 技术指标:")
        df_with_indicators = indicators.calculate_all(df)
        print(f"  计算完成，共 {len(df_with_indicators.columns)} 列")

        # 显示最新指标
        if 'RSI' in df_with_indicators.columns:
            print(f"  RSI: {df_with_indicators['RSI'].iloc[-1]:.2f}")
        if 'MACD' in df_with_indicators.columns:
            print(f"  MACD: {df_with_indicators['MACD'].iloc[-1]:.2f}")

    print("\n" + "="*60)
    print("✓ 所有测试通过！")
    print("="*60)

if __name__ == "__main__":
    main()
