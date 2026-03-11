"""
真实数据获取模块 - 修复版本
使用正确的akshare接口
"""

import akshare as ak
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from loguru import logger


class RealDataFetcher:
    """A股数据获取器 - 修复版本"""

    def __init__(self, cache_dir="data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def get_stock_list(self):
        """获取A股股票列表"""
        try:
            logger.info("正在获取A股股票列表...")
            # 使用stock_zh_a_spot_em获取实时列表
            stock_list = ak.stock_zh_a_spot_em()
            logger.info(f"获取到 {len(stock_list)} 只股票")
            return stock_list
        except Exception as e:
            logger.error(f"获取股票列表失败: {e}")
            return pd.DataFrame()

    def get_stock_history(self, stock_code, period="daily", start_date=None, end_date=None, lookback_days=60, long_term=False):
        """
        获取个股历史数据

        Args:
            stock_code: 股票代码 (6位数字，如 600519)
            period: 周期 (daily, weekly, monthly)
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            lookback_days: 回看天数（用于自动计算start_date）
            long_term: 是否获取长期数据（20年）
        """
        try:
            # 长期数据模式
            if long_term:
                start_date = "20060101"  # 2006年至今
                logger.info(f"长期数据模式: 获取 {stock_code} 从2006年至今")
            else:
                # 计算日期
                if lookback_days:
                    start_date = (datetime.now() - timedelta(days=lookback_days * 2)).strftime("%Y%m%d")
                else:
                    if start_date is None:
                        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

            if end_date is None:
                end_date = datetime.now().strftime("%Y%m%d")

            logger.debug(f"获取 {stock_code} 历史数据: {start_date} - {end_date}")

            # 使用stock_zh_a_hist接口
            df = ak.stock_zh_a_hist(
                symbol=stock_code,
                period=period,
                start_date=start_date,
                end_date=end_date,
                adjust=""  # ""=不复权, "qfq"=前复权, "hfq"=后复权
            )

            if df is not None and not df.empty:
                # 重命名列为英文（用于indicators模块）
                column_mapping = {
                    '日期': 'date',
                    '股票代码': 'stock_code',
                    '开盘': 'open',
                    '收盘': 'close',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'volume',
                    '成交额': 'amount',
                    '振幅': 'amplitude',
                    '涨跌幅': 'change_pct',
                    '涨跌额': 'change_amount',
                    '换手率': 'turnover'
                }
                df = df.rename(columns=column_mapping)

                # 保留中英文列名
                for cn, en in column_mapping.items():
                    if cn in df.columns:
                        df[cn] = df[en]

                logger.debug(f"成功获取 {stock_code} 数据: {len(df)} 行")
                return df
            else:
                logger.warning(f"{stock_code} 数据为空")
                return None
        except Exception as e:
            logger.error(f"获取 {stock_code} 数据失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_stock_realtime(self, stock_code):
        """获取实时行情"""
        try:
            df = ak.stock_zh_a_spot_em()
            stock_data = df[df['代码'] == stock_code]
            return stock_data
        except Exception as e:
            logger.error(f"获取 {stock_code} 实时数据失败: {e}")
            return None

    def get_index_data(self, index_code, start_date=None, end_date=None):
        """获取指数数据"""
        try:
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
            if end_date is None:
                end_date = datetime.now().strftime("%Y%m%d")

            # 指数代码映射
            index_map = {
                "000001": "000001",  # 上证指数
                "399001": "399001",  # 深证成指
                "399006": "399006",  # 创业板指
            }

            symbol = index_map.get(index_code, index_code)

            df = ak.index_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date
            )

            if df is not None and not df.empty:
                # 重命名列
                column_mapping = {
                    '日期': 'date',
                    '开盘': 'open',
                    '收盘': 'close',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'volume',
                    '成交额': 'amount',
                    '振幅': 'amplitude',
                    '涨跌幅': 'change_pct',
                    '涨跌额': 'change_amount',
                    '换手率': 'turnover'
                }
                df = df.rename(columns=column_mapping)

                df['index_code'] = index_code
                return df
            return None
        except Exception as e:
            logger.error(f"获取指数 {index_code} 数据失败: {e}")
            return None

    def batch_fetch_history(self, stock_codes, lookback_days=60):
        """批量获取历史数据"""
        all_data = {}

        for code in stock_codes:
            logger.info(f"获取股票 {code}...")
            df = self.get_stock_history(code, lookback_days=lookback_days)
            if df is not None:
                all_data[code] = df
            else:
                logger.warning(f"股票 {code} 数据获取失败")

        return all_data

    def save_to_cache(self, stock_code, data, data_type="history"):
        """保存数据到缓存"""
        try:
            filename = self.cache_dir / f"{stock_code}_{data_type}.parquet"
            if isinstance(data, pd.DataFrame):
                data.to_parquet(filename, index=False)
                logger.debug(f"缓存数据已保存: {filename}")
        except Exception as e:
            logger.error(f"保存缓存失败: {e}")

    def load_from_cache(self, stock_code, data_type="history"):
        """从缓存加载数据"""
        try:
            filename = self.cache_dir / f"{stock_code}_{data_type}.parquet"
            if filename.exists():
                data = pd.read_parquet(filename)
                logger.debug(f"从缓存加载数据: {filename}")
                return data
        except Exception as e:
            logger.error(f"加载缓存失败: {e}")
        return None

    def get_financial_data(self, stock_code):
        """获取财务数据"""
        try:
            # 获取基本信息
            basic_info = ak.stock_individual_info_em(symbol=stock_code)

            # 获取财务指标
            fin_indicator = ak.stock_financial_analysis_indicator(symbol=stock_code)

            return {
                "basic": basic_info,
                "financial": fin_indicator
            }
        except Exception as e:
            logger.error(f"获取 {stock_code} 财务数据失败: {e}")
            return None


if __name__ == "__main__":
    fetcher = RealDataFetcher()

    print("="*60)
    print("测试真实数据获取")
    print("="*60)

    # 测试获取股票历史数据
    print("\n1. 测试获取股票历史数据...")
    df = fetcher.get_stock_history('600519', lookback_days=30)
    if df is not None:
        print(f"✓ 成功获取 600519 数据: {len(df)} 行")
        print(df.tail(3))
    else:
        print("✗ 获取失败")

    # 测试获取股票列表
    print("\n2. 测试获取股票列表...")
    stocks = fetcher.get_stock_list()
    if not stocks.empty:
        print(f"✓ 成功获取股票列表: {len(stocks)} 只")
        print(stocks.head(3))

    # 测试批量获取
    print("\n3. 测试批量获取...")
    test_codes = ['600519', '000858', '002594']
    data_dict = fetcher.batch_fetch_history(test_codes, lookback_days=30)
    print(f"✓ 成功获取 {len(data_dict)}/{len(test_codes)} 只股票数据")
