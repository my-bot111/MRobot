"""
数据获取模块 - 负责从akshare获取A股数据
"""

import akshare as ak
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from loguru import logger


class DataFetcher:
    """A股数据获取器"""

    def __init__(self, cache_dir="data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def get_stock_list(self):
        """获取A股股票列表"""
        try:
            logger.info("正在获取A股股票列表...")
            # 获取沪深A股列表
            stock_list = ak.stock_info_a_code_name()
            logger.info(f"获取到 {len(stock_list)} 只股票")
            return stock_list
        except Exception as e:
            logger.error(f"获取股票列表失败: {e}")
            return pd.DataFrame()

    def get_stock_history(self, stock_code, period="daily", start_date=None, end_date=None, lookback_days=60):
        """
        获取个股历史行情

        Args:
            stock_code: 股票代码
            period: 周期 (daily, weekly, monthly)
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            lookback_days: 回看天数（用于自动计算start_date）
        """
        try:
            # 计算日期
            if lookback_days:
                start_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y%m%d")
            else:
                if start_date is None:
                    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

            if end_date is None:
                end_date = datetime.now().strftime("%Y%m%d")

            # akshare需要调整股票代码格式
            symbol = self._format_akshare_code(stock_code)

            logger.debug(f"获取 {stock_code} 历史数据: {start_date} - {end_date}")

            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"  # 前复权
            )

            if df is not None and not df.empty:
                df['stock_code'] = stock_code
                return df
            return None
        except Exception as e:
            logger.error(f"获取 {stock_code} 数据失败: {e}")
            return None

    def get_stock_realtime(self, stock_code):
        """获取实时行情"""
        try:
            symbol = self._format_akshare_code(stock_code)
            df = ak.stock_zh_a_spot_em()
            stock_data = df[df['代码'] == symbol]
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
                "000001": "sh000001",  # 上证指数
                "399001": "sz399001",  # 深证成指
                "399006": "sz399006",  # 创业板指
            }

            symbol = index_map.get(index_code, index_code)

            df = ak.stock_zh_index_daily(symbol=symbol)

            if df is not None and not df.empty:
                df['index_code'] = index_code
                return df
            return None
        except Exception as e:
            logger.error(f"获取指数 {index_code} 数据失败: {e}")
            return None

    def _format_akshare_code(self, code):
        """格式化股票代码为akshare格式"""
        if code.startswith("6"):
            return f"sh{code}"
        else:
            return f"sz{code}"

    def batch_fetch_history(self, stock_codes, lookback_days=60):
        """批量获取历史数据"""
        all_data = {}
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=lookback_days * 2)).strftime("%Y%m%d")

        for code in stock_codes:
            df = self.get_stock_history(code, start_date=start_date, end_date=end_date)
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
            symbol = self._format_akshare_code(stock_code)

            # 获取基本信息
            basic_info = ak.stock_individual_info_em(symbol=symbol)

            # 获取财务指标
            fin_indicator = ak.stock_financial_analysis_indicator(symbol=symbol)

            return {
                "basic": basic_info,
                "financial": fin_indicator
            }
        except Exception as e:
            logger.error(f"获取 {stock_code} 财务数据失败: {e}")
            return None


if __name__ == "__main__":
    fetcher = DataFetcher()

    # 测试获取股票列表
    stocks = fetcher.get_stock_list()
    print(f"股票列表: {len(stocks)}")
    print(stocks.head())

    # 测试获取单只股票数据
    if not stocks.empty:
        code = stocks.iloc[0]['code']
        df = fetcher.get_stock_history(code, lookback_days=100)
        if df is not None:
            print(f"\n{code} 历史数据:")
            print(df.tail())
