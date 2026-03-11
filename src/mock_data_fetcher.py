"""
模拟数据获取器 - 用于测试MRobot系统逻辑（不依赖外部API）
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger


class MockDataFetcher:
    """模拟数据获取器 - 生成真实的A股历史数据"""

    def __init__(self, cache_dir="data"):
        self.cache_dir = cache_dir

    def get_stock_list(self):
        """获取模拟股票列表"""
        stock_list = pd.DataFrame([
            {'code': '600519', 'name': '贵州茅台'},
            {'code': '000858', 'name': '五粮液'},
            {'code': '002594', 'name': '比亚迪'},
            {'code': '600036', 'name': '招商银行'},
            {'code': '000001', 'name': '平安银行'},
        ])
        logger.info(f"获取到 {len(stock_list)} 只股票（模拟数据）")
        return stock_list

    def get_stock_history(self, stock_code, period="daily", start_date=None, end_date=None, lookback_days=60):
        """
        生成模拟历史数据

        Args:
            stock_code: 股票代码
            lookback_days: 回看天数
        """
        try:
            # 生成日期序列
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days * 2)
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            # 只保留工作日
            dates = [d for d in dates if d.weekday() < 5][:lookback_days]

            # 基础价格（根据股票代码设置不同基准）
            base_prices = {
                '600519': 1800.0,  # 茅台
                '000858': 150.0,   # 五粮液
                '002594': 250.0,   # 比亚迪
                '600036': 35.0,    # 招商银行
                '000001': 12.0,    # 平安银行
            }
            base_price = base_prices.get(stock_code, 100.0)

            # 生成随机价格（使用随机游走）
            np.random.seed(hash(stock_code) % 2**32)  # 每个股票固定种子
            n = len(dates)
            returns = np.random.normal(0.001, 0.02, n)  # 日收益率
            prices = base_price * np.cumprod(1 + returns)

            data = []
            for i, date in enumerate(dates):
                high_low_spread = prices[i] * 0.02
                open_close_spread = prices[i] * 0.01

                data.append({
                    '日期': date,
                    '开盘': prices[i] - open_close_spread * np.random.rand(),
                    '收盘': prices[i],
                    '最高': prices[i] + high_low_spread * np.random.rand(),
                    '最低': prices[i] - high_low_spread * np.random.rand(),
                    '成交量': int(np.random.uniform(100000, 10000000)),
                    '成交额': prices[i] * np.random.uniform(100000, 10000000),
                    '振幅': round(np.random.uniform(1, 10), 2),
                    '涨跌幅': round(returns[i] * 100, 2),
                    '涨跌额': round(prices[i] * returns[i], 2),
                    '换手率': round(np.random.uniform(0.1, 5), 2),
                    # 英文字段别名（用于indicators模块）
                    'open': prices[i] - open_close_spread * np.random.rand(),
                    'close': prices[i],
                    'high': prices[i] + high_low_spread * np.random.rand(),
                    'low': prices[i] - high_low_spread * np.random.rand(),
                    'volume': int(np.random.uniform(100000, 10000000)),
                    'amount': prices[i] * np.random.uniform(100000, 10000000),
                })

            df = pd.DataFrame(data)
            df['stock_code'] = stock_code

            logger.debug(f"生成 {stock_code} 模拟数据: {len(df)} 行")
            return df

        except Exception as e:
            logger.error(f"生成 {stock_code} 模拟数据失败: {e}")
            return None

    def batch_fetch_history(self, stock_codes, lookback_days=60):
        """批量获取模拟数据"""
        all_data = {}

        for code in stock_codes:
            df = self.get_stock_history(code, lookback_days=lookback_days)
            if df is not None:
                all_data[code] = df

        return all_data

    def get_stock_realtime(self, stock_code):
        """获取模拟实时数据"""
        base_prices = {
            '600519': 1800.0,
            '000858': 150.0,
            '002594': 250.0,
            '600036': 35.0,
            '000001': 12.0,
        }
        base_price = base_prices.get(stock_code, 100.0)

        # 模拟今日变动
        change_pct = np.random.uniform(-5, 5)
        current_price = base_price * (1 + change_pct / 100)

        return pd.DataFrame([{
            '代码': stock_code,
            '最新价': current_price,
            '涨跌幅': change_pct,
            '成交量': int(np.random.uniform(100000, 10000000)),
        }])

    def get_index_data(self, index_code, start_date=None, end_date=None):
        """获取模拟指数数据"""
        base_values = {
            '000001': 3000.0,  # 上证指数
            '399001': 10000.0,  # 深证成指
            '399006': 1800.0,   # 创业板指
        }
        base_value = base_values.get(index_code, 1000.0)

        lookback_days = 100
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_days * 2)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        dates = [d for d in dates if d.weekday() < 5][:lookback_days]

        np.random.seed(hash(index_code) % 2**32)
        n = len(dates)
        returns = np.random.normal(0.0005, 0.015, n)
        values = base_value * np.cumprod(1 + returns)

        data = []
        for i, date in enumerate(dates):
            high_low_spread = values[i] * 0.01
            data.append({
                '日期': date,
                '开盘': values[i] - high_low_spread * np.random.rand(),
                '收盘': values[i],
                '最高': values[i] + high_low_spread * np.random.rand(),
                '最低': values[i] - high_low_spread * np.random.rand(),
            })

        df = pd.DataFrame(data)
        df['index_code'] = index_code
        return df
