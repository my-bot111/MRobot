"""
技术指标计算模块 - 计算各种技术分析指标
使用纯Python实现（pandas + numpy），不依赖talib
"""

import pandas as pd
import numpy as np
from loguru import logger


class TechnicalIndicators:
    """技术指标计算器 - 纯Python实现"""

    @staticmethod
    def calculate_all(df):
        """
        计算所有技术指标

        Args:
            df: 包含OHLCV数据的DataFrame
                需要的列: open, high, low, close, volume

        Returns:
            DataFrame: 添加技术指标列后的数据
        """
        if df is None or df.empty:
            return df

        result = df.copy()

        # 基础指标
        result = TechnicalIndicators.add_ma(result)
        result = TechnicalIndicators.add_ema(result)
        result = TechnicalIndicators.add_macd(result)
        result = TechnicalIndicators.add_rsi(result)
        result = TechnicalIndicators.add_kdj(result)
        result = TechnicalIndicators.add_boll(result)
        result = TechnicalIndicators.add_atr(result)
        result = TechnicalIndicators.add_cci(result)
        result = TechnicalIndicators.add_wr(result)
        result = TechnicalIndicators.add_obv(result)
        result = TechnicalIndicators.add_volume_indicators(result)

        logger.debug(f"计算完成，指标列数: {len(result.columns)}")
        return result

    @staticmethod
    def add_ma(df, periods=[5, 10, 20, 30, 60]):
        """添加均线 (MA) - 简单移动平均线"""
        for period in periods:
            df[f'MA{period}'] = df['close'].rolling(window=period, min_periods=1).mean()
        return df

    @staticmethod
    def add_ema(df, periods=[12, 26]):
        """添加指数移动平均线 (EMA)"""
        for period in periods:
            df[f'EMA{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        return df

    @staticmethod
    def add_macd(df, fast=12, slow=26, signal=9):
        """添加MACD指标"""
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_SIGNAL'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_HIST'] = df['MACD'] - df['MACD_SIGNAL']
        return df

    @staticmethod
    def add_rsi(df, periods=[6, 12, 24]):
        """添加RSI相对强弱指标"""
        def calculate_rsi(prices, period=14):
            """计算RSI"""
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

            rs = gain / loss
            return 100 - (100 / (1 + rs))

        for period in periods:
            df[f'RSI{period}'] = calculate_rsi(df['close'], period)
        return df

    @staticmethod
    def add_kdj(df, n=9, m1=3, m2=3):
        """添加KDJ随机指标"""
        low_list = df['low'].rolling(window=n, min_periods=1).min()
        high_list = df['high'].rolling(window=n, min_periods=1).max()
        rsv = (df['close'] - low_list) / (high_list - low_list) * 100

        df['K'] = rsv.ewm(com=m1-1, adjust=False).mean()
        df['D'] = df['K'].ewm(com=m2-1, adjust=False).mean()
        df['J'] = 3 * df['K'] - 2 * df['D']
        return df

    @staticmethod
    def add_boll(df, n=20, k=2):
        """添加布林带 (BOLL)"""
        middle = df['close'].rolling(window=n, min_periods=1).mean()
        std = df['close'].rolling(window=n, min_periods=1).std()

        df['BOLL_UPPER'] = middle + k * std
        df['BOLL_MIDDLE'] = middle
        df['BOLL_LOWER'] = middle - k * std
        df['BOLL_WIDTH'] = (2 * k * std) / middle  # 带宽
        return df

    @staticmethod
    def add_atr(df, n=14):
        """添加ATR平均真实波幅"""
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift(1)).abs()
        low_close = (df['low'] - df['close'].shift(1)).abs()

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = true_range.rolling(window=n, min_periods=1).mean()
        return df

    @staticmethod
    def add_cci(df, n=14):
        """添加CCI顺势指标"""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma = typical_price.rolling(window=n, min_periods=1).mean()
        mad = typical_price.rolling(window=n, min_periods=1).apply(lambda x: np.mean(np.abs(x - np.mean(x))))

        df['CCI'] = (typical_price - sma) / (0.015 * mad)
        return df

    @staticmethod
    def add_wr(df, periods=[10, 6]):
        """添加威廉指标 (WR)"""
        for period in periods:
            high_max = df['high'].rolling(window=period, min_periods=1).max()
            low_min = df['low'].rolling(window=period, min_periods=1).min()
            df[f'WR{period}'] = -100 * (high_max - df['close']) / (high_max - low_min)
        return df

    @staticmethod
    def add_obv(df):
        """添加OBV能量潮指标"""
        obv = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        df['OBV'] = obv
        return df

    @staticmethod
    def add_volume_indicators(df):
        """添加成交量相关指标"""
        # 量比 (当前成交量 / 过去5日平均成交量)
        df['VOL_MA5'] = df['volume'].rolling(window=5, min_periods=1).mean()
        df['VOL_MA10'] = df['volume'].rolling(window=10, min_periods=1).mean()
        df['VOL_RATIO'] = df['volume'] / df['VOL_MA5']

        # 成交量变化
        df['VOL_CHANGE'] = df['volume'].pct_change()

        return df

    @staticmethod
    def add_price_patterns(df):
        """添加K线形态识别"""
        # 十字星（简化判断）
        body = abs(df['close'] - df['open'])
        range_ = df['high'] - df['low']
        df['PATTERN_DOJI'] = (body / range_ < 0.1).astype(int)

        # 黄金交叉（短期均线上穿长期均线）
        df['PATTERN_GOLDEN_CROSS'] = 0
        if 'MA5' in df.columns and 'MA20' in df.columns:
            df['PATTERN_GOLDEN_CROSS'] = (
                (df['MA5'] > df['MA20']) &
                (df['MA5'].shift(1) <= df['MA20'].shift(1))
            ).astype(int)

        return df

    @staticmethod
    def get_signal(df, index=-1):
        """
        综合判断买卖信号

        Returns:
            dict: {
                'signal': 'buy'|'sell'|'hold',
                'confidence': 0-1,
                'reasons': [reason_list]
            }
        """
        if len(df) < 30:
            return {'signal': 'hold', 'confidence': 0, 'reasons': ['数据不足']}

        row = df.iloc[index]
        reasons = []
        score = 0

        # MACD信号
        if 'MACD_HIST' in df.columns:
            macd_hist = row['MACD_HIST']
            prev_hist = df.iloc[index-1]['MACD_HIST'] if index > 0 else macd_hist
            if macd_hist > 0 and prev_hist <= 0:
                score += 2
                reasons.append('MACD金叉')
            elif macd_hist < 0 and prev_hist >= 0:
                score -= 2
                reasons.append('MACD死叉')

        # RSI信号
        if 'RSI12' in df.columns:
            rsi = row['RSI12']
            if not np.isnan(rsi):
                if rsi < 30:
                    score += 2
                    reasons.append(f'RSI超卖({rsi:.1f})')
                elif rsi > 70:
                    score -= 2
                    reasons.append(f'RSI超买({rsi:.1f})')

        # KDJ信号
        if 'K' in df.columns and 'D' in df.columns:
            k = row['K']
            d = row['D']
            if not np.isnan(k) and not np.isnan(d):
                prev_k = df.iloc[index-1]['K'] if index > 0 else k
                prev_d = df.iloc[index-1]['D'] if index > 0 else d

                if not np.isnan(prev_k) and not np.isnan(prev_d):
                    if k > d and prev_k <= prev_d and k < 20:
                        score += 2
                        reasons.append('KDJ低位金叉')
                    elif k < d and prev_k >= prev_d and k > 80:
                        score -= 2
                        reasons.append('KDJ高位死叉')

        # 均线信号
        if 'MA5' in df.columns and 'MA20' in df.columns:
            ma5 = row['MA5']
            ma20 = row['MA20']
            if not np.isnan(ma5) and not np.isnan(ma20):
                if ma5 > ma20:
                    score += 1
                    reasons.append('短期均线在长期均线上方')
                else:
                    score -= 1

        # 成交量信号
        if 'VOL_RATIO' in df.columns:
            vol_ratio = row['VOL_RATIO']
            if not np.isnan(vol_ratio):
                if vol_ratio > 1.5:
                    score += 1
                    reasons.append(f'放量({vol_ratio:.1f}倍)')

        # 综合判断
        confidence = min(abs(score) / 8, 1.0)

        if score >= 3:
            signal = 'buy'
        elif score <= -3:
            signal = 'sell'
        else:
            signal = 'hold'

        return {
            'signal': signal,
            'confidence': confidence,
            'reasons': reasons,
            'score': score
        }


if __name__ == "__main__":
    # 测试代码
    import sys
    sys.path.append('..')
    from data_fetcher import DataFetcher

    fetcher = DataFetcher()
    df = fetcher.get_stock_history("600519", lookback_days=100)  # 茅台

    if df is not None:
        print("原始数据列:", df.columns.tolist())
        print(f"\n数据行数: {len(df)}")
        print(df.tail(5))

        print("\n" + "="*50)
        print("计算技术指标...")
        df = TechnicalIndicators.calculate_all(df)
        print(f"指标数据列数: {len(df.columns)}")
        print(df.tail(5))

        print("\n" + "="*50)
        print("买卖信号分析:")
        signal = TechnicalIndicators.get_signal(df)
        print(f"信号: {signal['signal']}")
        print(f"置信度: {signal['confidence']:.2%}")
        print(f"得分: {signal['score']}")
        print(f"原因: {', '.join(signal['reasons'])}")
