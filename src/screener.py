"""
选股筛选模块 - 多因子选股与评分
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from loguru import logger


class StockScreener:
    """股票筛选器"""

    def __init__(self, config):
        self.config = config
        self.screener_config = config.get('screener', {})
        self.max_stocks = self.screener_config.get('max_stocks', 10)
        self.min_score = self.screener_config.get('min_score', 0.6)
        self.filters = self.screener_config.get('filters', {})

    def screen_stocks(self, stocks_data: Dict[str, pd.DataFrame]) -> List[Dict]:
        """
        筛选股票

        Args:
            stocks_data: {股票代码: DataFrame} 字典

        Returns:
            List[Dict]: 推荐股票列表，按分数排序
        """
        recommendations = []

        for stock_code, df in stocks_data.items():
            try:
                # 计算综合评分
                score, reasons = self.calculate_score(df)

                if score >= self.min_score:
                    recommendations.append({
                        'stock_code': stock_code,
                        'score': score,
                        'reasons': reasons,
                        'current_price': df.iloc[-1]['close'] if 'close' in df.columns else 0,
                        'price_change': self.get_price_change(df),
                        'volume_ratio': self.get_volume_ratio(df),
                        'rsi': df.iloc[-1].get('RSI12', 50),
                        'recommendation': self.get_recommendation(score)
                    })
            except Exception as e:
                logger.warning(f"股票 {stock_code} 评分失败: {e}")
                continue

        # 按分数排序
        recommendations.sort(key=lambda x: x['score'], reverse=True)

        # 限制返回数量
        return recommendations[:self.max_stocks]

    def calculate_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """
        计算综合评分

        Returns:
            (分数, 原因列表)
        """
        if df is None or len(df) < 30:
            return 0.0, ["数据不足"]

        total_score = 0.0
        reasons = []

        # 获取最新数据
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest

        # 1. 技术指标评分（0-30分）
        tech_score, tech_reasons = self.technical_indicators_score(df)
        total_score += tech_score
        reasons.extend(tech_reasons)

        # 2. 趋势评分（0-25分）
        trend_score, trend_reasons = self.trend_score(df)
        total_score += trend_score
        reasons.extend(trend_reasons)

        # 3. 量能评分（0-25分）
        volume_score, volume_reasons = self.volume_score(df)
        total_score += volume_score
        reasons.extend(volume_reasons)

        # 4. 形态评分（0-20分）
        pattern_score, pattern_reasons = self.pattern_score(df)
        total_score += pattern_score
        reasons.extend(pattern_reasons)

        # 归一化到0-1
        normalized_score = min(total_score / 100.0, 1.0)

        return normalized_score, reasons

    def technical_indicators_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """技术指标评分"""
        score = 0.0
        reasons = []
        latest = df.iloc[-1]

        # RSI评分
        rsi = latest.get('RSI12', 50)
        if 30 <= rsi <= 50:
            score += 8
            reasons.append(f'RSI处于低位({rsi:.1f})')
        elif 20 <= rsi < 30:
            score += 10
            reasons.append(f'RSI严重超卖({rsi:.1f})')

        # MACD评分
        macd_hist = latest.get('MACD_HIST', 0)
        if macd_hist > 0:
            score += 8
            reasons.append('MACD向上')
            if macd_hist > df.iloc[-2].get('MACD_HIST', 0):
                score += 2
                reasons.append('MACD加速向上')

        # KDJ评分
        k = latest.get('K', 50)
        d = latest.get('D', 50)
        if k > d and k < 30:
            score += 6
            reasons.append('KDJ低位金叉')
        elif k < d and k > 70:
            score -= 6
            reasons.append('KDJ高位死叉')

        # CCI评分
        cci = latest.get('CCI', 0)
        if -100 <= cci <= 100:
            score += 4
        elif cci < -100:
            score += 6
            reasons.append(f'CCI超卖({cci:.1f})')

        return min(score, 30), reasons

    def trend_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """趋势评分"""
        score = 0.0
        reasons = []
        latest = df.iloc[-1]

        # 均线排列
        if 'MA5' in df.columns and 'MA20' in df.columns:
            ma5 = latest['MA5']
            ma20 = latest['MA20']
            ma60 = latest.get('MA60', 0)

            if ma5 > ma20:
                score += 8
                reasons.append('短期均线向上')
                if ma60 > 0 and ma20 > ma60:
                    score += 7
                    reasons.append('均线多头排列')

        # 股价位置
        if 'close' in df.columns and 'MA20' in df.columns:
            price = latest['close']
            ma20 = latest['MA20']
            if price > ma20:
                score += 5
                if price < ma20 * 1.05:  # 接近均线
                    score += 5
                    reasons.append('股价贴近均线支撑')

        # 布林带位置
        if 'BOLL_LOWER' in df.columns:
            boll_lower = latest['BOLL_LOWER']
            boll_upper = latest['BOLL_UPPER']
            price = latest['close']
            boll_width = (boll_upper - boll_lower) / boll_lower

            if price < boll_lower:
                score += 8
                reasons.append('跌破布林带下轨（可能超卖）')
            elif boll_width > 0.1:  # 布林带开口
                score += 4
                reasons.append('布林带开口（波动加大）')

        return min(score, 25), reasons

    def volume_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """量能评分"""
        score = 0.0
        reasons = []
        latest = df.iloc[-1]

        # 量比
        vol_ratio = latest.get('VOL_RATIO', 1)
        if vol_ratio > 1.5:
            score += 10
            reasons.append(f'放量({vol_ratio:.1f}倍)')
            if vol_ratio > 2.0:
                score += 5
                reasons.append('大幅放量')

        # 量价配合
        if 'volume' in df.columns and 'close' in df.columns:
            vol_change = (latest['volume'] - df.iloc[-2]['volume']) / df.iloc[-2]['volume']
            price_change = (latest['close'] - df.iloc[-2]['close']) / df.iloc[-2]['close']

            if vol_change > 0.3 and price_change > 0:
                score += 10
                reasons.append('量价齐升')

        return min(score, 25), reasons

    def pattern_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """形态评分"""
        score = 0.0
        reasons = []
        latest = df.iloc[-1]

        # 金叉形态
        if 'PATTERN_GOLDEN_CROSS' in df.columns:
            if latest['PATTERN_GOLDEN_CROSS'] == 1:
                score += 10
                reasons.append('均线金叉')

        # 早晨之星
        if 'PATTERN_MORNING_STAR' in df.columns:
            if latest['PATTERN_MORNING_STAR'] > 0:
                score += 8
                reasons.append('早晨之星形态')

        # 十字星（底部反转）
        if 'PATTERN_DOJI' in df.columns:
            doji = df.iloc[-3:].get('PATTERN_DOJI', 0)
            if doji.sum() > 0:
                # 检查是否在底部
                if latest.get('RSI12', 50) < 40:
                    score += 5
                    reasons.append('底部十字星')

        return min(score, 20), reasons

    def get_price_change(self, df: pd.DataFrame) -> float:
        """获取价格变化"""
        if 'close' in df.columns and len(df) > 1:
            return (df.iloc[-1]['close'] - df.iloc[-2]['close']) / df.iloc[-2]['close']
        return 0.0

    def get_volume_ratio(self, df: pd.DataFrame) -> float:
        """获取量比"""
        if 'VOL_RATIO' in df.columns:
            return df.iloc[-1]['VOL_RATIO']
        return 1.0

    def get_recommendation(self, score: float) -> str:
        """根据分数给出建议"""
        if score >= 0.8:
            return "强烈推荐 ⭐⭐⭐⭐⭐"
        elif score >= 0.7:
            return "推荐 ⭐⭐⭐⭐"
        elif score >= 0.6:
            return "谨慎推荐 ⭐⭐⭐"
        else:
            return "观望"

    def format_recommendations(self, recommendations: List[Dict]) -> str:
        """格式化推荐结果"""
        if not recommendations:
            return "暂无符合条件股票"

        lines = []
        lines.append("=" * 60)
        lines.append("📈 今日推荐股票")
        lines.append("=" * 60)
        lines.append(f"推荐时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        for i, stock in enumerate(recommendations, 1):
            lines.append(f"【{i}. {stock['stock_code']}】{stock['recommendation']}")
            lines.append(f"  评分: {stock['score']:.1%}")
            lines.append(f"  当前价: {stock['current_price']:.2f}")
            lines.append(f"  涨跌幅: {stock['price_change']:+.2%}")
            lines.append(f"  量比: {stock['volume_ratio']:.2f}")
            lines.append(f"  RSI: {stock['rsi']:.1f}")
            lines.append(f"  原因: {'; '.join(stock['reasons'][:3])}")  # 只显示前3个原因
            lines.append("")

        lines.append("=" * 60)
        lines.append("⚠️  风险提示：股票投资有风险，以上仅供参考，不构成投资建议")
        lines.append("=" * 60)

        return "\n".join(lines)

    def save_recommendations(self, recommendations: List[Dict], filepath: str):
        """保存推荐结果到文件"""
        df = pd.DataFrame(recommendations)
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"推荐结果已保存: {filepath}")


if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from data_fetcher import DataFetcher
    from indicators import TechnicalIndicators

    print("="*60)
    print("测试选股筛选器")
    print("="*60)

    # 加载配置
    import json
    with open('../config.json', 'r') as f:
        config = json.load(f)

    screener = StockScreener(config)

    # 获取测试数据
    fetcher = DataFetcher()
    stocks = ['600519', '000858', '600036']  # 茅台、五粮液、招行

    stocks_data = {}
    for code in stocks:
        df = fetcher.get_stock_history(code, lookback_days=100)
        if df is not None:
            df = TechnicalIndicators.calculate_all(df)
            stocks_data[code] = df

    # 筛选
    print("\n筛选中...")
    recommendations = screener.screen_stocks(stocks_data)

    # 显示结果
    print(screener.format_recommendations(recommendations))
