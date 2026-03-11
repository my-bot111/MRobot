"""
选股筛选模块 - 增强版：多因子选股+政策分析+舆情分析+概率排序
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from loguru import logger
from src.policy_analyzer import PolicyAnalyzer
from src.sentiment_analyzer import SentimentAnalyzer


class StockScreenerEnhanced:
    """增强版股票筛选器"""

    def __init__(self, config):
        self.config = config
        self.screener_config = config.get('screener', {})
        self.max_stocks = self.screener_config.get('max_stocks', 10)
        self.min_score = self.screener_config.get('min_score', 0.2)
        self.sort_by = self.screener_config.get('sort_by', 'prediction_confidence')
        self.filters = self.screener_config.get('filters', {})
        self.weights = self.screener_config.get('weights', {
            'technical': 0.4,
            'trend': 0.3,
            'volume': 0.2,
            'pattern': 0.1,
            'policy': 0.15,
            'sentiment': 0.15
        })

        # 初始化分析器
        self.policy_analyzer = PolicyAnalyzer()
        self.sentiment_analyzer = SentimentAnalyzer()

    def screen_stocks(self, stocks_data: Dict[str, pd.DataFrame], predictions: Dict = None) -> List[Dict]:
        """
        筛选股票（增强版）

        Args:
            stocks_data: {股票代码: DataFrame} 字典
            predictions: {股票代码: 预测结果} 字典

        Returns:
            List[Dict]: 推荐股票列表，按预测概率排序
        """
        recommendations = []

        for stock_code, df in stocks_data.items():
            try:
                # 价格过滤（推荐股票价格限定在30元以内）
                if 'close' in df.columns and len(df) > 0:
                    current_price = df.iloc[-1]['close']
                    price_max = self.filters.get('price_max', float('inf'))
                    if current_price > price_max:
                        logger.info(f"股票 {stock_code} 价格 {current_price:.2f} 元，超过限制 {price_max:.2f} 元，跳过")
                        continue

                # 计算综合评分（基础部分）
                base_score, base_reasons = self.calculate_score(df)

                # 政策影响分析
                policy_impact = self.policy_analyzer.analyze_stock_policy_impact(
                    stock_code,
                    df.iloc[-1].get('name', f'股票{stock_code}')
                )

                # 舆情分析
                sentiment = self.sentiment_analyzer.analyze_stock_sentiment(
                    stock_code,
                    df.iloc[-1].get('name', f'股票{stock_code}')
                )

                # 综合评分（包含政策和舆情）
                enhanced_score, enhanced_reasons = self.calculate_enhanced_score(
                    base_score,
                    base_reasons,
                    policy_impact,
                    sentiment
                )

                if enhanced_score >= self.min_score:
                    # 获取预测信息
                    prediction = predictions.get(stock_code, {}) if predictions else {}

                    recommendations.append({
                        'stock_code': stock_code,
                        'score': enhanced_score,
                        'base_score': base_score,
                        'reasons': enhanced_reasons,
                        'current_price': df.iloc[-1]['close'] if 'close' in df.columns else 0,
                        'price_change': self.get_price_change(df),
                        'volume_ratio': self.get_volume_ratio(df),
                        'rsi': df.iloc[-1].get('RSI12', 50),
                        'recommendation': self.get_recommendation(enhanced_score),
                        'policy_impact': policy_impact,
                        'sentiment': sentiment,
                        'prediction': prediction
                    })
            except Exception as e:
                logger.warning(f"股票 {stock_code} 评分失败: {e}")
                continue

        # 按预测概率排序
        if self.sort_by == 'prediction_confidence':
            recommendations.sort(key=lambda x: (
                -x.get('prediction', {}).get('confidence', 0),
                -x['score']
            ))
        else:
            recommendations.sort(key=lambda x: x['score'], reverse=True)

        # 限制返回数量（至少10只）
        return recommendations[:max(self.max_stocks, 10)]

    def calculate_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """
        计算基础评分（技术指标+趋势+量能+形态）

        Returns:
            (分数, 原因列表)
        """
        if df is None or len(df) < 30:
            return 0.0, ["数据不足"]

        total_score = 0.0
        reasons = []

        # 1. 技术指标评分（0-30分）
        tech_score, tech_reasons = self.technical_indicators_score(df)
        total_score += tech_score * self.weights['technical']
        reasons.extend(tech_reasons)

        # 2. 趋势评分（0-25分）
        trend_score, trend_reasons = self.trend_score(df)
        total_score += trend_score * self.weights['trend']
        reasons.extend(trend_reasons)

        # 3. 量能评分（0-25分）
        volume_score, volume_reasons = self.volume_score(df)
        total_score += volume_score * self.weights['volume']
        reasons.extend(volume_reasons)

        # 4. 形态评分（0-20分）
        pattern_score, pattern_reasons = self.pattern_score(df)
        total_score += pattern_score * self.weights['pattern']
        reasons.extend(pattern_reasons)

        # 归一化到0-1
        normalized_score = min(total_score, 1.0)

        return normalized_score, reasons

    def calculate_enhanced_score(self, base_score: float, base_reasons: List[str],
                                 policy_impact: Dict, sentiment: Dict) -> Tuple[float, List[str]]:
        """
        计算增强评分（包含政策和舆情）

        Returns:
            (分数, 原因列表)
        """
        enhanced_score = base_score
        enhanced_reasons = base_reasons.copy()

        # 政策影响评分
        if policy_impact.get('has_policy', False):
            policy_score = policy_impact['score'] * self.weights['policy']
            enhanced_score += policy_score

            policy_type = policy_impact['type']
            if policy_type == '利好':
                enhanced_reasons.append(f"政策利好({policy_impact['policies'][0]['reason']})")
            elif policy_type == '中性':
                enhanced_reasons.append("政策影响中性")

        # 舆情评分
        if sentiment.get('has_sentiment', False):
            sentiment_score = abs(sentiment['score']) * self.weights['sentiment']
            enhanced_score += sentiment_score

            sentiment_type = sentiment['type']
            if sentiment_type in ['正面', '偏正面']:
                enhanced_reasons.append(f"舆情{sentiment_type}")
            elif sentiment_type in ['负面', '偏负面']:
                # 负面舆情降低评分
                enhanced_score -= sentiment_score * 2
                enhanced_reasons.append(f"舆情{sentiment_type}")

        # 归一化到0-1
        return min(enhanced_score, 1.0), enhanced_reasons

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

        # 均线多头
        if 'MA5' in df.columns and 'MA20' in df.columns:
            if latest['MA5'] > latest['MA20']:
                score += 8
                reasons.append('短期均线向上')
            if latest['MA20'] > latest['MA60']:
                score += 5
                reasons.append('中期均线向上')

        # 价格位置
        if 'close' in df.columns and 'MA5' in df.columns:
            if latest['close'] > latest['MA5']:
                score += 7
                reasons.append('股价在均线上方')

        return min(score, 25), reasons

    def volume_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """量能评分"""
        score = 0.0
        reasons = []
        latest = df.iloc[-1]

        # 量能放大
        if 'volume' in df.columns and len(df) > 5:
            avg_volume = df['volume'].rolling(5).mean().iloc[-1]
            current_volume = latest['volume']
            volume_ratio = current_volume / avg_volume

            if volume_ratio > 1.5:
                score += 10
                reasons.append(f'放量({volume_ratio:.1f}倍)')
            elif volume_ratio > 1.2:
                score += 6
                reasons.append(f'量能放大({volume_ratio:.1f}倍)')

        # OBV趋势
        if 'OBV' in df.columns and len(df) > 5:
            if latest['OBV'] > df['OBV'].rolling(5).mean().iloc[-1]:
                score += 8
                reasons.append('OBV向上')

        return min(score, 25), reasons

    def pattern_score(self, df: pd.DataFrame) -> Tuple[float, List[str]]:
        """形态评分"""
        score = 0.0
        reasons = []

        # 金叉信号
        if 'MA5' in df.columns and 'MA20' in df.columns and len(df) > 2:
            if df.iloc[-1]['MA5'] > df.iloc[-1]['MA20'] and \
               df.iloc[-2]['MA5'] <= df.iloc[-2]['MA20']:
                score += 10
                reasons.append('均线金叉')

        # MACD金叉
        if 'MACD' in df.columns and 'MACD_SIGNAL' in df.columns and len(df) > 2:
            if df.iloc[-1]['MACD'] > df.iloc[-1]['MACD_SIGNAL'] and \
               df.iloc[-2]['MACD'] <= df.iloc[-2]['MACD_SIGNAL']:
                score += 10
                reasons.append('MACD金叉')

        return min(score, 20), reasons

    def get_price_change(self, df: pd.DataFrame) -> float:
        """获取最新涨跌幅"""
        if 'change_pct' in df.columns:
            return df.iloc[-1]['change_pct'] / 100  # 转换为小数
        return 0.0

    def get_volume_ratio(self, df: pd.DataFrame) -> float:
        """获取量比"""
        if 'volume' in df.columns and len(df) > 5:
            avg_volume = df['volume'].rolling(5).mean().iloc[-1]
            current_volume = df.iloc[-1]['volume']
            return current_volume / avg_volume
        return 1.0

    def get_recommendation(self, score: float) -> str:
        """根据评分获取推荐级别"""
        if score >= 0.7:
            return '强烈推荐 ⭐⭐⭐⭐⭐'
        elif score >= 0.5:
            return '推荐 ⭐⭐⭐⭐'
        elif score >= 0.3:
            return '观望 ⭐⭐⭐'
        elif score >= 0.2:
            return '关注 ⭐⭐'
        else:
            return '观望 ⭐'
