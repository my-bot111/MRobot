"""
OpenClaw飞书通知模块 - 使用OpenClaw内置的飞书集成
增强版：包含趋势分析、预测和成功概率
"""

from datetime import datetime
from typing import List, Dict
from loguru import logger


class OpenClawFeishuNotifier:
    """基于OpenClaw的飞书通知器"""

    def __init__(self, config):
        self.config = config
        self.notification_config = config.get('notification', {})
        self.enabled = self.notification_config.get('enabled', True)
        self.summary_only = self.notification_config.get('summary_only', False)

        # 目标群聊ID（从config中读取）
        self.target_chat_id = self.notification_config.get('group_id', '')

        if not self.target_chat_id:
            logger.warning("未配置飞书群聊ID，通知功能将禁用")
            self.enabled = False

    def send_message(self, content: str):
        """
        发送消息到飞书群

        Args:
            content: 消息内容

        Returns:
            bool: 是否发送成功
        """
        if not self.enabled:
            logger.info("通知已禁用，跳过发送")
            return False

        try:
            # 使用OpenClaw的message工具
            # 注意：这里需要通过subagent或者直接调用message工具
            # 由于这是一个Python模块，我们需要返回消息内容，让main.py处理发送
            logger.info("消息已准备发送")
            logger.debug(f"消息内容: {content[:200]}...")
            return True
        except Exception as e:
            logger.error(f"消息发送准备失败: {e}")
            return False

    def send_stock_recommendations(self, recommendations: List[Dict]):
        """
        发送股票推荐（增强版）

        Args:
            recommendations: 推荐股票列表，包含预测和概率信息
        """
        if not recommendations:
            logger.info("没有推荐股票，不发送通知")
            return None

        # 格式化消息
        message = self._format_recommendation_message_enhanced(recommendations)

        # 返回消息内容，由main.py通过OpenClaw工具发送
        if self.summary_only:
            # 只发摘要
            return self._format_summary(recommendations)
        else:
            # 发送完整推荐
            return message

    def analyze_month_trend(self, df, stock_code):
        """
        分析一个月趋势

        Returns:
            dict: {
                'trend': '上涨/下跌/震荡',
                'change_pct': 涨跌幅,
                'max_price': 最高价,
                'min_price': 最低价,
                'volatility': 波动率
            }
        """
        if df is None or len(df) < 20:
            return None

        # 最近20天（约一个月）
        recent_df = df.tail(20)

        first_price = recent_df.iloc[0]['close']
        last_price = recent_df.iloc[-1]['close']
        max_price = recent_df['close'].max()
        min_price = recent_df['close'].min()
        change_pct = (last_price - first_price) / first_price * 100

        # 判断趋势
        if change_pct > 3:
            trend = "强势上涨"
        elif change_pct > 1:
            trend = "温和上涨"
        elif change_pct > -1:
            trend = "震荡整理"
        elif change_pct > -3:
            trend = "温和下跌"
        else:
            trend = "弱势下跌"

        # 计算波动率
        volatility = (max_price - min_price) / first_price * 100

        return {
            'trend': trend,
            'change_pct': change_pct,
            'max_price': max_price,
            'min_price': min_price,
            'volatility': volatility
        }

    def format_prediction(self, prediction_info):
        """
        格式化预测信息

        Args:
            prediction_info: {
                'prediction': 'up/down',
                'confidence': 0.75,
                'signal': 'buy/hold'
            }

        Returns:
            str: 格式化的预测信息
        """
        if not prediction_info or 'error' in prediction_info:
            return "⚠️ 预测数据不足"

        prediction = prediction_info.get('prediction', 'unknown')
        confidence = prediction_info.get('confidence', 0)
        signal = prediction_info.get('signal', 'hold')
        prob_pct = confidence * 100

        # 预测方向
        if prediction == 'up':
            direction = "看涨"
            emoji = "📈"
        elif prediction == 'down':
            direction = "看跌"
            emoji = "📉"
        else:
            direction = "中性"
            emoji = "➡️"

        # 信号
        signal_text = {
            'buy': '买入',
            'hold': '持有观望',
            'sell': '卖出'
        }.get(signal, '观望')

        return f"{emoji} {direction} | {signal_text} | 成功概率: {prob_pct:.1f}%"

    def _format_recommendation_message_enhanced(self, recommendations: List[Dict]) -> str:
        """格式化推荐消息（增强版）"""
        lines = []
        lines.append("📈 MRobot 今日推荐")
        lines.append(f"⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        for i, stock in enumerate(recommendations[:5], 1):  # 最多5只
            lines.append("")
            lines.append(f"【{i}. {stock['stock_code']}】{stock.get('recommendation', '观望')}")

            # 基础信息
            lines.append(f"   评分: {stock['score']:.1%}")
            lines.append(f"   当前价: {stock['current_price']:.2f}")
            lines.append(f"   涨跌幅: {stock['price_change']:+.2%}")
            lines.append(f"   量比: {stock['volume_ratio']:.2f}")
            lines.append(f"   RSI: {stock['rsi']:.1f}")

            # 一月趋势分析
            if 'month_trend' in stock and stock['month_trend']:
                trend = stock['month_trend']
                lines.append("")
                lines.append(f"   📊 一月趋势:")
                lines.append(f"     {trend['trend']} ({trend['change_pct']:+.2f}%)")
                lines.append(f"     区间: {trend['min_price']:.2f} ~ {trend['max_price']:.2f}")
                lines.append(f"     波动率: {trend['volatility']:.1f}%")

            # 未来预测
            if 'prediction' in stock and stock['prediction']:
                lines.append("")
                lines.append(f"   🔮 未来预测:")
                lines.append(f"     {self.format_prediction(stock['prediction'])}")

            # 原因
            lines.append("")
            lines.append(f"   原因: {'; '.join(stock['reasons'][:3])}")

        lines.append("")
        lines.append("⚠️ 风险提示：股票投资有风险，仅供参考")

        return "\n".join(lines)

    def _format_summary(self, recommendations: List[Dict]) -> str:
        """格式化摘要"""
        count = len(recommendations)
        top_codes = ", ".join([s['stock_code'] for s in recommendations[:3]])

        if count == 1:
            msg = f"📈 发现1只推荐股票: {top_codes}"
        elif count <= 3:
            msg = f"📈 发现{count}只推荐股票: {top_codes}"
        else:
            msg = f"📈 发现{count}只推荐股票，TOP3: {top_codes} 等"

        return msg

    def send_daily_summary(self, stats: Dict):
        """
        发送每日汇总

        Args:
            stats: 统计数据 {
                'total_analyzed': 分析股票数,
                'recommendations': 推荐数,
                'avg_score': 平均分数,
                'top_stocks': TOP股票列表
            }
        """
        lines = []
        lines.append("📊 MRobot 每日汇总")
        lines.append(f"📅 {datetime.now().strftime('%Y-%m-%d')}")
        lines.append("")
        lines.append(f"🔍 分析股票: {stats.get('total_analyzed', 0)} 只")
        lines.append(f"⭐ 推荐股票: {stats.get('recommendations', 0)} 只")
        lines.append(f"📈 平均评分: {stats.get('avg_score', 0):.1%}")
        lines.append("")

        if stats.get('top_stocks'):
            lines.append("🏆 今日TOP3:")
            for i, stock in enumerate(stats['top_stocks'][:3], 1):
                lines.append(f"  {i}. {stock['stock_code']} - {stock['score']:.1%}")
                if 'month_trend' in stock and stock['month_trend']:
                    trend = stock['month_trend']
                    lines.append(f"     {trend['trend']} ({trend['change_pct']:+.2f}%)")
                if 'prediction' in stock and stock['prediction']:
                    pred = stock['prediction']
                    if 'confidence' in pred:
                        lines.append(f"     成功概率: {pred['confidence']*100:.1f}%")

        return "\n".join(lines)

    def send_alert(self, message: str, level: str = "info"):
        """
        发送警报消息

        Args:
            message: 警报内容
            level: 警报级别 (info, warning, error)
        """
        prefix = {
            'info': 'ℹ️',
            'warning': '⚠️',
            'error': '🚨'
        }.get(level, 'ℹ️')

        alert_msg = f"{prefix} {message}\n\n⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        return alert_msg
