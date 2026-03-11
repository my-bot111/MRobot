"""
飞书群通知模块 - 发送推荐结果到飞书群
"""

import requests
import json
from datetime import datetime
from typing import List, Dict
from loguru import logger


class FeishuNotifier:
    """飞书群通知器"""

    def __init__(self, config):
        self.config = config
        self.notification_config = config.get('notification', {})
        self.enabled = self.notification_config.get('enabled', True)
        self.group_id = self.notification_config.get('group_id', '')
        self.summary_only = self.notification_config.get('summary_only', False)

        # 飞书API配置（需要配置webhook URL或应用凭证）
        self.webhook_url = self.notification_config.get('webhook_url', '')
        self.app_id = self.notification_config.get('app_id', '')
        self.app_secret = self.notification_config.get('app_secret', '')

        self.access_token = None

    def get_access_token(self):
        """获取飞书访问令牌"""
        if not self.app_id or not self.app_secret:
            logger.warning("未配置飞书应用凭证")
            return None

        try:
            url = "https://open.feishu.cn/open-apis/auth/v3/app_access_token/internal"
            payload = {
                "app_id": self.app_id,
                "app_secret": self.app_secret
            }

            response = requests.post(url, json=payload, timeout=10)
            result = response.json()

            if result.get('code') == 0:
                self.access_token = result['app_access_token']
                return self.access_token
            else:
                logger.error(f"获取access_token失败: {result}")
                return None
        except Exception as e:
            logger.error(f"获取access_token异常: {e}")
            return None

    def send_message(self, content: str, msg_type: str = "text"):
        """
        发送消息到飞书群

        Args:
            content: 消息内容
            msg_type: 消息类型 (text, post, interactive)

        Returns:
            bool: 是否发送成功
        """
        if not self.enabled:
            logger.info("通知已禁用，跳过发送")
            return False

        # 优先使用webhook（简单模式）
        if self.webhook_url:
            return self._send_by_webhook(content, msg_type)

        # 使用API模式
        if not self.access_token:
            if not self.get_access_token():
                return False

        return self._send_by_api(content, msg_type)

    def _send_by_webhook(self, content: str, msg_type: str) -> bool:
        """通过webhook发送消息"""
        try:
            if msg_type == "text":
                data = {
                    "msg_type": "text",
                    "content": {"text": content}
                }
            elif msg_type == "post":
                data = {
                    "msg_type": "post",
                    "content": {
                        "post": {
                            "zh_cn": {
                                "title": "📈 MRobot 股票推荐",
                                "content": [
                                    [{"tag": "text", "text": content}]
                                ]
                            }
                        }
                    }
                }
            else:
                data = {"msg_type": "text", "content": {"text": content}}

            response = requests.post(
                self.webhook_url,
                json=data,
                headers={"Content-Type": "application/json"},
                timeout=10
            )

            result = response.json()
            if result.get('StatusCode', 0) == 0:
                logger.info("消息发送成功（webhook）")
                return True
            else:
                logger.error(f"消息发送失败: {result}")
                return False

        except Exception as e:
            logger.error(f"webhook发送异常: {e}")
            return False

    def _send_by_api(self, content: str, msg_type: str) -> bool:
        """通过API发送消息"""
        try:
            url = "https://open.feishu.cn/open-apis/message/v4/send"

            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json"
            }

            data = {
                "msg_type": msg_type,
                "receive_id": self.group_id,
                "receive_id_type": "chat_id",
                "content": {"text": content} if msg_type == "text" else {}
            }

            if msg_type == "post":
                data["content"] = {
                    "post": {
                        "zh_cn": {
                            "title": "📈 MRobot 股票推荐",
                            "content": [
                                [{"tag": "text", "text": content}]
                            ]
                        }
                    }
                }

            response = requests.post(url, json=data, headers=headers, timeout=10)
            result = response.json()

            if result.get('code') == 0:
                logger.info("消息发送成功（API）")
                return True
            else:
                logger.error(f"消息发送失败: {result}")
                return False

        except Exception as e:
            logger.error(f"API发送异常: {e}")
            return False

    def send_stock_recommendations(self, recommendations: List[Dict]):
        """
        发送股票推荐

        Args:
            recommendations: 推荐股票列表
        """
        if not recommendations:
            logger.info("没有推荐股票，不发送通知")
            return

        # 格式化消息
        message = self._format_recommendation_message(recommendations)

        # 发送
        if self.summary_only:
            # 只发摘要
            summary = self._format_summary(recommendations)
            self.send_message(summary, msg_type="text")
        else:
            # 发送完整推荐
            self.send_message(message, msg_type="post")

    def _format_recommendation_message(self, recommendations: List[Dict]) -> str:
        """格式化推荐消息"""
        lines = []
        lines.append("📈 MRobot 今日推荐")
        lines.append(f"⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        for i, stock in enumerate(recommendations[:5], 1):  # 最多5只
            lines.append("")
            lines.append(f"【{i}. {stock['stock_code']}】{stock['recommendation']}")
            lines.append(f"   评分: {stock['score']:.1%}")
            lines.append(f"   当前价: {stock['current_price']:.2f}")
            lines.append(f"   涨跌幅: {stock['price_change']:+.2%}")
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

        self.send_message(alert_msg, msg_type="text")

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

        self.send_message("\n".join(lines), msg_type="post")


class ConsoleNotifier:
    """控制台通知器（用于测试）"""

    @staticmethod
    def print_recommendations(recommendations: List[Dict]):
        """打印推荐到控制台"""
        if not recommendations:
            print("\n" + "="*60)
            print("暂无推荐股票")
            print("="*60)
            return

        lines = []
        lines.append("\n" + "="*60)
        lines.append("📈 今日推荐股票")
        lines.append("="*60)

        for i, stock in enumerate(recommendations, 1):
            lines.append(f"\n【{i}. {stock['stock_code']}】{stock['recommendation']}")
            lines.append(f"  评分: {stock['score']:.1%}")
            lines.append(f"  当前价: {stock['current_price']:.2f}")
            lines.append(f"  涨跌幅: {stock['price_change']:+.2%}")
            lines.append(f"  量比: {stock['volume_ratio']:.2f}")
            lines.append(f"  RSI: {stock['rsi']:.1f}")
            lines.append(f"  原因: {'; '.join(stock['reasons'][:3])}")

        lines.append("\n" + "="*60)
        lines.append("⚠️ 风险提示：股票投资有风险，以上仅供参考")
        lines.append("="*60 + "\n")

        print("\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.path.append('..')

    # 加载配置
    with open('../config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)

    notifier = FeishuNotifier(config)

    # 测试发送
    test_stocks = [
        {
            'stock_code': '600519',
            'score': 0.85,
            'recommendation': '强烈推荐 ⭐⭐⭐⭐⭐',
            'current_price': 1800.0,
            'price_change': 0.023,
            'volume_ratio': 1.8,
            'rsi': 35.0,
            'reasons': ['RSI处于低位(35.0)', 'MACD向上', '放量(1.8倍)']
        },
        {
            'stock_code': '000858',
            'score': 0.75,
            'recommendation': '推荐 ⭐⭐⭐⭐',
            'current_price': 120.5,
            'price_change': 0.015,
            'volume_ratio': 1.5,
            'rsi': 40.0,
            'reasons': ['短期均线向上', '量价齐升']
        }
    ]

    print("测试通知...")
    notifier.send_stock_recommendations(test_stocks)

    # 同时打印到控制台
    ConsoleNotifier.print_recommendations(test_stocks)
