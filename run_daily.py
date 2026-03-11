#!/usr/bin/env python3
"""
MRobot 每日选股运行脚本 - 返回消息供OpenClaw发送
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from src.data_fetcher import DataFetcher
from src.indicators import TechnicalIndicators
from src.predictor import StockPredictor
from src.screener import StockScreener
from src.openclaw_notifier import OpenClawFeishuNotifier


def run_daily_screening(config_path="config.json"):
    """
    运行每日选股流程

    Returns:
        dict: {
            'recommendations': 推荐股票列表,
            'messages': 要发送的消息列表,
            'summary': 每日汇总
        }
    """
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 初始化模块
    data_fetcher = DataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()
    predictor = StockPredictor(
        model_dir="models",
        model_type=config['predictor']['model_type']
    )
    screener = StockScreener(config)
    notifier = OpenClawFeishuNotifier(config)

    # 配置日志
    log_file = Path("logs") / f"mrobot_{datetime.now().strftime('%Y%m%d')}.log"
    logger.add(log_file, rotation="00:00", retention="30 days")

    messages = []

    try:
        logger.info("=" * 60)
        logger.info("MRobot 每日选股开始")
        logger.info("=" * 60)

        # 1. 获取股票池
        stock_pool = config['stock_pool'].get('custom_stocks', [])
        if not stock_pool:
            # 如果没有自定义股票，使用固定测试股票
            stock_pool = ['600519', '000858', '002594', '600036', '000001']
        logger.info(f"股票池: {stock_pool}")

        # 2. 批量获取数据
        logger.info("获取行情数据...")
        stocks_data = data_fetcher.batch_fetch_history(
            stock_pool,
            lookback_days=config['predictor']['lookback_days']
        )
        logger.info(f"成功获取 {len(stocks_data)} 只股票数据")

        if not stocks_data:
            logger.error("没有获取到任何股票数据")
            return {
                'recommendations': [],
                'messages': ['❌ MRobot运行失败：未获取到股票数据'],
                'summary': None
            }

        # 3. 计算技术指标
        logger.info("计算技术指标...")
        for code, df in stocks_data.items():
            stocks_data[code] = indicators.calculate_all(df)

        # 4. 筛选股票
        logger.info("筛选股票...")
        recommendations = screener.screen_stocks(stocks_data)
        logger.info(f"筛选出 {len(recommendations)} 只推荐股票")

        # 5. 准备消息
        if recommendations:
            # 推荐消息
            rec_msg = notifier.send_stock_recommendations(recommendations)
            if rec_msg:
                messages.append(rec_msg)

            # 每日汇总
            stats = {
                'total_analyzed': len(stock_pool),
                'recommendations': len(recommendations),
                'avg_score': sum(s['score'] for s in recommendations) / len(recommendations),
                'top_stocks': recommendations
            }
            summary_msg = notifier.send_daily_summary(stats)
            if summary_msg:
                messages.append(summary_msg)
        else:
            messages.append("📊 MRobot 今日汇总\n\n📅 " + datetime.now().strftime('%Y-%m-%d') +
                          f"\n\n🔍 分析股票: {len(stock_pool)} 只\n⭐ 推荐股票: 0 只\n\n💡 今日没有符合条件的推荐股票")

        # 6. 保存结果
        if recommendations:
            result_file = Path("data") / f"recommendations_{datetime.now().strftime('%Y%m%d')}.json"
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(recommendations, f, ensure_ascii=False, indent=2)
            logger.info(f"推荐结果已保存: {result_file}")

        logger.info("每日选股完成")

        return {
            'recommendations': recommendations,
            'messages': messages,
            'summary': stats if recommendations else None
        }

    except Exception as e:
        logger.error(f"每日选股异常: {e}", exc_info=True)
        return {
            'recommendations': [],
            'messages': [f"❌ MRobot运行异常: {str(e)}"],
            'summary': None
        }


if __name__ == "__main__":
    result = run_daily_screening()

    print("\n" + "="*60)
    print("执行结果:")
    print("="*60)
    print(f"推荐股票数: {len(result['recommendations'])}")

    if result['recommendations']:
        print("\n推荐详情:")
        for stock in result['recommendations']:
            print(f"  - {stock['stock_code']}: {stock['recommendation']} (评分: {stock['score']:.1%})")

    print("\n消息内容:")
    for i, msg in enumerate(result['messages'], 1):
        print(f"\n【消息{i}】")
        print(msg)

    # 返回消息内容（供OpenClaw使用）
    if result['messages']:
        print("\n\n=== 消息内容结束，以上内容可通过OpenClaw的message工具发送 ===")
