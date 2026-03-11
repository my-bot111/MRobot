#!/usr/bin/env python3
"""
MRobot 测试脚本 - 使用模拟数据验证系统
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.mock_data_fetcher import MockDataFetcher
from src.indicators import TechnicalIndicators
from src.predictor import StockPredictor
from src.screener import StockScreener
from src.openclaw_notifier import OpenClawFeishuNotifier


def run_test(config_path="config.json"):
    """使用模拟数据运行测试"""

    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 使用模拟数据获取器
    data_fetcher = MockDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()
    predictor = StockPredictor(
        model_dir="models",
        model_type=config['predictor']['model_type']
    )
    screener = StockScreener(config)
    notifier = OpenClawFeishuNotifier(config)

    messages = []

    try:
        logger.info("=" * 60)
        logger.info("MRobot 测试运行（模拟数据）")
        logger.info("=" * 60)

        # 1. 获取股票池
        stock_pool = config['stock_pool'].get('custom_stocks', ['600519', '000858', '002594'])
        logger.info(f"股票池: {stock_pool}")

        # 2. 批量获取模拟数据
        logger.info("生成模拟数据...")
        stocks_data = data_fetcher.batch_fetch_history(
            stock_pool,
            lookback_days=config['predictor']['lookback_days']
        )
        logger.info(f"成功生成 {len(stocks_data)} 只股票数据")

        # 显示数据样本
        for code, df in stocks_data.items():
            logger.info(f"  {code}: {len(df)} 行数据")
            print(f"\n{code} 最近3天:")
            print(df[['日期', '收盘', '涨跌幅', '成交量']].tail(3))

        # 3. 计算技术指标
        logger.info("\n计算技术指标...")
        for code, df in stocks_data.items():
            stocks_data[code] = indicators.calculate_all(df)
            logger.info(f"{code} 技术指标计算完成，共 {len(df.columns)} 列")

        # 4. 筛选股票
        logger.info("\n筛选股票...")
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
            messages.append("📊 MRobot 测试汇总\n\n📅 " + datetime.now().strftime('%Y-%m-%d') +
                          f"\n\n🔍 分析股票: {len(stock_pool)} 只\n⭐ 推荐股票: 0 只\n\n💡 没有符合条件的推荐股票")

        # 6. 保存结果
        if recommendations:
            result_file = Path("data") / f"test_recommendations_{datetime.now().strftime('%Y%m%d')}.json"
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(recommendations, f, ensure_ascii=False, indent=2)
            logger.info(f"测试推荐结果已保存: {result_file}")

        logger.info("\n测试完成 ✓")

        return {
            'recommendations': recommendations,
            'messages': messages,
            'summary': stats if recommendations else None
        }

    except Exception as e:
        logger.error(f"测试异常: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        return {
            'recommendations': [],
            'messages': [f"❌ 测试异常: {str(e)}"],
            'summary': None
        }


if __name__ == "__main__":
    result = run_test()

    print("\n" + "="*60)
    print("测试结果:")
    print("="*60)
    print(f"推荐股票数: {len(result['recommendations'])}")

    if result['recommendations']:
        print("\n推荐详情:")
        for stock in result['recommendations']:
            print(f"  - {stock['stock_code']}: {stock['recommendation']} (评分: {stock['score']:.1%})")
            print(f"    当前价: {stock['current_price']:.2f}, 涨跌幅: {stock['price_change']:+.2%}")
            print(f"    原因: {'; '.join(stock['reasons'][:3])}")

    print("\n消息内容:")
    for i, msg in enumerate(result['messages'], 1):
        print(f"\n【消息{i}】")
        print(msg)

    print("\n\n=== 测试完成 ===")
