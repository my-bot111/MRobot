#!/usr/bin/env python3
"""
MRobot 完整运行脚本 - 使用真实数据（增强版）
包含趋势分析、未来预测和成功概率
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data_fetcher import RealDataFetcher
from src.indicators import TechnicalIndicators
from src.predictor import StockPredictor
from src.screener import StockScreener
from src.openclaw_notifier_v2 import OpenClawFeishuNotifier


def main():
    """主函数 - 生成消息内容（增强版）"""

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 配置日志
    log_file = Path("logs") / f"mrobot_{datetime.now().strftime('%Y%m%d')}.log"
    logger.add(log_file, rotation="00:00", retention="30 days")

    # 使用真实数据
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()
    predictor = StockPredictor(
        model_dir="models",
        model_type=config['predictor']['model_type']
    )
    screener = StockScreener(config)

    # 使用增强版notifier
    from importlib import import_module
    notifier_module = import_module('src.openclaw_notifier_v2')
    notifier = notifier_module.OpenClawFeishuNotifier(config)

    messages = []

    try:
        logger.info("=" * 60)
        logger.info("MRobot 每日选股（真实数据，增强版）")
        logger.info("=" * 60)

        # 1. 获取股票池
        stock_pool = config['stock_pool'].get('custom_stocks', ['600519', '000858', '002594'])
        logger.info(f"股票池: {stock_pool}")

        # 2. 批量获取数据
        logger.info("获取真实行情数据...")
        stocks_data = data_fetcher.batch_fetch_history(
            stock_pool,
            lookback_days=config['predictor']['lookback_days']
        )
        logger.info(f"成功获取 {len(stocks_data)} 只股票数据")

        if not stocks_data:
            logger.error("没有获取到任何股票数据")
            messages.append("❌ MRobot运行失败：未获取到股票数据")
        else:
            # 显示数据样本
            for code, df in stocks_data.items():
                logger.info(f"  {code}: {len(df)} 行数据, 最新价 {df['close'].iloc[-1]:.2f}")

            # 3. 计算技术指标
            logger.info("计算技术指标...")
            for code, df in stocks_data.items():
                stocks_data[code] = indicators.calculate_all(df)
                logger.info(f"  {code} 技术指标计算完成")

            # 4. 筛选股票
            logger.info("筛选股票...")
            recommendations = screener.screen_stocks(stocks_data)
            logger.info(f"筛选出 {len(recommendations)} 只推荐股票")

            # 5. 为每只推荐股票添加趋势分析和预测
            for rec in recommendations:
                stock_code = rec['stock_code']
                df = stocks_data.get(stock_code)

                if df is not None and len(df) > 0:
                    # 一月趋势分析
                    month_trend = notifier.analyze_month_trend(df, stock_code)
                    if month_trend:
                        rec['month_trend'] = month_trend
                        logger.info(f"  {stock_code} 一月趋势: {month_trend['trend']}")

                    # 训练并预测
                    logger.info(f"  {stock_code} 训练预测模型...")
                    train_result = predictor.train(df, lookback_days=60)

                    if 'error' not in train_result:
                        # 保存模型
                        predictor.save_model(stock_code)

                        # 预测未来走势
                        logger.info(f"  {stock_code} 预测未来走势...")
                        prediction = predictor.predict(df)

                        if 'error' not in prediction:
                            rec['prediction'] = prediction
                            logger.info(f"  {stock_code} 预测: {prediction['prediction']}, 置信度: {prediction['confidence']:.2%}")
                        else:
                            logger.warning(f"  {stock_code} 预测失败: {prediction.get('message', 'Unknown')}")
                    else:
                        logger.warning(f"  {stock_code} 训练失败: {train_result.get('message', 'Unknown')}")

            # 6. 准备消息
            if recommendations:
                # 推荐消息（增强版）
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
                messages.append("📊 MRobot 每日汇总（真实数据，增强版）\n\n📅 " + datetime.now().strftime('%Y-%m-%d') +
                              f"\n\n🔍 分析股票: {len(stock_pool)} 只\n⭐ 推荐股票: 0 只\n\n💡 今日没有符合条件的推荐股票")

            # 7. 保存结果
            if recommendations:
                result_file = Path("data") / f"recommendations_{datetime.now().strftime('%Y%m%d')}.json"
                with open(result_file, 'w', encoding='utf-8') as f:
                    json.dump(recommendations, f, ensure_ascii=False, indent=2)
                logger.info(f"推荐结果已保存: {result_file}")

        logger.info("运行完成 ✓")

        # 输出消息（供OpenClaw使用）
        print("\n" + "="*60)
        print("消息内容（将通过OpenClaw发送到飞书）:")
        print("="*60 + "\n")

        for i, msg in enumerate(messages, 1):
            print(f"【消息 {i}】\n{msg}\n")

        print("="*60)

        # 保存消息到文件
        msg_file = Path("data") / f"messages_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(msg_file, 'w', encoding='utf-8') as f:
            for i, msg in enumerate(messages, 1):
                f.write(f"【消息 {i}】\n{msg}\n\n")

        logger.info(f"消息已保存: {msg_file}")

        # 返回第一条消息（用于直接发送）
        if messages:
            return messages[0]
        else:
            return None

    except Exception as e:
        logger.error(f"运行异常: {e}", exc_info=True)
        error_msg = f"❌ MRobot运行异常: {str(e)}"
        print(error_msg)
        return error_msg


if __name__ == "__main__":
    result = main()
    sys.exit(0 if result else 1)
