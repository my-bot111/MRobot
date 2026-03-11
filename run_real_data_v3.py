#!/usr/bin/env python3
"""
MRobot 完整运行脚本 - V3超增强版（10只推荐+政策+舆情+概率排序）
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
from src.screener_enhanced import StockScreenerEnhanced
from src.openclaw_notifier_v3 import OpenClawFeishuNotifierV3


def get_expanded_stock_pool(base_stocks: list, min_count: int = 10) -> list:
    """扩股票池到至少min_count只"""
    if len(base_stocks) >= min_count:
        return base_stocks[:min_count]

    # 热门股票池（扩展到20只）
    hot_stocks = [
        "300750",  # 宁德时代
        "601888",  # 中国中车
        "002475",  # 立讯精密
        "600036",  # 招商银行
        "000001",  # 平安银行
        "300015",  # 海尔智家
        "000651",  # 格力电器
        "300014",  # 亿纬锂能
        "601012",  # 隆基绿能
        "688981",  # 中芯国际
        "600887",  # 伊利股份
        "002714",  # 牧原股份
        "300144",  # 宋城演艺
        "600309",  # 万华化学
        "000858",  # 五粮液
        "300408",  # 思瑞浦
        "002371",  # 北方华创
        "688109",  # 品高股份
        "300274",  # 阳光电源
        "600519",  # 贵州茅台
        "002594",  # 比亚迪
    ]

    # 合并去重
    expanded_pool = list(set(base_stocks + hot_stocks))

    # 返回前min_count只
    return expanded_pool[:min_count]


def main():
    """主函数 - V3超增强版：10只推荐+政策+舆情+概率排序"""

    # 加载配置
    with open("config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 配置日志
    log_file = Path("logs") / f"mrobot_v3_{datetime.now().strftime('%Y%m%d')}.log"
    logger.add(log_file, rotation="00:00", retention="30 days")

    # 使用真实数据
    data_fetcher = RealDataFetcher(cache_dir="data")
    indicators = TechnicalIndicators()
    predictor = StockPredictor(
        model_dir="models",
        model_type=config['predictor']['model_type']
    )
    screener = StockScreenerEnhanced(config)

    # 使用V3超增强版notifier
    from importlib import import_module
    notifier_module = import_module('src.openclaw_notifier_v3')
    notifier = notifier_module.OpenClawFeishuNotifierV3(config)

    messages = []

    try:
        logger.info("=" * 60)
        logger.info("MRobot 每日选股 V3超增强版")
        logger.info("10只推荐 + 政策分析 + 舆情分析 + 概率排序")
        logger.info("=" * 60)

        # 1. 获取股票池（确保至少10只）
        base_stock_pool = config['stock_pool'].get('custom_stocks', ['600519'])
        stock_pool = get_expanded_stock_pool(base_stock_pool, min_count=10)
        logger.info(f"股票池: {stock_pool} (共{len(stock_pool)}只)")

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

            # 4. 训练预测模型（对所有股票）
            logger.info("训练预测模型...")
            predictions = {}

            for stock_code in stock_pool:
                df = stocks_data.get(stock_code)
                if df is not None and len(df) > 60:
                    logger.info(f"  训练 {stock_code} 模型...")

                    train_result = predictor.train(df, lookback_days=60)

                    if 'error' not in train_result:
                        # 保存模型
                        predictor.save_model(stock_code)

                        # 预测未来走势
                        logger.info(f"  预测 {stock_code} 未来走势...")
                        prediction = predictor.predict(df)

                        if 'error' not in prediction:
                            predictions[stock_code] = prediction
                            logger.info(f"  {stock_code} 预测: {prediction['prediction']}, 置信度: {prediction['confidence']:.2%}")
                        else:
                            logger.warning(f"  {stock_code} 预测失败: {prediction.get('message', 'Unknown')}")
                    else:
                        logger.warning(f"  {stock_code} 训练失败: {train_result.get('message', 'Unknown')}")

            # 5. 筛选股票（增强版：包含政策、舆情分析）
            logger.info("筛选股票（增强版）...")
            recommendations = screener.screen_stocks(stocks_data, predictions)
            logger.info(f"筛选出 {len(recommendations)} 只推荐股票")

            # 6. 为每只推荐股票添加趋势分析
            for rec in recommendations:
                stock_code = rec['stock_code']
                df = stocks_data.get(stock_code)

                if df is not None and len(df) > 0:
                    # 一月趋势分析
                    month_trend = notifier.analyze_month_trend(df, stock_code)
                    if month_trend:
                        rec['month_trend'] = month_trend
                        logger.info(f"  {stock_code} 一月趋势: {month_trend['trend']}")

            # 7. 准备消息
            if recommendations:
                # 推荐消息（V3超增强版）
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
                messages.append("📊 MRobot 每日汇总（V3超增强版）\n\n📅 " + datetime.now().strftime('%Y-%m-%d') +
                              f"\n\n🔍 分析股票: {len(stock_pool)} 只\n⭐ 推荐股票: 0 只\n\n💡 今日没有符合条件的推荐股票")

            # 8. 保存结果
            if recommendations:
                result_file = Path("data") / f"recommendations_v3_{datetime.now().strftime('%Y%m%d')}.json"
                with open(result_file, 'w', encoding='utf-8') as f:
                    json.dump(recommendations, f, ensure_ascii=False, indent=2)
                logger.info(f"推荐结果已保存: {result_file}")

        logger.info("运行完成 ✓")

        # 输出消息（供OpenClaw使用）
        print("\n" + "=" * 60)
        print("消息内容（将通过OpenClaw发送到飞书）:")
        print("=" * 60 + "\n")

        for i, msg in enumerate(messages, 1):
            print(f"【消息 {i}】\n{msg}\n")

        print("=" * 60)

        # 保存消息到文件
        msg_file = Path("data") / f"messages_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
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
