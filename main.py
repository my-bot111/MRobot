#!/usr/bin/env python3
"""
MRobot - A股智能推荐系统主程序
"""

import json
import sys
import argparse
from pathlib import Path
from datetime import datetime
from loguru import logger

from src.data_fetcher import DataFetcher
from src.indicators import TechnicalIndicators
from src.predictor import StockPredictor
from src.screener import StockScreener
from src.notifier import FeishuNotifier, ConsoleNotifier


class MRobot:
    """MRobot主类"""

    def __init__(self, config_path="config.json"):
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)

        # 初始化模块
        self.data_fetcher = DataFetcher(cache_dir="data")
        self.indicators = TechnicalIndicators()
        self.predictor = StockPredictor(
            model_dir="models",
            model_type=self.config['predictor']['model_type']
        )
        self.screener = StockScreener(self.config)
        self.notifier = FeishuNotifier(self.config)
        self.console_notifier = ConsoleNotifier()

        # 配置日志
        log_file = Path("logs") / f"mrobot_{datetime.now().strftime('%Y%m%d')}.log"
        logger.add(log_file, rotation="00:00", retention="30 days")
        logger.info("MRobot初始化完成")

    def run(self, mode="daily"):
        """
        运行主程序

        Args:
            mode: 运行模式
                - daily: 每日选股（默认）
                - train: 训练模型
                - predict: 单股预测
                - test: 测试模式
        """
        logger.info(f"开始运行，模式: {mode}")

        if mode == "daily":
            self.run_daily_screening()
        elif mode == "train":
            self.run_training()
        elif mode == "predict":
            self.run_prediction()
        elif mode == "test":
            self.run_test()
        else:
            logger.error(f"未知模式: {mode}")

    def run_daily_screening(self):
        """每日选股流程"""
        logger.info("=" * 60)
        logger.info("开始每日选股")
        logger.info("=" * 60)

        # 1. 获取股票池
        stock_pool = self.get_stock_pool()
        logger.info(f"股票池数量: {len(stock_pool)}")

        # 2. 批量获取数据
        logger.info("开始获取行情数据...")
        stocks_data = self.data_fetcher.batch_fetch_history(
            stock_pool,
            lookback_days=self.config['predictor']['lookback_days']
        )
        logger.info(f"成功获取 {len(stocks_data)} 只股票数据")

        # 3. 计算技术指标
        logger.info("计算技术指标...")
        for code, df in stocks_data.items():
            stocks_data[code] = self.indicators.calculate_all(df)

        # 4. 筛选股票
        logger.info("筛选股票...")
        recommendations = self.screener.screen_stocks(stocks_data)
        logger.info(f"筛选出 {len(recommendations)} 只推荐股票")

        # 5. 显示结果
        if recommendations:
            self.console_notifier.print_recommendations(recommendations)
        else:
            logger.info("没有符合条件的股票")

        # 6. 发送通知
        if recommendations:
            self.notifier.send_stock_recommendations(recommendations)

            # 发送每日汇总
            stats = {
                'total_analyzed': len(stock_pool),
                'recommendations': len(recommendations),
                'avg_score': sum(s['score'] for s in recommendations) / len(recommendations),
                'top_stocks': recommendations
            }
            self.notifier.send_daily_summary(stats)

        # 7. 保存结果
        self.save_results(recommendations)

        logger.info("每日选股完成")
        return recommendations

    def run_training(self):
        """训练模型"""
        logger.info("=" * 60)
        logger.info("开始训练模型")
        logger.info("=" * 60)

        stock_pool = self.get_stock_pool()

        all_results = []
        for code in stock_pool[:50]:  # 限制训练数量
            logger.info(f"训练 {code}...")
            df = self.data_fetcher.get_stock_history(code, lookback_days=365)
            if df is None or len(df) < 100:
                continue

            df = self.indicators.calculate_all(df)
            result = self.predictor.train(df)

            if 'error' not in result:
                self.predictor.save_model(code)
                all_results.append({
                    'stock_code': code,
                    'accuracy': result['accuracy'],
                    'cv_mean': result['cv_mean']
                })

        logger.info(f"训练完成，成功训练 {len(all_results)} 个模型")

        # 保存训练结果
        if all_results:
            results_df = pd.DataFrame(all_results)
            results_path = Path("data") / "training_results.csv"
            results_df.to_csv(results_path, index=False, encoding='utf-8-sig')
            logger.info(f"训练结果已保存: {results_path}")

    def run_prediction(self):
        """预测单只股票"""
        # 这里可以指定具体股票
        stock_code = "600519"  # 默认茅台

        logger.info(f"预测股票: {stock_code}")

        df = self.data_fetcher.get_stock_history(stock_code, lookback_days=365)
        if df is None:
            logger.error("数据获取失败")
            return

        df = self.indicators.calculate_all(df)

        # 尝试加载模型
        if self.predictor.load_model(stock_code):
            prediction = self.predictor.predict(df)
            logger.info(f"预测结果: {prediction}")
        else:
            logger.warning("模型未训练，使用技术指标分析")
            signal = self.indicators.get_signal(df)
            logger.info(f"技术指标信号: {signal}")

    def run_test(self):
        """测试模式"""
        logger.info("=" * 60)
        logger.info("测试模式")
        logger.info("=" * 60)

        # 测试数据获取
        logger.info("测试数据获取...")
        df = self.data_fetcher.get_stock_history("600519", lookback_days=100)
        if df is not None:
            logger.info(f"✓ 数据获取成功，{len(df)} 行数据")

            # 测试技术指标
            logger.info("测试技术指标...")
            df = self.indicators.calculate_all(df)
            logger.info(f"✓ 技术指标计算完成，{len(df.columns)} 列")

            # 测试筛选
            logger.info("测试筛选...")
            test_data = {"600519": df}
            recommendations = self.screener.screen_stocks(test_data)
            logger.info(f"✓ 筛选完成，{len(recommendations)} 只推荐")

            # 测试预测
            logger.info("测试预测...")
            result = self.predictor.train(df)
            logger.info(f"✓ 模型训练完成，准确率: {result.get('accuracy', 0):.2%}")

            # 测试通知
            logger.info("测试通知...")
            self.console_notifier.print_recommendations(recommendations)

        logger.info("测试完成 ✓")

    def get_stock_pool(self):
        """获取股票池"""
        stock_pool = []

        # 指数成分
        index_pool = self.config['stock_pool'].get('index_pool', [])

        # 自定义股票
        custom_stocks = self.config['stock_pool'].get('custom_stocks', [])
        stock_pool.extend(custom_stocks)

        # 如果没有自定义股票，获取所有股票（限制数量用于测试）
        if not stock_pool:
            stock_list = self.data_fetcher.get_stock_list()
            if not stock_list.empty:
                # 这里可以添加过滤条件
                stock_pool = stock_list['code'].tolist()[:100]  # 限制100只测试

        return stock_pool

    def save_results(self, recommendations):
        """保存结果"""
        if not recommendations:
            return

        # 保存CSV
        df = pd.DataFrame(recommendations)
        results_path = Path("data") / f"recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(results_path, index=False, encoding='utf-8-sig')
        logger.info(f"推荐结果已保存: {results_path}")


def main():
    parser = argparse.ArgumentParser(description="MRobot - A股智能推荐系统")
    parser.add_argument(
        '--mode',
        type=str,
        default='daily',
        choices=['daily', 'train', 'predict', 'test'],
        help='运行模式'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.json',
        help='配置文件路径'
    )

    args = parser.parse_args()

    try:
        robot = MRobot(config_path=args.config)
        robot.run(mode=args.mode)
    except KeyboardInterrupt:
        logger.info("程序被中断")
        sys.exit(0)
    except Exception as e:
        logger.error(f"程序异常: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
