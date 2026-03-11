# MRobot - A股智能推荐系统

基于技术分析和机器学习的A股走势预测与推荐系统。

## 功能特性

- 实时获取A股行情数据
- 多种技术指标分析（MACD、RSI、KDJ、均线等）
- 机器学习预测模型
- 智能选股筛选
- 飞书群自动提醒
- 每日交易结果追踪与调整

## 项目结构

```
mrobot/
├── README.md           # 项目说明
├── requirements.txt    # 依赖包
├── config.json         # 配置文件
├── src/                # 源代码
│   ├── data_fetcher.py     # 数据获取模块
│   ├── indicators.py      # 技术指标计算
│   ├── predictor.py       # 预测模型
│   ├── screener.py        # 选股筛选
│   └── notifier.py        # 群通知模块
├── data/               # 数据存储目录
├── models/             # 模型保存目录
├── logs/               # 日志目录
└── main.py             # 主程序入口
```

## 安装依赖

```bash
cd ~/git/mrobot
pip install -r requirements.txt
```

## 配置

编辑 `config.json` 配置股票池、通知设置等参数。

## 运行

```bash
python main.py
```

## 定时任务

建议使用 cron 每天定时运行：
```bash
# 每天9:25运行（开盘前5分钟）
25 9 * * 1-5 cd ~/git/mrobot && python main.py
```

## 注意事项

- 股票有风险，投资需谨慎
- 本系统仅供参考，不构成投资建议
- 请根据实际交易结果持续优化模型

---

Created by: 旺财 🐕
