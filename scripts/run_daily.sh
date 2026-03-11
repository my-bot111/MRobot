#!/bin/bash
# MRobot 每日自动执行脚本

set -e  # 遇到错误立即退出

# 配置
WORK_DIR=~/git/mrobot
LOG_DIR=$WORK_DIR/logs
CONDA_ENV=mrobot

# 创建日志目录
mkdir -p $LOG_DIR

# 日期
DATE=$(date +%Y%m%d)
DATETIME=$(date '+%Y-%m-%d %H:%M:%S')

# 日志文件
LOG_FILE=$LOG_DIR/daily_$DATE.log

# 进入工作目录
cd $WORK_DIR

echo "========================================" | tee -a $LOG_FILE
echo "MRobot 每日执行报告 - $DATETIME" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE

# 激活conda环境
echo "[INFO] 激活conda环境: $CONDA_ENV" | tee -a $LOG_FILE
source /usr/local/Caskroom/miniforge/base/etc/profile.d/conda.sh
conda activate $CONDA_ENV 2>&1 | tee -a $LOG_FILE

# 检查Python环境
echo "[INFO] Python版本:" | tee -a $LOG_FILE
python --version 2>&1 | tee -a $LOG_FILE

# 运行主程序
echo "[INFO] 开始运行MRobot V4..." | tee -a $LOG_FILE
echo "----------------------------------------" | tee -a $LOG_FILE

START_TIME=$(date +%s)

python3 run_real_data_v4_enhanced.py 2>&1 | tee -a $LOG_FILE

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo "----------------------------------------" | tee -a $LOG_FILE
echo "[INFO] MRobot执行完成" | tee -a $LOG_FILE
echo "[INFO] 执行时长: $DURATION 秒" | tee -a $LOG_FILE

# 检查飞书通知（如果失败则发送告警）
if grep -q "ERROR\|Exception\|Traceback" $LOG_FILE; then
    echo "[ERROR] 检测到错误，发送告警..." | tee -a $LOG_FILE
    # 这里可以添加发送到飞书或邮件的逻辑
    # 例如：发送错误日志的最后一行
    ERROR_MSG=$(tail -n 5 $LOG_FILE)
    # 通过OpenClaw发送告警（需要配置）
    # cd ~/.openclaw && ./send_alert.sh "$ERROR_MSG"
fi

echo "[INFO] 清理旧日志（保留最近7天）" | tee -a $LOG_FILE
find $LOG_DIR -name "daily_*.log" -mtime +7 -delete 2>/dev/null || true

echo "[INFO] 脚本执行完成" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE

# 发送飞书消息（通过OpenClaw）
echo "[INFO] 发送每日报告..." | tee -a $LOG_FILE
# 这里需要调用OpenClaw的消息接口
# 暂时跳过，等待配置

exit 0
