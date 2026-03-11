#!/bin/bash
# MRobot 启动脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$SCRIPT_DIR/logs/cron.log"
CONFIG_FILE="$SCRIPT_DIR/config.json"

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}[MRobot]${NC} === 启动脚本 ===" | tee -a "$LOG_FILE"
echo -e "${GREEN}[MRobot]${NC} 时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG_FILE"
echo -e "${GREEN}[MRobot]${NC} 模式: daily 选股" | tee -a "$LOG_FILE"
echo -e "${GREEN}[MRobot]${NC} === 开始执行 ===" | tee -a "$LOG_FILE"

cd "$SCRIPT_DIR"

# 运行主程序
if [ -f "main.py" ]; then
    /usr/local/bin/python3 main.py --mode daily >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?

    echo -e "${GREEN}[MRobot]${NC} === 执行完成 (退出码: $EXIT_CODE) ===" | tee -a "$LOG_FILE"

    if [ $EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}[MRobot]${NC} ✓ 选股任务完成" | tee -a "$LOG_FILE"
    else
        echo -e "${RED}[MRobot]${NC} ✗ 选股任务出错" | tee -a "$LOG_FILE"
        echo -e "${YELLOW}[MRobot]${NC} 查看日志: tail -50 $LOG_FILE" | tee -a "$LOG_FILE"
    fi
else
    echo -e "${RED}[MRobot]${NC} ✗ main.py 不存在，请检查项目目录" | tee -a "$LOG_FILE"
fi

exit $EXIT_CODE