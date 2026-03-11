#!/bin/bash
# MRobot 日志查看脚本

LOG_FILE="$1 ~/git/mrobot/logs/mrobot_$(date +%Y%m%d).log"

if [ -z "$1" ]; then
    LOG_FILE="$HOME/git/mrobot/logs/mrobot_$(date +%Y%m%d).log"
fi

if [ -f "$LOG_FILE" ]; then
    echo -e "\n\033[1;36m=== ${LOG_FILE} ===\033[0m"
    tail -100 "$LOG_FILE"
else
    echo -e "\033[1;33m日志文件不存在: $LOG_FILE\033[0m"
fi