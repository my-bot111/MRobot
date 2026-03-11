#!/bin/bash
#
# 设置MRobot每日定时推送
#

set -e

echo "=========================================="
echo "MRobot 定时任务设置"
echo "=========================================="

# 确认项目路径
PROJECT_DIR="$HOME/git/mrobot"
if [ ! -d "$PROJECT_DIR" ]; then
    echo "❌ 项目目录不存在: $PROJECT_DIR"
    exit 1
fi

echo "✓ 项目目录: $PROJECT_DIR"

# 确认运行脚本
RUN_SCRIPT="$PROJECT_DIR/run_real_data.py"
if [ ! -f "$RUN_SCRIPT" ]; then
    echo "❌ 运行脚本不存在: $RUN_SCRIPT"
    exit 1
fi

echo "✓ 运行脚本: $RUN_SCRIPT"

# 确认虚拟环境
VENV_DIR="$PROJECT_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "❌ 虚拟环境不存在: $VENV_DIR"
    exit 1
fi

echo "✓ 虚拟环境: $VENV_DIR"

# 创建日志目录
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
echo "✓ 日志目录: $LOG_DIR"

# 创建cron命令
CRON_CMD="cd $PROJECT_DIR && source venv/bin/activate && python3 run_real_data.py >> $LOG_DIR/cron.log 2>&1"

echo ""
echo "cron命令："
echo "$CRON_CMD"
echo ""

# 设置定时时间（默认9:25）
DEFAULT_HOUR=9
DEFAULT_MINUTE=25

echo "设置推送时间："
read -p "小时 (0-23, 默认$DEFAULT_HOUR): " HOUR
HOUR=${HOUR:-$DEFAULT_HOUR}

read -p "分钟 (0-59, 默认$DEFAULT_MINUTE): " MINUTE
MINUTE=${MINUTE:-$DEFAULT_MINUTE}

echo ""
echo "定时时间: 每天 $HOUR:$MINUTE"

# 创建cron条目
CRON_ENTRY="$MINUTE $HOUR * * 1-5 $CRON_CMD"
# 注意：1-5表示周一到周五（交易日）

echo ""
echo "cron条目："
echo "$CRON_ENTRY"
echo ""

# 确认安装
read -p "是否安装定时任务? (y/n): " CONFIRM
if [ "$CONFIRM" = "y" ] || [ "$CONFIRM" = "Y" ]; then
    # 检查是否已存在
    if crontab -l 2>/dev/null | grep -q "run_real_data.py"; then
        echo ""
        echo "⚠️  检测到已存在的MRobot定时任务"
        read -p "是否移除旧任务并安装新任务? (y/n): " REMOVE_OLD
        if [ "$REMOVE_OLD" = "y" ] || [ "$REMOVE_OLD" = "Y" ]; then
            # 移除旧任务
            crontab -l 2>/dev/null | grep -v "run_real_data.py" | crontab -
            echo "✓ 旧任务已移除"
        else
            echo "❌ 取消安装"
            exit 0
        fi
    fi

    # 添加新任务
    (crontab -l 2>/dev/null; echo "$CRON_ENTRY") | crontab -

    echo ""
    echo "✅ 定时任务已安装！"
    echo ""
    echo "当前crontab:"
    crontab -l | grep -v "^#" | grep -v "^$"
    echo ""
    echo "查看日志: tail -f $LOG_DIR/cron.log"
    echo "移除任务: crontab -e (删除对应行)"
else
    echo "❌ 取消安装"
fi

echo ""
echo "=========================================="
echo "完成！"
echo "=========================================="
