#!/bin/bash
#
# MRobot 日志管理工具
#

PROJECT_DIR="$HOME/git/mrobot"
LOG_DIR="$PROJECT_DIR/logs"
CRON_LOG="$LOG_DIR/cron.log"

# 菜单
echo "=========================================="
echo "MRobot 日志管理"
echo "=========================================="
echo ""
echo "1. 查看最近日志"
echo "2. 实时查看日志（tail -f）"
echo "3. 清理旧日志"
echo "4. 查看定时任务"
echo "5. 移除定时任务"
echo "0. 退出"
echo ""

read -p "请选择: " CHOICE

case $CHOICE in
    1)
        echo ""
        echo "最近20行日志："
        echo "----------------------------------------"
        if [ -f "$CRON_LOG" ]; then
            tail -20 "$CRON_LOG"
        else
            echo "❌ 日志文件不存在: $CRON_LOG"
        fi
        ;;

    2)
        echo ""
        echo "实时查看日志（Ctrl+C 退出）："
        echo "----------------------------------------"
        if [ -f "$CRON_LOG" ]; then
            tail -f "$CRON_LOG"
        else
            echo "❌ 日志文件不存在: $CRON_LOG"
        fi
        ;;

    3)
        echo ""
        echo "清理7天前的日志..."
        find "$LOG_DIR" -name "mrobot_*.log" -mtime +7 -delete
        if [ -f "$CRON_LOG" ]; then
            # 备份当前日志
            BACKUP_FILE="$LOG_DIR/cron_$(date +%Y%m%d_%H%M%S).log"
            cp "$CRON_LOG" "$BACKUP_FILE"
            > "$CRON_LOG"  # 清空当前日志
            echo "✓ 当前日志已备份: $BACKUP_FILE"
        fi
        echo "✓ 旧日志已清理"
        ;;

    4)
        echo ""
        echo "当前定时任务："
        echo "----------------------------------------"
        crontab -l 2>/dev/null | grep "run_real_data.py" || echo "未找到MRobot定时任务"
        ;;

    5)
        echo ""
        echo "移除定时任务..."
        if crontab -l 2>/dev/null | grep -q "run_real_data.py"; then
            crontab -l 2>/dev/null | grep -v "run_real_data.py" | crontab -
            echo "✓ 定时任务已移除"
        else
            echo "⚠️  未找到MRobot定时任务"
        fi
        ;;

    0)
        echo ""
        echo "退出"
        ;;

    *)
        echo ""
        echo "❌ 无效选择"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
