#!/bin/bash
# MRobot 快速启动脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR" && /usr/local/bin/python3 main.py "$@"