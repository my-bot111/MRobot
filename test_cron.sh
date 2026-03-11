#!/usr/bin/env python3
"""
测试定时推送 - 模拟cron环境运行
"""

import sys
import subprocess
from pathlib import Path

def main():
    print("="*60)
    print("测试MRobot定时推送")
    print("="*60)

    project_dir = Path("~/git/mrobot").expanduser()

    print(f"\n项目目录: {project_dir}")

    # 检查文件
    run_script = project_dir / "run_real_data.py"
    venv_dir = project_dir / "venv"

    if not run_script.exists():
        print(f"❌ 运行脚本不存在: {run_script}")
        return 1

    if not venv_dir.exists():
        print(f"❌ 虚拟环境不存在: {venv_dir}")
        return 1

    print(f"✓ 运行脚本: {run_script}")
    print(f"✓ 虚拟环境: {venv_dir}")

    # 模拟cron执行
    print("\n开始执行（模拟cron环境）...")

    cmd = [
        "bash",
        "-c",
        f"cd {project_dir} && source venv/bin/activate && python3 run_real_data.py"
    ]

    print(f"命令: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(
            cmd,
            capture_output=False,  # 显示输出
            text=True,
            timeout=120
        )

        if result.returncode == 0:
            print("\n✅ 测试成功！")
            print("\n定时任务应该可以正常工作。")
        else:
            print(f"\n❌ 测试失败，退出码: {result.returncode}")
            return 1

    except subprocess.TimeoutExpired:
        print("\n⚠️  执行超时（120秒）")
        return 1
    except Exception as e:
        print(f"\n❌ 执行异常: {e}")
        return 1

    print("\n" + "="*60)
    return 0

if __name__ == "__main__":
    sys.exit(main())
