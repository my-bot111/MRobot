#!/usr/bin/env python3
"""
更新MRobot的飞书群聊ID
"""

import json
import sys
from pathlib import Path

def update_chat_id(new_chat_id):
    """更新config.json中的群聊ID"""

    config_file = Path("config.json")

    if not config_file.exists():
        print(f"❌ 配置文件不存在: {config_file}")
        return False

    # 读取配置
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 显示当前配置
    current_id = config.get('notification', {}).get('group_id', '')
    print(f"当前群聊ID: {current_id}")

    # 更新配置
    config['notification']['group_id'] = new_chat_id

    # 保存配置
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"✓ 已更新为: {new_chat_id}")
    print(f"✓ 配置已保存: {config_file}")

    return True

def main():
    print("="*60)
    print("更新MRobot飞书群聊ID")
    print("="*60)
    print()

    if len(sys.argv) > 1:
        # 使用命令行参数
        new_chat_id = sys.argv[1]
    else:
        # 交互式输入
        print("请输入新的群聊ID：")
        print("格式: oc_xxxxxxxxxxxxxxxxxxxx")
        new_chat_id = input("> ").strip()

    # 验证格式
    if not new_chat_id.startswith('oc_'):
        print("❌ 无效的群聊ID格式")
        print("应该以 oc_ 开头")
        return 1

    # 更新配置
    if update_chat_id(new_chat_id):
        print()
        print("✅ 更新完成！")
        print()
        print("下次运行MRobot时，将发送到新群聊")
        print()
        print("测试运行:")
        print("  python3 run_real_data.py")
        return 0
    else:
        return 1

if __name__ == "__main__":
    sys.exit(main())
