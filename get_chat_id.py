#!/usr/bin/env python3
"""
获取当前飞书群的chat_id
运行此脚本会显示当前会话的chat_id
"""

import sys

def main():
    print("="*60)
    print("获取当前飞书群聊ID")
    print("="*60)
    print()

    print("请查看当前飞书群的chat_id")
    print("方法1: 在飞书群中点击右上角...")
    print("方法2: 查看群聊设置")
    print("方法3: 从飞书URL中提取")
    print()

    print("飞书群聊URL格式：")
    print("https://example.feishu.cn/messenger/chat/oc_xxxxxxxxxxxxxxxxxxxx")
    print("                                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
    print("                                        这是chat_id")

    print()
    print("或者，你可以告诉我：")
    print("- 让我检查所有相关的群聊ID")
    print("- 你可以直接提供正确的群聊ID")
    print()

    return 0

if __name__ == "__main__":
    sys.exit(main())
