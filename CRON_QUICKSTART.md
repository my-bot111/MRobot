# MRobot 定时推送 - 快速开始

## 🎯 三步设置每日推送

### 1️⃣ 测试运行

```bash
cd ~/git/mrobot
./test_cron.sh
```

如果看到"✅ 测试成功"，继续下一步。

### 2️⃣ 安装定时任务

```bash
./setup_cron.sh
```

按提示：
- 输入推送时间（默认9:25）
- 确认安装（输入y）

### 3️⃣ 验证安装

```bash
crontab -l | grep run_real_data
```

应该看到类似这样的行：
```
25 9 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

## ✅ 完成！

MRobot现在会在每个工作日的指定时间自动推送股票推荐到飞书群。

## 📊 查看运行状态

### 查看日志
```bash
tail -f ~/git/mrobot/logs/cron.log
```

### 管理定时任务
```bash
cd ~/git/mrobot
./manage_cron.sh
```

## 🔧 修改配置

### 修改股票池
编辑 `config.json`:
```json
{
  "stock_pool": {
    "custom_stocks": ["600519", "000858", "002594", "600036", "000001"]
  }
}
```

### 修改推送时间
重新运行 `setup_cron.sh` 并输入新时间。

## ❓ 常见问题

### Q: 修改配置后需要重启定时任务吗？
A: 不需要，下次定时执行时会自动使用新配置。

### Q: 如何临时禁用推送？
A: 运行 `manage_cron.sh` 选择5移除定时任务。

### Q: 如何查看历史推送？
A: 查看 `logs/mrobot_YYYYMMDD.log` 文件。

---

详细文档请查看 `CRON_SETUP.md`
