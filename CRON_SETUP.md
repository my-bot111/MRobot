# MRobot 定时推送配置

## 📋 概述

设置MRobot每天自动运行，分析股票并发送推荐到飞书群。

## 🚀 快速开始

### 方式一：自动设置（推荐）

```bash
cd ~/git/mrobot
./setup_cron.sh
```

按提示输入推送时间（默认：9:25），确认安装即可。

### 方式二：手动设置

```bash
# 编辑crontab
crontab -e

# 添加以下行（每天9:25运行）
25 9 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

保存并退出。

## 🔍 测试定时任务

在安装定时任务前，建议先测试：

```bash
cd ~/git/mrobot
./test_cron.sh
```

如果测试成功，定时任务应该可以正常工作。

## 📊 查看日志

### 查看最近日志
```bash
cd ~/git/mrobot
./manage_cron.sh
# 选择 1
```

或直接查看：
```bash
tail -20 logs/cron.log
```

### 实时查看日志
```bash
tail -f logs/cron.log
```

## 🗑️ 管理定时任务

### 查看当前任务
```bash
cd ~/git/mrobot
./manage_cron.sh
# 选择 4
```

或直接查看：
```bash
crontab -l | grep run_real_data
```

### 移除定时任务
```bash
cd ~/git/mrobot
./manage_cron.sh
# 选择 5
```

或手动编辑：
```bash
crontab -e
# 删除MRobot相关的行
```

### 清理旧日志
```bash
cd ~/git/mrobot
./manage_cron.sh
# 选择 3
```

## ⏰ 推送时间建议

### 常用时间
- **9:25** - 股市开盘前5分钟（推荐）
- **9:30** - 股市开盘时
- **15:05** - 股市收盘后5分钟
- **8:50** - 开盘前10分钟（最早）

### 工作日
默认设置只在周一到周五运行（1-5）：
```bash
25 9 * * 1-5 ...
```

如果要在周末也运行，将`1-5`改为`*`：
```bash
25 9 * * * ...
```

## 📁 文件说明

### 配置文件
- `config.json` - MRobot配置
  - `stock_pool.custom_stocks` - 股票池
  - `screener.min_score` - 最低评分
  - `screener.filters` - 筛选条件

### 脚本文件
- `setup_cron.sh` - 设置定时任务
- `test_cron.sh` - 测试定时任务
- `manage_cron.sh` - 管理定时任务和日志
- `run_real_data.py` - 运行MRobot（真实数据）

### 日志文件
- `logs/mrobot_YYYYMMDD.log` - 每日运行日志
- `logs/cron.log` - cron定时任务日志

## 🔧 故障排查

### 问题1: 定时任务未执行

**检查crontab：**
```bash
crontab -l
```

**检查日志：**
```bash
tail -50 logs/cron.log
```

**常见原因：**
1. crontab未正确保存
2. 虚拟环境路径错误
3. Python脚本有错误

### 问题2: 数据获取失败

**检查akshare：**
```bash
source venv/bin/activate
python3 -c "import akshare as ak; print(ak.__version__)"
```

**检查网络：**
```bash
ping www.akshare.xyz
```

**重试运行：**
```bash
./test_cron.sh
```

### 问题3: 飞书通知未发送

**检查配置：**
```bash
cat config.json | grep notification
```

**检查OpenClaw状态：**
```bash
openclaw status
```

**手动测试发送：**
```bash
cd ~/git/mrobot
source venv/bin/activate
python3 run_real_data.py
```

## 📊 性能优化

### 加速数据获取
```json
// config.json
{
  "predictor": {
    "lookback_days": 30  // 减少到30天
  },
  "data": {
    "cache_days": 30
  }
}
```

### 减少股票池
```json
{
  "stock_pool": {
    "custom_stocks": ["600519", "000858"]  // 只关注几只
  }
}
```

### 提高筛选阈值
```json
{
  "screener": {
    "min_score": 0.5,  // 提高到50%
    "max_stocks": 3   // 只推荐TOP3
  }
}
```

## 📱 多渠道推送

### 除了飞书，还可以添加：

#### 微信推送
使用Server酱：
```python
import requests

def send_wechat(title, content):
    url = f"https://sctapi.ftqq.com/{SCKEY}.send"
    data = {"title": title, "desp": content}
    requests.post(url, json=data)
```

#### 邮件推送
```python
import smtplib
from email.mime.text import MIMEText

def send_email(subject, body):
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = FROM_EMAIL
    msg['To'] = TO_EMAIL

    smtp = smtplib.SMTP('smtp.gmail.com', 587)
    smtp.send_message(msg)
    smtp.quit()
```

#### 钉钉推送
```python
import requests

def send_dingtalk(content):
    url = f"https://oapi.dingtalk.com/robot/send?access_token={TOKEN}"
    data = {"msgtype": "text", "text": {"content": content}}
    requests.post(url, json=data)
```

## 🎯 定时任务示例

### 示例1: 每天9:25推送（默认）
```bash
25 9 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

### 示例2: 每天早晚各推送一次
```bash
# 早上9:25
25 9 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1

# 晚上20:00
0 20 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

### 示例3: 每2小时推送一次（测试用）
```bash
0 */2 * * 1-5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

### 示例4: 只在周一和周五推送
```bash
25 9 * * 1,5 cd ~/git/mrobot && source venv/bin/activate && python3 run_real_data.py >> logs/cron.log 2>&1
```

## 🔐 安全建议

1. **限制cron权限**
   - 只给必要的执行权限
   - 定期审查crontab

2. **日志管理**
   - 定期清理旧日志
   - 避免磁盘空间耗尽

3. **错误处理**
   - 设置最大重试次数
   - 避免无限循环

4. **监控告警**
   - 监控任务执行状态
   - 异常时及时通知

## 📚 相关文档

- [MRobot项目README](README.md)
- [配置说明](config.json)
- [HEARTBEAT配置](../.openclaw/workspace/HEARTBEAT.md)

## 💡 最佳实践

1. **先测试，再上线**
   - 使用test_cron.sh验证
   - 检查日志输出

2. **合理设置时间**
   - 避免高峰时段
   - 考虑数据更新时间

3. **监控执行状态**
   - 定期查看日志
   - 关注错误和异常

4. **备份配置**
   - 备份config.json
   - 保存crontab配置

5. **逐步优化**
   - 根据实际效果调整参数
   - 持续改进推荐质量

---

**设置完成后，MRobot将每天自动推送股票推荐到飞书群！** 🚀
