# 第 4 题远程 GPU 训练

## 实例建议

- 单张 NVIDIA GPU 即可。8 GB 显存可尝试 batch 8；12 GB 以上推荐 batch 16，24 GB 的 RTX 3090/4090 也适合。
- Linux + 官方 PyTorch/CUDA 镜像，Python 3.10 或更新版本。
- 建议至少 30 GB 可用磁盘，便于放原始数据、整理后的副本、权重及训练记录。
- 优先选择能访问 Python 包源和 GitHub 权重下载的镜像；否则需预先上传依赖和预训练权重。

租好后需要提供 SSH 主机地址、端口、用户名及本机已有密钥路径，或平台的连接说明。如果平台需要密码，在本机建立认证或使用 SSH 密钥即可，无需把密码写入作业文件。

## 当前素材检查

已发现视频 `q4/source/sptest-video(1).mp4`：1920 × 1080，316 帧，约 30 fps，约 10.53 秒。

2026-12-01 检查通过：YOLOv4 格式的 `mydata/img` 含 11724 张图片及 11724 份同名标注，与网盘完整清单逐项、逐文件大小一致。全部图片可解码、标注格式有效；训练 9380 张、验证 2344 张，无缺项。详情见 `q4/data_audit.json`。

已转换生成本机训练目录 `q4/dataset`，保留原始划分和类别顺序：0=person、1=speedbump。原始数据未修改。远程程序支持自动识别 YOLOv4 的 `img` + `obj.names` 格式，以及 YOLOv8 的 `images` + `labels` + YAML 格式。

## 上传与运行

保留本地完整作业和原始数据，向远程实例上传以下文件，并保持相对目录结构：

```text
HW2/
  requirements.txt
  q4_yolo.py
  q4/
    remote_train.sh
    source/
      sptest-video(1).mp4
      mydata/
        img/                 # 图片与同名 .txt 标注一起存放
        obj.names
        speedbump-person.data
        train.txt
        val.txt
```

也可以只上传已经整理好的 `q4/dataset/`、测试视频和训练脚本，避免重复上传原始图片；脚本会自动将 `data.yaml` 中的 `path` 改为远程实例上的实际路径。已有的 `yolov8n.pt` 可以放在 `HW2/` 下，避免再次下载。

不要上传 Windows `.venv`。远程使用支持 CUDA 的 Python 环境。

在远程的 HW2 目录运行：

```bash
bash q4/remote_train.sh
```

脚本检查 CUDA，安装依赖，校验并整理数据，使用 YOLOv8n 预训练权重进行最多 100 epoch 的训练，并启用验证集早停。完成后自动使用 `best.pt` 处理完整指定视频，重新解码验证输出。每次运行使用带时间的目录名，保存训练和推理日志。

需要降低显存占用时：

```bash
BATCH=8 bash q4/remote_train.sh
```

RTX 3090 可先使用 `BATCH=32 WORKERS=8 bash q4/remote_train.sh`；`WORKERS` 控制并行数据加载进程数。脚本默认 batch 为 16，workers 为 8。

后台启动脚本会定期写入 `q4/remote_job/status.json` 和完整日志。使用下面的命令可让训练在 SSH 断开后继续：

```bash
cd /root/HW2
mkdir -p q4/remote_job
nohup env BATCH=32 WORKERS=8 SHUTDOWN_DELAY_SECONDS=300 \
  /root/hw2-gpu-env/bin/python -u q4/remote_background.py \
  > q4/remote_job/supervisor.log 2>&1 < /dev/null &
```

训练与视频检测完成后会把权重、指标、日志、脚本和检测视频打包到 `q4/archives/`，随后等待 5 分钟并调用恒源云镜像提供的 `/usr/local/bin/shutdown` 关机，按量实例进入关机状态后停止实例费用。归档留在实例系统盘，可在 10 天内重新开机取回；未自动上传至个人数据。`/hy-tmp` 关机超过 24 小时会被清除，因此归档不放在该临时盘。

本机 `q4/remote_monitor.py` 使用专用 SSH 密钥轮询进度，将状态保存到本机 `q4/remote_job/`；发现归档完成后，会自动下载至本机 `q4/archives/`，核验 SHA-256，并提取训练结果与检测视频。监控期间本机需要保持运行和联网。远程自动关机不依赖本机监控程序。连接配置在 `q4/remote_connection.json`，其中不保存密码。

平台依据：[训练结束后关机](https://www.gpushare.com/docs/best_practices/train/#upload)、[关机与自动释放](https://www.gpushare.com/docs/instance/manage/#_3)、[临时盘保留时间](https://www.gpushare.com/docs/product/price/#_2)。

不希望训练结束后自动关机时，可设置 `AUTO_SHUTDOWN=0`；如需调整等待时间，可设置 `SHUTDOWN_DELAY_SECONDS=600`（秒）。

## 验收

- 检查训练与验证标签确实含 person 和 speedbump，保留课程 YAML 的原始 ID 顺序。
- 检查验证集指标、训练曲线、各类预测样例；记录漏检和误检，不能仅以脚本退出成功判断效果。
- 检查指定视频中实际目标的框和类别，输出应保持 316 帧及原始尺寸和帧率。
- 最终提交检测视频；保留权重与报告以便复现。正式训练未完成前，不把软件验证权重当作正式权重。
