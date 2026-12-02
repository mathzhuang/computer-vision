# HW2-1 第 3、4 题实验操作说明

`README.md` 只保留题目分析；数学答案在 `math_answers.md`。本文记录编程实验的采集要求、操作命令和结果位置。

## 当前状态

- 第 3 题程序：`q3_birdseye.py`，实现棋盘生成、相机标定、去畸变、角点或手动点对应、线性最小二乘单应估计、原图逆向采样。
- 第 4 题程序：`q4_yolo.py`，采用课程提供的 YOLOv8 / Ultralytics 路线，实现数据整理、训练和检测结果视频导出。
- 本机使用 Python 3.13，已有 CPU 版 PyTorch，未检测到 NVIDIA CUDA GPU。正式训练可能需要较长时间，也可以把代码和整理后的数据迁移到有 GPU 的机器。
- 实际作业仍需要本人相机照片、课程检测数据集和指定测试视频。`verification` 中的课程示例与人工测试素材只用于检查程序。

## 已完成的程序验证

- 几何与数据验证：8 项测试通过，覆盖四点单应估计、大坐标尺度归一化、退化点拒绝、畸变映射与 OpenCV 投影的一致性、数据路径恢复及跨集合重复图片检测。
- 课程 `monoCalib/data` 的 45 张照片完成标定，整体重投影 RMS 为 0.4725 像素。相机参数只属于这组课程示例照片。
- 课程示例鸟瞰图输出为 800 × 560，单应拟合 RMS 为 0.2661 像素，目标区域有效采样比例为 100%；已检查棋盘方格的视觉结果。
- 人工测试数据完成 YOLOv8n 的 1 epoch CPU 训练，并使用所得权重处理 12 帧软件测试视频。导出后检查确认仍为 12 帧、12 fps、128 × 96。
- 人工数据训练结果没有实际检测能力，在该测试视频中未检测到目标；该检查只证明训练、权重加载和视频读写流程能够运行，不代表课程数据集上的检测效果。

运行几何与数据测试：

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

`pytest` 是开发检查依赖，本机已有；正式使用程序无需安装。验证结果保存在 `verification/q3_course/`、`verification/q4_fixture/`。

## 运行环境

以下 PowerShell 命令均在 `HW2` 文件夹执行。已建立 `.venv`，复用本机已有 PyTorch，同时将新增依赖安装在该虚拟环境中；无需修改 PowerShell 脚本执行策略。

```powershell
# 当前环境已经完成以下安装；换机器时再执行。
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若在新机器上希望使用 CUDA，应先根据该机器的 GPU 和驱动安装对应的 PyTorch 版本，再安装其余依赖。

## 第 3 题：准备棋盘与拍摄素材

已生成的棋盘主文件为 `q3/assets/chessboard_A4.svg`，`chessboard_preview.png` 是预览图。棋盘有 **9 列 × 6 行内角点**，即 10 列 × 7 行方格；设计单格边长为 20 mm。

1. 用浏览器打开 SVG，选择 A4、横向、实际大小 / 100% 打印，关闭页眉页脚和“适合页面”等缩放选项。
2. 用尺实际测量方格尺寸。如果打印结果不是 20 mm，使用实测值作为程序的 `--square-mm` 参数。将打印纸平整固定在硬板上。
3. 使用同一手机后置相机或固定焦距相机，保持镜头、变焦倍率、分辨率、横竖方向和拍摄模式一致。尽量固定对焦，关闭会改变几何关系的自动镜头切换、透视校正或裁剪；采集之后不要另行缩放图像。
4. 拍摄约 15–25 张棋盘照片，改变距离和倾斜角度，使棋盘覆盖画面中心及边缘，保持完整棋盘清晰可见。不要只拍正对棋盘的重复照片。
5. 把标定照片放入 `q3/input/calibration/`。这些照片不能用课程相机的示例图代替。
6. 将棋盘平贴在墙面、桌面或其他物理平面上，在**同一平面**贴上或写上本人姓名。姓名不要挡住棋盘内角点。
7. 用上述同一相机设置，斜拍一张既有完整棋盘、又能看清姓名的照片，保存为 `q3/input/wall.jpg`。输出鸟瞰区域要同时包含棋盘和姓名。

需要重新生成棋盘时：

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py board --pattern 9 6 --square-mm 20
```

## 第 3 题：标定与鸟瞰图生成

先标定相机：

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py calibrate --images q3/input/calibration --pattern 9 6 --square-mm 20 --output q3/calibration
```

标定结果：

- `q3/calibration/intrinsics.json`：图像尺寸、内参矩阵 K、五个畸变参数、每张照片及整体重投影误差。
- `q3/calibration/intrinsics.md`：便于阅读和提交的参数表。
- `q3/calibration/corners/`：每张照片的角点检查图。

OpenCV 参数顺序为 `[k1, k2, p1, p2, k3]`，其中 `p1=课程 rho1`、`p2=课程 rho2`。程序使用 Chapter 10 的五参数 Brown 模型；标定图与墙面图必须具有相同分辨率。

自动检测墙面棋盘并生成鸟瞰图：

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py birdseye --image q3/input/wall.jpg --intrinsics q3/calibration/intrinsics.json --pattern 9 6 --square-mm 20 --bounds-mm -20 -20 180 120 --pixels-per-mm 4 --output q3/result
```

上述 `--bounds-mm` 仅是完整棋盘的初始范围，**需要根据姓名位置扩大**。其顺序为 `xmin ymin xmax ymax`，单位 mm；`--pixels-per-mm 4` 表示每毫米 4 像素。输出区域宽、高分别为物理宽、高乘以该比例，因此不会分别拉伸两个方向。

自动模式以检测到的第 0 个内角点为世界坐标原点，x 沿角点列方向，y 沿角点行方向。这是墙面上人为选取的二维坐标系。对称棋盘的自动编号可能相对肉眼方向旋转 180 度，应查看 `correspondences.png` 的编号再决定范围；需要完全控制方向时使用下述手动点模式。

程序按 Chapter 11 的映射顺序生成每个输出像素：

```text
鸟瞰图像素 -> P_B→W -> 墙面物理坐标 -> H_W→U -> 去畸变像素
           -> K⁻¹ -> 理想归一化坐标 -> Brown 畸变 -> K -> 原图采样位置
```

墙面到去畸变像素的单应矩阵采用归一化 DLT + SVD 求齐次线性最小二乘解。鸟瞰图到墙面的变换使用相同的 x/y 比例。最终使用 `cv2.remap(..., INTER_LINEAR)` 对原始畸变图像进行一次双线性采样；同时保存题目要求检查的去畸变图像，避免先去畸变再投影时重复插值。

生成结果：

- `q3/result/original_wall.*`：原始拍摄文件的副本。
- `q3/result/intrinsics.json`、`intrinsics.md`：相机参数。
- `q3/result/birdseye.png`：鸟瞰图。
- `q3/result/undistorted.png`：去畸变图。
- `q3/result/correspondences.png`：用于估计单应矩阵的点和编号。
- `q3/result/geometry.json`：点对应、单应矩阵、相似变换矩阵、输出比例和误差。
- `q3/result/valid_mask.png`：原图内有效采样区域，白色有效，黑色为超出原图区域。

提交前检查原图和鸟瞰图中的姓名是否清楚，平面上规则方格是否保持正方形。若整体或个别照片重投影误差较大，先检查角点定位、棋盘平整度和拍摄方式。单应拟合误差只说明点对应拟合情况，不能代替标定质量检查。

### 可选：使用已测量的墙面特征点

如果无法完整检测棋盘，可先按 `q3/world_points.example.json` 的格式填写至少四个非退化的物理平面点。示例数值必须替换为本人实际测量值，建议使用超过四个分布在目标区域内的点。

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py select --image q3/input/wall.jpg --intrinsics q3/calibration/intrinsics.json --world-points q3/world_points.example.json --output q3/points.json
```

窗口显示的是去畸变后的图像。严格按 JSON 中物理点的顺序点击对应图像点，Backspace 撤销，Enter 保存，Esc 取消；保存的坐标会转换回原图分辨率，不使用缩放显示坐标。

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py birdseye --image q3/input/wall.jpg --intrinsics q3/calibration/intrinsics.json --points q3/points.json --bounds-mm 0 0 160 100 --pixels-per-mm 4 --output q3/result_manual
```

以上范围同样只是示例，必须按实际平面范围设置。

## 第 4 题：下载课程数据与视频

采用本地课程目录中 YOLOv8 版本的数据，其内容与 YOLOv4 数据一致，只是组织形式不同。

- YOLOv8 数据集：<https://pan.baidu.com/s/1sWbVBYBrYMrQtu5huvVRoA?pwd=ewot>，提取码 `ewot`。
- 题目原始 YOLOv4 数据集（参考）：<https://pan.baidu.com/s/1caaXJcXSyBT8Ovonb_hK3g?pwd=6yyl>，提取码 `6yyl`。
- 题目指定测试视频：<https://pan.baidu.com/s/14WuGQFhIvOjWvZYW4T3hCQ?pwd=fyei>，提取码 `fyei`。

链接来源：课程 `chapter-15-YOLO/For-yolov8` 和 `For-yolov4` 数据说明，以及 `HW2-1.pdf`。目前普通请求只到达网盘提取码页，尚未取得实际下载文件。

下载并解压后，将 YOLOv8 的 `mydata` 文件夹放入 `q4/source/`，使目录为：

```text
q4/source/mydata/
    images/
    labels/
    train.txt
    val.txt
    speedbump-person.yaml
q4/source/test.mp4
```

也可以保留在其他本地目录，运行时传入真实路径。不要假设 person 和 speedbump 的类别 ID 顺序；以原始 YAML 为准。

## 第 4 题：数据整理、训练与检测

```powershell
.\.venv\Scripts\python.exe q4_yolo.py prepare --source q4/source/mydata --output q4/dataset
```

数据整理程序会保留原始训练/验证划分和原始类别顺序，修复图片列表中的旧电脑路径，检查标签和集合交叉情况，并复制生成标准 Ultralytics 目录。原始数据保持原样；需要额外磁盘空间。若旧路径只能按文件名恢复而存在同名文件，程序会要求修正路径以避免误配。

输出 `q4/dataset/data.yaml` 和 `dataset_report.json`；报告含图片数、类别标注数及原始文件到新文件的对应关系。已有输出目录不为空时会拒绝覆盖，应另选新目录。

正式训练：

```powershell
.\.venv\Scripts\python.exe q4_yolo.py train --data q4/dataset/data.yaml --model yolov8n.pt --epochs 100 --imgsz 640 --batch 8 --device cpu
```

初次运行会下载 YOLOv8n 预训练权重。它是训练起点，需在课程数据集上继续训练。可先以 1–3 个 epoch 检查数据加载，再正式训练；正式结果不能以短暂检查训练代替。有 NVIDIA GPU 时改为 `--device 0`，并按显存调整 batch。

训练结果位于命令输出的实际运行目录，首次通常是 `q4/runs/speedbump_person/`。重复训练自动产生新目录，不覆盖历史结果。关注验证集的 precision、recall、mAP 和各类别指标，检查漏检与误检后再选择合适的阈值，不使用指定测试视频反向拟合标签。

使用本次训练的 `best.pt` 处理题目视频：

```powershell
.\.venv\Scripts\python.exe q4_yolo.py detect --weights q4/runs/speedbump_person/weights/best.pt --video q4/source/test.mp4 --conf 0.25 --iou 0.45 --imgsz 640 --device cpu --output q4/result/detected.mp4
```

程序对每一帧推理并绘制类别、置信度和边界框，保留原视频帧率和分辨率，导出不含音轨的 MP4。完成后重新解码检查帧数、尺寸和帧率，再生成：

- `q4/result/detected.mp4`：第 4 题要求提交的视频。
- `q4/result/detected.preview.jpg`：检测预览帧。
- `q4/result/detected.json`：权重路径、参数、处理帧数、各类框数量及输出检查结果。

不会覆盖现有结果文件。若中途失败，保留 `.partial.mp4` 供排查；再次运行时更换输出名或自行移走该文件。

## 提交清单

第 3 题提交自己的相机内参、含本人姓名的原始平面照片和鸟瞰图。第 4 题提交课程测试视频的检测结果 MP4。不要把 `verification` 中的示例图片、人工数据或软件测试权重当成正式作业结果。
