# 目标检测数据集工具箱

这是一套面向目标检测数据集构建的命令行工具，覆盖视频抽帧、图片抽样与重命名、LabelMe/YOLO/Pascal VOC 格式转换、训练集划分以及模型辅助预标注。

> 本仓库包含通用数据处理代码和一组五分类示例数据，不包含私有训练数据集、模型权重和任务控制代码。

## 功能概览

- 从单个或多个视频批量抽帧
- 按固定随机种子抽取图片
- 从每个末级目录分别抽取样本
- 批量重命名图片
- 划分 LabelMe 训练集与验证集
- LabelMe 矩形标注转 YOLO TXT
- YOLO 预测结果转可编辑的 LabelMe JSON
- LabelMe 标注转 Pascal VOC XML
- 成对重命名 VOC 图片与 XML，并同步更新 XML 字段

## 推荐工作流

```text
视频或原始图片
  ↓
抽帧、抽样与重命名
  ↓
人工标注少量初始数据
  ↓
LabelMe JSON → YOLO TXT
  ↓
训练初始 YOLO 模型
  ↓
对未标注图片批量预测
  ↓
YOLO TXT → LabelMe JSON
  ↓
人工检查与修正
  ↓
导出 YOLO 或 Pascal VOC 数据集
```

该流程属于“人在回路”的模型辅助标注。模型预测只作为预标注，必须经过人工检查后才能作为可靠的训练标签。

## 1. 安装

建议使用 Python 3.10 或更高版本。

```powershell
# 克隆仓库
 git clone https://github.com/qkgao-silas/object-detection-dataset-toolkit.git
 cd object-detection-dataset-toolkit

# 创建虚拟环境
python -m venv .venv

# Windows PowerShell 激活
.\.venv\Scripts\Activate.ps1

# 安装依赖
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如需使用 LabelMe 人工修正标注：

```powershell
pip install labelme
labelme
```

PowerShell 若阻止虚拟环境激活，可在当前用户范围执行一次：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 2. 视频抽帧

```powershell
python scripts\extract_frames.py `
  --input-dir data\videos `
  --output-dir outputs\frames `
  --every-n 5 `
  --prefix frame `
  --clear-output
```

常用参数：

- `--every-n 5`：每 5 帧保存一张；
- `--target-fps 2`：按约每秒 2 张抽取，优先级高于 `--every-n`；
- `--resize 640 480`：保存前缩放；
- `--recursive`：递归扫描子目录；
- `--dry-run`：只预览，不写入文件。

## 3. 随机抽取图片

```powershell
python scripts\sample_images.py `
  --input-dir outputs\frames `
  --output-dir outputs\sampled `
  --count 500 `
  --seed 42 `
  --clear-output
```

固定 `--seed` 后可以复现相同的抽样结果。

## 4. 从每个末级目录抽样

```powershell
python scripts\sample_by_folder.py `
  --input-root data\raw_dataset `
  --output-dir outputs\unlabeled `
  --count-per-leaf 100 `
  --seed 42 `
  --on-duplicate suffix `
  --clear-output
```

不填写 `--count-per-leaf` 时，会复制全部图片。脚本会生成 `sample_manifest.csv`，记录每张图片的来源。

## 5. 批量重命名图片

```powershell
python scripts\rename_images.py `
  --input-dir outputs\sampled `
  --output-dir outputs\renamed `
  --prefix train `
  --digits 5 `
  --start-index 1 `
  --clear-output
```

输出示例：

```text
train_00001.jpg
train_00002.jpg
train_00003.jpg
```

脚本默认复制到新目录，不会原地修改源文件。

## 6. 划分 LabelMe 数据集

输入目录中，图片和 JSON 应同名：

```text
data\labelme_all\
├── image_0001.jpg
├── image_0001.json
├── image_0002.jpg
└── image_0002.json
```

执行：

```powershell
python scripts\split_labelme_dataset.py `
  --input-dir data\labelme_all `
  --train-dir data\labelme\train `
  --val-dir data\labelme\val `
  --val-ratio 0.2 `
  --seed 42 `
  --clear-output
```

背景图片没有 JSON 时，可增加：

```text
--allow-missing-json
```

## 7. LabelMe 转 YOLO

```powershell
python scripts\labelme_to_yolo.py `
  --project-root . `
  --labelme-root data\labelme `
  --yolo-root outputs\yolo `
  --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green `
  --clear-output
```

输入结构：

```text
data\labelme\
├── train\
└── val\
```

输出结构：

```text
outputs\yolo\
├── images\train\
├── images\val\
├── labels\train\
├── labels\val\
└── data.yaml
```

没有同名 JSON 的图片默认作为背景样本，并生成空 TXT。使用 `--skip-images-without-json` 可跳过这些图片。

## 8. 训练 YOLO 模型

PowerShell 中可执行：

```powershell
yolo detect train `
  model=yolo11n.pt `
  data=outputs/yolo/data.yaml `
  imgsz=640 `
  epochs=100 `
  batch=8 `
  device=0 `
  name=baseline
```

没有 NVIDIA GPU 时，可使用 `device=cpu`，同时适当减小 `batch`。

## 9. 生成预标注

```powershell
yolo detect predict `
  model=runs/detect/baseline/weights/best.pt `
  source=data/unlabeled `
  imgsz=640 `
  conf=0.5 `
  save_txt=True `
  save_conf=True `
  name=prelabel
```

## 10. YOLO 预测结果转 LabelMe

```powershell
python scripts\yolo_to_labelme.py `
  --images data\unlabeled `
  --labels runs\detect\prelabel\labels `
  --out-dir outputs\labelme_review `
  --data-yaml outputs\yolo\data.yaml `
  --keep-confidence `
  --clear-output
```

随后使用 LabelMe 打开 `outputs\labelme_review`，检查：

- 漏检；
- 误检；
- 类别错误；
- 边界框偏差。

## 11. LabelMe 转 Pascal VOC

```powershell
python scripts\labelme_to_voc.py `
  --input-dir outputs\labelme_review `
  --output-root outputs\voc `
  --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green `
  --clear-output
```

输出结构：

```text
outputs\voc\
├── JPEGImages\
└── Annotations\
```

## 12. 重命名 Pascal VOC 数据集

```powershell
python scripts\rename_voc_dataset.py `
  --input-root outputs\voc `
  --output-root outputs\voc_renamed `
  --prefix train `
  --digits 5 `
  --clear-output
```

图片和 XML 会成对重命名，同时更新 XML 中的 `folder`、`filename` 和 `path` 字段。

## 脚本说明

| 脚本 | 用途 |
|---|---|
| `extract_frames.py` | 视频抽帧 |
| `sample_images.py` | 随机抽取图片 |
| `sample_by_folder.py` | 从每个末级目录抽样 |
| `rename_images.py` | 批量顺序重命名图片 |
| `split_labelme_dataset.py` | 划分 LabelMe 训练集和验证集 |
| `labelme_to_yolo.py` | LabelMe 矩形框转 YOLO TXT |
| `yolo_to_labelme.py` | YOLO 预测结果转 LabelMe JSON |
| `labelme_to_voc.py` | LabelMe 矩形框转 VOC XML |
| `rename_voc_dataset.py` | 成对重命名 VOC 图片与 XML |

## 使用安全提示

- 大批量操作前先使用 `--dry-run`；
- `--clear-output` 会清空输出目录中的已有内容；
- 处理前备份原始数据集；
- 不要将私有数据集、模型权重、账号密钥或绝对本地路径提交到公开仓库；
- 模型生成的是预标注，不是已验证的真实标签。

## License

MIT License

## 12. 随仓库提供的示例

`examples/` 目录提供了一张 320 × 240 的示例图片，并分别给出 LabelMe、YOLO 和 Pascal VOC 三种标注格式。五个类别为：

```text
bear_white
bear_brown
sandbag_lightblue
sandbag_red
tennis_green
```

可按照 [`examples/README.md`](examples/README.md) 中的命令直接验证格式转换结果。

![五分类示例图片](examples/images/example.jpg)
