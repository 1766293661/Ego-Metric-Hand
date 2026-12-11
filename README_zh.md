# Ego-Metric-Hand

[English](README.md) · [![测试状态](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml/badge.svg)](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml)

**以个人实测物理尺度和 MANO 手部先验为核心，在轻量级 CPU 框架下实现高精度三维手部标注，支持单目与多目第一视角视频。**

通过 MediaPipe 提取二维关键点、运动轨迹关联手部身份，再使用 PyTorch LBFGS 优化 MANO 姿态和平移，固定个人手型与物理尺度。两种输入模式均支持单手和双手；高精度对齐以可靠的二维观测和准确的相机标定为前提。

![二维关键点、三维关节和 MANO 投影对照](docs/assets/annotation_preview.gif)

[完整静态对照](docs/assets/annotation_overview.jpg) · [预览视频](docs/assets/annotation_preview.mp4)

![双手标注局部效果](docs/assets/hand_detail.jpg)

展示素材为选取的标注结果，预览经过裁剪或缩小；正式视频保留原始尺寸与帧数。详见[素材说明](docs/assets/README.md)。

## 标注效果对照

[![ViDiHand2 与 Ego-Metric-Hand 的关节和 MANO 手部对照](docs/assets/vidihand2_comparison_detail.jpg)](docs/assets/vidihand2_comparison.mp4)

**左侧：ViDiHand2；右侧：Ego-Metric-Hand。** 上排为关节投影，下排为 MANO 网格，同一动作片段按画面内容对齐。

[播放完整 7.5 秒对比视频](docs/assets/vidihand2_comparison.mp4) · [查看完整画面截图](docs/assets/vidihand2_comparison_overview.jpg)

## 实验结果

2026 年 12 月 9—10 日的研究实验，验证了个人先验的定位收益与准确二维观测下的拟合能力：

| 实验条件 | 绝对 MPJPE ↓ |
|---|---|
| HOT3D，211 个 Normal 手帧，全部 Normal 视角：通用 β → 个人标注 β | 44.85 → **28.33 mm**（降低 36.8%） |
| HOT3D，同一批 211 手帧、同一 Normal 单相机：个人标定几何方案 / WiLoR 网络相机输出 | **30.93 / 58.82 mm**（降低 47.4%） |
| ARCTIC / H2O，GT 二维输入＋固定个人 β，108 / 305 手帧 | **4.54 / 1.02 mm** |

以上均为**条件实验**：实际检测下的三维精度只统计预先冻结、由 GT 辅助核查的 MediaPipe Normal 子集，异常观测仍计入质量与覆盖率。HOT3D 使用个人标注 β 这一额外信息及公开训练片段。GT2D 控制保留了左手 β 的小幅既有近似，验证的是拟合能力，不代表 MediaPipe 端到端精度，也不与 RGB 模型直接排名。遮挡和掌部定位仍是当前前端的限制。

[完整协议、覆盖范围、β／scale 核算、局限与结果数据](docs/experiments_zh.md) · [English](docs/experiments.md)

## 技术亮点

- **个人物理先验。** 左右手分别固定 β 与实测全局尺度，保持整段视频的手型和骨骼尺寸一致。MANO/LBFGS 结合鲁棒重投影、手腕锚点、统计姿态先验与时序约束进行拟合。
- **轻量 CPU 管线。** MediaPipe 推理、逐帧解码、滑动窗口优化和分块存储控制内存占用，可调整相机与手部并行数。
- **单目射线与物理尺寸初始化。** 利用标定后的关节射线和固定 MANO 掌部几何，通过 PnP 与物理距离拟合初始化深度和朝向。
- **多目联合几何约束。** 同步相机共同重投影同一份三维姿态，结合极线一致性检查和深度不确定性评估，降低错误对应与不可靠三角化的影响。
- **相机适配与身份连续性。** 在原始图像上检测，按普通镜头或鱼眼模型将像素点转换到 `new_K` 对应空间；通过轨迹关联左右手，多目额外支持跨视角关联和可选漏检重检。
- **时序连续与来源记录。** 使用旋转、关节加速度约束和最终三维平滑；内部缺口采用三次样条平移插值、SLERP 旋转插值，首尾不外推，区分真实观测与插值结果。
- **自动质量检查。** 拟合前检查观测覆盖率、缺口与几何一致性，质量不足时只输出二维预览和原因日志。

| 模式 | 输入要求 | 配置入口 |
|---|---|---|
| 单目 | 一路视频、相机内参与畸变参数、个人手部标定 | [monocular.json](configs/monocular.json) |
| 多目 | 至少两路同步视频、各相机内参与畸变参数、统一外参、个人手部标定 | [multiview.json](configs/multiview.json) |

![处理流程](docs/assets/pipeline_overview.svg)

## 已测试设备

已在 **Windows 11、Intel Core i5-10400（2.90 GHz）、16 GB DDR4-2666 内存、Intel UHD Graphics 630 核显** 的设备上测试，确认可以正常运行，无需 NVIDIA 显卡。建议使用这一配置或性能相当及以上的设备。处理速度取决于视频大小、重检次数与拟合设置，不代表实时处理。

## 一、安装与激活

### 首次使用：安装依赖

在 Windows PowerShell 中执行：

```powershell
git clone https://github.com/1766293661/Ego-Metric-Hand.git ego_hand_calibration
cd ego_hand_calibration
uv sync --locked --python 3.10
uv sync --project environments/mediapipe --locked --python 3.12
```

主程序与 MediaPipe 使用独立环境，程序会自动发现 MediaPipe 的解释器。

### 已安装依赖：激活环境

```powershell
cd path\to\ego_hand_calibration
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& .\.venv\Scripts\Activate.ps1
```

Linux/macOS 使用 `source .venv/bin/activate`。不激活时，可将后文的 `python` 替换为 `uv run --locked python`。

下载官方 MediaPipe 模型，脚本会校验 SHA256：

```bash
python scripts/download_models.py
```

从 [MANO 官网](https://mano.is.tue.mpg.de/)取得对应模型，放到 `models/mano/MANO_RIGHT.pkl` 和 `models/mano/MANO_LEFT.pkl`。单手标注只需对应侧模型，也可通过 `--mano-model right=... --mano-model left=...` 指定路径。

WiLoR 仅用于可选的照片 β 估计；已有 β 和尺度时可直接导入。照片方式需另外准备 [WiLoR 代码与资产](https://github.com/rolpotamias/WiLoR)，详见[标定指南](docs/calibration_zh.md)。

## 二、人员标定

每位采集员的左右手分别标定一次，同一份人员档案可供单目与多目模式复用。

![双手与直尺标定示意](docs/assets/calibration_setup.svg)

| 已有材料 | 配置模板 |
|---|---|
| 每只手的 β 和全局尺度 | [参数导入](configs/calibration/subject.example.json) |
| 每只手的 β 和实测 MCP5–MCP17 宽度 | [物理尺度标定](configs/calibration/subject.metric.example.json) |
| 清晰照片与已核验的直尺参照 | [照片标定，需可选 WiLoR](configs/calibration/subject.photos.example.json) |

将对应模板复制到 `configs/local/`，修改人员 ID 和示例数据。已有参数时，一步登记：

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject example_person --hands both --calibration-config configs/local/example_person.parameters.json
```

结果保存到 `calibration/subjects/example_person/`，包含 `right.json`、`left.json`、`subject.json`。使用 `--hands right`、`left` 或 `both` 选择侧别，替换已有档案需加 `--overwrite-calibration`。模板中的零 β 和 `scale=1` 是占位值，必须替换为个人标定数据。

照片标定时，手与尺尽量共面、手指自然分开，尺子可以斜放。平面单应性需要至少四组非共线的像素/毫米对应点和直尺实际尺寸。该方式需核验对应点并显式配置 WiLoR 环境；完整命令、路径规则与结果检查见[标定指南](docs/calibration_zh.md)。

## 三、开始标注

以下命令均在项目根目录运行。先在所选 JSON 中配置输入路径、人员 ID、相机标定与模型路径；命令行参数可覆盖 JSON。

### 单目视频

编辑 [configs/monocular.json](configs/monocular.json)，然后运行：

```bash
python run_pipeline.py --config configs/monocular.json --subject example_person --hands both
```

仅选择一路相机，按[相机格式示例](configs/cameras/monocular.example.json)填入真实 `K`、`D`、镜头模型与分辨率。外参为相机自身坐标系的单位阵；没有采集时间戳时记录基于视频帧率的时间轴。单目深度与遮挡姿态仍依赖物理和姿态先验。

### 多目同步视频

至少准备两路同步视频，每帧提供一个整数纳秒采集时间戳：

```text
data/multiview/recording01/
├── cam0.mp4
├── cam0.txt
├── cam1.mp4
└── cam1.txt
```

编辑 [configs/multiview.json](configs/multiview.json)，填入真实[相机标定](configs/cameras/multiview.example.json)，然后运行：

```bash
python run_pipeline.py --config configs/multiview.json --subject example_person --hands both
```

外参约定为 `X_camera = R_camera_reference × X_reference + t_camera_reference`，平移单位为米，参考相机使用单位阵。多目需要真实采集时间戳与物理相机基线。支持 `camera/cam0/cam0.mp4` 等布局，相机 ID 可使用 `cam0` 或 `m00`～`m04`。

### 参数与性能设置

两种模式均支持 `--hands right`、`--hands left`、`--hands both`。双手模式需要独立的左右手标定和 MANO 模型。

| 配置项 / 命令行 | 作用 |
|---|---|
| `input_mode` / `--mode` | `mono`、`multiview` 或 `auto` |
| `input_path` / `--input` | 视频、录制目录或录制父目录 |
| `camera_ids` / `--cameras` | 参与拟合的相机 |
| `calibration_path` / `--camera-calibration` | 相机内参、畸变与外参 |
| `reference_camera_id` / `--reference-camera` | 同步参考时间轴 |
| `display_camera_id` / `--display-camera` | 三份输出视频的展示视角 |
| `subject_id` / `--subject` | 人员标定档案 |
| `hands` / `--hands` | `right`、`left` 或 `both` |
| `output_dir` / `--output` | 输出根目录 |
| `workers` / `--workers` | 相机提取并行数 |
| `recovery.workers` | 漏检重检并行数 |
| `optimizer.hand_workers` / `--hand-workers` | 手部拟合并行数，1 或 2 |
| `optimizer.threads` / `--optimizer-threads` | 每个拟合进程的数值线程数 |
| `mediapipe.min_*_confidence` | 检测、存在与追踪阈值 |
| `quality_gate` | 最低观测覆盖率、最长缺口等 |
| `run_tag` / `--run-tag` | 不同参数方案的独立缓存 |

去畸变、二维提取和最终三维平滑默认开启。为日常操作预留资源，可使用：

```json
{
  "workers": 1,
  "batch_workers": 1,
  "recovery": {"workers": 1},
  "optimizer": {"hand_workers": 1, "threads": 2}
}
```

全量运行前可先检查短片段：

```bash
python run_pipeline.py --config configs/monocular.json --stage extract --max-frames 120
python run_pipeline.py --help
```

## 四、输出结果

单目与多目均只输出一份二维、一份关节、一份 MANO 视频。多目使用全部选中相机共同拟合，由 `display_camera_id` 选择展示视角。

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
├── ego01_joint.mp4
├── ego01_mano.mp4
├── ego01.log
├── 位姿记录/          poses.npz / poses.jsonl / metadata.json
└── video/             去畸变视频 / 更新后的相机参数
```

二维视频展示检测观测，关节与 MANO 视频展示三维拟合投影。三维坐标单位为米，MANO 轴角单位为弧度；内部插值单独标记，首尾不外推。

二维质量不足时，仅输出 `ego01_2d.mp4` 和 `ego01.log`，原因记录于日志及 `.cache/runs/.../2d_quality.json`。输入录制父目录时，按文件夹名称排序，依次输出 `ego01`、`ego02` 等。

## 开发与许可证

核心模块位于 `src/ego_hand_pipeline/`，配置模板位于 `configs/`，工具脚本位于 `scripts/`，测试位于 `tests/`。

```bash
python -m unittest discover -s tests -v
```

默认测试使用合成数据；真实模型测试需设置 `EGO_HAND_TEST_ASSETS`。路径配置与重构约定见[路径指南](docs/path_portability_zh.md)。

原创代码采用 [MIT 许可证](LICENSE)。MANO、WiLoR 等依赖遵循各自条款，仓库不分发受限权重、私人视频或人员标定档案。详见[第三方依赖声明](THIRD_PARTY.md)。
