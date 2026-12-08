# Ego-Metric-Hand

[English](README.md)

[![测试状态](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml/badge.svg)](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml)

**以个人实测物理尺度和 MANO 手部先验为核心，在轻量级 CPU 框架下实现高精度三维手部标注，支持单目与多目第一视角视频。**

本项目支持单目和多目输入，两种模式均可标注单手或双手，采用 **MediaPipe 二维提取 → 手部轨迹与身份关联 → 固定个人手型与物理尺度 → MANO/LBFGS 三维拟合** 的处理流程。左右手分别标定；多目模式额外使用跨视角身份关联与联合重投影约束。

在 **二维观测可靠、相机标定准确** 的情况下，个人手型、真实尺度与相机几何共同约束三维姿态，可获得贴合图像、骨骼比例一致的高精度标注。单目利用标定后的关节射线与固定 MANO 掌部几何初始化深度和朝向；多目进一步利用三角化与其他视角的观测约束空间位置、补充遮挡信息。

目前尚无统一真值基准支持“毫米级精度”或“超过某商业系统”等结论；最终质量取决于二维观测、同步与标定质量。

| 输入模式 | 需要准备 | 三维拟合依据 | 使用入口 |
|---|---|---|---|
| 单目 | 一路视频、相机内参与畸变参数、个人手部标定；无需多相机设备或跨相机同步 | 关节射线、固定物理尺度、MANO 手型与姿态先验、时序连续性；深度与遮挡姿态仍存在歧义 | [单目用法](#单目视频) · [配置文件](configs/monocular.json) |
| 多目 | 至少两路同步视频、各相机内参与畸变参数、统一外参、个人手部标定 | 跨视角联合重投影与几何初始化；效果受同步、基线及检测质量影响 | [多目用法](#多目同步视频) · [配置文件](configs/multiview.json) |

![三秒动图：二维关键点、三维关节和 MANO 投影对照](docs/assets/annotation_preview.gif)

[查看完整静态对照图](docs/assets/annotation_overview.jpg) · [播放预览视频](docs/assets/annotation_preview.mp4)

![双手局部效果对照](docs/assets/hand_detail.jpg)

展示素材来自多目管线的精选预测结果，并非人工真值。局部图经过裁剪，短视频为文档预览缩小尺寸、降低帧率；正式输出保留原始尺寸与帧数。详见[素材说明](docs/assets/README.md)。

## 项目特点

- **轻量，普通 CPU 可运行。** 使用官方 MediaPipe 推理和固定形状 MANO 优化，不要求大显存或大型视觉模型；相机提取、漏检重检和双手拟合可分别并行。
- **流式处理，控制内存占用。** 逐帧解码、滑动窗口优化、分块写入，不把整个视频一次读入内存。
- **将个人物理先验用于高精度拟合。** 每只手独立固定 10 维 β 和全局尺度 `scale`，通过 PyTorch LBFGS 优化姿态与平移，结合像素重投影、姿态先验和时序约束，减少逐帧手型及骨骼尺度变化。
- **一路标定视频即可进行单目标注。** 支持单手与双手，无需多相机设备；结合关节射线和固定手部物理尺寸初始化深度与掌面朝向，再进行重投影、姿态先验和时序拟合。单目深度仍是估计值。
- **多目联合约束同一份三维姿态。** 同步观测与真实物理外参共同约束每只手；相机基线较短或观测冲突时，通过独立几何检查与深度不确定性指导初始化。
- **普通镜头和鱼眼可以混用。** 分别处理 Brown/OpenCV 与等距鱼眼模型；在原始图像上检测，再将观测点转换到 `new_K` 对应的去畸变坐标，不额外引入虚拟相机旋转。
- **保持左右手身份连续。** 单目使用运动轨迹关联左右手，多目进一步结合同步几何建立跨相机身份关联，不只依赖逐帧侧别标签。原始视频检测与当前帧图像重检分开记录；恢复阶段只补缺失观测，不把插值当作检测结果。
- **二维质量不足时及时停止。** 检查有效观测、内部缺口、骨架塌缩和几何一致性；不满足条件时，仅输出二维视频与原因日志，跳过三维拟合。

## 处理流程

![相机观测与个人标定到关节和 MANO 标注的处理流程](docs/assets/pipeline_overview.svg)

优化过程中，个人 β 与物理尺度保持固定，只求解姿态和平移。缺失或不一致的二维观测会明确记录；质量检查不通过时，在三维拟合前停止。单目流程使用尺度和姿态先验，不进行多目三角化。

## 与 ViDiHand2 的对比

**本方案的核心差异是面向采集员的物理尺度标定：** 将真实测量尺寸直接用于约束模型尺度。在标定准确、二维观测可靠的受控采集场景中，这为高精度标注提供了明确的个体物理参照。

| 维度 | Ego-Metric-Hand | ViDiHand2 |
|---|---|---|
| 物理尺度与精度 | 每只手独立标定 β 与实测尺度并固定，多目几何进一步约束空间位置；测量和二维误差仍会影响姿态精度 | 估计片段级 MANO 手型并通过几何求解空间位置，无需逐人直尺标定 |
| 泛化与部署前提 | 支持单目、多目；最强尺度约束来自已标定人员及同步标定多目，新采集员需要独立档案 | 输入单目视频与相机内参，不要求同步多目 |
| 遮挡与时序 | 轨迹关联、当前帧重检、时序约束和有限区间插值依赖有效观测；长时间缺失可能触发拒绝标注 | 利用学习到的视频先验、时序上下文与置信度门控融合处理遮挡和出画 |
| 工程与算力 | 标注流程可在 CPU 上流式运行，并行数可调；可选 WiLoR 标定较重，实际速度受拟合和重检开销影响 | 当前官方实现要求 CUDA；论文所用 A100 是测速硬件，并非声明的最低配置 |

ViDiHand2 也使用几何约束，不能简单归类为纯深度回归。作者报告 A100-SXM4-80GB 上 **57.23 FPS**、**14.79 GiB 峰值显存**，计时不含解码、读写、模型加载、预热和 SLAM。来源：[论文第 3.1 节与附录 F](https://arxiv.org/html/2611.30597v2)、[官方 CUDA 推理实现](https://github.com/NTUYWANG103/ViDiHand/blob/main/vidihand_v2/inference.py)。

以上是设计与部署方式对比，并非同一基准下的实测排名。本项目尚未与 ViDiHand2 在相同带真值数据和硬件上完成对照，因此不提供未经测量的精度或速度提升数值。本方案侧重个体实测尺度、可检查的几何约束和 CPU 部署；大量遮挡下的视频先验重建有不同的适用价值。

## 已测试设备与配置建议

本项目已在配备 **Intel Core i5-10400（2.90 GHz）、16 GB DDR4-2666 内存、Intel UHD Graphics 630 核显** 的 Windows 11 设备上测试，确认可以正常运行，无需 NVIDIA 显卡。这是已验证的设备配置，并非实测最低配置；单目与多目标注均建议使用这一配置或性能相当及以上的设备。

| 部件 | 推荐基线 |
|---|---|
| 处理器 | Intel Core i5-10400，或性能相当及以上的处理器 |
| 内存 | 16 GB 及以上；同时运行其他软件或增加并行数时，应保留更多余量 |
| 显卡 | 核显即可；标注流程不要求独显、CUDA 或特定专用显存容量 |
| 操作系统 | 64 位系统；实际标注参考平台为 Windows 11 |
| 存储 | 按原始视频、工作缓存和导出视频预留空间，建议使用固态硬盘 |

核显界面中显示的专用显存数值不是本项目的显存门槛，本机的硬盘总容量也不是项目要求。实际耗时取决于分辨率、视频长度、重检次数与 MANO 拟合开销，满足上述配置不代表实时处理。可选 WiLoR 照片标定需要另外准备依赖，在 CPU 上可能明显更慢。

如果希望处理时仍能流畅操作电脑，可在已有配置中设置以下字段，保留其他参数不变：

```json
{
  "workers": 1,
  "batch_workers": 1,
  "recovery": {"workers": 1},
  "optimizer": {"hand_workers": 1, "threads": 2}
}
```

也可以通过命令行覆盖对应参数；重检并行数 `recovery.workers` 在 JSON 中设置：

```bash
python run_pipeline.py --config configs/monocular.json --workers 1 --batch-workers 1 --hand-workers 1 --optimizer-threads 2
```

## 一、安装与启动环境

主程序使用 **Python 3.10**，MediaPipe 使用独立的 **Python 3.12** 环境，两者由 `uv` 管理。FFmpeg 由 `imageio-ffmpeg` 提供，也支持使用系统安装版本。

### 首次使用：安装依赖

在 Windows PowerShell 中进入项目目录，再执行：

```powershell
git clone https://github.com/1766293661/Ego-Metric-Hand.git ego_hand_calibration
cd ego_hand_calibration
uv sync --locked --python 3.10
uv sync --project environments/mediapipe --locked --python 3.12
```

### 已安装依赖：日常激活

```powershell
cd path\to\ego_hand_calibration
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& .\.venv\Scripts\Activate.ps1
```

Linux/macOS 使用相同的安装命令，激活命令改为 `source .venv/bin/activate`。不激活环境时，可将后文的 `python` 替换为 `uv run --locked python`。

程序会自动查找 `environments/mediapipe/.venv`；如需指定其他已安装官方 SDK 的解释器，可使用 `--mediapipe-python /path/to/python`。

仓库另提供[主程序依赖清单](requirements.txt)与 [MediaPipe 依赖清单](environments/mediapipe/requirements.txt)，均从锁文件导出。**不要将两份清单合并安装到同一环境。** 推荐使用上述 `uv sync --locked` 命令，以保留环境隔离、CPU PyTorch 源和 Chumpy 构建依赖配置；普通依赖清单无法完整表达这些设置。修改依赖后，可用各清单顶部的 `uv export` 命令重新导出。

## 二、准备模型资产

下载固定版本的官方 MediaPipe 模型：

```bash
python scripts/download_models.py
```

脚本校验 SHA256，仅下载官方 MediaPipe 模型文件，不下载 MANO 或 WiLoR 权重。

### MANO：三维拟合所需

请自行从 [MANO 官方网站](https://mano.is.tue.mpg.de/)申请并取得对应授权，将 `MANO_RIGHT.pkl`、`MANO_LEFT.pkl` 放到 `models/mano/`。也可以通过 `--mano-model right=... --mano-model left=...` 指定文件位置。只标注单手时，仅需对应侧的模型。

### WiLoR：可选的照片手型估计

WiLoR 仅用于可选的照片 β 估计；已有个人 β 与 `scale` 时，无需安装。使用该适配器时，请按 [WiLoR 官方仓库](https://github.com/rolpotamias/WiLoR)准备代码、权重和依赖，并在人员标定配置中显式填写 `wilor_repo`。

适配器读取该目录中的 `pretrained_models/wilor_final.ckpt`、`pretrained_models/model_config.yaml`，以及 `mano_data/` 中按上游要求准备的资产。这些文件不得随本仓库提交或分发。

**授权与结果说明：** 本仓库不提供受限模型、私人标定及原始视频。MIT 许可证仅覆盖本仓库原创代码，不替代 MANO、SMPL-X、WiLoR 或其他依赖的授权。自动估计会受到遮挡、检测与标定误差影响，不保证所有输入均达到特定精度。详见[第三方依赖与资产声明](THIRD_PARTY.md)。

## 三、人员标定：每人一次，后续复用

以下命令均在项目根目录运行。普通输入、输出路径以项目根目录为基准。直接导入参数时，相对 MANO 路径以标定 JSON 所在目录为基准；可选照片适配器中的资产路径目前以运行时工作目录为基准。

完整拍摄要求、尺子对应点示例、配置模板与结果验收，见[标定指南](docs/calibration_zh.md)。

![双手与直尺的标定拍摄示意](docs/assets/calibration_setup.svg)

根据已有材料选择方式：

| 已有材料 | 配置模板 | 实际执行内容 |
|---|---|---|
| 每只手独立估计的 β 和全局尺度 | [参数导入示例](configs/calibration/subject.example.json) | 登记已有参数，不进行照片估计 |
| 每只手独立 β，以及实测 MCP5 至 MCP17 宽度 | [物理尺寸示例](configs/calibration/subject.metric.example.json) | 使用对应侧 MANO 模型计算全局尺度 |
| 清晰手部照片与已核验的物理参照 | [照片标定示例](configs/calibration/subject.photos.example.json) | 使用可选 WiLoR 适配器估计 β，再利用已核验的尺子平面对应点对齐尺度 |

新采集员建议拍摄双手平放桌面、手指自然分开、旁边放置已知尺寸直尺的照片。单张清晰照片可以处理，建议保留数张不同拍摄位置的清晰照片，便于交叉检查。尺子可以斜放；求平面单应性至少需要四组**非共线**的像素与毫米坐标，仅同一边上的一列刻度不够。尺宽应使用当前直尺的实测值，不能默认都是 28 mm。当前照片标定需要核验平面对应点，并非把尺子放进画面就能自动完成。

编辑[人员标定示例](configs/calibration/subject.example.json)，为每只手提供独立的 10 维 `betas`，以及 `scale` 或实测掌宽 `mcp_width_mm`，后两者二选一。

**示例中的零 β 和 `scale=1` 只是格式占位，不代表已完成个人标定。**

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject example_person --hands both --calibration-config configs/calibration/subject.example.json
```

结果保存到 `calibration/subjects/example_person/`，包含 `right.json`、`left.json`、`subject.json`。人员标定由单目和多目模式共用，上述命令使用单目配置不会将标定限制为单相机使用。同一采集员后续的视频复用该目录；更新已有标定时，需显式加上 `--overwrite-calibration`。

| 标注对象 | 参数 | 标定要求 |
|---|---|---|
| 右手 | `--hands right` | 右手 β、尺度与模型 |
| 左手 | `--hands left` | 左手 β、尺度与模型 |
| 双手 | `--hands both` | 左右手分别标定，不以镜像替代 |

`mcp_width_mm` 表示中性手形下食指 MCP5 至小指 MCP17 的宽度，用于固定 β 后对齐全局尺度。采用该方式时，还需填写对应的 `mano_model_paths`，相对路径以人员标定 JSON 所在目录为基准。

使用直尺测量时，尺子可以斜放，但需要核验平面对应点、单位，并使手与尺近似共面。尺子本身不能恢复个人 β 或逐根骨长。照片 β 估计需要另外配置 WiLoR，不属于基础安装后自动具备的能力；也可直接导入外部已标定的 β 与尺度。

## 四、开始标注

### 单目视频

编辑[单目配置](configs/monocular.json)，填写输入、人员与相机标定路径，然后运行：

```bash
python run_pipeline.py --config configs/monocular.json
```

命令行参数可以覆盖配置中的对应值：

```bash
python run_pipeline.py --config configs/monocular.json --mode mono --input data/monocular/clip.mp4 --cameras cam0 --camera-calibration configs/cameras/monocular.example.json --subject example_person --hands right
```

标注双手时，先准备独立的左右手标定，再选择 `both`：

```bash
python run_pipeline.py --config configs/monocular.json --subject example_person --hands both
```

只标注一只手时使用 `--hands left` 或 `--hands right`。单目与多目输出相同的三类视频和位姿记录格式。

单目模式只能选择一个相机，需要提供真实的 `K`、`D`、镜头模型与分辨率；[相机示例](configs/cameras/monocular.example.json)只展示格式。没有时间戳文件时，使用视频帧率构造时间轴并记录来源；外参为自身坐标系的单位阵。双手使用独立轨迹关联；单目配置关闭跨视角图像重检功能。

单目拟合默认利用已标定的 MANO 掌部几何和观测关节射线，初始化手腕深度与手掌朝向。掌部锚点充分时，通过 PnP 朝向估计和鲁棒的物理距离拟合，替代固定深度起点；保留前一窗口已接受的时序上下文，观测不足的帧使用数值回退。随后继续执行原有的重投影、姿态先验与时序优化。该初始化没有增加第二个视角，不能消除所有单目深度和掌面朝向歧义。

个别深度估计被拒绝时，掌部朝向初值仍保持连贯，已提交的上下文参与朝向分支选择。单目流程还对超过 12 rad/s 的根节点角速度施加软惩罚，防止不合理的逐帧旋转；这个额外项不惩罚低于该速度的手腕运动。该阈值是数值保护设置，不是经过认证的人体关节活动上限。

### 多目同步视频

至少准备两路同步视频，并为每个视频提供逐帧整数纳秒时间戳：

```text
data/multiview/recording01/
├── cam0.mp4
├── cam0.txt
├── cam1.mp4
├── cam1.txt
├── cam2.mp4
└── cam2.txt
```

也支持 `camera/cam0/cam0.mp4` 等布局。相机 ID 可使用 `cam0`、`cam1` 或 `m00`～`m04`。多目模式要求真实采集时间戳，不允许以视频帧率生成的时间轴代替同步时间。

编辑[多目配置](configs/multiview.json)，填入真实的[相机标定](configs/cameras/multiview.example.json)，然后运行：

```bash
python run_pipeline.py --config configs/multiview.json
```

各相机使用同一参考坐标系，外参约定为 `X_camera = R_camera_reference × X_reference + t_camera_reference`，平移单位为米。参考相机的变换为单位阵，其他相机必须具有真实物理基线。普通镜头与鱼眼可以混用，但必须明确填写 `distortion_model`，不能只根据四个畸变系数猜测镜头类型。

`reference_camera_id` 决定同步时间轴，`display_camera_id` 只决定展示画面，`camera_ids` 中的全部相机参与拟合。输入多个录制的父目录时，按目录名稳定排序，依次输出 `ego01`、`ego02` 等。

三角化用于初始化，不作为无条件可信的三维目标。程序根据投影雅可比、相机几何及明确的像素噪声假设估计条件深度不确定性：几何条件良好时保留三角化初值，深度条件较弱时与可用的固定手型掌部射线初值融合；没有可靠替代值则保留数值回退。现有的独立极线共识会屏蔽不一致视角或关节，不改写原始二维观测。

深度可靠度还控制沿参考相机光轴的额外加速度惩罚，深度总惩罚最多为基础值的四倍。它不会强迫深度恒定或单调，不惩罚正常恒速运动，也不会移除二维重投影对深度的约束。这里采用每图像坐标至少 1 像素的噪声假设，并在相对深度标准差 5%～25% 之间启发式调整可靠度；该数值不是经过标定的检测置信度，也不是真实精度上界。相机系统误差、跨视角相关的错误对应仍可能逃过检查。诊断记录保存在各窗口的初始化报告中。

## 五、常用参数与性能设置

| 配置项 / 命令行参数 | 作用 |
|---|---|
| `input_mode` / `--mode` | 单目 `mono`、多目 `multiview`，或按相机数量判断的 `auto` |
| `input_path` / `--input` | 视频、录制目录或录制父目录 |
| `camera_ids` / `--cameras` | 参与优化的全部相机 |
| `reference_camera_id` / `--reference-camera` | 同步参考相机 |
| `display_camera_id` / `--display-camera` | 展示相机 |
| `subject_id` / `--subject` | 对应人员标定目录的 ID |
| `hands` / `--hands` | 右手 `right`、左手 `left`、双手 `both` |
| `workers` / `--workers` | 并行相机提取进程数 |
| `recovery.workers` | 并行漏检重检相机数，取值 1～3 |
| `optimizer.hand_workers` / `--hand-workers` | 同时拟合的手数，取值 1 或 2 |
| `optimizer.threads` / `--optimizer-threads` | 每个拟合进程的数值线程数 |
| `mediapipe.min_*_confidence` | 检测、存在与追踪阈值，不等于逐点定位精度 |
| `quality_gate` | 最低有效帧数、覆盖率、最长内部缺口等 |
| `run_tag` / `--run-tag` | 不同参数版本使用独立缓存 |

去畸变、二维提取与最终三维平滑默认开启。建议先取少量帧验证输入：

```bash
python run_pipeline.py --config configs/monocular.json --stage extract --max-frames 120
python run_pipeline.py --help
```

资源有限时，将相机提取、重检、手部拟合的并行数各设为 1，数值线程设为 1～2，再按机器余量调整。增加线程不一定更快。当前基础推理使用 CPU，未实现 GPU 批量推理选项。

## 六、输出与质量检查

正常标注仅输出一份二维提取、一份三维关节投影和一份 MANO 投影视频，展示相机由配置选择：

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
├── ego01_joint.mp4
├── ego01_mano.mp4
├── ego01.log
├── 位姿记录/          poses.npz / poses.jsonl / metadata.json
└── video/             展示相机去畸变视频与新相机参数
```

二维视频展示检测器的观测；三维关节与 MANO 视频展示拟合后的三维投影。多目模式中，拟合结果由全部选中相机共同约束，只在展示相机画面上输出这三份视频。

质量检查在每只手首末有效观测之间进行，允许开头和结尾出画。默认要求至少 8 个有效帧、内部覆盖率不低于 0.5、最长内部缺口不超过 1 秒；多目还检查几何支持。这是可观测性检查，不能证明每个关节都准确。

二维质量不足时，仅输出以下文件，日志说明具体原因：

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
└── ego01.log
```

此时跳过 MANO、三维平滑与重投影，旧三维输出移入缓存，避免混淆。结构化报告位于 `.cache/runs/.../2d_quality.json`，摘要状态为 `rejected_2d_quality`，`annotation_complete=false`。

三维坐标单位为米，旋转使用 MANO 轴角，单位为弧度。内部缺口采用三次样条平移插值与 SO(3) 球面旋转插值，首尾不外推。先验、插值与平滑不能创造被遮挡部位的真实观测。

## 七、开发与测试

```text
run_pipeline.py           统一启动入口
src/ego_hand_pipeline/    输入、提取、身份关联、质量检查、优化与导出
configs/                 运行、相机与人员配置示例
environments/mediapipe/   独立的官方推理环境
scripts/                 模型下载与通用评测
tests/                   合成几何与流水线测试
docs/assets/             小型展示素材
```

```bash
python -m unittest discover -s tests -v
```

默认测试使用合成数据，无需私人录制；真实 MANO 测试需显式设置 `EGO_HAND_TEST_ASSETS`，否则跳过。

路径扫描正则、`argparse`/`pathlib` 重构示例及 Git 已跟踪文件的处理方式，见[去硬编码指南](docs/path_portability_zh.md)。发布时直接将项目目录作为 Git 仓库推送，无需另生成源码压缩包。原始视频、实际标定、权重、虚拟环境与历史报告均不随仓库发布；本地 MP4 默认忽略，仅保留明确列出的文档展示短片。

## 许可证

本仓库原创代码采用 [MIT 许可证](LICENSE)。MANO、SMPL-X、MediaPipe 及其他依赖与模型权重遵循各自条款，本项目开源不扩大其授权范围。详见[第三方依赖与资产声明](THIRD_PARTY.md)。
