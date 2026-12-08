# 个人手型与物理尺度标定

[English](calibration.md) · [项目说明](../README_zh.md)

人员标定用于固定每只手的 **MANO 手型 β 和全局物理尺度**。它与相机标定不同：相机内参、畸变和多目外参需要另外提供。尺子不能替代相机标定，也不能直接测出所有骨长或真实三维姿态。

## 一、先确定使用哪种标定方式

| 方式 | 需要准备 | 命令实际执行的内容 | 模板 |
|---|---|---|---|
| A：导入手型与尺度 | 每只手独立的 10 维 β 和正数 `scale` | 登记已有参数；登记时无需照片、WiLoR 或加载 MANO | [参数示例](../configs/calibration/subject.example.json) |
| B：导入手型与实测掌宽 | 独立 β、`mcp_width_mm` 及对应侧 MANO 模型 | 根据中性模型掌宽计算全局尺度 | [物理尺寸示例](../configs/calibration/subject.metric.example.json) |
| C：照片估计手型与尺度 | 原始照片、已核验尺子对应点、WiLoR 和对应侧 MANO 资产 | 从照片估计 β，再用平面 MCP 测量对齐尺度 | [照片示例](../configs/calibration/subject.photos.example.json) |

**模板中的零 β、`scale=1`、掌宽与像素坐标都只是格式示例，不是任何人的有效标定。** 程序可以检查数据结构和数值一致性，不能证明输入的测量值真实准确。

A、B 两种方式中，每只手只能提供 `scale` 或 `mcp_width_mm` 其中一个。双手分别标定，不能直接复制右手参数、镜像后当作左手标定。左右手需要对应侧的 MANO 模型。

## 二、新采集员的照片怎么拍

单张清晰照片可以同时提供双手观测，但无法检查重复性。实际采集建议先拍 **3～5 张独立取景、对焦清晰的照片**，并确保每只手至少有一张适合尺度测量的照片。这是采集建议，不是程序硬性张数要求；大量相似视频帧不等于独立证据，照片多也不保证 β 准确。

![双手平放与尺子平面对应点示意](assets/calibration_setup.svg)

| 项目 | 建议 |
|---|---|
| 手部姿势 | 双手自然平放，手指轻轻分开，手腕和全部指尖入画；不要过度撑开 |
| 平面关系 | 手掌、手指尽量贴近尺子参照平面；避免弯指、抬掌或尺子垫在另一层物体上 |
| 拍摄角度 | 尽量从桌面上方接近垂直拍摄，手和尺避开镜头畸变明显的边缘 |
| 画面质量 | 光线均匀，背景有对比，对焦清晰；避免运动模糊、反光、遮挡和过度压缩 |
| 侧别与镜像 | 使用同一人的真实左右手，保存未镜像图像；之后检查预览中的侧别标签 |
| 文件 | 用完整原图选择尺子对应点；记录坐标后不要再裁剪、缩放、旋转或镜像图片 |

照片读取会**忽略 EXIF 自动旋转**。选择坐标时，要以程序实际解码的像素方向为准，而不是看图软件自动旋转后的显示方向。必要时先统一图片方向、保存新文件，再在该文件上记录对应点。

当前照片适配器**不自动去畸变**。平面单应性可以处理透视，不能消除镜头的非线性畸变。优先用低畸变、靠近画面中心的照片；如果先在外部去畸变，所有点都必须在处理后的同一份图片上重新选取，不能混用原图和去畸变图坐标。

## 三、尺子能斜放，但对应点不能共线

尺子不要求水平或竖直。平面换算至少需要四组不同、**非共线**的像素坐标与毫米坐标，且两组列表必须一一对应。只选择尺子同一条边上的若干刻度，无法确定完整平面映射。

推荐在尺子两个已知纵向位置，分别取两条长边上的点，组成四角矩形。纵向距离使用两个已知位置之间的实际距离，不要将尺子未标刻度的端部误当作零点。其他尺寸已知的二维标定目标也可以提供对应点。

以下是一个**虚构的** 100 mm × 28 mm 参照矩形，只用于解释配置：

| 对应点 | 图像像素 `(x, y)` | 平面毫米坐标 `(u, v)` |
|---|---|---|
| A | `(300, 300)` | `(0, 0)` |
| B | `(1100, 300)` | `(100, 0)` |
| C | `(1100, 524)` | `(100, 28)` |
| D | `(300, 524)` | `(0, 28)` |

使用自己的照片时，必须替换全部像素坐标。平面坐标轴朝向可以自行选择，但要保持对应关系一致。英寸刻度需先换算为毫米：`1 inch = 25.4 mm`。

**28 mm 不是所有直尺的标准宽度。** 请核验当前尺子的实际尺寸，同时修改 `ruler_width_mm` 和 `plane_points_mm` 中相应的坐标，再将 `metric_reference.width_confirmed` 设为 `true`。只修改尺宽字段不会自动缩放单应矩阵，真正决定换算的是毫米坐标。

检查像素对应、图像分辨率、共面假设后，才把有效图片的 `plane.manually_reviewed` 设为 `true`。照片模板故意将两项核验标志设为 `false`，不能仅为了绕过检查而改成 `true`。

当前方案需要这一步核验，**不会自动检测尺子或自动选择参照点**。没有 `plane` 的照片可以只贡献 β；只用于尺度测量的照片可以设置 `use_for_beta: false`。每只待标定手仍需有有效 β 预测，以及尺平面上有效的 MCP5、MCP17 观测。

## 四、这里测量的“物理尺寸”是什么

`mcp_width_mm` 指中性手形下**食指 MCP（关节 5）至小指 MCP（关节 17）的距离**，不是手掌外侧皮肤的总宽度。照片方式将检测到的两个 MCP 点投影到已核验的桌面平面，得到近似距离。

物理尺寸方式和照片方式使用的尺度关系是：

```text
scale = 实测或估计的 MCP5 至 MCP17 宽度 / 未缩放中性 MANO 模型的同位置宽度
```

分子分母统一使用毫米。该全局缩放保留模型内部比例，不会单独校正每根手指骨长。手部厚度、皮肤表面关键点与骨中心的差异、不共面、镜头畸变和定位误差，都会影响结果。

照片方式对多张 β 按分量取中位数，对有效宽度取中位数。中位数可以减轻个别异常值，无法消除系统性偏差。

## 五、从标定到标注的完整例子

先按主文档安装环境。以下命令都在项目根目录运行。将所需模板复制到已忽略的 `configs/local/`，把 `subject_id` 改为 `person01`，再替换示例数据。个人配置不应提交到公开仓库。下面以单目配置演示标定；人员手部标定由两种模式共用，不要求提供多目视频。

### A：已有 β 和全局尺度

将 `subject.example.json` 复制为 `configs/local/person01.parameters.json` 并修改：

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject person01 --hands both --calibration-config configs/local/person01.parameters.json
```

这一步只是登记已有参数，不会从照片重新估计。`--input .` 为统一入口提供路径；该分支不会读取照片。

### B：已有 β 和实测 MCP 宽度

将 `subject.metric.example.json` 复制为 `configs/local/person01.metric.json`，修改 β、宽度与模型路径：

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject person01 --hands both --calibration-config configs/local/person01.metric.json
```

这一参数分支的相对 `mano_model_paths` 以**标定 JSON 所在目录**为基准。模板的 `../../models/mano/` 路径适用于 `configs/calibration/` 和 `configs/local/`；放在其他位置时需同步修改。

### C：从照片估计 β 并用尺子对齐尺度

将原图放入 `data/calibration/person01/`。把 `subject.photos.example.json` 复制为 `configs/local/person01.photos.json`，修改文件名、对应点、尺寸与资产路径，并完成前面的核验。

该适配器在**主 Python 进程**加载 WiLoR，需要另行准备其依赖和上游资产；只安装基础环境不足以运行。WiLoR 比常规 MediaPipe 标注前端重得多，在 CPU 上可能较慢。

照片分支的 `wilor_repo`、显式 `mano_model_paths` 与 `mediapipe_model_path` 目前以**运行时工作目录**为基准，不以标定 JSON 目录为基准。请从项目根目录运行；模板使用该目录下的 `external/WiLoR`、`models/mano/` 和 `models/mediapipe/`。

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input data/calibration/person01 --subject person01 --hands both --calibration-config configs/local/person01.photos.json
```

标定单手时，将 `--hands both` 改为 `--hands right` 或 `--hands left`，并准备对应侧的观测与模型。只有确实需要替换已有人员标定时才加 `--overwrite-calibration`；程序会保留旧目录备份。

`--dry-run` 只检查输入目录和配置文件是否存在，并显示计划；它不会核验配置内部数据、模型依赖或测量质量，不能代替标定验收。

### 标定完成后，接着标注视频

在对应模式的运行配置中填入真实视频和相机标定，沿用同一个人员 ID。

一路相机：

```bash
python run_pipeline.py --config configs/monocular.json --input data/monocular/clip.mp4 --subject person01 --hands both
```

多路同步相机：还需提供统一外参，并选择展示相机。

```bash
python run_pipeline.py --config configs/multiview.json --input data/multiview/recording01 --subject person01 --hands both
```

两种模式均可使用 `--hands right`、`left` 或 `both` 选择单手或双手。同一人的手型标定可以跨相机复用；内参与畸变参数应匹配录制相机，多目外参应匹配当前相机设备。

## 六、标定结果怎么检查

人员标定保存到 `calibration/subjects/person01/`，左右手分别为 `right.json`、`left.json`，由 `subject.json` 索引。A、B 方式保留传入的来源信息，并将物理测量标为未经程序验证；成功登记不代表测量正确。

照片方式还生成 `quality_report.json` 和中性模型数组。`.cache/calibration/person01/` 下的工作目录包含 `metric_measurements.json`、图片检测、β 预测和预览图。报告记录预览路径，并明确标记为 `requires_visual_review`。

建议逐项检查：

1. **侧别与关键点**：左右手标签正确，手腕、食指 MCP、小指 MCP 落在对应手的位置。绿色 SDK 与红色 WiLoR 应描述同一只手；二者一致也不等于真值。
2. **尺子对应点**：蓝色参照点对应同一份原图的真实像素及物理位置，不能在缩小的预览图上选点；手与尺近似共面。
3. **每侧独立证据**：两只手都有有效 β 和宽度观测，检查有效张数、文件名、β 分散度 `beta_mad`、宽度中位数、MAD、最小值与最大值。
4. **测量一致性**：对照独立照片和其他物理测量；明显不一致时，应重拍或修正。当前没有经过统一验证的通用数值验收阈值。
5. **下游短片验证**：先标注一小段，再批量处理。错误尺度不能指望通过增大时序平滑来修复。

如果平面对应已核验、尺宽仍未确认，照片流程会缓存 β，返回 `beta_ready_metric_reference_unconfirmed`，不发布人员标定目录；命令行返回码为 3。确认真实尺寸后再运行。缺少或未核验平面对应时会更早报错，核验标志不能替代实际检查。

照片、个人配置、标定结果和模型资产均不应公开提交。更多安装与授权说明见[项目说明](../README_zh.md)和[第三方依赖声明](../THIRD_PARTY.md)。
