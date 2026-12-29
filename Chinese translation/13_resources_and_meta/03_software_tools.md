# 软件工具与框架

> **英文原文：** [cv-knowledge-base/13_resources_and_meta/03_software_tools.md](../../cv-knowledge-base/13_resources_and_meta/03_software_tools.md)（本中文版供参考，内容以英文原文为准）

> **最后更新：** 2026年12月
> **难度级别：** 基础
> **相关章节：**
> - [博士学习指南](./04_phd_study_guide.md)
> - [高效架构](../09_efficiency_and_deployment/01_efficient_architectures.md)
> - [边缘部署](../09_efficiency_and_deployment/03_edge_deployment.md)

> **🆕 2026年12月更新：**
> - **版本快照已于 2026年12月29日重新对照 PyPI 核对**：PyTorch 2.16、Transformers 5.27、diffusers 0.44、timm 1.0.32、JAX 0.12、LeRobot 0.7、Isaac Sim 6.3、**Isaac Lab 3.1**、**MuJoCo 4.2**、Newton 1.9、Genesis 1.7。gsplat 和 nerfstudio 仍没有新的 PyPI 发布。
> - **仿真领域出现两个大版本：** Isaac Lab 3.0（2026年10月）支持切换物理与渲染后端，其中包括 Newton；MuJoCo 4.0（2026年11月）新增推测性接触和弹塑性。
> - **LeRobot** 除 VLA 外，现已内置一整组世界动作模型策略（FLUX 3 Action、Cosmos 3、Praxis-1、Long-WAM、FastWAM 等）。
> - 新增本文此前缺少的 **OpenCV 5**（自 2018 年以来的首个大版本，2026年6月）、**Kornia** 和 **RF-DETR**。
> - **所有权：** NVIDIA 于 2026年9月同意收购 Hugging Face（`transformers`、`diffusers`、LeRobot、Hub）。交易预计于 2027 年上半年完成；目前对用户没有任何变化。

> **2026年10月更新：**
> - 新增依据 PyPI 核对的**版本快照（2026年10月）**：PyTorch 2.14、Transformers 5.x（v5 于2026年1月正式发布）、timm 1.0.30、diffusers 0.41、JAX 0.11、LeRobot 0.6、Isaac Sim 6.2、MuJoCo 3.16、Newton 1.7、Genesis 1.4、Ultralytics 8.4（YOLO26）。
> - **机器人工具栈：** LeRobot 现已内置 π₀/π₀.₅、GR00T N1.7、SmolVLA、X-VLA、MolmoAct2 以及世界模型策略。**Newton**（Disney / Google DeepMind / NVIDIA；Linux 基金会）于 2026 年发布 1.0，以 MuJoCo Warp 为主要求解器。
> - **三维：** gsplat 仍是标准的高斯泼溅（Gaussian Splatting）核函数库（2026 年 main 分支加入稀疏和多 GPU 光栅化）。前馈式重建（VGGT、MapAnything）已成为 COLMAP 初始化的常见替代方案。nerfstudio 和 MMDetection 自 2024 年以来没有新的 PyPI 发布。
> - **实验追踪：** W&B（2025 年被 CoreWeave 收购）仍是默认选择；Hugging Face 的 **Trackio** 是免费的本地优先替代品。Papers With Code 已于2025年7月关停，其数据归档在 Hugging Face。

---

## 概述

计算机视觉研究者的生产力在很大程度上取决于一套成熟的软件栈：深度学习框架、模型中心、领域专用库和实验追踪工具。熟练掌握这一生态并非可有可无，它决定了实现一个想法、复现一个基线、扩展一个实验的速度。软件栈已经收敛到以下格局：**PyTorch** 是占主导地位的研究框架（JAX 在大规模和 TPU 工作中占有重要地位），**Hugging Face** 是模型/数据集分发中心，再加上一批任务专用库（timm、MMDetection、Detectron2、Open3D、nerfstudio），以简洁的 API 封装了最先进的实现。

第二个维度是**可复现性与基础设施工具**，它们本身已成为研究的“硬通货”：实验追踪器（Weights & Biases）、带版本管理的模型中心以及标准化的数据格式。通过这些渠道发布干净、可运行的代码和预训练权重，能实质性地提升论文的影响力和引用量（参见[博士学习指南](./04_phd_study_guide.md)）。本文概览核心工具、各自的用途，以及它们在现代 CV 研究工作流中如何协同。（工具生态演进很快；在依赖任何单一库之前，请先核实其当前维护状态。）

---

## 深度学习框架

- **PyTorch** — 默认的研究框架：即时执行（eager）、动态图、生态庞大。`torch.compile` 和 FSDP/DDP（FSDP2）支持大规模训练。几乎所有 CV 研究代码都用 PyTorch 编写。版本大约每两个月发布一次（2025年10月 2.9，2026年2月 2.10，9 月 2.14，10 月 2.15，2026年12月17日 2.16），因此在每个发布的代码库中都应锁定精确版本。
- **JAX**（+ Flax/Haiku）— 函数式、可组合的变换（`grad`、`vmap`、`pmap`、`jit`）；在 TPU 和超大规模工作中占主导（ViT-22B、DeepMind 的大部分技术栈）。学习曲线较陡，扩展性极佳。2026 年底的版本为 JAX 0.12 / Flax 0.12，它还驱动着用于仿真到现实（sim-to-real）强化学习的 GPU 并行仿真（MuJoCo MJX、MuJoCo Playground）。
- **TensorFlow / Keras** — 曾经占主导，如今主要用于生产/遗留系统和部分 Google 技术栈。Keras 3（2026年12月为 3.16）支持多后端（JAX/PyTorch/TF）；TensorFlow 的发布已放缓，2026 年只有两个次版本（3 月 2.21，11 月 2.22）。

## 模型中心与骨干网络

- **Hugging Face Hub** — 预训练模型、数据集和 Spaces 的中心仓库；提供 `transformers`、`diffusers`、`datasets`、`accelerate` 等库，是基础模型（Foundation Model）事实上的分发渠道。**Transformers v5**（2026年1月正式发布）将该库重新定位为训练和推理引擎共享的“模型定义”层。DINOv3、SAM 3 以及较新的 VLM 均获原生支持。NVIDIA 于 2026年9月3日同意收购 Hugging Face（约 129 亿美元，预计于 2027 年上半年完成，尚待监管批准），并表示 Hub 将继续对所有模型、云平台和加速器开放。
- **timm**（PyTorch Image Models）— Ross Wightman 开发的库，包含数百种 CV 骨干网络（ViT、ConvNeXt、EfficientNet），提供预训练权重和统一 API；是分类/骨干网络基线不可或缺的工具（参见 [CNN 架构](../03_architectures/00_cnn_architectures.md)）。自 timm 1.0.20（2025年9月）起提供 DINOv3 骨干网络。

## 任务专用库

- **经典与可微图像处理** — **OpenCV** 仍是 I/O、标定和经典几何的默认选择。**OpenCV 5.0**（2026年6月；5.1 自 2026年11月起发布在 PyPI）是自 2018 年以来的首个大版本：重写了 DNN 引擎，ONNX 算子覆盖率大幅提高；最低要求 C++17；移除了旧的 C API；G-API 和经典 ML 模块移至 `opencv_contrib`。4.x 系列仍在维护，因此应锁定大版本。**Kornia**（0.10，2026年12月）在 PyTorch 中提供可批处理、支持 GPU 的可微等价实现。
- **检测/分割** — **Detectron2**（FAIR）、**MMDetection / MMSegmentation / MMCV**（OpenMMLab）、**Ultralytics**（YOLO），提供标准实现和配置。各库的维护状况已出现分化：Ultralytics 非常活跃（2026年1月发布 8.4 / **YOLO26**；YOLO27 仅有预告，既无权重也无发布日期）；**RF-DETR**（Roboflow，`rfdetr` 1.14）是持续活跃发布的实时 Transformer 检测器；MMDetection 的最后一个版本是 v3.3.0（2024年1月），Detectron2 更新缓慢。在分割方面，Meta 官方的 **`sam3`** 包（SAM 3 / SAM 3.1）已成为标准的开放词汇（open-vocabulary）分割与跟踪工具。
- **三维与渲染** — **Open3D**（点云/网格；2026年9月发布 0.20）、**PyTorch3D**、**COLMAP**（SfM/MVS）、**nerfstudio**（NeRF；最后一次 PyPI 发布为 1.1.5，2024年11月）、**gsplat / 3DGS 参考实现**（高斯泼溅；参见[高斯泼溅](../04_3d_vision_and_scene/02_gaussian_splatting.md)）。gsplat 最后一个打标签的版本是 1.5.3（2025年7月），但其 main 分支在 2026 年持续加入 3DGUT、稀疏与多 GPU 光栅化以及新的相机/LiDAR 模型（最近一条记录为 2026年8月的球谐函数核函数），因此需要新功能时应从源码安装。COLMAP 状态良好：`pycolmap` 4.2.1 发布于 2026年9月。**前馈式重建**模型（可导出 COLMAP 格式的 VGGT；MapAnything）越来越多地被用来替代或初始化 COLMAP（参见 [SfM 与 SLAM](../04_3d_vision_and_scene/03_sfm_and_slam.md)）。
- **生成式** — **diffusers**（Hugging Face；2026年12月29日发布 0.44，包含 Cosmos 3 的 pipeline）、ComfyUI/AUTOMATIC1111（Stable Diffusion 工具）；以及开放的三维生成器，如 **TRELLIS.2**（MIT 许可，含训练代码）和 **SAM 3D Objects**（参见[三维生成](../04_3d_vision_and_scene/04_3d_generation.md)）。
- **机器人** — **LeRobot**（Hugging Face 的机器人学习库）、**Isaac Lab**、**MuJoCo/MJX**、**robosuite**（参见[仿真与数据](../06_robotics_and_embodied_ai/05_simulation_and_data.md)）。
  - **LeRobot** 从 0.4（2025年10月）发展到 0.5（2026年3月）、0.6（2026年7月）和 0.7（2026年11月）。它现在集成了模仿学习（ACT、Diffusion、VQ-BeT）、强化学习（HIL-SERL、TD-MPC）和 VLA 策略（π₀、π₀-FAST、π₀.₅、GR00T N1.7、SmolVLA、X-VLA、MolmoAct2、WALL-OSS 等），其 main 分支还包含八种世界模型策略（VLA-JEPA、LingBot-VA、FastWAM、Long-WAM、LaWAM、FLUX 3 Action、Cosmos 3 和 Praxis-1），因而成为开放 VLA 与世界动作模型事实上的通用接口。
  - **NVIDIA Isaac Sim / Isaac Lab：** Isaac Sim 可通过 pip 安装（2026年3月 6.0，2026年12月 6.3）。**Isaac Lab 3.0**（2026年10月；12 月发布 3.1）是一个大版本，可在不修改任务代码的情况下切换物理、渲染和可视化后端：物理可用 Newton，渲染可用 Newton Warp 或 OVRTX。它还新增了用于部署的策略导出功能。从 2.3.x 迁移需要一定的移植工作。
  - **Newton** — 开放的、GPU 加速的可微物理引擎，基于 NVIDIA Warp 构建并支持 OpenUSD。它由 Disney Research、Google DeepMind 和 NVIDIA 发起，现为 Linux 基金会项目，以 **MuJoCo Warp** 为主要后端（2026 年初发布 1.0，2026年12月发布 1.9）。
  - **MuJoCo**（2026年11月发布 4.0，12 月发布 4.2）配合 MuJoCo Warp / MJX 实现大规模并行 GPU 仿真。第 4 版新增推测性接触（防止快速物体穿透薄物体），以及弹簧和软体的塑性变形。**Genesis**（2026年5月发布 1.0，12 月发布 1.7）是另一种 GPU 仿真器选择。

## 实验与可复现性工具

- **Weights & Biases (W&B)** — 实验追踪、超参数搜索（sweeps）、产物/版本管理、仪表盘；使用最广泛的追踪工具（2025 年被 CoreWeave 收购，产品继续运营）。**Trackio**（Hugging Face/Gradio，2025）是免费、本地优先、兼容 W&B API 的替代品，将日志记录到 HF Datasets/Spaces。
- **TensorBoard**、**MLflow**、**Hydra**（配置管理）、**DVC**（数据版本管理）。
- **Papers With Code** — 曾是标准的 SOTA/排行榜追踪网站。Meta 于2025年7月关停了原网站；其数据转储（论文、代码链接、评测表）归档在 Hugging Face（`pwc-archive`），其发现功能的很大一部分已由 Hugging Face 的 Daily/Trending Papers 接替。
- **Semantic Scholar / Connected Papers / arXiv** — 文献发现与引用图谱（参见[博士学习指南](./04_phd_study_guide.md)）。

```mermaid
graph LR
    A["PyTorch / JAX"] --> B["timm / HF transformers<br/>骨干网络与模型"]
    B --> C["任务库<br/>sam3 · gsplat · diffusers · LeRobot · Newton"]
    C --> D["训练 + 追踪<br/>W&B · Trackio · Hydra"]
    D --> E["发布<br/>HF Hub · GitHub"]
    style B fill:#1d3557,color:#fff
    style E fill:#2d6a4f,color:#fff
```

---

## 工具对比

| 工具 | 类别 | 最适合 | 备注 |
|------|----------|----------|------|
| PyTorch | 框架 | 通用研究 | 占主导；eager + compile |
| JAX | 框架 | 大规模/TPU | 函数式；扩展性极佳 |
| Hugging Face | 中心/库 | 模型/数据分发 | 核心生态 |
| timm | 骨干网络 | 分类基线 | 数百个预训练模型 |
| OpenCV / Kornia | 图像处理 | I/O、标定、经典与可微算子 | OpenCV 5 需要 C++17；请锁定 4.x 或 5.x |
| Detectron2/MMDet | 检测 | 检测/分割 | 标准配置 |
| nerfstudio/gsplat | 三维 | NeRF/3DGS | 可复现的三维 |
| W&B | 追踪 | 实验/超参数搜索 | 行业标准 |
| Ultralytics | 检测 | 实时 YOLO 训练/部署 | YOLO26（8.4）；AGPL-3.0 许可 |
| LeRobot | 机器人 | 数据集 + VLA/WAM/模仿学习/强化学习策略 | 开放机器人策略的通用接口 |
| Isaac Lab / Newton / MuJoCo | 仿真 | GPU 并行强化学习、仿真到现实 | Newton 为 LF 项目；MuJoCo Warp 后端；Isaac Lab 3 可在 Newton 上运行 |

### 版本快照（2026年12月29日）

| 软件包 | 最新版本（PyPI，2026年12月29日） | 2025–2026 年重要里程碑 |
|---------|-------------------------|-----------------------------|
| torch | 2.16.0（12月17日） | 2.9（2025年10月）→ 2.16（2026年12月），约每两个月发布一次 |
| transformers | 5.27.1 | v5.0 于 2026年1月26日正式发布 |
| timm | 1.0.32 | 自 1.0.20 起支持 DINOv3；1.0.32 新增 EMO/EMOv2 和 TinyNeXt |
| diffusers | 0.44.0（12月29日） | 0.36（2025年12月）→ 0.44（2026年12月） |
| jax / flax | 0.12.2 / 0.12.12 | jax 0.8（2025年10月）→ 0.12（2026年10月） |
| lerobot | 0.7.1 | 0.4（2025年10月）、0.5（2026年3月）、0.6（2026年7月）、0.7（2026年11月） |
| isaacsim / isaaclab | 6.3.0 / 3.1.0 | Isaac Sim 6.0（2026年3月）；Isaac Lab 3.0（2026年10月） |
| newton | 1.9.0 | 1.0（2026 年初），Linux 基金会 |
| mujoco / mujoco-warp | 4.2.0 / 4.2.0 | 4.0（2026年11月6日）；MuJoCo Warp 版本号同步 |
| genesis-world | 1.7.0 | 1.0（2026年5月） |
| opencv-python / kornia | 5.1.0.95 / 0.10.0 | OpenCV 5.0（2026年6月） |
| gsplat | 1.5.3（2025年7月） | main 分支在最后一个标签之后仍活跃开发 |
| ultralytics / rfdetr | 8.4.265 / 1.14.2 | 8.4.0 / YOLO26（2026年1月） |
| open3d / pycolmap | 0.20.0 / 4.2.1 | 均发布于 2026年9月 |
| sam3 | 0.1.4（2026年5月） | SAM 3（2025年11月）、SAM 3.1 检查点（2026年3月） |
| wandb / trackio | 0.32.0 / 0.47.1 | Trackio 于 2025 年推出 |

*版本变化很快；锁定版本前请先运行 `pip index versions <pkg>` 查看。*

---

## 优缺点（框架选择）

| 方面 | PyTorch | JAX |
|--------|---------|-----|
| 易用性 | 高；社区庞大 | 学习曲线较陡 |
| 扩展性 | 强（FSDP、compile） | 极佳（pmap、TPU） |
| 生态 | 庞大（timm、HF、Detectron2） | 较小但在增长 |
| 调试 | 即时执行，直观 | 函数式，较棘手 |

---

## 开放问题与研究空白（工具层面）

- **可复现性缺口。** 代码发布规范在改善但仍不一致；环境/版本漂移会破坏复现。
- **基准工具的脆弱性。** 排行榜基础设施（如 Papers With Code 的变化）脆弱且资源不足。
- **算力获取。** 工具默认用户能使用 GPU/TPU，而许多研究者并不具备；普惠化尚未完成。
- **评测标准化。** 缺乏可在各实验室间公平评测 CV/VLM 的通用评测框架。
- **边缘/部署鸿沟。** 从研究框架到优化后的边缘运行时的衔接仍需大量手工工作（参见[边缘部署](../09_efficiency_and_deployment/03_edge_deployment.md)）。
- **机器人工具不成熟。** 机器人学习软件（LeRobot、仿真接口）比核心 CV 工具更年轻、标准化程度更低。LeRobot 的策略库和 Newton 的多求解器设计正在推动工具栈趋同，但各 VLA 的检查点和动作空间格式仍不统一。
- **“弃坑”风险。** 曾经的标准库（nerfstudio、MMDetection、Detectron2）发布已放缓或停止，而研究正转向特定模型的代码库（sam3、TRELLIS.2、vggt）。在为一篇需要数年完成的博士论文选用某个库之前，请先查看它的最后发布日期。所有权同样重要：Hugging Face 即将并入 NVIDIA，W&B 归 CoreWeave 所有，因此应在本地保留你所依赖的检查点和日志。
- **多后端可移植性。** 针对 PyTorch CUDA 核函数编写的代码很少能不经修改地运行在 TPU、Apple Silicon 或边缘 NPU 上，被迫针对每个后端重写，拖慢了研究迭代。
- **依赖脆弱性。** 快速演进的库频繁引入破坏性变更，使多年后的复现变得困难；锁定环境和容器有所帮助，但在领域内的采用并不一致。仅 2026 年第四季度，MuJoCo 和 Isaac Lab 就都发布了大版本，因此报告仿真结果时应始终注明精确版本。

---

## 延伸阅读

- [PyTorch](https://pytorch.org/) — 占主导的研究框架
- [Hugging Face Hub](https://huggingface.co/) — 模型、数据集、Spaces
- [timm (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models) — 骨干网络库
- [nerfstudio](https://docs.nerf.studio/) — NeRF/3DGS 工具包
- [Weights & Biases](https://wandb.ai/) — 实验追踪
- [Trackio](https://github.com/gradio-app/trackio) — 基于 Hugging Face 的轻量级本地优先追踪工具
- [LeRobot](https://huggingface.co/docs/lerobot/index) — 机器人学习数据集与策略（VLA、模仿学习、强化学习）
- [gsplat](https://github.com/nerfstudio-project/gsplat) — CUDA 高斯泼溅光栅化库
- [Newton](https://github.com/newton-physics/newton) — 开放的 GPU 物理引擎（Linux 基金会）
- [Isaac Lab 3.0 公告](https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354)与 [MuJoCo 更新日志](https://mujoco.readthedocs.io/en/stable/changelog.html) — 2026 年底的两个仿真大版本
- [OpenCV 5](https://opencv.org/opencv-5/) — 新大版本的官方介绍
- [NVIDIA 宣布收购 Hugging Face](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/) — 公告与开放承诺（2026年9月）
- [SAM 3](https://github.com/facebookresearch/sam3) — 官方 SAM 3 / SAM 3.1 代码与检查点
