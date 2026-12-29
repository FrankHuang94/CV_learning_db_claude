# Software Tools & Frameworks

> **Last Updated:** December 2026
> **Level:** Foundational
> **Related Sections:**
> - [PhD Study Guide](./04_phd_study_guide.md)
> - [Efficient Architectures](../09_efficiency_and_deployment/01_efficient_architectures.md)
> - [Edge Deployment](../09_efficiency_and_deployment/03_edge_deployment.md)

> **🆕 December 2026 update:**
> - **Version snapshot re-checked on 29 December 2026** against PyPI: PyTorch 2.16, Transformers 5.27, diffusers 0.44, timm 1.0.32, JAX 0.12, LeRobot 0.7, Isaac Sim 6.3, **Isaac Lab 3.1**, **MuJoCo 4.2**, Newton 1.9, Genesis 1.7. gsplat and nerfstudio still have no new PyPI release.
> - **Two major versions landed in simulation:** Isaac Lab 3.0 (Oct 2026) makes the physics and rendering backends switchable, with Newton as an option; MuJoCo 4.0 (Nov 2026) adds speculative contacts and elasto-plasticity.
> - **LeRobot** now ships a full group of world-action-model policies (FLUX 3 Action, Cosmos 3, Praxis-1, Long-WAM, FastWAM and others) beside its VLAs.
> - Added **OpenCV 5** (first major version since 2018, June 2026), **Kornia** and **RF-DETR**, which were missing from this file.
> - **Ownership:** NVIDIA agreed in September 2026 to acquire Hugging Face (`transformers`, `diffusers`, LeRobot, the Hub). The deal is expected to close in the first half of 2027; nothing changes for users so far.

> **October 2026 update:**
> - Added a **version snapshot (October 2026)** checked against PyPI: PyTorch 2.14, Transformers 5.x (v5 GA in Jan 2026), timm 1.0.30, diffusers 0.41, JAX 0.11, LeRobot 0.6, Isaac Sim 6.2, MuJoCo 3.16, Newton 1.7, Genesis 1.4, Ultralytics 8.4 (YOLO26).
> - **Robotics stack:** LeRobot now ships π₀/π₀.₅, GR00T N1.7, SmolVLA, X-VLA, MolmoAct2 and world-model policies. **Newton** (Disney / Google DeepMind / NVIDIA; Linux Foundation) reached 1.0 in 2026 with MuJoCo Warp as its main solver.
> - **3D:** gsplat is still the standard Gaussian-splatting kernel library (sparse and multi-GPU rasterization on main in 2026). Feed-forward reconstruction (VGGT, MapAnything) is now a common replacement for COLMAP initialization. nerfstudio and MMDetection have had no PyPI release since 2024.
> - **Tracking:** W&B (acquired by CoreWeave in 2025) remains the default; Hugging Face's **Trackio** is a free local-first alternative. Papers With Code was sunset in July 2025, and its data is archived on Hugging Face.

---

## Overview

The productivity of a computer vision researcher is heavily mediated by a mature software stack: deep-learning frameworks, model hubs, domain-specific libraries, and experiment-tracking tools. Fluency with this ecosystem is not incidental—it determines how fast one can implement an idea, reproduce a baseline, and scale an experiment. The stack has consolidated around **PyTorch** as the dominant research framework (with JAX prominent for large-scale and TPU work), **Hugging Face** as the model/dataset distribution hub, and a constellation of task-specific libraries (timm, MMDetection, Detectron2, Open3D, nerfstudio) that package state-of-the-art implementations behind clean APIs.

A second axis is the **reproducibility and infrastructure tooling** that has become research currency in its own right: experiment trackers (Weights & Biases), versioned model hubs, and standardized data formats. Releasing clean, runnable code and pretrained weights through these channels materially increases a paper's impact and citation count (see [PhD Study Guide](./04_phd_study_guide.md)). This file surveys the core tools, what each is for, and how they fit together in a modern CV research workflow. (Tool ecosystems evolve quickly; verify current maintenance status before relying on any single library.)

---

## Deep-Learning Frameworks

- **PyTorch** — the default research framework: eager execution, dynamic graphs, vast ecosystem. `torch.compile` and FSDP/DDP (FSDP2) support large-scale training. Nearly all CV research code is PyTorch. Releases have come roughly every two months (2.9 in Oct 2025, 2.10 in Feb 2026, 2.14 in Sept, 2.15 in Oct and 2.16 on 17 Dec 2026), so pin the exact version in every released repository.
- **JAX** (+ Flax/Haiku) — functional, composable transforms (`grad`, `vmap`, `pmap`, `jit`); dominant for TPU and very-large-scale work (ViT-22B, much of DeepMind's stack). Steeper learning curve, excellent scaling. At the end of 2026 it is at JAX 0.12 / Flax 0.12, and it also powers GPU-parallel simulation (MuJoCo MJX, MuJoCo Playground) used for sim-to-real RL.
- **TensorFlow / Keras** — historically dominant, now mostly in production/legacy and some Google stacks. Keras 3 (3.16 in Dec 2026) is multi-backend (JAX/PyTorch/TF); TensorFlow releases have slowed to two minor versions in 2026 (2.21 in March, 2.22 in November).

## Model Hubs & Backbones

- **Hugging Face Hub** — the central repository for pretrained models, datasets, and Spaces; `transformers`, `diffusers`, `datasets`, `accelerate` libraries. The de-facto distribution channel for foundation models. **Transformers v5** (GA Jan 2026) repositions the library as the shared "model-definition" layer for training and inference engines. DINOv3, SAM 3 and the newer VLMs are supported natively. NVIDIA agreed on 3 September 2026 to acquire Hugging Face (about $12.9B, closing expected in the first half of 2027, subject to regulatory approval) and says the Hub will stay open to all models, clouds and accelerators.
- **timm** (PyTorch Image Models) — Ross Wightman's library of hundreds of CV backbones (ViTs, ConvNeXt, EfficientNet) with pretrained weights and a unified API; indispensable for classification/backbone baselines (see [CNN Architectures](../03_architectures/00_cnn_architectures.md)). DINOv3 backbones have been available since timm 1.0.20 (Sept 2025).

## Task-Specific Libraries

- **Classical and differentiable image processing** — **OpenCV**, still the default for I/O, calibration and classical geometry. **OpenCV 5.0** (June 2026; 5.1 on PyPI since Nov 2026) is its first major version since 2018: a rewritten DNN engine with much wider ONNX operator coverage, C++17 as the minimum, the legacy C API removed, and G-API and the classic ML module moved to `opencv_contrib`. The 4.x line is still maintained, so pin the major version. **Kornia** (0.10, Dec 2026) offers GPU-batched, differentiable equivalents in PyTorch.
- **Detection/Segmentation** — **Detectron2** (FAIR), **MMDetection / MMSegmentation / MMCV** (OpenMMLab), **Ultralytics** (YOLO). Standard implementations and configs. Maintenance has diverged. Ultralytics is very active (8.4 / **YOLO26** in Jan 2026; YOLO27 is previewed without weights or a launch date). **RF-DETR** (Roboflow, `rfdetr` 1.14) is an actively released real-time transformer detector. MMDetection's last release is v3.3.0 (Jan 2024), and Detectron2 is slow-moving. For segmentation, Meta's official **`sam3`** package (SAM 3 / SAM 3.1) has become the standard open-vocabulary segmentation and tracking tool.
- **3D & Rendering** — **Open3D** (point clouds/meshes; 0.20 in Sept 2026), **PyTorch3D**, **COLMAP** (SfM/MVS), **nerfstudio** (NeRF; last PyPI release 1.1.5, Nov 2024), **gsplat / 3DGS reference** (Gaussian splatting; see [Gaussian Splatting](../04_3d_vision_and_scene/02_gaussian_splatting.md)). gsplat's last tagged release is 1.5.3 (Jul 2025), but its main branch kept adding 3DGUT, sparse and multi-GPU rasterization and new camera/LiDAR models through 2026 (latest note: spherical-harmonics kernels, Aug 2026), so install from source for new features. COLMAP is healthy: `pycolmap` 4.2.1 dates from Sept 2026. **Feed-forward reconstruction** models (VGGT, which exports COLMAP format; MapAnything) are increasingly used to replace or initialize COLMAP (see [SfM and SLAM](../04_3d_vision_and_scene/03_sfm_and_slam.md)).
- **Generative** — **diffusers** (Hugging Face; 0.44 on 29 Dec 2026, including pipelines for Cosmos 3), ComfyUI/AUTOMATIC1111 (Stable Diffusion tooling); open 3D generators such as **TRELLIS.2** (MIT-licensed, with training code) and **SAM 3D Objects** (see [3D Generation](../04_3d_vision_and_scene/04_3d_generation.md)).
- **Robotics** — **LeRobot** (Hugging Face robot-learning library), **Isaac Lab**, **MuJoCo/MJX**, **robosuite** (see [Simulation and Data](../06_robotics_and_embodied_ai/05_simulation_and_data.md)).
  - **LeRobot** went from 0.4 (Oct 2025) to 0.5 (Mar 2026), 0.6 (Jul 2026) and 0.7 (Nov 2026). It now bundles imitation-learning (ACT, Diffusion, VQ-BeT), RL (HIL-SERL, TD-MPC) and VLA policies (π₀, π₀-FAST, π₀.₅, GR00T N1.7, SmolVLA, X-VLA, MolmoAct2, WALL-OSS, among others), plus eight world-model policies on its main branch (VLA-JEPA, LingBot-VA, FastWAM, Long-WAM, LaWAM, FLUX 3 Action, Cosmos 3 and Praxis-1). This makes it the de-facto common interface for open VLAs and world-action models.
  - **NVIDIA Isaac Sim / Isaac Lab:** Isaac Sim is pip-installable (6.0 in Mar 2026, 6.3 in Dec 2026). **Isaac Lab 3.0** (Oct 2026; 3.1 in Dec) is a major version in which physics, rendering and visualization backends can be switched without changing task code: Newton for physics, Newton Warp or OVRTX for rendering. It also adds policy export for deployment. Expect some porting work from 2.3.x.
  - **Newton** — an open, GPU-accelerated, differentiable physics engine built on NVIDIA Warp with OpenUSD support. It was initiated by Disney Research, Google DeepMind and NVIDIA, is now a Linux Foundation project, and uses **MuJoCo Warp** as its primary backend (1.0 in early 2026, 1.9 in Dec 2026).
  - **MuJoCo** (4.0 in Nov 2026, 4.2 in Dec 2026) with MuJoCo Warp / MJX for massively parallel GPU simulation. Version 4 adds speculative contacts, which stop fast objects from tunnelling through thin ones, and plastic deformation of springs and soft bodies. **Genesis** (1.0 in May 2026, 1.7 in Dec 2026) is an alternative GPU simulator.

## Experiment & Reproducibility Tooling

- **Weights & Biases (W&B)** — experiment tracking, sweeps, artifact/versioning, dashboards; the most widely used tracker (acquired by CoreWeave in 2025; the product continues). **Trackio** (Hugging Face/Gradio, 2025) is a free, local-first, W&B-API-compatible alternative that logs to HF Datasets/Spaces.
- **TensorBoard**, **MLflow**, **Hydra** (config management), **DVC** (data versioning).
- **Papers With Code** — historically the standard SOTA/leaderboard tracker. Meta sunset the original site in July 2025; its data dumps (papers, code links, evaluation tables) are archived on Hugging Face (`pwc-archive`), and Hugging Face's Daily/Trending Papers took over much of its discovery role.
- **Semantic Scholar / Connected Papers / arXiv** — literature discovery and citation graphs (see [PhD Study Guide](./04_phd_study_guide.md)).

```mermaid
graph LR
    A[PyTorch / JAX] --> B[timm / HF transformers<br/>backbones & models]
    B --> C[Task libs<br/>sam3 · gsplat · diffusers · LeRobot · Newton]
    C --> D[Train + track<br/>W&B · Trackio · Hydra]
    D --> E[Release<br/>HF Hub · GitHub]
    style B fill:#1d3557,color:#fff
    style E fill:#2d6a4f,color:#fff
```

---

## Tool Comparison

| Tool | Category | Best for | Note |
|------|----------|----------|------|
| PyTorch | Framework | General research | Dominant; eager + compile |
| JAX | Framework | Large-scale/TPU | Functional; great scaling |
| Hugging Face | Hub/libs | Model/data distribution | Central ecosystem |
| timm | Backbones | Classification baselines | Hundreds of pretrained models |
| OpenCV / Kornia | Image processing | I/O, calibration, classical and differentiable ops | OpenCV 5 needs C++17; pin 4.x or 5.x |
| Detectron2/MMDet | Detection | Detection/segmentation | Standard configs |
| nerfstudio/gsplat | 3D | NeRF/3DGS | Reproducible 3D |
| W&B | Tracking | Experiments/sweeps | Industry standard |
| Ultralytics | Detection | Real-time YOLO training/deploy | YOLO26 (8.4); AGPL-3.0 license |
| LeRobot | Robotics | Datasets + VLA/WAM/IL/RL policies | Common interface for open robot policies |
| Isaac Lab / Newton / MuJoCo | Simulation | GPU-parallel RL, sim-to-real | Newton = LF project; MuJoCo Warp backend; Isaac Lab 3 can run on Newton |

### Version Snapshot (29 December 2026)

| Package | Latest (PyPI, 29 Dec 2026) | Notable 2025–2026 milestone |
|---------|-------------------------|-----------------------------|
| torch | 2.16.0 (17 Dec) | 2.9 (Oct 2025) → 2.16 (Dec 2026), roughly bimonthly releases |
| transformers | 5.27.1 | v5.0 GA on 26 Jan 2026 |
| timm | 1.0.32 | DINOv3 support from 1.0.20; EMO/EMOv2 and TinyNeXt added in 1.0.32 |
| diffusers | 0.44.0 (29 Dec) | 0.36 (Dec 2025) → 0.44 (Dec 2026) |
| jax / flax | 0.12.2 / 0.12.12 | jax 0.8 (Oct 2025) → 0.12 (Oct 2026) |
| lerobot | 0.7.1 | 0.4 (Oct 2025), 0.5 (Mar 2026), 0.6 (Jul 2026), 0.7 (Nov 2026) |
| isaacsim / isaaclab | 6.3.0 / 3.1.0 | Isaac Sim 6.0 (Mar 2026); Isaac Lab 3.0 (Oct 2026) |
| newton | 1.9.0 | 1.0 (early 2026), Linux Foundation |
| mujoco / mujoco-warp | 4.2.0 / 4.2.0 | 4.0 (6 Nov 2026); MuJoCo Warp versioned in lockstep |
| genesis-world | 1.7.0 | 1.0 (May 2026) |
| opencv-python / kornia | 5.1.0.95 / 0.10.0 | OpenCV 5.0 (June 2026) |
| gsplat | 1.5.3 (Jul 2025) | Active main branch beyond the last tag |
| ultralytics / rfdetr | 8.4.265 / 1.14.2 | 8.4.0 / YOLO26 (Jan 2026) |
| open3d / pycolmap | 0.20.0 / 4.2.1 | Both released Sept 2026 |
| sam3 | 0.1.4 (May 2026) | SAM 3 (Nov 2025), SAM 3.1 checkpoints (Mar 2026) |
| wandb / trackio | 0.32.0 / 0.47.1 | Trackio launched 2025 |

*Versions change quickly; check `pip index versions <pkg>` before pinning.*

---

## Pros & Cons (framework choice)

| Aspect | PyTorch | JAX |
|--------|---------|-----|
| Ease of use | High; large community | Steeper curve |
| Scaling | Strong (FSDP, compile) | Excellent (pmap, TPU) |
| Ecosystem | Vast (timm, HF, Detectron2) | Smaller but growing |
| Debugging | Eager, intuitive | Functional, trickier |

---

## Open Problems & Research Gaps (tooling)

- **Reproducibility gaps.** Code release norms are improving but inconsistent; environment/version drift breaks reproduction.
- **Benchmark tooling fragility.** Leaderboard infrastructure (e.g., Papers With Code changes) is fragile and under-resourced.
- **Compute access.** Tooling assumes GPU/TPU access many researchers lack; democratization is incomplete.
- **Eval standardization.** No universal harness for fair CV/VLM evaluation across labs.
- **Edge/deployment gap.** Bridging research frameworks to optimized edge runtimes remains manual (see [Edge Deployment](../09_efficiency_and_deployment/03_edge_deployment.md)).
- **Robotics tooling immaturity.** Robot-learning software (LeRobot, sim interfaces) is younger and less standardized than core CV. LeRobot's policy zoo and Newton's multi-solver design are converging the stack, but checkpoint and action-space formats still differ across VLAs.
- **Abandonware risk.** Once-standard libraries (nerfstudio, MMDetection, Detectron2) have slowed or stopped releasing, while research moves to model-specific repositories (sam3, TRELLIS.2, vggt). Check a library's last release date before adopting it for a multi-year thesis. Ownership matters too: with Hugging Face due to join NVIDIA and W&B owned by CoreWeave, keep local copies of the checkpoints and logs you depend on.
- **Multi-backend portability.** Code written against PyTorch CUDA kernels rarely runs unmodified on TPUs, Apple Silicon, or edge NPUs, forcing per-backend rewrites that slow research iteration.
- **Dependency fragility.** Fast-moving libraries with frequent breaking changes make multi-year reproducibility difficult; pinned environments and containers help but are inconsistently adopted across the field. The last quarter of 2026 alone brought major versions of MuJoCo and Isaac Lab, so simulation results should always be reported with exact versions.

---

## Further Reading

- [PyTorch](https://pytorch.org/) — the dominant research framework
- [Hugging Face Hub](https://huggingface.co/) — models, datasets, Spaces
- [timm (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models) — backbone library
- [nerfstudio](https://docs.nerf.studio/) — NeRF/3DGS toolkit
- [Weights & Biases](https://wandb.ai/) — experiment tracking
- [Trackio](https://github.com/gradio-app/trackio) — lightweight, local-first tracker on Hugging Face
- [LeRobot](https://huggingface.co/docs/lerobot/index) — robot-learning datasets and policies (VLAs, IL, RL)
- [gsplat](https://github.com/nerfstudio-project/gsplat) — CUDA Gaussian-splatting rasterization library
- [Newton](https://github.com/newton-physics/newton) — open GPU physics engine (Linux Foundation)
- [Isaac Lab 3.0 announcement](https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354) and [MuJoCo changelog](https://mujoco.readthedocs.io/en/stable/changelog.html) — the two major simulation releases of late 2026
- [OpenCV 5](https://opencv.org/opencv-5/) — official overview of the new major version
- [NVIDIA to acquire Hugging Face](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/) — announcement and openness commitments (Sept 2026)
- [SAM 3](https://github.com/facebookresearch/sam3) — official SAM 3 / SAM 3.1 code and checkpoints
