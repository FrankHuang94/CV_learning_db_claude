# 重要实验室与研究组

> **英文原文：** [cv-knowledge-base/13_resources_and_meta/02_key_labs_and_groups.md](../../cv-knowledge-base/13_resources_and_meta/02_key_labs_and_groups.md)（本中文版供参考，内容以英文原文为准）

> **最后更新：** 2026年12月
> **难度级别：** 基础
> **相关章节：**
> - [具身智能概览与路线图](../06_robotics_and_embodied_ai/00_overview_roadmap.md)
> - [博士学习指南](./04_phd_study_guide.md)
> - [关键论文](./00_key_papers.md)

> **🆕 2026年12月更新：**
> - **AMD 收购 World Labs**（9 月 28 日宣布，2026年11月16日完成；据报道以约 82 亿美元股票支付）。**李飞飞**现任 AMD 执行副总裁兼首席科学家；Justin Johnson 和 Ben Mildenhall 在 AMD 内部领导 World Labs 团队，该团队先后发布了 Atlas（9 月）和 Martel（12 月）。**NVIDIA 同意收购 Hugging Face**（2026年9月3日，约 129 亿美元）；该交易尚未完成，预计于 2027 年上半年完成。
> - **Physical Intelligence** 发布 **π1**；据路透社和《福布斯》援引的消息人士，公司同日（12 月 16 日）以 206 亿美元估值融资约 15 亿美元。**Figure** 继 Helix 2.5 之后推出 The Loop，这是一处由 400 台机器人组成的真实世界强化学习设施（12 月 22 日）。
> - 更新产业实验室条目：Google DeepMind（Gemini 4、Gemini Robotics 2.5、Genie 4）、NVIDIA（GR00T 2、Cosmos 3）、OpenAI（GPT-6；Sora 已停止服务）、Meta（Superintelligence Labs 旗下的 Muse 模型家族）、Ai2（Molmo 3），以及中国实验室（Qwen4、RynnUnify、Hy3D 3.6）。
> - 已核实：AMI Labs 的 10.3 亿美元种子轮（2026年3月10日）、Figure 与 OpenAI 合作的终止，以及何恺明在 MIT 的教职（他还在 Google DeepMind 兼职）。已更正：GR00T N1.7 的*权重*采用 NVIDIA Open Model License（只有代码是 Apache-2.0）；AMI Labs 成立于 2025年12月。

> **2026年10月更新：**
> - **Meta** 于 2025 年将其 AI 研究整合进 Meta Superintelligence Labs。其 2025–2026 年发布的视觉成果包括 SAM 3 / SAM 3.1、SAM 3D、DINOv3 和 V-JEPA 2 / 2.1。**Yann LeCun 于 2025 年底离开 Meta**，创立了 **AMI Labs**，这是一家研究 JEPA 式世界模型的初创公司，据报道于 2026 年完成大额融资。
> - **Google DeepMind：** Genie 3、Gemini Robotics 1.5 / ER 1.5、Gemini 3、Veo 3.x，以及 CVPR 2026 最佳论文 D4RT（与 Oxford VGG 合作）。**NVIDIA：** GR00T N1.6 → N1.7、Cosmos Reason 2，以及 Newton 物理引擎（与 Google DeepMind 和 Disney Research 合作，现为 Linux 基金会项目）。
> - 学术界亮点：**Oxford VGG** 连续两年获得 CVPR 最佳论文（2025 年 VGGT、2026 年 D4RT）；**CMU** 获得 ICCV 2025 Marr 奖（BrickGPT）；**帝国理工学院**获得 ECCV 2026 最佳论文（HKTex）；**清华/微软**获得 CVPR 2026 最佳学生论文（TRELLIS.2）。
> - 初创公司变化：π₀.₅ / π\*₀.₆（Physical Intelligence）、Figure 03 以及 Figure 与 OpenAI 合作的终止、1X NEO 面向消费者开放预订、World Labs 推出 Marble、Covariant 创始人加入 Amazon。新增中国产业界实验室（Qwen、字节跳动 Seed）。

---

## 概述

计算机视觉研究由相对集中的一批产业实验室和学术研究组产出，其成果对领域方向的影响远超其数量占比。了解谁在哪里工作，以及每个研究组的研究计划和“风格”，对博士生很有实际价值：它决定了读谁的论文、信任谁的代码、去哪里申请实习，以及如何解读一篇论文的来源和可能的后续工作。整体格局分为两类：**产业研究实验室**（FAIR/Meta、Google DeepMind、OpenAI、NVIDIA、Microsoft Research）日益主导需要大规模算力的前沿工作；**学术研究组**（Berkeley BAIR、Stanford、CMU、MIT、Oxford VGG 等）贡献基础性思想、培养领域人才，并常与产业界合作。

2024–2026 年的一个标志性特征是**具身智能初创公司**的兴起：Physical Intelligence、Figure AI、1X、Skild AI、World Labs 等，它们常由下文所列学术研究组孵化，并吸纳其教师和学生（参见[具身智能概览](../06_robotics_and_embodied_ai/00_overview_roadmap.md)）。本文梳理主要研究组、其关注方向和代表性贡献。（人员流动频繁；下列隶属关系反映截至 2026年12月的情况，请自行核实最新状态。）2025–2026 年还出现了**前沿实验室重组**（Meta Superintelligence Labs）、资深研究者离职创业（LeCun → AMI Labs）、从产业界到学术界的教职流动（何恺明于 2024 年加入 MIT），以及首例对视觉原生初创公司的大型收购（AMD 收购 World Labs）。

---

## 产业研究实验室

- **FAIR / Meta AI** — 开放研究的重镇；SAM/SAM 2/SAM 3（概念分割，2025年11月；SAM 3.1 Object Multiplex，2026年3月）、SAM 3D（CVPR 2026 最佳论文荣誉提名）、DINO/DINOv2/DINOv3（2025年8月）、MAE、ImageBind、V-JEPA/V-JEPA 2（2025年6月）/V-JEPA 2.1（2026年3月）、VGGT（与牛津合作）、MapAnything、Llama。坚定致力于开放权重和自监督学习（参见[自监督学习](../03_architectures/03_self_supervised_learning.md)）。2025 年，Meta 将其 AI 工作重组到 **Meta Superintelligence Labs（MSL）** 之下，FAIR（Fundamental AI Research）隶属其中。阅读时请留意署名：SAM 3 和 SAM 3D 署名为 MSL，DINOv3 和 V-JEPA 2 署名为 FAIR。MSL 的产品线现为 **Muse** 家族（Muse Spark，2026年4月；Muse Image 2 / Video 2，2026年12月），发布在独立的 research.meta.ai 博客上。它部分闭源，但 Muse Spark Open 和 Muse Glimmer 提供开放权重。SAM 3.1、DINOv3 和 V-JEPA 2.1 仍是各自系列的最新版本。JEPA 世界模型议程的设计者 Yann LeCun **于 2025 年底离开 Meta**，创立了 AMI Labs（见下文）。
- **Google DeepMind** — 由 Google Brain 与 DeepMind 合并而成；RT-1/2/X、Gemini（Gemini 3，2025年11月；Gemini 4 Argon，2026年9月30日发布）、Gemini Robotics（1.5 于 2025年9月；2 于 2026年7月；**2.5** 于 2026年11月，并在梅赛德斯-奔驰开展 Apollo 2 试点）、Genie/Genie 2/Genie 3（2025年8月；Waymo World Model 的基础，2026）和 **Genie 4**（2026年10月，原生音频）、Gemini Omni、Veo 3.x、Imagen、ViT、Flamingo，以及 D4RT（CVPR 2026 最佳论文，与 Oxford VGG/UCL 合作）。Newton 物理引擎的共同发起方，MuJoCo / MuJoCo Warp 的维护者。研究覆盖基础 VLM、机器人和世界模型。
- **OpenAI** — GPT-4V/4o/GPT-5、GPT-6 家族（2026）、DALL·E 与 ChatGPT Images、CLIP（原创）、Sora / Sora 2（已停止服务：应用于 2026年4月，API 于 2026年9月）。组建 DALL·E 和 Sora 团队的 Aditya Ramesh 现领导其 “Worldsim” 团队和一项新的机器人工作。此前它与 Figure 的人形机器人合作于 2025年2月终止，此后 Figure 转向自研的 Helix VLA。
- **NVIDIA Research** — Cosmos（Predict 2.5、Transfer、Reason / Reason 2，以及自 2026年5月起统一的 **Cosmos 3** 家族）、GR00T N1 → N1.5 → N1.6 → N1.7（开放的 30 亿参数 VLA：代码为 Apache-2.0，权重采用 NVIDIA Open Model License；使用 Cosmos-Reason2 / Qwen3-VL 骨干，并用 2 万小时 EgoScale 人类视频预训练）→ **GR00T 2**（2026年11月；建立在 Cosmos 之上的 20 亿参数世界动作模型，权重尚不可下载）、RoboTTT 与 GRAIL（分别为 CoRL 2026 最佳学生论文和入围论文）、Isaac Sim（2026 年为 6.x 版本）/Isaac Lab 3.x、Newton（与 Google DeepMind 和 Disney Research 共同发起；现为 Linux 基金会项目）、NitroGen（CVPR 2026 荣誉提名）、FoundationPose、StyleGAN 系列、Instant-NGP；是机器人仿真与物理 AI 基础设施领域的主导力量（参见[仿真与数据](../06_robotics_and_embodied_ai/05_simulation_and_data.md)）。2026年9月，NVIDIA 同意收购 **Hugging Face**，即大多数开放视觉与机器人权重的分发中心（向股东支付约 119 亿美元，另加最高约 10 亿美元的留任计划）。交易预计于 2027 年上半年完成，尚待监管批准；NVIDIA 承诺保持该平台开放且不绑定特定硬件。
- **Microsoft Research** — Swin Transformer、BEiT、LayoutLM、Florence、CvT、TRELLIS / TRELLIS.2（CVPR 2026 最佳学生论文，与清华和中国科大合作）；在文档 AI、骨干网络和三维生成方面实力强劲。
- **Apple、艾伦人工智能研究所（Ai2）** — MobileViT/高效模型（Apple）；OLMo、ProcTHOR、Molmo → **Molmo 3**（2026年12月；开放的 4B/8B 权重，支持三维定位）、MolmoAct / MolmoAct2 开放动作推理模型（现已集成到 LeRobot）、具身基准（Ai2）。
- **中国产业界实验室** — 阿里巴巴 **Qwen**（Qwen2.5-VL → Qwen3-VL，被广泛使用的开放 VLM 骨干，NVIDIA 的 Cosmos-Reason2 也基于它构建 → 原生多模态的 Qwen4-35B-A3B，2026年12月）和**达摩院**（RynnUnify）；**字节跳动 Seed**（Seedance 视频生成、Depth Anything 3、机器人 VLA）；**腾讯**（Hy3D 三维生成、WeVisOne-VL）；商汤（SenseNova）；上海人工智能实验室（InternVL）。学术界的 VLA 工作如今所用的开放权重 VLM 骨干，很多来自这些实验室。

## 学术研究组（侧重机器人-CV）

- **UC Berkeley (BAIR)** — Sergey Levine、Pieter Abbeel、Trevor Darrell、Alyosha Efros、Jitendra Malik。机器人学习（BridgeData、参与 OpenVLA 开发、SuperMimic：CoRL 2026 最佳论文）、生成模型、表示学习，可以说是最具影响力的学术 CV/机器人研究组。
- **Stanford** — 李飞飞（Fei-Fei Li；ImageNet、空间智能；自 2026年11月起任 AMD 首席科学家，仍列于斯坦福教师名录）、Chelsea Finn（ALOHA、π₀ 联合创始人、元学习）、吴佳俊（Jiajun Wu）、Karen Liu。视觉 + 机器人学习 + 三维。
- **CMU** — 机器人研究所；Deepak Pathak、Abhinav Gupta、Shubham Tulsiani、Deva Ramanan、朱俊彦（Jun-Yan Zhu）、Changliu Liu。自监督机器人学习、三维、Genesis 仿真器（1.0 于2026年5月发布）；ICCV 2025 Marr 奖（BrickGPT）。
- **MIT** — CSAIL；Russ Tedrake（基于模型的控制、Diffusion Policy；同时正在创办一家仍处于隐身阶段的物理 AI 初创公司）、Antonio Torralba、Phillip Isola、Vincent Sitzmann（神经场）、Bill Freeman、何恺明（Kaiming He；2024 年从 FAIR 加入 MIT EECS，现已获终身教职；兼任 Google DeepMind 杰出科学家；ResNet、Mask R-CNN、MAE）。
- **Oxford VGG** — Andrew Zisserman、Andrea Vedaldi 等。连续两年获得 CVPR 最佳论文：VGGT（2025，与 Meta 合作）和 D4RT（2026，与 Google DeepMind/UCL 合作）。它是前馈式三维/四维重建领域领先的学术研究组。
- **其他值得关注的研究组** — 帝国理工学院（HKTex，ECCV 2026 最佳论文；Zafeiriou、Birdal）、清华大学（TRELLIS.2）、以色列理工学院（Technion；FlowEdit，ICCV 2025 最佳学生论文）、多伦多大学/Vector 研究所、普林斯顿、NYU、图宾根、ETH Zürich、上海人工智能实验室（InternVL/InternImage）、华中科技大学（Vision Mamba）。

## 具身智能初创公司（2024–2026）

- **Physical Intelligence (π)** — Karol Hausman、Sergey Levine、Chelsea Finn、Brian Ichter；π₀/π₀-FAST/π₀.₅ 流匹配（flow matching）VLA（π₀.₅ 权重在 openpi 中开放，自 2025年9月起支持 PyTorch），π\*₀.₆（2025年11月，在 VLA 之上加入了基于经验的强化学习）、π0.7（2026年4月），以及 **π1**（2026年12月16日），后者以 80 亿参数模型为骨干，并把动作作为一种预训练模态。π1 通过 API 向合作伙伴提供，并未开放权重。融资：2026年12月以 206 亿美元估值融资约 15 亿美元（依据路透社和《福布斯》援引的消息人士；公司未正式宣布），而 2025年11月的估值为 56 亿美元。
- **Figure AI** — Figure 02 和 Figure 03（2025年10月）人形机器人；Helix 系列 VLA（自 2025年2月与 OpenAI 合作结束后自研），最新为 **Helix 2.5**（2026年9月）：在 Index 人类行为数据集上预训练后，30 个未见过的家庭中的零样本成功率从 9% 提升到 56%（公司自评）。Figure 03 在 BMW 部署；**The Loop**（2026年12月）是一支由 400 台机器人组成的机队，以洗碗任务开展真实世界强化学习，尚未公布成功率。
- **1X Technologies** — NEO 人形机器人；获 OpenAI 投资；面向消费者的家用机器人。NEO 于 2025年10月开放预订；公司在加州 Hayward 设有工厂，拥有腱驱动的 25 自由度灵巧手，并设立了内部的世界模型实验室（2026）。截至 2026年12月下旬，我们未找到其大规模向客户交付的确认信息。
- **World Labs（自 2026年11月16日起隶属 AMD）** — 李飞飞、Justin Johnson、Ben Mildenhall 和 Christoph Lassner；空间智能与三维世界模型。**Marble**（2025年11月）可根据文本、图像或视频生成持久、可导出的三维世界；**Atlas**（2026年9月）在一个自回归扩散模型中统一了生成与重建；**Martel**（2026年12月）把单张图像转换为以高斯泼溅（Gaussian Splatting）或带纹理网格表示的三维世界。据报道 AMD 以约 82 亿美元股票完成收购，并表示该团队将继续开展基础模型研究，同时参与塑造其硬件。
- **AMI Labs（Advanced Machine Intelligence）** — 总部位于巴黎；由 Yann LeCun（执行董事长）在离开 Meta 后于 2025年12月创立，Alexandre LeBrun 任 CEO，谢赛宁（Saining Xie；NYU；ConvNeXt、DiT）任首席科学官。公司于 2026年3月10日宣布完成 **10.3 亿美元种子轮**，据报道投前估值为 35 亿美元。它追求 JEPA 式的预测性世界模型，而非生成式 LLM 的规模扩展。预计它将与 Meta、Google DeepMind 和 NVIDIA 争夺同一批自监督视频与世界模型人才（参见[世界模型](../06_robotics_and_embodied_ai/02_world_models.md)）。
- **Skild AI、Covariant（Pieter Abbeel）、Wayve** — 操作基础模型（Skild Brain，2025）、自动驾驶端到端（end-to-end）驾驶（Wayve 的 GAIA-4 世界模型；2026 年与梅赛德斯-奔驰签订量产协议）。Covariant 的创始人（Abbeel、Peter Chen、Rocky Duan）于 2024 年通过一项授权协议加入 Amazon，这是机器人学习初创公司以“收购式招聘”（acqui-hire）方式并入大型科技公司的一个例子。

---

## 研究组对比

| 研究组 | 类型 | 关注方向 | 代表性工作 |
|-------|------|-------|---------------------|
| FAIR / Meta (MSL) | 产业界 | 自监督学习、开放基础模型、世界模型 | SAM 3, DINOv3, V-JEPA 2, Muse |
| Google DeepMind | 产业界 | VLM、机器人、世界模型 | Gemini 4, Gemini Robotics 2.5, Genie 4 |
| NVIDIA | 产业界 | 仿真、物理 AI | Cosmos 3, GR00T N1.7 / GR00T 2, Isaac, Newton |
| Oxford VGG | 学术界 | 三维/四维重建、视频 | VGGT, D4RT |
| Berkeley BAIR | 学术界 | 机器人学习、生成模型 | OpenVLA, BridgeData, SuperMimic |
| Stanford | 学术界 | 视觉、机器人学习、三维 | ImageNet, ALOHA |
| Physical Intelligence | 初创公司 | 操作类 VLA | π₀, π₀.₅, π\*₀.₆, π1 |
| World Labs | 产业界（AMD） | 空间智能、三维世界 | Marble, Atlas, Martel |
| AMI Labs | 初创公司 | JEPA 世界模型 | （2025年12月成立；早期阶段） |

---

## 优缺点（博士生视角：产业界与学术界）

| 方面 | 产业实验室 | 学术研究组 |
|--------|--------------|-----------------|
| 算力/数据 | 充足；前沿规模 | 有限；倒逼巧思 |
| 自由度 | 受产品/战略约束 | 可自由选择问题 |
| 指导 | 资深研究者，反馈快 | 长期指导、教学 |
| 开放性 | 不一（部分闭源） | 通常公开发表 |

---

## 开放问题与研究空白（元层面）

- **算力鸿沟。** 前沿成果越来越需要产业级资源，压缩了学术界可开展的研究范围。
- **人才流失。** 教师和学生流向初创公司/产业界，重塑了学术界的研究能力。
- **闭源工作的可复现性。** 关键成果（Gemini Robotics、GPT-4o）无法被独立复现。
- **开放与封闭的张力。** 领域的开源传统与商业整合之间存在张力。
- **人才集中。** 少数研究组占据主导，引发对思想多样性的担忧。
- **数据护城河。** 机器人数据采集上的优势可能巩固现有领先者的地位（参见[优缺点与路线图](../06_robotics_and_embodied_ai/07_pros_cons_roadmaps.md)）。
- **实验室不稳定。** 频繁的重组（如 Meta 的 MSL 重组和 2025 年裁员）和创始人离职，使实验室的“风格”和代码维护更难预测。在基于某个代码库开展工作之前，请先确认它是否仍在维护。
- **初创公司“吸纳”。** 收购式招聘和授权交易（Covariant → Amazon）、整体收购（World Labs → AMD）以及数亿到数十亿美元级别的初创公司融资（Physical Intelligence、Skild AI、AMI Labs），把资深研究者拉离了公开发表。
- **平台依赖。** 如果 Hugging Face 交易完成，开放权重的主要分发中心、领先的 GPU 以及机器人仿真工具栈的很大一部分将归同一家公司所有。NVIDIA 承诺保持中立，监管机构尚未作出决定；博士论文所依赖的检查点应自行保留独立备份。
- **权重滞后于发布。** GR00T 2、π1 和 Gemini Robotics 2.5 都在 2026年11–12月发布，但均没有可下载的权重。学术研究组仍基于 GR00T N1.7、π₀.₅ 和开放的世界动作模型开展工作，比公开宣称的成果落后一代。

---

## 延伸阅读

- [BAIR Blog](https://bair.berkeley.edu/blog/) — 伯克利人工智能研究院
- [Meta AI Research](https://ai.meta.com/research/) — FAIR 论文发表
- [Google DeepMind](https://deepmind.google/research/) — 研究索引
- [Physical Intelligence](https://www.physicalintelligence.company/) — π₀ 与机器人基础模型
- [Stanford Vision & Learning Lab (SVL)](https://svl.stanford.edu/) — 视觉 + 机器人
- [Oxford Visual Geometry Group](https://www.robots.ox.ac.uk/~vgg/) — VGGT、D4RT
- [World Labs](https://www.worldlabs.ai/) — Marble、Atlas、Martel 与空间智能研究
- [AMD Completes Acquisition of World Labs](https://ir.amd.com/news-events/press-releases/detail/1306/amd-completes-acquisition-of-world-labs) — 新闻稿，2026年11月16日
- [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) — 开放的人形机器人 VLA 发布（N1.5 → N1.7）；[GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) 项目页面
- [NVIDIA 宣布收购 Hugging Face](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/) — 公告（2026年9月）；条款与时间安排见 NVIDIA 的 [Form 8-K](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000078/nvda-20260902.htm)
- [AMI Labs raises $1.03B (SiliconANGLE)](https://siliconangle.com/2026/03/10/yann-lecuns-new-startup-ami-labs-raises-1-03b-train-world-models/) — 种子轮融资，2026年3月
- [Physical Intelligence raises $1.5B at $20.6B (The Next Web)](https://thenextweb.com/news/physical-intelligence-1-5bn-20-6bn-valuation-pi1) — 据报道的融资与 π1 发布，2026年12月
- [Newton physics engine](https://github.com/newton-physics/newton) — 由 Disney Research、Google DeepMind 和 NVIDIA 发起的 Linux 基金会项目
