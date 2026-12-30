# 视频生成：从 Sora 到开源世界模拟器

> **英文原文：** [cv-knowledge-base/10_generative_vision/02_video_generation.md](../../cv-knowledge-base/10_generative_vision/02_video_generation.md)（本中文版供参考，内容以英文原文为准）

> **最后更新：** 2026年12月
> **难度级别：** 高级
> **相关章节：** [扩散模型](./01_diffusion_models.md) | [GAN 与 VAE](./00_gans_and_vaes.md) | [世界模型](../06_robotics_and_embodied_ai/02_world_models.md) | [评估与安全](./04_evaluation_and_safety.md)

> **🆕 2026年12月更新：**
> - **Sora 已停止服务**（网页与应用于 2026 年 4 月 26 日，API 于 2026 年 9 月 24 日）；本文仅将其作为历史保留。
> - 更新闭源前沿：Gemini Omni 1.2 Flash、Kling 4.0、Seedance 2.5、FLUX 3 / 3.1 Video、Muse Video 2。单次生成时长在 2026 年内由约 15 秒翻倍至约 30 秒。
> - 开放权重模型已具备规模化的原生音频：MiniMax H3（33B）、LTX-2.5（22B）、MAGI-2（482B MoE）、Kandinsky 6.0 Video、Vidu S3。
> - 流式生成一节新增 Wave Forcing、DuoMatching、Speculative/Semantic Forcing 与 Genie 4；并补充了对"视频模型作为推理器"的反面证据（VideoGym）。
> - 此前标注"据报道"的规格（Kling 2.6/3.0、Seedance 1.5/2.0、LTX-2）现已由一手来源确认。更正：VBench 总分、HunyuanVideo 的 VAE 压缩比、SVD 的基础模型，以及关于 Veo 2 与 Movie Gen 的说法。

> **2026年10月更新：**
> - 更正了 Sora 2 的时间线（发布于 2025 年 9 月 30 日，而非 2026 年），并新增 Veo 3.1（2025 年 10 月）与 Google 的 Gemini Omni（I/O 大会，2026 年 5 月；Omni Flash 开发者预览版于 2026 年 6 月开放）。
> - 新增**原生音视频联合生成**一节（Veo 3/3.1、Sora 2、Kling 2.6、Wan 2.5、LTX-2）以及 **Seedance**（字节跳动）一节。
> - 新增**自回归、少步与实时视频生成**一节（CausVid、Self Forcing、MAGI-1、Seaweed-APT），以及与交互式世界模型（Genie 3）的联系。
> - 新增**视频模型作为零样本视觉推理器**一节（Veo 3）；更新了对比表、关键论文、开放问题与延伸阅读。

---

## 概述

视频生成与图像合成处于质上不同的难度层级：时间连贯性、物理合理性、相机运动、长程依赖以及数秒的时长，都提出了无法通过独立生成各帧来满足的要求。2024 年之前的主流范式——循环网络、视频 GAN 或基于帧序列的自回归模型——难以生成超过几秒且视觉一致的画面。OpenAI 于 2024 年初发布的 Sora 表明，单一架构（作用于时空图块的扩散 Transformer）在大规模训练后，可根据文本或图像提示生成长达 60 秒、照片级逼真且物理上合理的视频，从根本上改变了该领域的预期。

现代模型背后的核心架构洞见，是把空间压缩与时间压缩统一到共享的 3D 潜空间中（通过 3D 因果 VAE），再由基于 Transformer 的扩散过程作用于"时空图块"（spacetime patches）——跨越若干帧和一个空间区块的连续 3D token。由于图块可以从任意分辨率、时长和宽高比的视频中提取而无需修改架构，同一个模型即可处理多种多样的生成任务。Peebles 与 Xie [Peebles2023] 首先证明，用 Transformer（DiT，扩散 Transformer）取代 U-Net 骨干在图像生成上的扩展性优于 U-Net；Sora 及其后继者将 DiT 扩展到了时空域。

截至 2026 年 12 月，视频生成格局分为闭源专有模型（Google 的 Veo 3.1 与 Gemini Omni 1.2 Flash、Kling 4.0、Seedance 2.5、FLUX 3.1 Video、Muse Video 2、Runway Gen-4.5）和快速演进的开放权重生态（MiniMax H3、MAGI-2、LTX-2.5、Kandinsky 6.0 Video、Vidu S3，以及较早的 Wan 2.2、HunyuanVideo 1.5 和 CogVideoX）。以 Sora 开启这一时代的 OpenAI 已退出该市场：Sora 应用于 2026 年 4 月关闭，API 于 2026 年 9 月关闭。2025–2026 年的决定性转变是**原生同步音频**——对白、音效和音乐与画面联合生成——由 Veo 3（2025 年 5 月）和 Sora 2（2025 年 9 月）率先大规模实现。第二个转变是**实时自回归生成**（Self Forcing、Wave Forcing、Genie 3/4），它模糊了视频生成器与交互式世界模型（World Model）之间的界限。第三个转变是**任务统一**：以文本、图像、参考素材和音频为条件的生成，以及编辑与延展，如今由同一个模型完成。开放权重模型在 2026 年 7 月已实现 2K 分辨率的音视频联合生成（MiniMax H3），因此与闭源前沿的差距以月而非以年计，不过能力最强的开放版本往往附带限制性许可。几乎所有主流系统都采用以流匹配（flow matching）而非 DDPM 训练的时空图块 DiT，体现了 SD3/FLUX 的经验对视频领域的影响。

---

## 核心架构：时空图块 DiT

Sora 风格的架构通过 3D 卷积将视频 $V \in \mathbb{R}^{T \times H \times W \times 3}$ 分解为时空图块：

```
视频 V (T x H x W x 3)
  --> 3D 因果 VAE 编码器
  --> 潜变量 L (T/t_c x H/s x W/s x C)    [典型取值 t_c=4, s=8]
  --> 图块化（p_t x p_h x p_w 个 token）
  --> 展平为长度为 N 的 token 序列
  --> Transformer 层（对全部 N 个 token 做自注意力）
  --> 反图块化
  --> 3D 因果 VAE 解码器
  --> 输出视频

N = (T/t_c / p_t) * (H/s / p_h) * (W/s / p_w)

对于 480p、5 秒 @ 24fps：
  T=120, H=480, W=854
  VAE 之后：30 x 60 x 107 x C
  图块大小 (1,2,2)：N = 30*30*54 = 48,600 个 token
```

Transformer 采用带 3D RoPE 位置编码的完整时空自注意力（HunyuanVideo、Wan），或高效近似（长视频与蒸馏实时变体中的稀疏 / 滑动窗口注意力）。文本条件通过对编码器嵌入的交叉注意力注入，或将文本 token 与视频 token 置于同一序列。2025 年之前通常使用 T5-XXL 作为编码器；2026 年的开放模型则改用大型语言模型或视觉-语言模型（MiniMax H3 用 Qwen3-VL-32B，MAGI-2 用 Qwen3.5-27B，LTX-2.5 用 Gemma 4 12B）。3D 因果 VAE 至关重要："因果"意味着某一帧的编码只依赖该帧及更早的帧，从而支持流式生成和时间一致性。

---

## Sora（OpenAI，2024–2026，已停止服务）

OpenAI 的 Sora [OpenAI2024] 使用作用于视频潜变量时空图块的 DiT。该产品已不复存在，但其设计为整个领域树立了模板。关键特性：

- **架构**：采用可变分辨率、可变时长时空图块的扩散 Transformer（DiT）；通过 DALL-E 风格的重新标注描述进行文本条件化。
- **时长**：2024 年研究预览版最长 60 秒。**Sora 2**（2025 年 9 月 30 日发布，同时推出社交类 iOS 应用"Sora"）可生成同步的对白与音效，能遵循多镜头指令，并引入了基于同意的"客串"（cameos）功能（用户可插入经验证的本人形象）；片段最初为 10 秒，后延长至 15 秒（Pro 用户的故事板模式为 25 秒）。Sora 2 的输出带有可见的移动水印以及 C2PA 元数据（参见[评估与安全](./04_evaluation_and_safety.md)）。
- **时空图块**：图块是同时跨越多帧和多个空间区域的 3D token，使模型对宽高比、分辨率和帧率不敏感——无需为不同格式设置单独的编码器。
- **物理与 3D 一致性**：Sora 在没有显式物理仿真的情况下，展现出涌现的 3D 一致性、物体恒存性以及一定的物理合理性（流体动力学、碰撞），这被归因于训练数据的规模。
- **训练数据**：未公开披露；估计涉及数千万个视频片段，并通过合成重标注实现文本对齐。
- **停止服务**：OpenAI 于 2026 年 3 月 24 日宣布关停，4 月 26 日关闭网页与应用，9 月 24 日关闭 API。2025 年 12 月与迪士尼签署的三年期角色授权协议也随之终止。仍在调用 Sora API 的流程都需要迁移。

OpenAI 发布的是技术报告而非完整的研究论文；许多架构细节始终未公开。

---

## Stable Video Diffusion（SVD）

Stable Video Diffusion [Blattmann2023] 通过以下方式将 Stable Diffusion 2.1 适配到视频：
1. 训练一个视频专用的 3D U-Net（在空间 U-Net 中插入时间注意力层）。
2. 图像到视频条件化：给定参考帧作为条件，生成 512×512 至 1024×576 分辨率的 14–25 帧。
3. 三阶段课程：图像预训练 → 视频预训练 → 高质量视频微调。

SVD 基础版不支持文本提示；运动幅度通过 `motion_bucket_id` 和 `augmentation_level` 控制。SVD-XT 将输出扩展到 25 帧。

---

## Runway Gen-3 Alpha 与 Kling

**Runway Gen-3 Alpha**（2024）是一个专有模型，支持根据文本或图像提示生成最长 10 秒、1280×768 的片段，强调电影级相机运动以及通过自然语言实现的导演式控制。**Gen-4.5**（2025 年末）发布时位列 Artificial Analysis 文本到视频排行榜第一，截至 2026 年 12 月仍是 Runway 在列的现行视频生成模型。

**Kling（可灵）**（快手，2024 年 6 月）将 3D VAE 与采用完整时空注意力的扩散 Transformer 相结合。其历次发布反映了该领域的重点变化：
- **Kling 2.6**（2025 年 12 月 3 日）：首个将人声、音效和环境声与画面一同生成的 Kling 版本。**Kling-Omni** 技术报告 [KlingTeam2025]（2025 年 12 月）介绍了背后的转变：以统一的多模态输入为条件，由一个模型完成生成、参考与编辑。
- **Kling 3.0**（2026 年 2 月 5 日）：片段最长 15 秒，支持可逐镜头控制的多镜头故事板以及多语言、多说话人音频；原生 4K 输出于 2026 年 4 月 23 日上线。
- **Kling 4.0**（2026 年 10 月）：单次生成最长 30 秒，最多 10 个关键帧和 15 项混合参考，支持立体声；10-bit HDR 宣布将在后续提供。面向二维动画的 **Kling 4.5 Preview** 于 2026 年 12 月 28 日开放。

---

## Veo 2 与 Veo 3

**Veo 2**（Google DeepMind，2024）：VideoPoet 的后继者，采用带视频专用 Transformer 骨干的潜在扩散模型。Google 宣布其输出最高可达 4K、时长可扩展至数分钟，并可用自然语言指定镜头与相机运动；发布时报告称在与主流模型的人工对比评分中取得最优结果。

**Veo 3**（Google I/O，2025 年 5 月）：新增与视频同步的原生音频生成（带口型同步的对白、环境声、音效）；架构细节未公开。支持最长 8 秒、带音频的 1080p 片段；扩展功能允许拼接成数分钟的视频。

**Veo 3.1**（2025 年 10 月）：音频更丰富、提示遵循更强，支持参考图像（"素材"，ingredients）条件、首尾帧插值和场景延展，通过 Google 的 Flow 电影制作工具和 Gemini API 提供（包括更便宜的 Veo 3.1 Fast 档位）。输出提供 1080p 与 4K。截至 2026 年 12 月，Veo 3.1 仍是现行的 Veo 模型；Google 更新的视频工作以 Omni 的名义发布。

**Gemini Omni**（Google I/O，2026 年 5 月）：Google 的"任意模态到视频"模型，可将文本、图像和音频的组合转换为视频，并支持对话式多轮视频编辑；**Gemini Omni Flash** 开发者预览版于 2026 年 6 月 30 日开放（API 初期支持 10 秒生成）。**Gemini Omni 1.2 Flash**（2026 年 11 月 5 日）已正式可用，原生生成 3–15 秒 720p 视频并可放大至 1080p 或 4K，多轮编辑可在整段片段内保持一致，定价为每秒 0.07 美元。这一产品线标志着视频生成被吸收进通用的多模态 Gemini 产品线，类似于 Nano Banana 吸收了图像生成（参见[扩散模型](./01_diffusion_models.md)）。

---

## CogVideoX（清华 / 智谱 AI）

CogVideoX [Yang2024] 是一个完全开源（Apache 2.0）的视频生成模型，基于 3D 因果 VAE + 专家 Transformer（Expert Transformer）架构：
- **CogVideoX-5B**：5B 参数；生成 720×480、6 秒、8fps 的片段；英文提示最长 226 个 token；最低需 12GB 显存。
- **架构**：带 3D RoPE 的专家 Transformer；全帧（时间 + 空间）注意力。
- 该模型在 UCF-101 上取得了有竞争力的 FVD 分数，并在 VBench 上展现出很强的文本-视频对齐能力。

---

## Movie Gen（Meta，2024）

Meta 的 Movie Gen [Polyak2024] 是一个 30B 参数的视频与音频生成基础模型（Foundation Model）：
- 文本到视频：1080p、16 秒 @ 16fps；音频协同生成模型（13B 参数）。
- 在约 10 亿个视频-文本对上训练；通过图像条件实现个性化生成。
- 架构：基于 Transformer 的时间自编码器 + 流匹配扩散；在 Meta 的人工评估中，其整体质量明显优于 Runway Gen-3（净胜率 35%），与 Kling 1.5 持平（3.9%）。
- 未开源；发布了详细的技术报告。

---

## Wan 2.x（阿里巴巴）

Wan（万相）[WanTeam2025] 是阿里巴巴推出的开源视频生成模型系列：
- **Wan 2.1**（2025 年 2 月）：首个在多个基准上达到专有模型质量的开源模型；支持 720p 文本到视频和图像到视频。
- **Wan 2.2**（2025 年 7 月）：混合专家（Mixture-of-Experts, MoE）架构——A14B 模型将*高噪声*去噪步骤（全局布局）和*低噪声*步骤（细节）分别路由到两个约 14B 的独立专家，因此每步计算量和显存占用保持在 2.1 的水平；在大幅扩充的图像 + 视频数据上训练，并带有电影美学标签。稠密的 **TI2V-5B** 模型使用 16×16×4 的高压缩 VAE，可在单张消费级 GPU 上生成 720p@24fps 视频。在人物主体的照片级真实感（面部细节、皮肤纹理、头发）上领先于其他开源模型。
- **Wan 2.5**（2025 年 9 月，预览版）：新增原生音视频生成（人声、音效、口型同步）；最初通过阿里云提供，而非以开放权重形式发布。
- **Wan 2.7、Wan 3.0 与 HappyWan**（2026）：仅通过阿里云 API 提供的后继版本。Wan 3.0 支持文本、图像、视频和音频参考，最长生成 30 秒；HappyWan（2026 年 12 月）标称最长 45 秒、1080p。最新的*开放* Wan 权重仍是 2.2 的衍生版本（如 2026 年 7 月的 Wan2.2-Animate-2），因此"Wan 是开源的"如今只对旧版本成立。

---

## HunyuanVideo（腾讯）

HunyuanVideo（混元视频）[KongTeam2024] 在首次发布时是参数规模最大的公开开源视频模型：
- 基础模型 **13B 参数**；3D 因果 VAE 在空间上压缩 8 倍、时间上压缩 4 倍，输出 16 个通道。
- 架构：带 3D RoPE 的全 Transformer；双流文本条件（CLIP + LLM）。
- **HunyuanVideo 1.5**（2025 年 11 月）：精简到 8.3B 参数，采用 16×16×4 的 VAE，并以超分辨率阶段输出 1080p；借助卸载（offloading）可在 14GB 显存上运行；擅长物理效果（流体动力学、布料模拟）。
- 人类偏好评估显示其运动质量可与闭源模型竞争。

---

## 原生音视频联合生成（2025–2026）

2025–2026 年的前沿把一个片段视为联合的视听信号。已公开的设计分为两类，二者都采用时间对齐的位置编码，使口型动作与撞击声等声音对齐：

- **双流**：独立的视频 DiT 流与音频 DiT 流（作用于频谱图或音频编解码器潜变量）通过双向交叉注意力或联合模块交换信息。LTX-2 刻意采用非对称设计（视频 14B、音频 5B）；Seedance 1.5 pro 与 Kandinsky 6.0 Video 也遵循这一模式。预训练的无声视频模型可直接复用为其中一个流。
- **单流**：视频、音频、文本与参考 token 组成一个打包序列，由共享层处理。MiniMax H3（33B 稠密模型，模态专属参数仅存在于输入/输出层与 AdaLN 层）和 MAGI-2（482B 混合专家模型，每个 token 激活约 27B）采用这一路线，使任意混合参考与编辑成为序列排布问题，而无需新增模块。

```
音视频联合流匹配（示意，双流形式）：
  z_v ~ 视频潜变量 (T_v x H x W x C_v),  z_a ~ 音频潜变量 (T_a x C_a)
  x_t = (z_v,t , z_a,t) = (1 - t) * (z_v, z_a) + t * (eps_v, eps_a)
  L = E || v_theta^V(x_t, t, c) - (eps_v - z_v) ||^2
    + lambda_a * E || v_theta^A(x_t, t, c) - (eps_a - z_a) ||^2
  跨模态同步：共享时间对齐的 RoPE，使第 k 帧 <-> 音频窗口 [k*T_a/T_v, (k+1)*T_a/T_v]
```

| 系统 | 发布时间 | 音频能力 | 备注 |
|--------|----------|------------------|-------|
| Veo 3 / 3.1 | 2025 年 5 月 / 10 月 | 对白、音效、环境声 | 首个大规模部署的音视频联合模型 |
| Sora 2 | 2025 年 9 月 | 对白、音效 | 客串功能（经同意的本人形象）；通过社交应用分发；**2026 年已停止服务** |
| Wan 2.5 | 2025 年 9 月（预览） | 人声、音效、口型同步 | 阿里云服务 |
| Kling 2.6 → 4.0 | 2025 年 12 月 3 日 → 2026 年 10 月 | 人声、音效、环境声；4.0 支持立体声 | Kling 2.6 是快手首个原生音频模型 |
| Seedance 1.5 pro / 2.0 / 2.5 | 2025 年 12 月 / 2026 年 2 月 / 2026 年 7 月 | 音视频联合，多语言与方言口型同步 | 字节跳动；自 2.0 起可接受音频片段作为参考 |
| LTX-2 / LTX-2.5 | 2026 年 1 月 / 7 月（开放权重） | 同步立体声音频 | Lightricks；LTX-2 最长生成 20 秒；LTX-2.5 为 22B；社区许可 |
| Gemini Omni | 2026 年 5 月 | 音频可作输入与输出 | 任意模态到视频，支持对话式编辑 |
| MiniMax H3 | 2026 年 7 月（开放权重） | 原生 32 kHz 立体声；11 种对白语言 | 768p 下 4–15 秒，经第二遍再生成可达 2K；社区许可 |
| FLUX 3 / 3.1 Video | 2026 年 8 月 / 12 月 | 多语言人声、音效、环境声 | 在图像、视频与音频上训练的单一模型；3.1 支持最多 8 项混合参考 |
| Kandinsky 6.0 Video | 2026 年 10 月（开源） | 44 kHz 音频，支持口型同步 | 3B Lite 与 29B Pro；5 秒片段，可超分至 1080p |
| MAGI-2 | 2026 年 11 月（权重于 12 月 20 日发布） | 44.1 kHz 立体声 | Sand AI；540p/720p，16 步采样、无需 CFG；非商用许可；bf16 推理需要 8 张各约 240 GB 显存的 GPU |

---

## Seedance（字节跳动）

**Seedance 1.0** [Seedance2025]（2025 年 6 月）是字节跳动 Seed 团队的视频基础模型。其技术报告强调：(i) 多来源数据整理及精确的稠密视频描述；(ii) 一个空间层与时间层解耦、并采用交错多模态位置编码的 DiT，原生支持文本到视频和图像到视频的**多镜头**生成（跨剪辑保持主体一致）；(iii) 使用多个奖励模型的视频专用 RLHF；(iv) 多阶段蒸馏加系统级优化，报告约 10 倍推理加速（在 NVIDIA L20 上约 41 秒生成一段 5 秒 1080p 视频）。发布时 Seedance 1.0 在第三方文本到视频和图像到视频竞技场中位居榜首。**Seedance 1.5 pro** [Seedance15]（2025 年 12 月）改用双分支 DiT，实现原生联合音频。**Seedance 2.0** [Seedance20]（2026 年 2 月在中国发布；模型卡于 2026 年 4 月公布）统一了架构，可接受文本、最多 9 张图像、3 段视频和 3 段音频，原生生成 480p 或 720p、4–15 秒的片段。**Seedance 2.5**（2026 年 7 月 31 日）将单次生成时长翻倍至 30 秒，并可多轮延展至数分钟，参考素材上限提高到 30 张图像、10 段视频和 10 段音频，还加入了时间戳级编辑。2.0 发布后，涉及名人和受版权保护角色的病毒式传播片段引发了好莱坞制片厂和行业机构的公开反对，这正说明了[评估与安全](./04_evaluation_and_safety.md)中讨论的肖像权与版权问题。

---

## 自回归、少步与实时视频生成

双向 DiT 对整个片段进行联合去噪，因此延迟随片段长度增长，而且在结束之前无法显示任何内容。2025–2026 年的一系列工作将其转换为**因果的流式生成器**：

- **CausVid** [Yin2025CausVid]（CVPR 2025）用 DMD 将双向教师模型蒸馏为块因果的自回归学生模型，并借助 KV 缓存实现逐帧流式输出。
- **Self Forcing** [Huang2025SelfForcing]（NeurIPS 2025）在学生模型*自身*推演出的上下文（而非真实帧）上训练自回归学生模型，并使用整体的视频级分布匹配损失，弥合了训练-测试之间的暴露偏差（exposure bias），在单张 GPU 上实现实时流式生成。
- **MAGI-1**（Sand AI，2025）是一个开源的（最大 24B）、按块自回归的视频扩散模型，专为流式生成和无限延展而设计。
- **Seaweed-APT** [Lin2025APT] 表明对抗后训练可以实现*单步* 720p 视频生成（参见 [GAN 与 VAE](./00_gans_and_vaes.md)）。
- **DuoMatching** [Zhan2026DuoMatching]（2026 年 10 月）保留 Self Forcing 的视频级联合匹配，并加入*边缘*匹配项：借助两个潜空间之间学习得到的桥接，让单帧也与更强的图像生成器对齐。在其自身评测中，4 步按块生成的学生模型 VBench 得分为 83.51，Self Forcing 为 81.52。
- **Wave Forcing** [Jin2026WaveForcing]（2026 年 11 月）消除了块与块之间的串行瓶颈：每个去噪阶段运行在各自的模型副本上，后面的块可以关注更干净但尚未完成的先前块。在 8 张 H200 上，4 步的 Wan2.1-1.3B 学生模型在 832×480 下达到端到端 134.8 FPS，是单 GPU 基线的 7 倍。
- 同期的两个互补思路：**Speculative Forcing** [Choi2026SpecForcing] 在 token 的草稿足够好时即将其冻结，而不是让每个 token 走完所有步骤；**Semantic Forcing** [He2026SemanticForcing] 加入语言模型规划器，当用户中途更改指令时，由其语义 token 引导因果渲染器。

```
Self Forcing（示意）：
  for 块 k = 1..K:
      x^k ~ G_theta( . | x^{<k}_generated , c )   # 少步去噪，KV 缓存保存自身过去的输出
  L = D( p_theta(x^{1:K}) || p_data(x^{1:K}) )     # 视频级 DMD / GAN / SiD 目标
  => 不使用教师强制（teacher forcing）；训练中遇到的误差与推理时一致
```

```
串行按块自回归：第 k 块需要 S 次去噪 + 1 次缓存刷新，之后第 k+1 块才能开始
Wave Forcing： 在第 r 轮，副本 s 对第 (r - s) 块执行阶段 s，所有副本并行
  => 流水线填满后，每一轮都输出一个完成的块
  => 8 张 GPU 上 7 倍提速降低的是延迟；每帧的 GPU 成本并未下降
```

实时生成也正在进入产品。**Vidu S3** [Zhang2026ViduS3]（2026 年 12 月，以社区许可开放权重）可在多张消费级 GPU 上流式输出 1080p，覆盖三类任务：会说话的角色、实时视频编辑，以及对代码驱动的游戏引擎的低保真画面进行重渲染。最后一种用法体现了更广泛的转变，2026 年 12 月的一篇综述称之为*生成式渲染* [Li2026GenRender]：由外部程序、引擎或 3D 代理决定发生什么，视频模型负责补全外观。

同样的要素也支撑着**交互式世界模型**：DeepMind 的 **Genie 3**（2025 年 8 月）可实时生成 24 fps、720p 的可导航环境，具备分钟级一致性和可通过提示触发的世界事件；2026 年初又开放了范围更广的"Project Genie"访问。**Genie 4**（2026 年 10 月 27 日）新增原生音频，并允许用户在运行过程中用自然语言引导场景；Google 称由 Gemini Omni 为其提供真实世界外观的依据。这些系统在[世界模型](../06_robotics_and_embodied_ai/02_world_models.md)中有详细介绍。

---

## 视频模型作为零样本视觉推理器

Wiedemer 等人 [Wiedemer2025]（"Video models are zero-shot learners and reasoners"）以一张输入图像和一条文本指令提示 Veo 3，并从生成的视频中读出答案。在没有任务特定训练的情况下，Veo 3 能完成分割、边缘检测、物理属性推理、图像编辑，以及走迷宫、对称补全等简单视觉推理任务——相比 Veo 2 有大幅提升。作者认为，视频模型可能会像 LLM 之于语言那样，成为通用的视觉基础模型（以"帧链"，chain-of-frames，类比思维链）。然而，Physics-IQ 等以物理为重点的基准表明，视觉真实感与物理理解之间的相关性仍然很弱（参见[评估与安全](./04_evaluation_and_safety.md)）。

后续证据将*感知*与*推理*区分开来。在感知上，这一论断经得起检验：Google 的 Vision Banana [Gabeur2026] 及其可复现版本 Open Vision Banana [Jadon2026] 把图像生成器变成零样本的分割与深度模型，可与专用模型匹敌（开源版本在 Cityscapes 上达到 73.9 mIoU）。在推理上则目前并不成立：VideoGym [Chen2026VideoGym]（2026 年 12 月）逐帧验证整段视频，发现基础模型得分接近零，而监督或强化学习后训练仅在熟悉的任务模式上有帮助，在未见任务或新的规则组合上又回落至接近零。

---

## 模型对比表

| 模型 | 机构 | 开源 | 最大时长 | 最大分辨率 | 架构 | 音频 | 主要优势 |
|-------|-------------|------|-----------|---------|-------------|-------|-------------|
| Veo 3.1 | Google DeepMind | 否 | 8s（可延展） | 1080p / 4K | LDM Transformer | 是 | 相机控制、音频同步、参考图像 |
| Gemini Omni 1.2 Flash | Google DeepMind | 否 | 15s | 原生 720p，可放大至 4K | 多模态 Gemini（未公开） | 是 | 任意模态到视频、对话式编辑、价格 |
| Runway Gen-4 | Runway | 否 | 10s | 1280×768 | 专有 DiT | 否 | 电影级运动；后继为 Gen-4.5 |
| Kling 4.0 | 快手 | 否 | 30s | 4K（厂商自述） | DiT，统一多模态（未公开） | 是（立体声） | 10 个关键帧、15 项参考、多镜头 |
| Seedance 2.5 | 字节跳动 | 否 | 30s（可延展） | 未披露（2.0 为 720p） | 音视频联合（未公开） | 是 | 单次长叙事、参考素材容量大 |
| FLUX 3.1 Video | Black Forest Labs | 否 | 20s（FLUX 3） | 最高 4K | 图像-视频-音频联合模型 | 是 | 混合参考、统一编辑 |
| Muse Video 2 | Meta | 否 | 30s | 720p | 未披露 | 是 | 图像、视频与音频参考；片段续写（2026 年 12 月） |
| MiniMax H3 | MiniMax | 权重（社区许可） | 15s | 768p；经再生成达 2K | 33B 单流 DiT | 是（立体声） | 混合参考；2026 年末开放研究的常用基座 |
| MAGI-2 | Sand AI | 权重（非商用） | 未披露 | 720p | 482B MoE DiT（激活约 27B） | 是（立体声） | 超大规模稀疏 MoE；16 步、无 CFG |
| LTX-2 / 2.5 | Lightricks | 权重（社区许可） | 20s（LTX-2） | 1080p；经放大达 4K | 14B 视频流 + 5B 音频流；2.5 为 22B | 是（立体声） | 速度、LoRA 生态 |
| Kandinsky 6.0 Video | Kandinsky Lab | 是 | 5s | 经超分达 1080p | 3B / 29B 双流 CrossDiT | 是 | 小型开源音视频模型 |
| HunyuanVideo 1.5 | 腾讯 | 是 | 5s（121 帧） | 720p；经超分达 1080p | 8.3B DiT + 3D VAE | 否 | 借助卸载可在 14 GB 显存上运行 |
| Wan 2.2 | 阿里巴巴 | 是（Apache-2.0） | 5s | 720p | MoE DiT | 否 | 照片级真实的人物、生态 |
| CogVideoX-5B | 智谱 AI | 是 | 6s | 720×480 | 5B 专家 Transformer | 否 | 轻量、易用 |
| Movie Gen（研究，2024） | Meta | 否 | 16s | 1080p | 30B 流 Transformer | 是 | 公开了详细报告 |
| Sora 2（2026 年已停止服务） | OpenAI | 否 | 10–25s | 1080p | DiT 时空图块 | 是 | 历史参照 |

---

## 关键论文

| 论文 | 作者 | 年份 | 会议/期刊 | 核心贡献 |
|-------|---------|------|-------|-----------------|
| Scalable Diffusion Models with Transformers (DiT) | Peebles & Xie | 2023 | ICCV | 用 Transformer 取代 U-Net；表明 ViT 的扩展规律适用于扩散模型 |
| Video generation models as world simulators (Sora) | OpenAI | 2024 | Technical Report | 时空图块；可变分辨率/时长生成；60 秒视频 |
| Stable Video Diffusion (SVD) | Blattmann et al. | 2023 | arXiv | 基于时间 U-Net 的图像到视频；三阶段训练课程 |
| CogVideo | Hong et al. | 2022 | ICLR | 首个大规模预训练的文本到视频 Transformer |
| CogVideoX | Yang et al. | 2024 | arXiv | 开源专家 Transformer；3D 因果 VAE；有竞争力的 FVD |
| Movie Gen | Polyak et al. (Meta) | 2024 | arXiv | 30B 模型；视频 + 音频联合；1080p 16 秒 |
| HunyuanVideo | Kong et al. (Tencent) | 2024 | arXiv | 13B 开源模型；双流条件；3D RoPE |
| HunyuanVideo 1.5 | Wu et al. (Tencent) | 2025 | arXiv (2511.18870) | 8.3B 开源模型；16×16×4 VAE；选择性滑动图块注意力；超分辨率阶段 |
| Emu Video | Girdhar et al. (Meta) | 2023 | CVPR 2024 | 分解式文本 + 图像到视频；时间一致性 |
| From Slow Bidirectional to Fast Autoregressive Video Diffusion (CausVid) | Yin et al. | 2025 | CVPR | 通过 DMD 蒸馏为块因果的流式生成器 |
| Wan: Open and Advanced Large-Scale Video Generative Models | Wan Team (Alibaba) | 2025 | arXiv | Wan 2.1（14B/1.3B）技术报告；Wan-VAE；开放权重 |
| Seedance 1.0 | ByteDance Seed | 2025 | arXiv | 原生多镜头文生视频/图生视频；视频 RLHF；约 10 倍蒸馏推理加速 |
| Self Forcing | Huang et al. | 2025 | NeurIPS | 在自身推演上训练自回归视频扩散；实时流式生成 |
| Diffusion Adversarial Post-Training (Seaweed-APT) | Lin et al. (ByteDance) | 2025 | ICML | 通过对抗后训练实现单步视频生成 |
| Video models are zero-shot learners and reasoners | Wiedemer et al. (Google DeepMind) | 2025 | arXiv | Veo 3 零样本完成感知/操控/推理任务；"帧链" |
| Kling-Omni Technical Report | Kling Team | 2025 | arXiv (2512.16776) | 以多模态输入为条件、统一生成、参考与编辑的通用模型 |
| LTX-2: Efficient Joint Audio-Visual Foundation Model | HaCohen et al. | 2026 | arXiv (2601.03233) | 非对称的 14B 视频流 + 5B 音频流；开放权重；最长 20 秒并带立体声 |
| Seedance 2.0 | Team Seedance (ByteDance) | 2026 | arXiv (2604.14148) | 以文本、图像、视频和音频为参考的统一音视频生成；4–15 秒 |
| DuoMatching | Zhan et al. | 2026 | arXiv (2610.03543) | 视频级联合匹配 + 借助图像教师的帧级边缘分布匹配 |
| Wave Forcing | Jin et al. | 2026 | arXiv (2611.00859) | 在多个模型副本上错开去噪阶段；每轮前向输出一个块 |
| Vidu S3 | Zhang et al. | 2026 | arXiv (2612.05429) | 开放权重的实时 1080p 数字人、视频编辑与游戏渲染 |
| Can Video Generation Models Really Learn to Reason? (VideoGym) | Chen et al. | 2026 | arXiv (2612.19990) | 后训练的视频模型无法泛化到未见任务或规则组合 |

---

## 基准性能

| 模型 | 数据集 | 指标 | 分数 | 备注 |
|-------|---------|--------|-------|-------|
| Sora | UCF-101 | FVD | 未公开报告 | 技术报告；未披露 FVD |
| SVD | UCF-101 | FVD | 242 | 14 帧，256px |
| CogVideoX1.5-5B | VBench Total | 分数 | 80.3 | 长提示版 VBench，以下三行均由 SkyReels-V2 论文测得 |
| HunyuanVideo-13B | VBench Total | 分数 | 82.7 | 相同协议（质量 84.4，语义 76.2） |
| Wan2.1-14B | VBench Total | 分数 | 83.7 | 相同协议（质量 84.2，语义 81.4） |
| HiDream-O1-Video | VBench 排行榜 Total | 分数 | 89.74 | 自报 2026 年 12 月排名第一（2612.22396）；提示不同，与上述各行不可直接比较 |
| Movie Gen | 人类偏好 vs Kling 1.5 | 净胜率 | 3.9% | Meta 评估；统计上持平（对 Runway Gen-3 为 35%） |
| Veo 2 | EvalCrafter | Overall | 未公开报告 | Google 在专有基准上的评估 |
| Seedance 1.0 | Artificial Analysis Video Arena（T2V、I2V） | 排名 | 发布时第一（2025 年 6 月） | 第三方人类偏好竞技场；排名变化频繁 |
| Self Forcing（基于 Wan-1.3B） | 流式延迟 | 吞吐量 | 单张 H100 上 17.0 FPS | 首帧延迟 0.69 秒，按块生成版本 |
| Wave Forcing（基于 Wan2.1-1.3B） | 流式，832×480 | 吞吐量 | 8 张 H200 上端到端 134.8 FPS | 4 步；VBench Total 80.7（5 步为 81.6） |

---

## 优缺点

| 方面 | 优点 | 缺点 |
|--------|------|------|
| **时空 DiT** | 统一架构可处理任意分辨率/时长；时间一致性强；随算力扩展良好 | 长序列上的二次注意力代价高；长视频需要窗口注意力近似 |
| **开放权重模型** | MiniMax H3、LTX-2.5 与 MAGI-2 提供原生音频与混合参考；社区庞大；可微调 | "开放"往往意味着限制性的社区许可或非商用许可；硬件需求从 14 GB（HunyuanVideo 1.5）到 8 张约 240 GB 的 GPU（MAGI-2）不等 |
| **视频中的流匹配** | 比 DDPM 采样更快、一致性更好；SD3/FLUX 的经验可迁移 | 极长序列下训练不稳定；运动 ODE 的积分误差随时间累积 |
| **文本条件化** | 自然语言控制；对新概念零样本泛化 | 通过文本精确控制运动、轨迹或时间并不可靠；"镜头缓慢推近"之类的语义不明确 |
| **专有前沿** | Veo、Gemini Omni、Kling 与 Seedance 实现接近照片的真实感并带音频 | 权重闭源；无法进行社区微调；失败模式不透明；产品可能被下线（如 2026 年的 Sora） |

---

## 开放问题与研究空白

- **长视频连贯性**：对于电影级生成器，在远超 30 秒的时长上保持身份、光照和场景布局的一致性仍未解决：约 30 秒是 2026 年单次生成的常见上限（HappyWan 标称 45 秒），更长的作品依靠反复延展拼成。交互式世界模型（Genie 3）在 720p 下达到分钟级一致性，但依靠的是仍会漂移的自回归记忆；显式场景记忆（3D 缓存、检索过去的帧）与隐式上下文之间如何取舍，仍是开放的设计问题。WorldAtlas [Tian2026WorldAtlas] 在 19 个模型上测量了这种漂移：推演时长从 30 秒增至 60 秒时，其中 18 个模型的动作准确率下降。
- **自回归视频中的暴露偏差**：Self Forcing 式训练减少但并未消除长推演中的误差累积；如何把实时因果生成与双向教师模型的质量结合起来仍是开放问题。
- **物理准确性**：当前模型展现出涌现的物理合理性，但在刚体碰撞、流体飞溅和可变形体动力学上会可预见地失败。整合可微物理仿真器或物理信息损失是一个活跃方向。
- **相机轨迹控制**：自然语言的相机指令（"缓慢推近"、"180° 环绕"）的落地效果很差。视频模型中正在探索显式的相机条件（外参矩阵序列），类似于图像领域的 ControlNet。
- **高效长视频生成**：生成 5 分钟以上的 1080p 视频需要分层潜表征或流式架构。开放的流式模型已经存在（MAGI-1、Self Forcing、Vidu S3），但质量仍落后于双向生成器。在当前 token 密度下，内存需求随时长线性增长。
- **音视频同步**：Veo 3/3.1、Kling、Seedance、LTX-2 和 MiniMax H3 表明音视频联合生成可行且具有商业价值，但精确的音素-视素对齐、多说话人对白归属以及画内声源绑定仍不够精确，且尚无衡量音视频同步质量的标准基准。
- **肖像、同意与版权**：经同意的客串功能（由现已关闭的 Sora 2 首创）以及制片厂对 Seedance 2.0 输出的反对表明，控制对真实人物和受保护角色的生成已成为首要的产品约束；相应的技术手段（身份过滤器、肖像登记、来源证明）尚不成熟。
- **评估**：VBench 和 EvalCrafter 捕捉了质量的部分维度，但没有基准能充分衡量物理真实感、3D 一致性或细粒度的时间忠实度。关于将视频生成视为世界建模的讨论，参见[世界模型](../06_robotics_and_embodied_ai/02_world_models.md)。
- **个性化与一致性**：在不微调的情况下跨镜头保持主体身份（特定人物、物体），需要比 IP-Adapter 类方法泛化更好的稳健参考图像条件化。

---

## 延伸阅读

- [OpenAI Sora Technical Report (2024)](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Peebles & Xie (2023), "Scalable Diffusion Models with Transformers," ICCV 2023](https://arxiv.org/abs/2212.09748)
- [Kong et al. (2024), "HunyuanVideo: A Systematic Framework For Large Video Generation Model"](https://arxiv.org/abs/2412.03603)
- [Polyak et al. (2024), "Movie Gen: A Cast of Media Foundation Models," Meta arXiv](https://arxiv.org/abs/2410.13720)
- [Yang et al. (2024), "CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer"](https://arxiv.org/abs/2408.06072)
- [Blattmann et al. (2023), "Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets"](https://arxiv.org/abs/2311.15127)
- [OpenAI (2025), "Sora 2 is here"](https://openai.com/index/sora-2/)（历史资料）以及 [OpenAI Help Center (2026), "What to know about the Sora discontinuation"](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation)
- [Google DeepMind，Veo 模型页面](https://deepmind.google/models/veo/)
- [TechCrunch (2026), "Google's Gemini Omni turns images, audio, and text into video"](https://techcrunch.com/2026/05/19/googles-gemini-omni-turns-images-audio-and-text-into-video-and-thats-just-the-start/) 以及 [Google (2026), "Start building with Nano Banana 2 Lite and Gemini Omni Flash"](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni-flash-nano-banana-2-lite/)
- [Wan Team (2025), "Wan: Open and Advanced Large-Scale Video Generative Models"](https://arxiv.org/abs/2503.20314) 以及 [Wan 2.2 代码库](https://github.com/Wan-Video/Wan2.2)
- [ByteDance Seed (2025), "Seedance 1.0: Exploring the Boundaries of Video Generation Models"](https://arxiv.org/abs/2506.09113)
- [Yin et al. (2025), "From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"（CausVid），CVPR 2025](https://arxiv.org/abs/2412.07772)
- [Huang et al. (2025), "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"](https://arxiv.org/abs/2506.08009)
- [Wiedemer et al. (2025), "Video models are zero-shot learners and reasoners"](https://arxiv.org/abs/2509.20328)
- [Google DeepMind (2025), "Genie 3: A new frontier for world models"](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/)
- [Google (2026), "Gemini Omni 1.2 Flash"](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemini-omni-1-2-flash/)
- [Kling AI (2026), "Kling AI Launches 3.0 Model"](https://www.prnewswire.com/news-releases/kling-ai-launches-3-0-model-ushering-in-an-era-where-everyone-can-be-a-director-302679944.html)
- [Team Seedance (2025), "Seedance 1.5 pro"](https://arxiv.org/abs/2512.13507)
- [ByteDance Seed (2026), "Introducing Seedance 2.5"](https://seed.bytedance.com/en/blog/one-take-creation-flexible-referencing-introducing-seedance-2-5)
- [MiniMax-H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [MAGI-2 model card (Sand AI)](https://huggingface.co/sand-ai/MAGI-2)
- [Team Kandinsky (2026), "Kandinsky 6.0 Video"](https://arxiv.org/abs/2610.05608)
- [Choi et al. (2026), "Speculative Forcing for Efficient Autoregressive Video Generation"](https://arxiv.org/abs/2610.22347)
- [He et al. (2026), "Semantic Forcing"](https://arxiv.org/abs/2611.41909)
- [Li et al. (2026), "Video Models as Generative Renderers"](https://arxiv.org/abs/2612.02428)
- [Gabeur et al. (2026), "Image Generators are Generalist Vision Learners"](https://arxiv.org/abs/2604.20329)
- [Jadon et al. (2026), "Open Vision Banana"](https://arxiv.org/abs/2611.15844)
- [Tian et al. (2026), "WorldAtlas"](https://arxiv.org/abs/2612.29238)
