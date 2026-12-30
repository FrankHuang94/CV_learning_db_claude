# 多模态大语言模型：2025–2026 年技术前沿

> **英文原文：** [cv-knowledge-base/12_research_frontier_2024_2026/03_multimodal_llm_2025_2026.md](../../cv-knowledge-base/12_research_frontier_2024_2026/03_multimodal_llm_2025_2026.md)（本中文版供参考，内容以英文原文为准）

> **最后更新：** 2026年12月
> **难度级别：** 研究前沿
> **相关章节：**
> - [大型视觉-语言模型](../05_multimodal_vision_language/02_large_vision_language_models.md)
> - [VLA 与具身智能前沿](./04_vla_embodied_2025_2026.md)
> - [未来趋势](./07_future_trends.md)

> **🆕 2026年12月更新：**
> - 新一代前沿模型：**Gemini 4**（Argon、Carbon）、**GPT-6** 系列（至 GPT-6.3 Astra）与 **Claude Opus 5.5 / 5.6**；新增采用同源精确数字的对比表。
> - **MMMU-Pro 已接近饱和**：最佳闭源模型为 89.5%，最佳开放权重模型为 83.9%（Artificial Analysis，2026 年 12 月 29 日）。
> - 新增开放权重模型简介：Qwen4-35B-A3B、Molmo 3、Kimi K3.1 Pro、Mistral Large 4、Muse Spark Open、Nemotron 3.5 Super VL、WeVisOne-VL 等。
> - 新增架构说明：用于原生 1M token 多模态上下文的线性/稀疏混合注意力，以及原生音视频感知。
> - 新增一节，介绍前沿多模态大模型直接充当机器人策略（GPT-6 Astra 在 RoboDojo 上的表现）。

> **2026年10月更新：**
> - 补充 2025–2026 年前沿：**GPT-5**（MMMU 84.2%）、**Gemini 3 Pro**（MMMU-Pro 81.0%、Video-MMMU 87.6%、ScreenSpot-Pro 72.7%），以及评测重心从 MMMU 向 MMMU-Pro / Video-MMMU / GUI 定位的转移。
> - 新增开放模型简介：**Qwen3-VL**（2B–235B-A22B，Interleaved-MRoPE、DeepStack，256K→1M 上下文）、**InternVL3 / InternVL3.5**（Cascade RL，最大 241B-A28B）、**Qwen3.5 / Qwen3.6**（早期融合多模态预训练）、GLM-4.5V/4.6V、MiniCPM-V 4.5–4.7、PerceptionLM。
> - 新增架构家族：**早期融合以及理解+生成一体化模型**（Qwen3.5、BAGEL、Emu3.5），以及强化学习/“思考”式后训练。
> - 更正了“没有开放模型提供 1M token 多模态上下文”的开放问题表述（Qwen3-VL 原生支持 256K，可扩展至 1M）；对未经核实的第三方分数加以限定说明。

---

## 概述

2024 至 2026 年间，多模态大语言模型（MLLM）走向决定性的成熟：从在冻结语言模型上外挂视觉适配器，转向在文本、图像、音频和视频上端到端训练的原生多模态架构。当前的竞争前沿由四个维度定义：（1）感知广度——单一模型原生处理多少种模态与分辨率；（2）上下文长度——从 32 K token 到 1 M+ token，解锁小时级视频理解；（3）推理深度——基于视觉证据的数学与科学问题求解；（4）开放/闭源差距——开源社区能在多大程度上复现闭源模型的性能。

闭源模型在 2024 年一路领先。GPT-4o（2024 年 5 月）将文本、视觉和音频统一到单个端到端全模态解码器中，确立了新的参照点，在 MMMU 上达到 69.1%，显著超越其前身 GPT-4V。Google 的 Gemini 1.5 Pro 以稀疏混合专家架构开辟新局，支持多达 1 M token 的混合模态上下文——足以摄入并推理整部长片。到 2025 年初，Gemini 2.0 Flash 以更低推理成本在 MMMU 上达到 70.7%，延续了这一谱系；而 Anthropic 的 Claude 3.5/3.7 Sonnet 视觉版本将文档理解推到 DocVQA 接近 96%。

开源领域经历了平行的革命。InternVL2.5-78B 成为首个在 MMMU 上超过 70% 的开放模型（使用思维链时为 70.1%），Qwen2.5-VL-72B 在 MathVista（74.8）、MMBench（88.6）和 DocVQA（96.4）上达到或超过许多闭源基线。到 2026 年中，领先的开放与闭源模型在标准基准上的功能差距已大幅缩小，但闭源模型在智能体、长时程和安全敏感任务上仍保有优势。

自 2025 年中起，前沿再次推进。**推理（“思考”）模型**成为默认：GPT-5（2025 年 8 月）报告 MMMU 84.2%、MMMU-Pro 78.4%；Gemini 3 Pro（2025 年 11 月）报告 MMMU-Pro 81.0%、Video-MMMU 87.6%、ScreenSpot-Pro（GUI 定位）72.7%——因此 MMMU 本身已接近饱和，评测已转向更难的视频与智能体基准。在开放权重方面，**Qwen3-VL**（2025 年 9–11 月）与 **InternVL3.5**（2025 年 8 月）采用 MoE 语言主干（235B-A22B 和 241B-A28B）、强化学习后训练和长原生上下文；**Qwen3.5**（2026 年 2 月）转向**早期融合**训练，“在数万亿多模态 token 上”训练，使视觉成为旗舰 LLM 的原生模态，而非单独的 “-VL” 分支。中国实验室（阿里巴巴 Qwen、上海人工智能实验室、智谱、OpenBMB、月之暗面、字节跳动 Seed）如今提供了大多数最强的开放权重多模态大模型。

2026 年最后四个月又带来了完整的一代模型：GPT-6 Astra（9 月 3 日）、Claude Opus 5.5（9 月 22 日）、Gemini 4 Argon（9 月 30 日发布）、Gemini 4 Carbon（11 月 10 日）、GPT-6.3 Astra（12 月 11 日）与 Claude Opus 5.6（12 月 21 日）。变化有三点。MMMU-Pro 的头部分数集中在约两分之内，该基准已无法区分前沿模型。厂商转而以长视频（LVBench）、稠密图表（ChartoGraphy）、计算机使用（OSWorld 2.1）以及 3D 或 CAD 工作来展示能力。此外，以 Kimi K3.1 Pro 为首的开放权重模型在 MMMU-Pro 上与最佳闭源分数的差距缩小到约六分，而在 Ai2 自己的测试中，Molmo 3 等小型开放模型在度量 3D 感知上超过了闭源前沿。

---

## 架构家族

### 端到端全模态（GPT-4o、Gemini）

GPT-4o 通过一个端到端训练的统一纯解码器 Transformer 处理文本、视觉和音频。该架构不使用独立的冻结视觉编码器；视觉 token 被投影到与文本相同的 token 空间，并在所有 Transformer 层中联合进行注意力计算。这使得实时语音-视觉交互成为可能，据报道延迟低于 300 ms。细节仍属专有，但相较 GPT-4V 的关键进步在于以联合预训练取代两阶段流水线（冻结视觉编码器 + 适配器）。

Gemini 1.5 Pro 使用稀疏混合专家（Mixture-of-Experts, MoE）Transformer。一个可学习的路由函数为每个 token 仅激活部分专家参数，使每 token 的 FLOPs 在总参数量增长时保持不变。多模态输入——图像帧、音频频谱图、文本——各自由模态专属的前端编码后进入 MoE 主干。1 M token 的上下文窗口通过修改注意力机制（环形注意力 / 线性注意力变体）并结合激进的 KV 缓存管理来实现。

### CLIP 适配器流水线（LLaVA、InstructBLIP）

较早的范式——在较小规模上仍极具竞争力——在冻结的 CLIP 式视觉编码器与冻结或部分冻结的 LLM 之间加入轻量级 MLP 或 Q-Former 桥接。投影器将稠密的空间视觉特征转换为一串软视觉 token，由 LLM 与文本一同处理。InternVL2 改进了这一范式，使用从零开始以高分辨率训练的 60 亿参数视觉编码器（InternViT-6B），大幅缓解了较小 ViT-L/14 编码器固有的信息瓶颈。

### 动态分辨率原生多模态（Qwen2-VL、InternVL2.5）

2024–2025 年的一项关键创新是**动态分辨率处理**：不再将所有图像缩放到固定的 336 × 336 网格，Qwen2-VL 等模型采用朴素动态分辨率（Naive Dynamic Resolution）机制，将图像切分为可变长度的 patch 序列。Qwen2-VL 的**多模态旋转位置编码（Multimodal Rotary Position Embedding, M-RoPE）**分别编码 2-D 空间位置和视频的时间位置，使同一模型能以单一统一的注意力栈处理静态图像和多帧视频。InternVL2.5 将 InternViT-6B（448 px 图块）与动态高分辨率模式结合——对文档图像可达 4K 分辨率——通过把图像分解为重叠图块实现。

**Qwen3-VL**（2025）在这条路线上做了三项改进：**Interleaved-MRoPE**，以交错、全频率的方式在时间、宽度和高度上分配旋转频率，用于长时程视频推理；**DeepStack**，将多层级 ViT 特征（而不仅是最后一层）注入 LLM 以获取细粒度细节；以及用于视频事件定位的**文本-时间戳对齐**，取代 T-RoPE。原生上下文为 256K token，借助 YaRN 可扩展到 1M。**InternVL3**（2025 年 4 月）引入*原生多模态预训练*——在单一阶段联合训练多模态与文本数据，而非对已完成的 LLM 进行适配——并采用可变视觉位置编码（Variable Visual Position Encoding, V2PE）；**InternVL3.5**（2025 年 8 月）加入视觉分辨率路由器（Visual Resolution Router, ViR），以近乎无损的精度将视觉 token 减半，并采用视觉-语言解耦部署（Decoupled Vision–Language Deployment, DvD），推理速度最高提升约 4 倍。

### 早期融合与理解+生成一体化（2025–2026）

缩放定律证据表明，在同等算力下早期融合（原始 patch 输入同一个 Transformer）可与晚期融合（独立编码器 + LLM）相当（参见 [视觉中的缩放定律](./01_scaling_laws_vision.md)），这一点如今已反映在生产模型中：

- **Qwen3.5**（2026 年 2 月；0.8B–397B-A17B）描述其为通过在数万亿多模态 token 上进行早期融合训练构建的“统一视觉-语言基础”；Qwen3.6（2026 年 4 月）随后推出，侧重智能体应用。智谱称 GLM-5.3-Flash（2026 年 8 月）是其首个开源的原生多模态模型。
- **BAGEL** [Deng2025]（字节跳动 Seed，2025 年 5 月；总计 14B / 激活 7B，Mixture-of-Transformers）统一了理解与生成（文生图、编辑、多视角合成、导航）；在 MMMU 上得分 55.3，在 GenEval 上得分 0.82（使用改写器时为 0.88）。
- **Emu3.5**（智源研究院 BAAI，2025 年 10 月）在超过 10T 交错的视频帧/转录文本 token 上以单一下一 token 预测目标训练，将多模态大模型定位为“世界学习者”；据报道，离散扩散适配（Discrete Diffusion Adaptation, DiDA）可使图像解码加速约 20 倍。
- **Rho-1**（Reka，2026 年 10 月研究预览；19B，从零训练）将文本、图像、视频与机器人动作放入同一上下文。无论是一个框、一次编辑还是一段视频，都从同一缓存读出并写回。Reka 公开列出了其局限：长时展开会漂移；框定位在图像上可靠，但尚不能跨视频使用；输出仅为 672×384。

```mermaid
graph LR
    A["晚期融合：冻结 ViT + 投影器 + LLM（LLaVA，2023）"] --> B["联合训练的编码器 + LLM，动态分辨率（Qwen2/2.5-VL、InternVL2.5）"]
    B --> C["MoE LLM + DeepStack / 原生多模态预训练 + 强化学习（Qwen3-VL、InternVL3.5）"]
    C --> D["旗舰 LLM 中的早期融合（Qwen3.5）以及理解+生成一体化（BAGEL、Emu3.5）"]
    D --> E["2026 年末：线性/稀疏混合注意力、原生 1M 上下文、原生音视频（Qwen4、Kimi K3.1、GPT-6.3）"]
```

### 混合注意力与原生长上下文（2026 年末）

小时级视频与冗长的智能体轨迹使全注意力成为瓶颈。2026 年末领先的开放模型给出了相似的混合方案：大多数层维持固定大小的循环状态，少数层以稀疏方式查找精确 token。

- **Qwen4-35B-A3B** 重复堆叠由三层 Gated DeltaNet（线性注意力）加一层 Qwen Sparse Attention 组成的模块，后者的索引器为每个查询最多选取 2,048 个 token。原生上下文为 1M token。视频按每秒 2 帧采样，并在进入 LLM 之前两两成对。
- **Kimi K3.1 Pro** 混合使用 69 层 Kimi Delta Attention 与 24 层门控稀疏注意力，上下文同样为 1M。
- **MiniMax M4** 在全部 68 层中使用稀疏注意力（MSA2，arXiv 2612.07395），并将大部分 KV 缓存卸载到 SSD。
- **CausalViT** [Diao2026] 将同样的思路带入视觉编码器，使其以恒定的历史记忆在视频流上因果运行（参见 [视觉中的缩放定律](./01_scaling_laws_vision.md)）。

闭源模型则改变了读取视频的方式。GPT-6.3 Astra 直接将声音作为 token 输入，把多帧合并编码，并可自行决定以更高帧率重看小时级视频中的几秒钟。

### 推理后训练：强化学习与“思考”模式

继纯文本推理模型之后，多模态大模型在 2025 年采用了强化学习后训练和显式思考预算。InternVL3.5 的 **Cascade RL** 先运行离线强化学习（MPO）以稳定收敛，再运行在线强化学习（GSPO 式）进行精修，将 MMMU 提升到 73.4（8B）和 77.7（241B-A28B）；据作者称，其所需 GPU 时数约为两轮在线强化学习的一半即可达到同等性能。智谱的 **GLM-4.1V-Thinking** 采用带课程采样的强化学习（RLCS），使 9B 模型在 18 个基准上达到或超过 Qwen2.5-VL-72B；Qwen3-VL 则分别发布 *Instruct* 与 *Thinking* 检查点。收益主要集中在数学/图示/图表推理上；纯感知任务（计数、小目标定位）获益要少得多。

---

## 基准概览

用于追踪前沿进展的关键基准：

- **MMMU**（Yue et al., 2023）：涵盖 6 个学科的 1.15 万道大学水平题目。需要对图像 + 文本进行真正的推理。
- **MathVista**（Lu et al., 2023）：6 141 道数学密集型视觉问答题。
- **MMBench**（Liu et al., 2023）：覆盖 20 个技能维度的约 3 000 道结构化 VQA 题目。
- **DocVQA**（Mathew et al., 2021）：文档图像问答；测试 OCR 与版面理解。
- **RefCOCO/+/g**（Yu et al., 2016）：指代表达理解；测试定位（grounding）能力。
- **MMMU-Pro**（Yue et al., 2024）：MMMU 的鲁棒版本（更多选项，以及将问题嵌入图像中的纯视觉设置），旨在杜绝仅靠文本的捷径。
- **Video-MMMU**（2025）：从专家级讲座视频中获取知识。
- **ScreenSpot-Pro**（2025）：在高分辨率专业软件界面上进行 GUI 元素定位——计算机使用智能体的代理指标。
- **CharXiv**（2024）：对 arXiv 论文中真实科学图表的推理。
- **LVBench**：针对小时级视频的问答；2026 年末最常用的长视频指标。
- **ChartoGraphy**：读取稠密图表，分为使用与不使用代码工具两种设置报告；两者差距很大。
- **OSWorld 2.1**：真实桌面上的计算机使用任务；需核对分数是完全成功还是部分得分，以及覆盖哪个任务子集。

```
基准难度（近似人类上限）：
MMMU: 76–89%（专家中位数 82.6%）  |  MathVista: ~60%  |  MMBench: ~89%  |  DocVQA: ~98%
```

注意：MMMU 测试集答案已于 2026 年 2 月公开发布，因此此后在本地计算的 MMMU 测试集分数在数据污染方面需格外谨慎。

---

## 闭源与开源差距分析

```mermaid
graph TD
    A["闭源前沿"] -->|"MMMU 约 74-86%"| B["GPT-4.5 / Gemini 2.0 / Claude 3.7"]
    C["开源 SOTA"] -->|"MMMU 约 70-72%"| D["InternVL2.5-78B / Qwen2.5-VL-72B"]
    B -->|"差距在 2024-2026 年缩小"| D
    D --> E["Qwen3.6 Plus 据报道 MMMU 86%（2026）"]
    E --> F["标准基准上持平"]
    F --> G["差距仍存在：智能体任务、安全、延迟"]
    B --> H["GPT-5 MMMU 84.2%；Gemini 3 Pro MMMU-Pro 81.0%（2025）"]
    D --> I["Qwen3-VL-235B MMMU 78.7%；InternVL3.5-241B 77.7%（2025）"]
    H --> J["2026 年 12 月：MMMU-Pro 上 GPT-6.2 Astra 89.5、Gemini 4 Carbon 89.2、Claude Opus 5.5 87.7"]
    I --> K["2026 年 12 月：MMMU-Pro 上 Kimi K3.1 Pro 83.9、Mistral 5 Flash 81.7、Inkling 2 Small 81.6"]
```

到 2026 年中，最大的开放权重模型在静态基准上的差距已基本消除。第三方追踪平台报告 Qwen3.6 Plus 在 MMMU 上达到 86.0%，与早期闭源结果持平或超越（注意 Qwen3.6-Plus 是 API 模型；其开放权重的同系模型 Qwen3.6-27B/35B-A3B 报告分数较低）。然而，前沿闭源模型在多步智能体评测（GUI 定位、计算机使用）、1 M+ token 的真实世界视频理解以及低延迟部署上走得更远——在这些方面开放模型仍然落后。在更难的基准上差距更为明显：例如 Gemini 3 Pro 在 MMMU-Pro 上为 81.0%，而 Qwen3-VL-235B 报告约为 68–69%。

到 2026 年 12 月，这一差距大约缩小了一半。在 Artificial Analysis 的 MMMU-Pro 榜单（2026 年 12 月 29 日）上，最佳闭源模型为 89.5%，最佳开放权重模型 Kimi K3.1 Pro 为 83.9%。但有两点需要注意。第一，最强的开放模型规模极大（Kimi K3.1 Pro 总参数量为 2.8T），且其中数个采用自定义许可证。第二，差距因任务而异：在 Ai2 的几何基准上，开放的 Molmo 3 在点深度上领先闭源前沿约 20 分，但在 12 个通用具身推理基准的平均分上落后 Gemini 4 Argon 13 分。

---

## 模型简介

### GPT-4o（OpenAI，2024 年 5 月）
端到端全模态 Transformer。原生语音、视觉和文本，延迟低于 300 ms。MMMU：69.1%。MathVista：63.8%。DocVQA：约 92.8%（截至 2025 年初）。后缀 “o” 表示真正的全模态（omni）训练，而非级联流水线。

### GPT-5（OpenAI，2025 年 8 月）
在快速模型与更深层“思考”模型之间路由的统一系统。OpenAI 报告（高推理强度下）MMMU 84.2%、MMMU-Pro 78.4%、CharXiv-Reasoning（启用 python）81.1%、Video-MMMU 84.6%（最多 256 帧）——这是首个被广泛引用的 MMMU 超过 80% 的结果。后续 GPT-5.x 小版本持续发布至 2026 年。

### GPT-6 系列（OpenAI，2026 年 9–12 月）
GPT-6 Astra（9 月 3 日）之后，OpenAI 又发布了 GPT-6.2 Astra（11 月 17 日）与 GPT-6.3 Astra（12 月 11 日）。三者在 Artificial Analysis 上以 max 推理强度取得的 MMMU-Pro 分别为 86.9、89.5 和 88.5。GPT-6.3 是该系列中首个原生感知声音与运动的模型，不再依赖工具处理转录文本和抽取的帧；OpenAI 的演示是仅凭一段视频和每次击球的声音恢复网球的 3D 轨迹。

### Gemini 1.5 Pro / 2.0 Flash（Google DeepMind，2024–2025）
Gemini 1.5 Pro：稀疏 MoE，1 M token 上下文，在长视频上的“大海捞针”召回近乎完美。MMMU：最初报告为 62.2%，2024 年 9 月更新版为 65.8%。Gemini 2.0 Flash：更轻、更快的继任者，MMMU 70.7%、DocVQA 96.4%，在生产使用中具有出色的性价比。

### Gemini 2.5 / Gemini 3（Google DeepMind，2025–2026）
Gemini 2.5 Pro（2025 年 3 月）为 Gemini 系列引入了内置思考能力。**Gemini 3 Pro**（2025 年 11 月 18 日）报告 MMMU-Pro 81.0%、Video-MMMU 87.6%、ScreenSpot-Pro 72.7%，最后一项代表 GUI 定位能力的大幅跃升，与计算机使用智能体密切相关。Gemini 3.1 Pro 于 2026 年初推出，Gemini Flash 模型在 2026 年获得了智能体式视频分析能力（自主选择要检查的片段、帧率和模态）（据报道）。Gemini 系列也是 Gemini Robotics 1.5 / ER 1.5 的基础（参见 [VLA 与具身智能 2025–2026](./04_vla_embodied_2025_2026.md)）。

### Gemini 4（Google DeepMind，2026 年 9–12 月）
**Gemini 4 Argon** 于 2026 年 9 月 30 日发布，最初仅面向经过审核的网络安全防御人员。Google 报告其 LVBench 为 91.7%，ChartoGraphy 为 71.6%。**Gemini 4 Carbon** 是基于 Argon 的更强版本，于 11 月 10 日正式开放（ChartoGraphy 72.5%，OSWorld 2.1 离线子集 81.5%）。该系列还作为组件用于其他系统：Google 称 Argon 构建了仿真与数字孪生，加快了 Gemini Robotics 2.5 的研发，而其他 Gemini 模型负责维持 Genie 4 世界的连贯性。

### Claude 3.5 / 3.7 Sonnet Vision 与 Claude 4.x（Anthropic，2024–2026）
文档与图表理解能力强。MMMU：68.3%（Claude 3.5 Sonnet）。后续的 Claude 4.x 模型（Opus 4.5，2025 年 11 月；Opus 4.6，2026 年初）继续侧重文档/图表理解、工具使用、计算机使用和智能体工作流；与其他实验室相比，Anthropic 公布的标准视觉基准数字较少。

### Claude Opus 5.5 / 5.6（Anthropic，2026 年 9–12 月）
Opus 5.5（9 月 22 日）报告 OSWorld 2.1 部分得分为 81.8%，使用工具时 ChartoGraphy 为 89.0%。Opus 5.6 与 Sonnet 5.6（12 月 21 日）将视觉与空间能力放在首位：Opus 5.6 报告使用工具时 BenchCAD 2.1 为 91.4%，而 Opus 5.5 为 65.3%。Anthropic 还在 RoboDojo 机器人操作仿真器上测试了多个前沿模型，报告 Opus 5.6 为 82.2%，GPT-6.3 Astra 为 75.5%，Gemini 4 Neon 为 44.2%。这些均为 Anthropic 自行测试，设置与公开排行榜不同。

### InternVL2 / InternVL2.5（OpenGVLab，CVPR 2024 Oral → 2024 年 12 月）
开源 SOTA。InternViT-6B 视觉编码器 + MLP 投影器 + InternLM2 或 Llama-3 LLM。三个渐进训练阶段：对比对齐、生成式训练、有监督微调。InternVL2.5-78B：MMMU 70.1%（思维链）、MMBench-EN 88.3%、RefCOCO val 90.3%。

### InternVL3 / InternVL3.5（OpenGVLab，2025 年 4 月 → 8 月）
InternVL3（1B–78B）引入原生多模态预训练与 V2PE；InternVL3-78B 达到 72.2% MMMU。InternVL3.5 涵盖稠密模型（1B–38B）与 MoE 模型（基于 GPT-OSS 的 20B-A4B、30B-A3B，以及采用 5.5B InternViT 编码器的 241B-A28B），并加入 Cascade RL、ViR 和 DvD。InternVL3.5-241B-A28B 报告 MMMU 77.7；据作者称，在其综合指标上通用多模态能力与 GPT-5 持平（74.1 对 74.0），总体差距约 3.9%。

### Qwen2-VL / Qwen2.5-VL（阿里巴巴达摩院，2024 年 9 月 → 2025 年 2 月）
动态分辨率 + M-RoPE。Qwen2.5-VL-72B：MMMU 70.2%、MathVista 74.8%、MMBench-EN 88.6%、DocVQA 96.4%。截至 2025 年初在文档理解方面领跑开源排行榜。

### Qwen3-VL（阿里巴巴 Qwen，2025 年 9–11 月）
稠密 2B/4B/8B/32B 与 MoE 30B-A3B/235B-A22B，每个都有 Instruct 与 Thinking 两个版本；技术报告为 arXiv 2511.21631（2025 年 11 月）。采用 Interleaved-MRoPE、DeepStack 与文本-时间戳对齐；原生 256K 上下文（借助 YaRN 可达 1M），据报道可分析两小时视频。Qwen3-VL-235B-A22B-Instruct 模型卡：MMMU 78.7、DocVQA 97.1、ChartQA 90.3；Thinking 版本据报道 MMMU 约 80.6。Qwen3-VL 还是 NVIDIA Cosmos-Reason2 的主干架构，因而也是 GR00T N1.7 的主干架构。

### Qwen3.5 / Qwen3.6（阿里巴巴 Qwen，2026 年 2–4 月）
Qwen3.5（2026 年 2 月 16 日，首发 397B-A17B；随后发布 122B-A10B、35B-A3B、27B 以及 0.8B–9B）通过早期融合多模态预训练，将 VL 系列并入主线 LLM。Qwen3.6（2026 年 4 月：开放的 35B-A3B 与 27B；API 版 Qwen3.6-Plus）侧重智能体编程与稳定性；第三方追踪平台报告 Qwen3.6-Plus 的 MMMU 为 86.0%，开放的 Qwen3.6-27B 约为 82.9%。Qwen3.8（2026 年 8 月）新增 27B 与 2.4T-A95B 两个开放权重版本；27B 模型卡列出 CharXiv（RQ）83.7（不使用代码解释器）、OmniDocBench 1.5 91.1 和 ERQA 65.5。

### Qwen4（阿里巴巴 Qwen，2026 年 11–12 月）
Qwen4-Max 仅提供 API。**Qwen4-35B-A3B**（12 月初，Apache-2.0）是开放版本：约 35B 参数，其中激活 3–4B，另有可放在主机内存中的 20B n-gram 嵌入表。它以原生 1M 上下文读取文本、图像与视频，Hugging Face 实测单块 H200 上约为每秒 330 个输出 token。Meta 的对比列出其 ScreenSpot-Pro 为 70.0，VideoMME v2 为 62.8。

### Molmo 3（Ai2，2026 年 12 月）
4B 与 8B 开放权重模型（Apache-2.0，基于 Qwen3 与 SigLIP 2），为 VLM 加入了几何能力：度量点深度、表面法线、跨视角对应、3D 框与原生分割。在 Ai2 的基准上，8B 模型在 Depth-Eval 上达到 83.0（Gemini 4 Argon 为 62.0），Normal-Eval 为 74.7（GPT-6 Astra 为 56.7），3D 多视角指点为 66.6（GPT-6 Astra 为 12.3）。它在空间问答上落后于 Argon（7 个基准平均 64.9 对 70.6）。作为 VLA 主干，4B 模型在 LIBERO 上与同规模 Qwen 模型大致持平，在 RoboTwin 2.0 Hard 上优于 Qwen3.5-4B（28.7% 对 16.3%）。微调代码已发布；完整训练数据预计于 2027 年初发布。

### 其他值得关注的开放多模态大模型（2025–2026）
- **GLM-4.5V / GLM-4.6V**（智谱，2025 年 8 月 → 2025 年末）：GLM-4.5V（基于 GLM-4.5-Air）在 42 个基准上报告同规模 SOTA，并带有思考模式开关；GLM-4.6V（106B）与 GLM-4.6V-Flash（9B）将上下文扩展到 128K，并加入原生多模态函数调用。
- **MiniCPM-V / MiniCPM-o**（OpenBMB）：MiniCPM-o 4.5（9B，端到端全模态）在 8 个 OpenCompass 基准上平均 77.6；MiniCPM-V 4.6（2026 年 5 月）加入 4×/16× 混合视觉 token 压缩；MiniCPM-V 4.7（2026 年 10 月）是该系列首个端侧 MoE 模型（35B-A3B），据称在旗舰手机上约 3 GB 内存即可实现每秒 13+ token。
- **PerceptionLM（PLM）**（Meta，2025 年 4 月）：基于 Perception Encoder、数据完全开放的 1B/3B/8B 模型，同时发布 PLM-VideoBench；PLM-8B：DocVQA 94.6、VideoMME 58.3。
- **LLaVA-OneVision-1.5**（2025）：完全开放的训练框架（见下文）。
- **Kimi K2.5**（月之暗面，2026 年 1 月）：作为开放权重的原生多模态智能体模型，据报道 MMMU-Pro 78.5%、Video-MMMU 86.6%（报道数字）。
- **Kimi K3.1 Pro**（月之暗面，2026 年 10 月）：Artificial Analysis 的 MMMU-Pro 榜单上最强的开放权重模型。总参数 2.8T、激活参数 104B，视觉编码器为 401M；模型卡报告 MMMU-Pro 84.1（使用 Python 时 90.0）、使用 Python 时 ChartoGraphy 90.2、OSWorld 2.1 79.6。
- **Mistral Large 4**（Mistral，2026 年 10 月 29 日发布权重）：总参数约 1T、激活 52B，支持文本与图像输入，采用自定义开放权重许可证。
- Meta 的 **Muse Spark Open**（总参数 816B、激活 42B；2026 年 10 月）与 **Muse Glimmer 1.5**（稠密 30B；2026 年 12 月）：后者报告 ScreenSpot-Pro 72.6、VideoMME v2 66.0，面向单块消费级 GPU。
- **Nemotron 3.5 Super VL**（NVIDIA，2026 年 10 月 15 日）：面向智能体的 OCR、表格、图表与网页理解的开放 120B 模型，同时发布数据集与训练方案。
- **WeVisOne-VL**（腾讯，2026 年 10 月；2B/4B）：在一个 VLM 中完成检测、计数、OCR、分割与抠图（参见 [“Anything”模型范式](./02_any_model_paradigm.md)）。
- **MiniMax M4**（2026 年 12 月）：原生多模态 MoE，总参数 2.74T、激活 66B。
- **文档与检索模型：** Granite Docling V2（IBM，500M/2B，Apache-2.0）将页面图像转换为结构化标记，IBM 报告其精度高于规模达其十倍的转换模型。Clipstral（Mistral，1.24B）与 EmbeddingGemma 2（Google，740M）将图像、视频与文本嵌入同一空间，用于多模态检索。

### LLaVA-OneVision（Haotian Liu et al., 2024）
LLaVA 谱系的集大成之作。单一模型处理单图、多图和视频，提供 0.5B/7B/72B 版本。LLaVA-OV-72B 在 47 个基准上取得有竞争力的结果。LLaVA-OV-1.5-8B 平均准确率 76.0%，对比 Qwen2.5-VL-7B 的 74.2%。

---

## 前沿多模态大模型充当机器人策略（2026 年末）

2026 年末的一个意外发现是：通用多模态大模型无需任何机器人训练即可充当操作策略。在 *An Unexpected Robot Policy* [Zhang2026]（arXiv 2609.24170）中，GPT-6 Astra 接收三路 RGB 相机与本体感知，并通过固定的、非学习的执行框架选择末端执行器目标。在 RoboDojo-Sim（42 个任务、2,100 次试验）上，其平均成功率达到 22.48%。9 月公开榜单上 40 个学习型策略中的最佳者为 19.34%，而 GPT-5.5 在同一框架中仅为 0.88%。

这一结果比标题看上去更有限。绝对成功率仍然很低。模型擅长语义与几何，但在精度、动态控制与双臂协调上表现较差。真实机器人测试因出现不安全动作而中止。目前更稳健的做法是混合方案：在 NVIDIA 的 GR00T 2 中，由前沿智能体负责规划、检查与恢复，由学习型策略处理接触操作，在 100 次玩具组装试验中成功 97 次以上（参见 [VLA 与具身智能 2025–2026](./04_vla_embodied_2025_2026.md)）。

---

## 关键论文

| 论文 | 作者 | 年份 | 会议/期刊 | 核心贡献 |
|---|---|---|---|---|
| GPT-4V System Card | OpenAI | 2023 | 技术报告 | 首个具备视觉能力的 GPT-4 级模型；确立新的 VQA/推理基线 |
| Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context | Team Gemini | 2024 | arXiv 2403.05530 | 稀疏 MoE + 1M token 多模态上下文窗口 |
| InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks | Chen et al. | 2024 | CVPR（Oral） | InternViT-6B；开源 VLM 的三阶段训练流程 |
| Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling | Chen et al. | 2024 | arXiv 2412.05271 | InternVL2.5；首个 MMMU 超过 70% 的开放模型；VLM 测试时缩放 |
| Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution | Wang et al. | 2024 | arXiv 2409.12191 | 动态分辨率 + M-RoPE；强大的定位与视频理解 |
| Qwen2.5-VL Technical Report | Bai et al. | 2025 | arXiv 2502.13923 | 72B 模型在 DocVQA 上比肩闭源；Qwen2.5-VL 系列概述 |
| LLaVA-OneVision: Easy Visual Task Transfer | Li et al. | 2024 | arXiv | 覆盖 47 个基准的单图/多图/视频统一模型 |
| LLaVA-OneVision-1.5 | Li et al. | 2025 | arXiv 2509.23661 | 完全开放的训练框架；通过离线并行打包将 GPU 利用率提升 3.5 倍 |
| InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models | Zhu et al. | 2025 | arXiv 2504.10479 | 原生多模态预训练；V2PE；72.2% MMMU（78B） |
| InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency | Wang et al. | 2025 | arXiv 2508.18265 | Cascade RL、ViR、DvD；241B-A28B MoE；MMMU 77.7 |
| Qwen3-VL Technical Report | Bai et al.（Qwen Team） | 2025 | arXiv 2511.21631 | Interleaved-MRoPE、DeepStack、文本-时间戳对齐；256K→1M 上下文 |
| GLM-4.1V-Thinking / GLM-4.5V | GLM-V Team（智谱） | 2025 | arXiv 2507.01006 | 带课程采样的强化学习；9B 模型比肩 72B 模型 |
| PerceptionLM: Open-Access Data and Models for Detailed Visual Understanding | Cho et al. | 2025 | arXiv 2504.13180 | 基于 Perception Encoder 的完全开放多模态大模型；PLM-VideoBench |
| Emerging Properties in Unified Multimodal Pretraining (BAGEL) | Deng et al. | 2025 | arXiv 2505.14683 | 14B-A7B 理解 + 生成一体化 |
| Emu3.5: Native Multimodal Models are World Learners | BAAI Emu Team | 2025 | arXiv 2510.26583 | 在 >10T 交错视频 token 上进行下一 token 世界学习；DiDA |
| WeVisOne-VL: Unified Visual Perception from Objects to Pixels | Liang et al. | 2026 | arXiv 2610.31329 | 通过结构化下一 token 预测实现物体级与像素级感知 |
| CausalViT: A Native Causal Vision Encoder at Million-Token Scale | Diao et al. | 2026 | arXiv 2612.11463 | 流式视觉编码器；近乎无损地去除 60–75% 的视觉 token |
| MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale | Lai et al. | 2026 | arXiv 2612.07395 | 在 1M 上下文多模态 MoE 的每一层使用稀疏注意力 |
| An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond | Zhang et al. | 2026 | arXiv 2609.24170 | 冻结的多模态大模型充当操作策略；登顶 RoboDojo-Sim 榜单，但未通过真实机器人安全检验 |
| MarrBench: Can Multimodal Agents Solve Classic Vision Tasks? | Tang et al. | 2026 | arXiv 2611.38006 | 54 项经典视觉任务；最佳智能体 65.2/100，像素级表现较弱 |

---

## 基准性能

| 模型 | MMMU (val) | MathVista | MMBench-EN | DocVQA | 备注 |
|---|---|---|---|---|---|
| GPT-4o (0513) | 69.1 | 63.8 | ~83 | ~92.8 | 闭源；全模态 |
| GPT-4.5 | 74.4 | 未公开报告 | 未公开报告 | 未公开报告 | 闭源；2025 |
| GPT-5 (high) | 84.2 | 未公开报告 | 未公开报告 | 未公开报告 | 闭源；2025 年 8 月 |
| Gemini 1.5 Pro（2024 年 9 月更新版） | 65.8 | 未公开报告 | 未公开报告 | 未公开报告 | 1M token 上下文 |
| Gemini 2.0 Flash | 70.7 | 未公开报告 | 未公开报告 | 96.4 | 高性价比闭源模型 |
| Claude 3.5 Sonnet | 68.3 | 未公开报告 | 未公开报告 | ~95+ | 文档 OCR 能力强 |
| InternVL2.5-78B | 70.1 (CoT) | 未公开报告 | 88.3 | 未公开报告 | 2024 年 12 月开源 SOTA |
| InternVL2.5-8B | ~65 | 未公开报告 | 84.6 | 未公开报告 | 开源；高效尺寸 |
| Qwen2.5-VL-72B | 70.2 | 74.8 | 88.6 | 96.4 | 2025 年 2 月开源 SOTA |
| Qwen2.5-VL-7B | ~68 | ~70 | ~85 | 95.7 | 高效开源模型 |
| LLaVA-OV-1.5-8B | 未公开报告 | 未公开报告 | 76.0（均值） | 未公开报告 | 完全开放训练 |
| InternVL3-78B | 72.2 | 未公开报告 | 未公开报告 | 95.4 | 开源；2025 年 4 月 |
| InternVL3.5-8B | 73.4 | 未公开报告 | 未公开报告 | 未公开报告 | 开源；Cascade RL |
| InternVL3.5-241B-A28B | 77.7 | 未公开报告 | 未公开报告 | 未公开报告 | 开源 MoE；2025 年 8 月 |
| Qwen3-VL-235B-A22B-Instruct | 78.7 | 未公开报告 | 未公开报告 | 97.1 | 开源 MoE；Thinking 版本 MMMU 约 80.6（据报道） |
| BAGEL (14B-A7B) | 55.3 | 未公开报告 | 未公开报告 | 未公开报告 | 理解 + 生成一体化 |
| PLM-8B | 未公开报告 | 未公开报告 | 未公开报告 | 94.6 | 数据与模型完全开放 |
| Qwen3.6 Plus | 86.0 | 未公开报告 | 未公开报告 | 未公开报告 | API 模型；MMMU 由第三方追踪平台报告（2026） |

**2025–2026 年更难的基准（闭源前沿）：**

| 模型 | MMMU-Pro | Video-MMMU | ScreenSpot-Pro | 其他 | 备注 |
|---|---|---|---|---|---|
| GPT-5 (high) | 78.4 | 84.6 | 未公开报告 | CharXiv-R 81.1 | OpenAI，2025 年 8 月 |
| Gemini 3 Pro | 81.0 | 87.6 | 72.7 | — | Google，2025 年 11 月 |
| Kimi K2.5 | 78.5（据报道） | 86.6（据报道） | 未公开报告 | OCRBench 92.3（据报道） | 开放权重，2026 年 1 月 |

**2026 年末闭源前沿。** MMMU-Pro 来自 Artificial Analysis（2026 年 12 月 29 日，取得分最高的推理强度）。其余各列来自 Google 的 Gemini 4 模型卡（2026 年 10 月），因此相互可比，但由厂商自行测试：

| 模型 | MMMU-Pro | LVBench | ChartoGraphy | OSWorld 2.1（离线子集） | 备注 |
|---|---|---|---|---|---|
| GPT-6.2 Astra | 89.5 | — | — | — | 2026 年 11 月 |
| Gemini 4 Carbon | 89.2 | — | 72.5 | 81.5 | 2026 年 11 月 10 日正式开放 |
| GPT-6.3 Astra | 88.5 | — | — | — | 2026 年 12 月；原生音视频 |
| Gemini 4 Argon | 88.3 | 91.7 | 71.6 | 74.7 | 2026 年 9 月 30 日发布 |
| Claude Opus 5.5 | 87.7 | 83.7 | 66.3 | 87.2 | 2026 年 9 月 |
| GPT-6 Astra | 86.9 | 87.5 | 71.0 | 80.9 | 2026 年 9 月 |

Claude Opus 5.6（2026 年 12 月 21 日）当时尚未出现在该 MMMU-Pro 榜单上。

**2026 年末开放权重。** Kimi 一行来自其模型卡；其余各行来自 Meta 的 Muse Glimmer 1.5 对比（2026 年 12 月），均以各模型的最高推理强度运行：

| 模型 | MMMU-Pro | ScreenSpot-Pro | VideoMME v2 | ChartoGraphy（无工具 / Python） | 备注 |
|---|---|---|---|---|---|
| Kimi K3.1 Pro | 84.1（使用 Python 时 90.0） | — | — | — / 90.2 | 总参数 2.8T，激活 104B |
| Muse Glimmer 1.5 | — | 72.6 | 66.0 | 29.8 / 78.0 | 稠密 30B |
| Qwen4-35B-A3B | — | 70.0 | 62.8 | 20.5 / 67.7 | Apache-2.0 |
| Qwen3.8-27B | — | 60.2 | 61.1 | 14.5 / 51.2 | Apache-2.0 |

---

## 优缺点

| 方面 | 优点 | 缺点 |
|---|---|---|
| 闭源模型（GPT-4o、Gemini 2.0） | 绝对性能最高；长上下文视频；实时全模态；企业级 SLA | 无权重；API 成本；无微调控制；隐私顾虑；架构不透明 |
| 开源 VLM（InternVL2.5、Qwen2.5-VL） | 完全获取权重；可针对领域任务微调；研究可复现；可本地部署 | 在长上下文/智能体任务上略逊于闭源模型；70B+ 模型显存需求高 |
| 动态分辨率（M-RoPE、基于图块） | 处理任意图像尺寸；高分辨率文档 OCR 能力强 | token 数增加；推理延迟可变；批处理复杂 |
| 长上下文（1M+ token）模型 | 整部电影问答；多文档推理；长期视频分析 | 无 MoE/环形注意力时注意力成本为二次方；KV 缓存内存大 |
| 思维链 / 测试时缩放 | 推理基准上显著提升精度（MMMU +3–7 分） | 延迟更高；token 消耗增加；在简单任务上不稳定 |
| MoE 开放多模态大模型（Qwen3-VL-235B-A22B、InternVL3.5-241B-A28B） | 以约 20–30B 激活参数达到前沿级质量；长原生上下文 | 权重达数百 GB；需多 GPU 部署；专家路由使微调更复杂 |
| 早期融合 / 一体化模型（Qwen3.5、BAGEL、Emu3.5） | 一个模型同时负责感知、文本以及（部分模型）生成；技术栈更简单；小规模下缩放更好 | 需要数万亿多模态 token；难以替换为更好的视觉编码器；某些场景下生成质量仍落后于专用扩散模型 |
| 强化学习训练的“思考”多模态大模型 | 在数学/图示/图表推理上大幅提升；推理预算可调 | 纯感知任务获益甚微（有时退化）；输出冗长；在模板化基准上存在奖励投机 |
| 线性/稀疏混合注意力（Qwen4、Kimi K3.1、MiniMax M4） | 原生 1M 上下文且缓存小；长视频与智能体轨迹成本低 | 两次稀疏查找之间的记忆有损；需要新的计算核；关于细粒度视觉召回的独立证据尚少 |

---

## 开放问题与研究空白

1. **空间与 3-D 推理**：当前模型擅长 2-D 识别与 OCR，但在 3-D 场景理解、深度排序和物理推理上表现吃力。MMStar 和 SpatialBench 等基准暴露出一贯的弱点；更新的具身/空间评测套件（VSI-Bench、ERQA、OmniSpatial）显示，即便是 2025–2026 年的前沿模型也存在同样差距（参见 [空间智能](./06_spatial_intelligence.md)）。Molmo 3 表明，只要有合适的数据，4–8B 参数即可学会度量几何；如何将其与前沿水平的空间*推理*结合仍是开放问题。

2. **长视频定位**：尽管 Gemini 1.5 在合成长视频任务上实现了近乎完美的检索，稠密时间定位（例如在 2 小时视频中定位一个 3 秒事件）在高精度下仍未解决。Qwen3-VL 的文本-时间戳对齐和 Gemini 的智能体式片段选择是进展，但并非解决方案。LVBench 如今已超过 90%（Gemini 4 Argon，91.7%），但它考核的是问答而非定位。

3. **组合式指令遵循**：需要同时满足空间、关系和语义约束的多步骤、多从句指令，仍是所有当前 VLM 的系统性失效模式。

4. **视觉问答中的幻觉**：模型经常虚构图像中不存在的物体属性、关系或数量。POPE 和 HallusionBench 对此进行了量化；缓解方法仍是活跃的研究方向。强化学习“思考”可能放大自信但缺乏视觉依据的论断。

5. **高效的长上下文开放模型**：Qwen3-VL 现已提供 256K 原生上下文并可扩展至 1M，但用全注意力服务 1M token 多模态上下文的成本仍然高得令人却步。2026 年末的混合架构（Qwen4、Kimi K3.1 Pro、MiniMax M4）使 1M 成为原生能力且成本大幅降低；其压缩记忆中能保留多少视觉细节尚未得到充分检验。高效注意力、视觉 token 压缩（ViR、MiniCPM-V 的 4×/16× 压缩）和智能体式帧选择是活跃方向。

6. **基准饱和与过拟合**：MMMU 分数快速膨胀（从 2023 年 GPT-4V 的约 56% 到 2025–2026 年的 84–86%），加之 MMMU 测试集答案已公开（2026 年 2 月），引发了对训练数据污染以及该基准持续区分能力的担忧；社区已迁移到 MMMU-Pro、Video-MMMU、ScreenSpot-Pro 以及私有评测。MMMU-Pro 只维持了约两年：其前五名如今集中在 87.7% 到 89.5% 之间，而仅使用工具就能使分数变动数分，因此报告结果时需注明推理强度与工具设置。

7. **细粒度跨模态定位**：与自然语言绑定的像素级定位（指代分割、部件级属性）明显弱于粗粒度的边界框定位，尤其是在开放词汇设置下。将多模态大模型与概念分割器配对（例如 SAM 3 Agent；参见 [“Anything”模型范式](./02_any_model_paradigm.md)）是最初的权宜之计；WeVisOne-VL 与 Molmo 3 如今已将像素解码器内置于 VLM。精度仍是短板：在 MarrBench 上，所有受测模型的像素级得分都比粗粒度得分低 14–36 分。

8. **理解与生成一体化**：单个早期融合模型能否同时在感知、推理和图像/视频生成上达到同类最佳，抑或仍需要专用生成器，尚无定论。Rho-1 将这一问题延伸到机器人动作，但仍处于研究预览水平。

---

## 延伸阅读

- [InternVL GitHub 与技术博客](https://github.com/OpenGVLab/InternVL)
- [Qwen2.5-VL 技术报告 — arXiv 2502.13923](https://arxiv.org/abs/2502.13923)
- [Gemini 1.5 技术报告 — arXiv 2403.05530](https://arxiv.org/abs/2403.05530)
- [MMMU 基准排行榜](https://mmmu-benchmark.github.io/)
- [MathVista 排行榜 — llm-stats.com](https://llm-stats.com/benchmarks/mathvista)
- [LLaVA-OneVision-1.5 — arXiv 2509.23661](https://arxiv.org/abs/2509.23661)
- [Qwen3-VL 技术报告 — arXiv 2511.21631](https://arxiv.org/abs/2511.21631) 及 [GitHub](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3.5 / Qwen3.6 GitHub](https://github.com/QwenLM/Qwen3.5)
- [InternVL3 — arXiv 2504.10479](https://arxiv.org/abs/2504.10479) 与 [InternVL3.5 — arXiv 2508.18265](https://arxiv.org/abs/2508.18265)
- [GLM-V（GLM-4.1V-Thinking、GLM-4.5V、GLM-4.6V）— arXiv 2507.01006](https://github.com/zai-org/GLM-V)
- [Perception Encoder 与 PerceptionLM](https://github.com/facebookresearch/perception_models)
- [BAGEL — arXiv 2505.14683](https://github.com/ByteDance-Seed/Bagel)
- [Emu3.5 — arXiv 2510.26583](https://github.com/baaivision/Emu3.5)
- [MiniCPM-V / MiniCPM-o](https://github.com/OpenBMB/MiniCPM-V)
- [Introducing GPT-5 — OpenAI](https://openai.com/index/introducing-gpt-5/)
- [Gemini 3 发布公告 — Google](https://blog.google/products/gemini/gemini-3/)
- [Gemini 4 Argon 发布公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-argon/) 与 [Gemini 4 Carbon 模型卡](https://deepmind.google/models/model-cards/gemini-4-carbon/) — Google
- [Introducing GPT-6.3 Astra — OpenAI](https://openai.com/index/introducing-gpt-6-3-astra)
- [Claude Opus 5.6 与 Sonnet 5.6 — Anthropic](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)
- [AA MMMU-Pro 排行榜（BenchLeader 转载的 Artificial Analysis 数据）](https://www.benchleader.com/benchmarks/aa_mmmu_pro)
- [Qwen4 介绍 — Hugging Face 博客](https://huggingface.co/blog/qwen4) 与 [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Molmo 3 — Ai2](https://allenai.org/blog/molmo3)
- [Kimi K3.1 Pro 模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- [Mistral Large 4 — Mistral](https://mistral.ai/news/mistral-large-4-oss/)
- [Muse Glimmer 1.5 — Meta](https://research.meta.ai/blog/muse-glimmer-1-5)
- [RoboProbe：GPT-6 Astra 在 RoboDojo 上的评测](https://roboprobe.org/blog/gpt-6-astra-eval/)
