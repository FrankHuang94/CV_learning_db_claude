# Multimodal Datasets

> **Last Updated:** December 2026
> **Level:** Intermediate
> **Related Sections:**
> - [Large Vision-Language Models](../05_multimodal_vision_language/02_large_vision_language_models.md)
> - [Core Datasets](./00_core_datasets.md)
> - [Evaluation Metrics](./04_evaluation_metrics.md)
> - [Scaling Laws in Vision](../12_research_frontier_2024_2026/01_scaling_laws_vision.md)

> **🆕 December 2026 update:**
> - **MMMU-Pro is now close to saturated.** On Artificial Analysis's independent runs (29 Dec 2026), GPT-6.2 Astra scores 89.5% and Gemini 4 Carbon 89.2%, above the 80.8–85.4 human-expert range. The best open-weight model, Kimi K3.1 Pro, scores 83.9%.
> - **ZeroBench jumped** to 52% pass@5 and 35% pass^5 (GPT-6 Astra). 77% of its questions have now been solved at least once.
> - Added **OSWorld 2.0 / 2.1** (long computer-use workflows, top published score 44.3%) and pointers to MarrBench. These are where visual agents still fail.
> - Added the Molmo 3 3D-grounding datasets (weights out in December, full training data promised for early 2027).

> **October 2026 update:**
> - **MMMU is effectively saturated.** On the official leaderboard, GPT-5.1 reaches 85.4 on MMMU-val (Nov 2025), between the human-expert medium (82.6) and high (88.6) references. Frontier labs now report **MMMU-Pro** instead: Gemini 3 Pro 81.0, GPT-5.4 Thinking 81.2 (82.1 with tools), all author-reported. MMMU **test-set answers were publicly released in Feb 2026**, so test scores are no longer held out.
> - Added **spatial and embodied reasoning benchmarks**: VSI-Bench, MMSI-Bench (ICLR 2026; best model Gemini 3 Pro 49.2% vs human 97.2%) and Google DeepMind's ERQA.
> - Added **"anti-saturation" and contamination-aware benchmarks**: MMStar (vision-indispensable samples, leakage metrics) and ZeroBench. ZeroBench started near 0%, and the best officially evaluated model now reaches 30.0% pass@5.
> - Added new **open pretraining and instruction data**: Meta CLIP 2 (worldwide, NeurIPS 2025), PixMo (Molmo), LLaVA-OneVision-1.5 Mid-Training-85M, Molmo2 data and LLaVA-OneVision-2 video/spatial data (2026).
> - Refreshed the benchmark snapshot table with late-2025/2026 frontier numbers (image, chart, video).

---

## Overview

Multimodal datasets—paired image-text (and increasingly video-text and interleaved) corpora—are the fuel of the vision-language era. Their scale and quality determine the capabilities of every model from CLIP to GPT-4o (see [Large Vision-Language Models](../05_multimodal_vision_language/02_large_vision_language_models.md)). Two distinct dataset categories serve different stages: **web-scale pretraining corpora** (LAION-5B, WebLI, DataComp) provide the billions of noisy image-text pairs needed for contrastive and generative pretraining, while **curated benchmark datasets** (VQAv2, GQA, MMMU, MMBench) provide the cleaner, annotated evaluations that measure progress. The defining tension of this subfield—established empirically by DataComp and MetaCLIP—is that **data quality and curation often matter more than raw quantity** (see [Scaling Laws in Vision](../12_research_frontier_2024_2026/01_scaling_laws_vision.md)).

A critical, often-underappreciated issue is that the largest pretraining corpora are web-scraped and therefore carry noise, bias, duplication, NSFW content, and copyright/privacy concerns. LAION-5B's temporary withdrawal over problematic content underscored that dataset governance is now a first-order research and ethical concern, not an afterthought. This file surveys the major pretraining corpora and evaluation benchmarks, their scale and construction, and the open problems of curation, contamination, and governance.

By late 2026 the evaluation side of this field is defined by a **benchmark half-life problem**. MMMU went from GPT-4V at 56% (Nov 2023) to above the human-expert-medium reference in about two years. ZeroBench, explicitly designed to be "impossible", saw 77% of its questions solved at least once in under two years. Two responses have emerged. One is *harder, vision-indispensable* suites (MMMU-Pro, MMStar, ZeroBench, CharXiv), though MMMU-Pro has itself passed the human-expert range by December 2026. The other is *capability-specific* suites in areas where frontier models still fail badly, notably **spatial and embodied reasoning** (VSI-Bench, MMSI-Bench, ERQA); on MMSI-Bench the best model is still about 48 points below humans. On the data side, fully open recipes (PixMo, LLaVA-OneVision-1.5/2, Molmo2, PerceptionLM) now release their pretraining and instruction corpora, which reduces the field's dependence on distillation from proprietary models.

---

## Web-Scale Pretraining Corpora

- **LAION-400M / LAION-5B** [Schuhmann2022] — open CLIP-filtered image-text pairs (400M / 5.85B); the corpus behind open CLIP and Stable Diffusion. Influential but raised content-governance issues (temporarily taken down for re-filtering).
- **Conceptual Captions (CC3M / CC12M)** — Google's cleaned, alt-text-derived image-caption pairs (3M / 12M); higher quality, smaller scale.
- **WebLI** (Google) — ~10B+ multilingual image-text pairs behind PaLI/SigLIP (not public).
- **DataComp** [Gadre2023] — not a fixed dataset but a *benchmark for data curation*: a fixed candidate pool with filtering tracks, demonstrating curation beats scale.
- **WebVid / HowTo100M / VideoCC** — large video-text corpora for video-language pretraining (see [Video Datasets](./01_video_datasets.md)).
- **Meta CLIP 2 (worldwide)** [Chuang2025] (Jul 2025; NeurIPS 2025 spotlight) — extends MetaCLIP's metadata-balanced curation from English-only to *worldwide*, multilingual web data. It shows that English and non-English data can benefit each other rather than trading off. Models are released in open_clip and Hugging Face; the raw corpus is not.
- **Recap-DataComp-1B** [Li2024] — DataComp-1B recaptioned with a LLaMA-3-based captioner. A representative of the *synthetic re-captioning* trend, now standard in both CLIP and text-to-image pretraining.
- **PixMo** [Deitke2025] (Ai2, Nov 2024) — the open data behind Molmo, collected *without distillation from proprietary VLMs*. It includes PixMo-Cap (dense captions averaging ~200 words), PixMo-Points (pointing/counting), PixMo-AskModelAnything, PixMo-Docs (synthetic charts and documents) and PixMo-Clocks. **Molmo2** (2026) extends the release to video, multi-image pointing and tracking data. **Molmo 3** (December 2026) adds 11 datasets for depth, surface normals, multi-view correspondence, 3D grounding and spatial QA, built by verifying points in 30+ RGB-D, LiDAR, SLAM and simulation sources. The weights are out; Ai2 plans to release the full training data in early 2027.
- **LLaVA-OneVision-1.5 / -2 data** (EvolvingLMMs-Lab, 2025–2026) — a fully open stack with an **85M-sample mid-training set** and instruction data (OV-1.5, Sep 2025), plus video-caption and *spatial* datasets released with LLaVA-OneVision-2 (Apr 2026).

## Evaluation Benchmarks

- **VQAv2** [Goyal2017] — visual question answering with balanced answer pairs to counter language priors; the standard VQA benchmark.
- **GQA** — compositional VQA from scene graphs, testing reasoning over relations.
- **Visual Genome** — dense annotations: objects, attributes, relationships, region captions; basis for scene-graph and grounding work.
- **COCO Captions** — 5 captions per image over MS-COCO; the captioning/retrieval standard.
- **MMMU** [Yue2024] — massive multi-discipline multimodal understanding (college-level), the hard reasoning benchmark for modern LMMs. It has 11.5K questions (150 dev / 900 val / 10.5K test) across 30 subjects and 183 subfields. **Test answers were released in Feb 2026**, so local test evaluation is possible but contamination can no longer be ruled out.
- **MMMU-Pro** [Yue2025] (ACL 2025) — a hardened MMMU. It filters out text-answerable questions, expands the candidate options, and adds a *vision-only* setting in which the question is embedded in an image. Release-era models scored 16.8–26.9%. It is the MMMU variant frontier labs report as of 2026, and it is now close to its ceiling. Artificial Analysis runs the standard setting itself. On 29 December 2026 it lists GPT-6.2 Astra 89.5, Gemini 4 Carbon 89.2, GPT-6.3 Astra 88.5, Gemini 4 Argon 88.3 and Claude Opus 5.5 87.7. **Kimi K3.1 Pro** leads the open-weight models at 83.9.
- **MMBench** — systematically constructed multiple-choice multimodal benchmark with circular evaluation; **MathVista** (visual math), **DocVQA** (documents), **TextVQA** (scene text), **POPE** (hallucination) round out the LMM evaluation suite.
- **MMStar** [Chen2024] (NeurIPS 2024) — 1,500 human-selected *vision-indispensable* samples, filtered from 22,401 candidates drawn from existing benchmarks. It was motivated by two findings: many benchmark questions are answerable without the image, and benchmark data leaks into LLM/LVLM training. It introduces **multi-modal gain (MG)** and **multi-modal leakage (ML)** metrics.
- **ZeroBench** [Roberts2025] (ICML 2026) — 100 manually curated visual-reasoning questions calibrated to be beyond frontier models at release, plus a canary string for training-data filtering. As of the latest official evaluations (December 2026), 77% of questions have been solved at least once. GPT-6 Astra leads with **52.0% pass@5** and **35.0% pass^5** (correct in all five samples), ahead of Claude Opus 5.5 at 43.0 / 25.0. Earlier in 2026 the best model stood at 30.0 / 13.0. Reliability has improved faster than capability, but a gap remains.
- **CharXiv** — realistic scientific-chart understanding. Its reasoning-question score (CharXiv-RQ) is a standard frontier metric, with Gemini 3 Pro at 81.4 (self-reported, Nov 2025).
- **OSWorld 2.0 / 2.1** [Yuan2026] (XLANG Lab, arXiv 2606.29537, Jun 2026) — 108 long computer-use workflows driven from the screen. A person needs a median of about 1.6 hours per task, and an agent needs hundreds of steps. The original OSWorld is nearly solved (Claude Opus 5 at 83.4%). On version 2.1 the best result published by the authors is 44.3% of tasks fully completed (Claude Opus 5, as tracked by BenchLeader in December 2026).
- **Spatial / embodied reasoning suites:**
  - **VSI-Bench** [Yang2025a] (CVPR 2025) — video-based visual-spatial intelligence on 3D-scanned scenes (see [Video Datasets](./01_video_datasets.md)).
  - **MMSI-Bench** [Yang2025c] (ICLR 2026, Shanghai AI Lab) — 1,000 fully human-designed multi-image spatial-reasoning MCQs, each with a step-by-step reasoning trace, drawn from driving, robot manipulation and scene-scan imagery. Leaderboard: human 97.2%, **Gemini 3 Pro 49.2%**, GPT-5 41.9%, random 25%. Most open-source models score near chance.
  - **ERQA** (Google DeepMind, Mar 2025) — an *embodied reasoning* multiple-choice benchmark of interleaved images and text, released with Gemini Robotics. It covers spatial reasoning and world knowledge in robotics contexts and is used as a standard axis for embodied-reasoning VLMs such as Gemini Robotics-ER.

```mermaid
graph TD
    A[Web scrape] --> B[Filter/curate<br/>CLIP score, dedup, DataComp,<br/>MetaCLIP balancing, recaptioning]
    B --> C[Pretraining corpus<br/>LAION/WebLI/CC/PixMo]
    C --> D[Pretrain VLM]
    D --> E[Evaluate<br/>VQAv2/MMMU-Pro/MMStar]
    D --> F[Capability probes<br/>VSI-Bench/MMSI/ERQA/ZeroBench]
    style B fill:#1d3557,color:#fff
    style E fill:#2d6a4f,color:#fff
    style F fill:#6a040f,color:#fff
```

---

## Key Datasets

| Dataset | Authors/Org | Year | Scale | Purpose |
|---------|-------------|------|-------|---------|
| LAION-5B | Schuhmann et al. | 2022 | 5.85B pairs | Open CLIP/diffusion pretraining |
| Conceptual Captions | Sharma et al. | 2018 | 3M/12M | Cleaner caption pretraining |
| DataComp | Gadre et al. | 2023 | benchmark | Data-curation evaluation |
| VQAv2 | Goyal et al. | 2017 | 1.1M QA | Balanced VQA |
| Visual Genome | Krishna et al. | 2017 | 108K images | Dense scene-graph annotations |
| MMMU | Yue et al. | 2024 | 11.5K Q | College-level multimodal reasoning |
| MMMU-Pro | Yue et al. | 2025 | filtered MMMU + vision-only setting | Hardened MMMU (text-shortcut-free) |
| MMStar | Chen et al. | 2024 | 1,500 Q | Vision-indispensable, leakage-aware eval |
| ZeroBench | Roberts et al. | 2025 | 100 Q | "Impossible" visual reasoning; pass@5 / pass^5 |
| MMSI-Bench | Yang et al. (Shanghai AI Lab) | 2025 | 1,000 Q | Multi-image spatial reasoning |
| ERQA | Google DeepMind | 2025 | MCQ set | Embodied reasoning for robotics |
| OSWorld 2.0 | Yuan et al. (XLANG Lab) | 2026 | 108 workflows | Long-horizon computer use from screenshots |
| Meta CLIP 2 | Chuang et al. (Meta) | 2025 | worldwide web pairs (recipe) | Multilingual CLIP curation |
| PixMo | Deitke et al. (Ai2) | 2024 | multiple sets | Non-distilled open VLM data |
| LLaVA-OneVision-1.5 Mid-Training | EvolvingLMMs-Lab | 2025 | 85M samples | Fully open LMM mid-training |

---

## Benchmark Snapshot (indicative LMM scores)

| Benchmark | What it tests | Strong model (approx.) |
|-----------|---------------|------------------------|
| MMMU (val) | Expert reasoning | ~85 (GPT-5.1, Nov 2025); human expert 82.6–88.6; ~70 in 2024 (InternVL2.5 / GPT-4o) |
| MMMU-Pro | Text-shortcut-free expert reasoning | 89.5 (GPT-6.2 Astra); open-weight best 83.9 (Kimi K3.1 Pro); both run by Artificial Analysis, Dec 2026; human expert 80.8–85.4 |
| MMBench | Broad perception | ~85–88 (2024–25; near-saturated) |
| MathVista | Visual math | ~90 (Kimi K2.5 90.1; Gemini 3 Pro 89.8 as re-evaluated by Moonshot); ~63–72 in 2024 |
| CharXiv (RQ) | Scientific-chart reasoning | ~81–82 (Gemini 3 Pro 81.4; GPT-5.2 82.1) |
| DocVQA | Document reading | ~92–96 (saturated) |
| ZeroBench (main) | "Impossible" visual reasoning | 52.0 pass@5 / 35.0 pass^5 (GPT-6 Astra, official, Dec 2026) |
| MMSI-Bench | Multi-image spatial reasoning | 49.2 (Gemini 3 Pro) vs human 97.2 |
| Video-MMMU | Knowledge from lecture video | ~87.6 (Gemini 3 Pro) |
| LVBench | Hour-long video QA | 91.7 (Gemini 4 Argon, self-reported, Sep 2026) |
| OSWorld 2.1 | Long computer-use workflows | 44.3 (Claude Opus 5, best published) |
| POPE | Hallucination | high but imperfect |

*Scores approximate, version- and protocol-dependent. Most 2025–2026 frontier numbers are self-reported by model developers (often with "thinking" or tool use enabled) and are not independently reproduced.*

---

## Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Web-scale corpora | Enable foundation-scale pretraining | Noise, bias, NSFW, copyright/privacy |
| Curated benchmarks | Clean, comparable evaluation | Saturation, contamination, format-overfit |
| Compositional benchmarks (GQA/MMMU) | Test reasoning, not memorization | Costly to build; still gameable |
| Vision-indispensable / "impossible" suites (MMStar, MMMU-Pro, ZeroBench) | Remove text shortcuts; long headroom at release | Small (100–1,500 items) → high variance; headroom erodes within ~1–2 years |
| Spatial/embodied suites (VSI-Bench, MMSI, ERQA) | Expose a large, persistent human–model gap | Narrow scene distributions; MCQ format allows guessing (needs circular eval) |
| Fully open data recipes (PixMo, LLaVA-OV, Molmo2) | Reproducible; avoid proprietary distillation | Still smaller than closed corpora; synthetic portions inherit generator biases |

---

## Open Problems & Research Gaps

- **Data governance.** Consent, copyright, privacy, and harmful content in web-scale corpora are unresolved (LAION withdrawal).
- **Curation theory.** DataComp shows curation matters but lacks a predictive theory of *what* to keep (see [Scaling Laws in Vision](../12_research_frontier_2024_2026/01_scaling_laws_vision.md)). Meta CLIP 2 adds the multilingual dimension: balancing concepts across languages without degrading English performance.
- **Benchmark contamination.** Test data leaking into pretraining inflates scores; clean held-out evaluation is hard. The Feb 2026 public release of MMMU test answers removes the last held-out MMMU split. Canary strings (ZeroBench) and leakage metrics (MMStar's ML) are only partial mitigations.
- **Saturation.** VQAv2/COCO are near-saturated; harder, robust benchmarks (MMMU) age quickly too. MMMU-val is now within the human-expert band, and frontier labs have dropped it in favour of MMMU-Pro. By December 2026 MMMU-Pro had followed: the top five models score 87.7–89.5, above its human-expert range, so differences between them say little.
- **Reliability vs. capability.** ZeroBench's gap between pass@5 (52%) and pass^5 (35%) shows that single-sample accuracy still hides large run-to-run inconsistency, even for the best model. Benchmark reports rarely include variance or all-k success.
- **Spatial intelligence gap.** On multi-image spatial reasoning (MMSI-Bench), the best model remains about 48 points below humans, and most open models are near chance. Video is closer: on VSI-Bench specialised models report up to 74 against a human level of 79. Whether this gap closes through scale, spatial training data (VSI-590K, LLaVA-OV-2 spatial) or explicit 3D representations is open.
- **From answering to doing.** Question-answering suites are running out of room, while tasks that need precise perception over many steps are not: OSWorld 2.1 (44%) and MarrBench (65/100, see [Core Datasets](./00_core_datasets.md)). Benchmarks of this kind cost far more to run and are harder to compare across agent harnesses.
- **Cultural/linguistic bias.** English- and Western-centric data skews model behavior.
- **Multimodal coverage.** Beyond image-text, paired video/audio/3D-text data remains scarce (see [3D & Robotics Datasets](./02_3d_and_robotics_datasets.md)).
- **Synthetic data quality.** As model-generated captions and images increasingly enter training corpora, controlling for model-collapse effects and verifying synthetic-data fidelity is an emerging, unsolved concern.
- **Dynamic benchmarks.** Static leaderboards age quickly against fast-improving models; live, contamination-resistant, periodically-refreshed evaluation remains an open infrastructure problem.
- **Self-reported numbers.** Most frontier results are author-reported under heterogeneous settings (thinking budget, tools, frame counts). Independent re-evaluations, for example the starred entries in third-party model reports, often differ by several points.

---

## Further Reading

- [LAION-5B (arXiv:2210.08402)](https://arxiv.org/abs/2210.08402) — open web-scale image-text
- [DataComp (arXiv:2304.14108)](https://arxiv.org/abs/2304.14108) — data curation benchmark
- [VQAv2 (arXiv:1612.00837)](https://arxiv.org/abs/1612.00837) — balanced visual QA
- [MMMU (arXiv:2311.16502)](https://arxiv.org/abs/2311.16502) — multi-discipline multimodal benchmark
- [Visual Genome (arXiv:1602.07332)](https://arxiv.org/abs/1602.07332) — dense annotations
- [MMMU / MMMU-Pro repository and leaderboard data](https://github.com/MMMU-Benchmark/MMMU) — [MMMU-Pro (arXiv:2409.02813)](https://arxiv.org/abs/2409.02813)
- [MMStar (arXiv:2403.20330)](https://github.com/MMStar-Benchmark/MMStar) — vision-indispensable evaluation and leakage metrics
- [ZeroBench (arXiv:2502.09696)](https://github.com/jonathan-roberts1/zerobench) — "impossible" visual benchmark, pass@k / pass^k
- [Artificial Analysis MMMU-Pro results via BenchLeader](https://www.benchleader.com/benchmarks/aa_mmmu_pro) — third-party runs, updated hourly
- [OSWorld 2.0 (arXiv:2606.29537)](https://arxiv.org/abs/2606.29537) — long-horizon computer use
- [Molmo 3 model card](https://huggingface.co/allenai/Molmo3-8B) — 3D grounding data and models
- [MMSI-Bench (arXiv:2505.23764)](https://github.com/InternRobotics/MMSI-Bench) — multi-image spatial intelligence
- [ERQA](https://github.com/embodiedreasoning/ERQA) — embodied reasoning QA (Gemini Robotics)
- [Meta CLIP 2 (arXiv:2507.22062)](https://github.com/facebookresearch/MetaCLIP) — worldwide CLIP data curation
- [Molmo / PixMo](https://github.com/allenai/molmo) · [Molmo2 (arXiv:2601.10611)](https://github.com/allenai/molmo2) — open VLM data
- [LLaVA-OneVision-1.5 / 2 (arXiv:2509.23661)](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5) — fully open LMM training data
