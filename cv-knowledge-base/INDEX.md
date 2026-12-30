# Computer Vision PhD-Level Knowledge Database

> **A living research reference for PhD-level computer vision, with emphasis on the 2024–2026 frontier: VLA models, world models, embodied AI, and robotics.**
>
> **Last Updated:** December 2026
>
> **中文版 (Simplified Chinese):** a full reference translation mirroring this folder lives in [`../Chinese translation/`](../Chinese%20translation/INDEX.md).
>
> **Executive overview (Chinese PDF, 55 pages):** [CV知识库_高管速览_2026-12.pdf](../Chinese%20translation/CV%E7%9F%A5%E8%AF%86%E5%BA%93_%E9%AB%98%E7%AE%A1%E9%80%9F%E8%A7%88_2026-12.pdf) — the whole database condensed for a fast read, one topic per page, with links back to the source modules.

Each Markdown file is a self-contained, deeply researched reference module: architecture descriptions, mathematical formulations, real benchmark numbers, key-paper tables, pros/cons analysis, open problems, and curated further reading. Files cross-link via relative Markdown links.

---

## 📍 Build Status

This database is being built in priority-ordered phases. The robotics/embodied-AI and 2024–2026 frontier sections are highest priority.

**Legend:** `[x]` Complete · `[ ]` Not yet written

### Phase 1 — Core Robotics & Frontier (highest priority)
- [x] `06_robotics_and_embodied_ai/00_overview_roadmap.md`
- [x] `06_robotics_and_embodied_ai/01_vla_models.md`
- [x] `06_robotics_and_embodied_ai/02_world_models.md`
- [x] `06_robotics_and_embodied_ai/03_diffusion_policy.md`
- [x] `06_robotics_and_embodied_ai/04_cross_embodiment.md`
- [x] `06_robotics_and_embodied_ai/06_manipulation_navigation.md`
- [x] `06_robotics_and_embodied_ai/08_perception_for_robotics.md`
- [x] `06_robotics_and_embodied_ai/11_generalist_vs_specialist.md`
- [x] `12_research_frontier_2024_2026/07_future_trends.md`
- [x] `06_robotics_and_embodied_ai/05_simulation_and_data.md`
- [x] `06_robotics_and_embodied_ai/07_pros_cons_roadmaps.md`
- [x] `06_robotics_and_embodied_ai/09_robot_data_and_teleoperation.md`
- [x] `06_robotics_and_embodied_ai/10_language_conditioned_control.md`
- [x] `06_robotics_and_embodied_ai/12_hardware_robot_platforms.md`

> **Phase 1 complete** ✅ — all 13 `06_robotics_and_embodied_ai/` files + `12/07_future_trends.md` populated.

### Phase 2 — Recent Advances (2024–2026 frontier)
- [x] `12_research_frontier_2024_2026/00_overview_latest.md`
- [x] `12_research_frontier_2024_2026/01_scaling_laws_vision.md`
- [x] `12_research_frontier_2024_2026/02_any_model_paradigm.md`
- [x] `12_research_frontier_2024_2026/03_multimodal_llm_2025_2026.md`
- [x] `12_research_frontier_2024_2026/04_vla_embodied_2025_2026.md`
- [x] `12_research_frontier_2024_2026/05_4d_and_dynamic_scenes.md`
- [x] `12_research_frontier_2024_2026/06_spatial_intelligence.md`
- [x] `05_multimodal_vision_language/02_large_vision_language_models.md`

> **Phase 2 complete** ✅ — all 8 `12_research_frontier_2024_2026/` files + the large-VLM module populated.

### Phase 3 — Core Technical Depth ✅ **Complete**
- [x] `02_core_tasks/00_image_classification.md`
- [x] `02_core_tasks/01_object_detection.md`
- [x] `02_core_tasks/02_semantic_segmentation.md`
- [x] `02_core_tasks/03_instance_panoptic_segmentation.md`
- [x] `02_core_tasks/04_pose_estimation.md`
- [x] `02_core_tasks/05_depth_estimation.md`
- [x] `02_core_tasks/06_optical_flow_tracking.md`
- [x] `02_core_tasks/07_image_generation.md`
- [x] `02_core_tasks/08_video_understanding.md`
- [x] `02_core_tasks/09_3d_reconstruction.md`
- [x] `03_architectures/00_cnn_architectures.md`
- [x] `03_architectures/01_vision_transformers.md`
- [x] `03_architectures/02_hybrid_architectures.md`
- [x] `03_architectures/03_self_supervised_learning.md`
- [x] `03_architectures/04_multimodal_architectures.md`
- [x] `03_architectures/05_state_space_models.md`
- [x] `04_3d_vision_and_scene/00_3d_representations.md`
- [x] `04_3d_vision_and_scene/01_nerf_and_variants.md`
- [x] `04_3d_vision_and_scene/02_gaussian_splatting.md`
- [x] `04_3d_vision_and_scene/03_sfm_and_slam.md`
- [x] `04_3d_vision_and_scene/04_3d_generation.md`
- [x] `05_multimodal_vision_language/00_overview.md`
- [x] `05_multimodal_vision_language/01_vlp_models.md`
- [x] `05_multimodal_vision_language/03_open_vocabulary_detection.md`
- [x] `05_multimodal_vision_language/04_document_and_ocr.md`
- [x] `10_generative_vision/00_gans_and_vaes.md`
- [x] `10_generative_vision/01_diffusion_models.md`
- [x] `10_generative_vision/02_video_generation.md`
- [x] `10_generative_vision/03_3d_generation.md`
- [x] `10_generative_vision/04_evaluation_and_safety.md`

### Phase 4 — Supporting Sections ✅ **Complete**
- [x] `00_foundations/` — overview, image formation, processing, feature engineering, classical geometry (5 files)
- [x] `01_history/` — timeline + pre-DL, DL revolution, detection/seg, generative, transformer, foundation eras (7 files)
- [x] `07_autonomous_driving/` — overview, perception, occupancy, end-to-end, simulation/data (5 files)
- [x] `08_medical_and_scientific_cv/` — medical imaging, medical foundation models, scientific imaging (3 files)
- [x] `09_efficiency_and_deployment/` — compression, efficient architectures, hardware accel, edge (4 files)
- [x] `11_datasets_and_benchmarks/` — core, video, 3D/robotics, multimodal datasets, metrics (5 files)
- [x] `13_resources_and_meta/` — key papers, venues, labs, tools, PhD study guide (5 files)

---

## ✅ Database Complete

All **86 content modules** across **14 sections** are fully populated (plus this INDEX). Every file follows the mandatory template — PhD-level overview, technical sections with LaTeX formulas and Mermaid diagrams, a Key Papers table with verified authors/venues/years, benchmark tables with real numbers (or explicit "not publicly reported" where unavailable), Pros & Cons, 5–7 open problems, and curated further reading — with cross-links throughout. The 2024–2026 frontier and robotics/embodied-AI sections are the deepest, per the project's priority ordering.

---

## 🗂️ Directory Tree

```
cv-knowledge-base/
├── INDEX.md                          # This file — master navigation
├── 00_foundations/                   # Rigorous foundations (image formation, processing, geometry)
├── 01_history/                       # CV history: perceptrons → foundation models
├── 02_core_tasks/                    # Classification, detection, segmentation, depth, flow, 3D
├── 03_architectures/                 # CNNs, ViTs, hybrids, SSL, multimodal, state-space models
├── 04_3d_vision_and_scene/           # 3D representations, NeRF, 3DGS, SfM/SLAM, 3D generation
├── 05_multimodal_vision_language/    # VLP, large VLMs, open-vocab detection, document/OCR
├── 06_robotics_and_embodied_ai/      # ★ VLA, world models, diffusion policy, cross-embodiment
├── 07_autonomous_driving/            # BEV perception, occupancy, end-to-end driving
├── 08_medical_and_scientific_cv/     # Medical imaging, medical foundation models, scientific CV
├── 09_efficiency_and_deployment/     # Compression, efficient architectures, hardware, edge
├── 10_generative_vision/             # GANs/VAEs, diffusion, video/3D generation, eval & safety
├── 11_datasets_and_benchmarks/       # Core/video/3D/multimodal datasets, evaluation metrics
├── 12_research_frontier_2024_2026/   # ★ Latest SOTA, scaling laws, spatial intelligence, trends
└── 13_resources_and_meta/            # Key papers, venues, labs, tools, PhD study guide
```

★ = highest-priority sections

---

## 🚀 Start Here — Recommended Reading Path for a New PhD Student

1. **Ground yourself in the field's shape:** [Embodied AI Overview & Roadmap](06_robotics_and_embodied_ai/00_overview_roadmap.md) — the perception→reasoning→action pipeline and where the field is converging.
2. **The control paradigm that defines the frontier:** [VLA Models](06_robotics_and_embodied_ai/01_vla_models.md) — RT-1 → RT-2 → OpenVLA → π₀ → GR00T N1 → π₀.₅ / π\*₀.₆ → Gemini Robotics 1.5 → π₀.₇ → Gemini Robotics 2 / GR00T N1.7 → Gemini Robotics 2.5, GR00T 2 (a world-action model) and π₁ (late 2026).
3. **The principal alternative:** [World Models](06_robotics_and_embodied_ai/02_world_models.md) — DreamerV3 / Dreamer 4, V-JEPA 2, Genie 3/4, Cosmos 3, and world-action models.
4. **The core intellectual debate:** [Generalist vs. Specialist](06_robotics_and_embodied_ai/11_generalist_vs_specialist.md).
5. **Where it's all going:** [Future Trends](12_research_frontier_2024_2026/07_future_trends.md).
6. **Supporting depth:** [Diffusion Policy](06_robotics_and_embodied_ai/03_diffusion_policy.md), [Cross-Embodiment Learning](06_robotics_and_embodied_ai/04_cross_embodiment.md), [Manipulation & Navigation](06_robotics_and_embodied_ai/06_manipulation_navigation.md), [Perception for Robotics](06_robotics_and_embodied_ai/08_perception_for_robotics.md).

---

## 🔥 Latest Developments (Section 12)

The [Research Frontier 2024–2026](12_research_frontier_2024_2026/) section tracks the cutting edge (all 8 modules complete, refreshed December 2026):
- [State of the Field](12_research_frontier_2024_2026/00_overview_latest.md) — latest SOTA across VLMs, VLAs and world models; open-model landscape; industry context; CVPR, ECCV, CoRL and NeurIPS 2026 highlights.
- [Scaling Laws in Vision](12_research_frontier_2024_2026/01_scaling_laws_vision.md) · [The "Any-Model" Paradigm](12_research_frontier_2024_2026/02_any_model_paradigm.md) · [Multimodal LLMs 2025–2026](12_research_frontier_2024_2026/03_multimodal_llm_2025_2026.md)
- [VLA & Embodied 2025–2026](12_research_frontier_2024_2026/04_vla_embodied_2025_2026.md) · [4D & Dynamic Scenes](12_research_frontier_2024_2026/05_4d_and_dynamic_scenes.md) · [Spatial Intelligence](12_research_frontier_2024_2026/06_spatial_intelligence.md)
- [Future Trends](12_research_frontier_2024_2026/07_future_trends.md) — embodied foundation models, spatial intelligence, 4D scenes, video-as-data-engine, tactile fusion, edge VLAs, neuromorphic vision, embodied safety.

---

## 🆕 December 2026 Refresh

Every module was reviewed against developments from mid-October to 29 December 2026, and many facts marked "reported" in October were re-checked against primary sources. Each file carries `Last Updated: December 2026` and a **🆕 December 2026 update** callout above the earlier October one. The main changes since October:

- **Robotics moves from VLAs to world-action models:** GR00T 2, FLUX 3 Action and Praxis-1 predict video and actions together, pre-trained largely on human video; π₁ and Gemini Robotics 2.5 extend task length and reliability. → [VLA Models](06_robotics_and_embodied_ai/01_vla_models.md), [World Models](06_robotics_and_embodied_ai/02_world_models.md)
- **World models:** Genie 4; World Labs' Atlas and Martel, and AMD's acquisition of World Labs. → [Spatial Intelligence](12_research_frontier_2024_2026/06_spatial_intelligence.md)
- **Multimodal LLMs:** Gemini 4, GPT-6.x, Claude 5.x, Qwen4 and Molmo 3; MMMU-Pro is close to saturated. → [Multimodal LLMs](12_research_frontier_2024_2026/03_multimodal_llm_2025_2026.md)
- **Generation and policy:** Sora is discontinued; EU AI Act marking duties now apply to existing systems too. → [Video Generation](10_generative_vision/02_video_generation.md), [Evaluation & Safety](10_generative_vision/04_evaluation_and_safety.md)
- **Awards:** ECCV 2026 (Heat Kernel Textures), CoRL 2026 (SuperMimic, RoboTTT) and NeurIPS 2026. → [Key Venues](13_resources_and_meta/01_key_venues.md)
- **Consistency pass (30 Dec 2026):** figures that disagreed between files were reconciled, mostly against the original papers and official pages. Examples: SAM 3's mask and box scores are now labelled separately, SEA-RAFT's two Spring metrics are no longer swapped, MAE and GoogLeNet accuracies are corrected, and Tesla's occupancy labels are described as camera-derived.

Folder names (e.g. `12_research_frontier_2024_2026/`) are kept unchanged so that all cross-links remain valid. A complete Simplified Chinese reference translation, with identical folder structure and per-file links back to the English originals, is in [`Chinese translation/`](../Chinese%20translation/INDEX.md).

---

## ⚖️ Core Debates

- **Generalist vs. Specialist** — single "robot GPT" vs. modular perception/planning/control: [11_generalist_vs_specialist.md](06_robotics_and_embodied_ai/11_generalist_vs_specialist.md)
- **VLA vs. World Model** — end-to-end action prediction vs. learned latent dynamics: [01_vla_models.md](06_robotics_and_embodied_ai/01_vla_models.md) vs. [02_world_models.md](06_robotics_and_embodied_ai/02_world_models.md)
- **Pixel-space vs. latent-space prediction** — diffusion world models vs. JEPA: [02_world_models.md](06_robotics_and_embodied_ai/02_world_models.md)
- **Discrete tokens vs. flow matching for action generation:** [01_vla_models.md](06_robotics_and_embodied_ai/01_vla_models.md), [03_diffusion_policy.md](06_robotics_and_embodied_ai/03_diffusion_policy.md)

---

## ✍️ Contributing / Maintenance Notes

Every file follows a mandatory template: Overview → tailored technical sections → Key Papers table → Benchmark Performance → Pros & Cons → Open Problems & Research Gaps → Further Reading. Citations use `[AuthorYear]` notation; equations are in fenced code blocks; pipelines use Mermaid diagrams. This INDEX is updated as each phase completes. When editing an English module, mirror the change in the corresponding file under `../Chinese translation/` (same relative path).
