# 4D and Dynamic Scene Reconstruction

> **Last Updated:** December 2026
> **Level:** Research Frontier
> **Related Sections:**
> - [3D Gaussian Splatting](../04_3d_vision_and_scene/02_gaussian_splatting.md)
> - [World Models for Robotics](../06_robotics_and_embodied_ai/02_world_models.md)
> - [Perception for Robotics](../06_robotics_and_embodied_ai/08_perception_for_robotics.md)
> - [Future Trends](./07_future_trends.md)

> **🆕 December 2026 update:**
> - Added **D4RT's benchmark numbers** from the paper (camera pose, video depth, 3D tracking, throughput). There is still no official code or weight release; community OpenD4RT weights fill the gap.
> - New subsection on **streaming 4D reconstruction** (Delta3R, HIST3R, Stream4D, DynStream) and D4RT follow-ups (CROSSBOW, FastD4RT).
> - Generative worlds: **Genie 4**, World Labs' **Atlas** and **Martel**.
> - Corrected: SC-GS uses about 512 control points (not ~100K) and its author list was wrong; PSNR entries for Deformable 3D Gaussians, 4D-GS and SC-GS now match the papers.

> **October 2026 update:**
> - Added **D4RT** (Google DeepMind / UCL / Oxford), the **CVPR 2026 Best Paper**: a feed-forward, query-based model that jointly recovers depth, 3D correspondence and full camera parameters from a single video.
> - New section on **feed-forward 4D reconstruction** (MonST3R, CUT3R, MegaSaM, Stereo4D, St4RTrack, SpatialTrackerV2) and the multi-view geometry foundation models it builds on (VGGT, π³, MapAnything, Depth Anything 3, **VGGT-Ω**, a CVPR 2026 Best Paper finalist).
> - Updated 4D generation with CAT4D and NVIDIA Lyra / Lyra 2.0, and linked it to interactive world models (Genie 3, World Labs Marble, Cosmos 3).
> - Extended Key Papers, Benchmark, Pros & Cons, Open Problems and Further Reading accordingly.

---

## Overview

Dynamic scene reconstruction — recovering both geometry and motion from video — is one of the central unsolved problems in computer vision. For decades, solutions were either limited to controlled multi-camera capture rigs (e.g., the Technicolor light-stage or professional volumetric video studios) or to rigid scenes where the world can be modeled as a static radiance field. The advent of Neural Radiance Fields (NeRF) for dynamic content [ParkNerfies21, PumarolaD-NeRF21] and its successor, Gaussian Splatting, fundamentally changed the complexity/quality tradeoff, making it possible to reconstruct non-rigid, deformable, and articulated objects from sparse or even monocular video streams.

The "4D" framing unifies the three spatial dimensions with time as a fourth axis, demanding that representations be both spatially continuous and temporally coherent. Two broad families have emerged: (1) **deformation-field methods**, which learn a canonical 3D representation plus a time-conditioned warp field mapping observations into a shared canonical space, and (2) **native 4D representations**, which model all four dimensions jointly, typically via 4D neural voxel grids or 4D Gaussian primitives. The former achieves high fidelity but can struggle with topological changes (e.g., hands separating); the latter handles topology changes more gracefully but requires careful regularization to avoid degenerate solutions.

The connection to robotics and world models is direct and high-stakes: a robot manipulating objects, navigating a crowd, or planning over a dynamic environment must model how the world changes — both from external dynamics and from the robot's own actions [SzegedyWorldModel23]. Differentiable 4D representations that can be queried for future states, edited, or composed with physics simulators represent the natural bridge between passive scene reconstruction and active world modeling. As of 2025–2026, this intersection — neural 4D representations that are physically grounded, real-time capable, and robotics-deployable — is the dominant open frontier.

The biggest methodological change since 2024 is a shift from **per-scene optimization** (fit a deformation field or 4D Gaussians to each video, minutes to hours per clip) to **feed-forward 4D reconstruction**: large transformers trained across many datasets that regress depth, camera poses and dense 3D motion for a new video in a single forward pass. This trend, seeded by DUSt3R-style pointmaps and accelerated by VGGT (CVPR 2025 Best Paper), culminated in **D4RT** receiving the **CVPR 2026 Best Paper Award** — the second consecutive year that CVPR's top award went to feed-forward geometric reconstruction. Optimization-based dynamic Gaussians remain the tool of choice for high-fidelity novel-view rendering, while feed-forward models increasingly provide their initialization (cameras, depth, tracks).

---

## Background: Dynamic NeRF Lineage

### NeRFies [ParkNerfies21]

**Nerfies: Deformable Neural Radiance Fields** (Park et al., ICCV 2021) introduced the canonical-deformation paradigm. A single NeRF is trained in a canonical coordinate frame; a second network learns a per-timestep SE(3) deformation field mapping observed rays back into canonical space. The method was demonstrated on selfie videos captured with a handheld phone, handling non-rigid face and hair deformations. Key limitation: the deformation field is assumed to be smooth and does not handle large topological changes.

### HyperNeRF [ParkHyperNeRF21]

**HyperNeRF** (Park et al., ACM TOG / SIGGRAPH Asia 2021) extended Nerfies by lifting the canonical NeRF into a higher-dimensional "hyper-space." Each point in 3D is mapped to a higher-dimensional slice; the network learns which slice corresponds to each timestep, allowing representation of topologically varying content (e.g., a mouth opening) that a single 3D manifold cannot represent. This came at the cost of increased memory and slower rendering.

### D-NeRF [PumarolaD-NeRF21]

**D-NeRF: Neural Radiance Fields for Dynamic Scenes** (Pumarola et al., CVPR 2021) independently proposed a two-network architecture — a deformation MLP plus a canonical NeRF — trained entirely from a single moving camera. D-NeRF became the standard benchmark dataset provider for subsequent dynamic methods, offering eight synthetic monocular sequences (jumping jacks, stand-up, hook, etc.) with known ground truth camera poses.

---

## 4D Gaussian Splatting (4D-GS) [Wu2024]

**4D Gaussian Splatting for Real-Time Dynamic Scene Rendering** (Wu et al., CVPR 2024, pp. 20310–20320) is the foundational paper that extended 3D Gaussian Splatting [Kerbl3DGS23] to the temporal domain. The core insight is that instead of applying independent 3D-GS per frame (which is storage-expensive and temporally incoherent), one should maintain a **shared set of 4D Gaussian primitives** whose spatial properties are modulated by a compact temporal encoding.

**Architecture.** The method introduces a joint representation: (1) a set of 3D Gaussians whose base attributes (position, opacity, covariance, color) are stored explicitly, and (2) a 4D neural voxel grid inspired by HexPlane [CaoHexPlane23] that encodes time-varying features. A lightweight MLP reads features from the 4D voxel grid and predicts per-Gaussian deformations (position offset, rotation delta, scale delta) at any query timestamp. Rendering proceeds via the standard differentiable splatting rasterizer, yielding real-time performance.

```
Mathematical formulation:

For Gaussian i at time t:
  μ_i(t) = μ_i^0 + Δμ_i(t)         # position deformation
  R_i(t) = R_i^0 · ΔR_i(t)          # rotation deformation
  s_i(t) = s_i^0 ⊙ Δs_i(t)          # scale deformation

where [Δμ_i(t), ΔR_i(t), Δs_i(t)] = MLP(F_4D(μ_i^0, t))

F_4D encodes joint (x,y,z,t) features via factored planes:
  F_4D(x,y,z,t) = F_XY(x,y) ⊗ F_ZT(z,t) ⊕ F_XT(x,t) ⊗ F_YZ(y,z) ⊕ ...
```

**Training.** Training on D-NeRF sequences takes approximately 8 minutes on a single GPU, and 30 minutes on HyperNeRF sequences. Real-time rendering at 30+ fps is achieved after training.

**Full author list:** Guanjun Wu, Taoran Yi, Jiemin Fang, Lingxi Xie, Xiaopeng Zhang, Wei Wei, Wenyu Liu, Qi Tian, Xinggang Wang.

---

## Deformable 3D Gaussians [Yang2024]

**Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction** (Yang et al., CVPR 2024) approaches the same problem with a cleaner deformation-field framing. A canonical 3D-GS scene is maintained; a deformation network — conditioned on time via sinusoidal positional encoding — predicts per-Gaussian offset vectors in position, rotation quaternion, and scale. The canonical scene is initialized from the first frame's SfM reconstruction, providing stable geometry before optimization begins.

Key design choices that distinguish it from 4D-GS include: (1) direct temporal embeddings rather than neural voxel grids, making the model lighter and faster to train on short sequences; (2) an annealing schedule for the deformation loss that encourages rigidity early in training; and (3) an explicit regularization term penalizing implausibly large deformations. On the D-NeRF benchmark at 800×800, the method reports a mean PSNR of 39.51 dB, well above prior NeRF-based approaches.

**Authors:** Ziyi Yang, Xinyu Gao, Wen Zhou, Shaohui Jiao, Yuqing Zhang, Xiaogang Jin.

---

## SC-GS: Sparse-Controlled Gaussian Splatting [Huang2024]

**SC-GS: Sparse-Controlled Gaussian Splatting for Editable Dynamic Scenes** (Huang et al., CVPR 2024, arXiv:2312.14937) addresses a key limitation of per-Gaussian deformation fields: they are dense, high-dimensional, and cannot be easily edited by a human or downstream controller. SC-GS decomposes scene dynamics into a small set of **sparse control points** (~512) and a large set of **dense Gaussians** (~100K). The control points learn compact 6-DoF SE(3) transformation bases that are locally interpolated (via learned skinning weights) to produce the motion field for all Gaussians.

This architecture is motivated by the physical observation that real-world motions tend to be **locally rigid** and **spatially continuous** — the same prior exploited in blend-shape models for human bodies. The learned control-point representation directly exposes an editable, semantically meaningful motion parameterization: a user can grab a control point and drag it to produce plausible novel motions, enabling downstream applications in content editing, re-targeting, and animation synthesis.

```mermaid
graph TD
    A[Monocular Video Input] --> B[Initialize 3D Gaussians]
    B --> C[Sparse Control Points ~512]
    C --> D[Deformation MLP - 6-DoF per control point]
    D --> E[Skinning Weight Interpolation]
    E --> F[Dense Gaussian Deformation Field]
    F --> G[Differentiable Splatting Rasterizer]
    G --> H[Rendered Frame]
    H --> I[Photometric Loss]
    I --> B
    C --> J[User Editable Interface]
    J --> E
```

**Authors:** Yi-Hua Huang, Yang-Tian Sun, Ziyi Yang, Xiaoyang Lyu, Yan-Pei Cao, and Xiaojuan Qi.

---

## 4D Generation: From Text and Video

Beyond reconstruction from real captured video, a parallel line of work addresses **generative 4D synthesis** — producing plausible dynamic 3D scenes from text prompts or monocular video inputs without any multi-view supervision.

**Make-A-Video3D / Text-to-4D** (Singer et al., 2023) pioneered score distillation from a video diffusion model (Make-A-Video) to optimize a dynamic NeRF, generating short animated 3D scenes from text descriptions.

**4Dynamic** (2024) introduced hybrid priors, combining image diffusion and video diffusion models to achieve more coherent geometry while maintaining temporal consistency.

**4Real** (NeurIPS 2024) discards multi-view generative priors entirely, relying solely on video diffusion models trained on large real-world video corpora to guide dynamic 4D reconstruction. This yields more photorealistic results by grounding generation in natural video statistics.

**PaintScene4D** (December 2024) targets full scene generation rather than single-object animation, producing backgrounds and foreground objects jointly from text prompts.

**Vidu4D / Sync4D** (2024) explore single-video-to-4D pipelines where a generated monocular video from a video diffusion model is "lifted" into dynamic 3D using Gaussian surfels, closing the loop between 2D video generation and 3D reconstruction.

**CAT4D** (Wu et al., CVPR 2025) converts a monocular video into multi-view videos with a multi-view video diffusion model and then reconstructs a dynamic 3D Gaussian scene from them. **NVIDIA Lyra** (ICLR 2026) performs feed-forward 3D *and* 4D scene generation from a single image or video by **self-distilling a video diffusion model** into an explicit 3D Gaussian decoder; **Lyra 2.0** (April 2026) targets explorable, long-horizon, 3D-consistent generated worlds.

At the scale of whole environments, generative 4D now overlaps with **interactive world models**: Google DeepMind's **Genie 3** (August 2025) generates navigable worlds in real time at 720p / 24 fps with consistency over several minutes; its successor **Genie 4** (October 2026) adds native audio, live language control and more realism, but currently supports only about a minute of continuous interaction; World Labs' **Marble** (launched November 2025) produces persistent, exportable 3D worlds (Gaussian splats, meshes) from text, images, video or coarse 3D layouts; and NVIDIA's **Cosmos 3** (May 2026) unifies world prediction, transfer and action generation for physical AI (see [World Models for Robotics](../06_robotics_and_embodied_ai/02_world_models.md)).

**Reconstruction and generation are converging.** World Labs (part of AMD since late 2026) published **Atlas** (arXiv:2612.12474, December 2026), a 14B autoregressive diffusion model that represents a world as posed, timestamped images and predicts new views in space and time. On dynamic scenes it beats explicit 4D methods even where most target pixels were observed: LPIPS 0.189 on Cam×Time against 0.256 for MoVieS, and 0.236 on NVDynScene against 0.406 for Shape of Motion. The authors still report drift on long rollouts, and Atlas needs camera poses as input. **Martel** (arXiv:2612.35454) fine-tunes Atlas to generate geometry directly on a voxel grid, so one image becomes a persistent *static* 3D world (splats or PBR meshes). Code and weights for Atlas are planned for early 2027.

The emerging consensus (2025–2026) is that **video diffusion models are the preferred 4D prior**: they are trained on far more diverse real-world dynamics than any 3D-specific model and capture motion and temporal coherence well. Looking real is only weakly tied to being physically correct, though (see [Evaluation & Safety](../10_generative_vision/04_evaluation_and_safety.md)).

---

## Monocular Dynamic Reconstruction: Challenges and Advances

Monocular reconstruction — a single camera, no depth sensor, no multi-view rig — is the hardest setting and the most practically relevant for robotics and mobile capture. Key challenges include:

1. **Depth-motion ambiguity**: a point moving toward the camera is indistinguishable from a stationary point with changing depth under monocular perspective without additional cues.
2. **Initialization sensitivity**: dynamic Gaussian methods require reasonable initial geometry; poor initialization causes local minima or "floater" artifacts.
3. **Thin and fast-moving objects**: small, fast structures (fingers, hair strands) are under-sampled in video and tend to collapse during optimization.
4. **Long sequences**: most methods assume short clips; temporal drift accumulates over minutes-long captures.

Recent advances (2025) include **Prior-Enhanced Gaussian Splatting** (SIGGRAPH Asia 2025), which injects monocular depth priors from pretrained depth estimators (e.g., Depth Anything V2) and optical flow to constrain the deformation field, achieving measurable gains on the DyCheck dataset. **ProDyG** (2025) introduces progressive reconstruction, building the scene incrementally over time to reduce the initialization bottleneck.

---

## Feed-Forward 4D Reconstruction (2025–2026)

### From Static Pointmaps to Dynamic Video Geometry

The DUSt3R/MASt3R family regresses per-pixel 3D *pointmaps* from image pairs. A series of 2025 papers extended this idea to dynamic video:

- **MonST3R** (Zhang et al., ICLR 2025) fine-tunes DUSt3R on dynamic data to estimate time-varying point clouds plus per-frame camera poses and intrinsics in a predominantly feed-forward manner, enabling video depth and static/dynamic segmentation.
- **CUT3R** — *Continuous 3D Perception Model with Persistent State* (Wang, Zhang, Holynski, Efros, Kanazawa; CVPR 2025 Oral) — maintains a recurrent state that is updated online with each new frame, giving streaming reconstruction of static and dynamic scenes.
- **MegaSaM** (Li, Tucker, Cole, Wang, Jin, Ye, Kanazawa, Holynski, Snavely; CVPR 2025) — a hybrid that combines learned monocular depth priors with a differentiable bundle-adjustment camera tracker to obtain accurate, fast and robust structure and motion from casual dynamic videos (including focal-length optimization).
- **Stereo4D** (CVPR 2025 Oral) — mines internet *stereo* videos to build a large real-world dataset of 3D motion trajectories, addressing the data bottleneck for learned dynamic geometry.
- **St4RTrack** (ICCV 2025) — simultaneous 4D reconstruction *and* tracking in a world coordinate frame by predicting two pointmaps per frame pair, with a new WorldTrack benchmark.
- **SpatialTrackerV2** (Xiao et al., ICCV 2025) and **Shape of Motion** (ICCV 2025 Highlight) — 3D point tracking and globally consistent 4D motion from monocular video.

### Multi-View Geometry Foundation Models

Static multi-view "geometry foundation models" became the backbone of dynamic methods:

- **VGGT** (Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny; Oxford VGG + Meta; **CVPR 2025 Best Paper**) infers camera intrinsics/extrinsics, depth maps, point maps and 3D point tracks from one to hundreds of views within seconds.
- **π³** (Shanghai AI Lab et al., arXiv:2507.13347) uses a fully **permutation-equivariant** architecture with no fixed reference view; **Pi3X** (Dec 2025) adds conditional injection of poses/intrinsics/depth and approximate metric scale.
- **MapAnything** (Meta + CMU, arXiv:2509.13414, 3DV 2026) — a single feed-forward transformer for *metric* 3D reconstruction from images plus optional calibration, poses or depth, covering 12+ reconstruction tasks.
- **Depth Anything 3** (ByteDance Seed, arXiv:2511.10647, Nov 2025) — a plain DINO transformer with a single **depth-ray** representation that recovers consistent geometry from any number of views, with or without known poses; it reports gains over DA2 (monocular) and VGGT (multi-view depth and pose), and DA3-Streaming handles ultra-long videos in < 12 GB of GPU memory.
- **VGGT-Ω** (Oxford VGG + Meta, arXiv:2605.15195, **CVPR 2026 Best Paper Finalist**) shows that feed-forward reconstruction quality **scales predictably with model and data size**. Register tokens and *register attention* replace much of the global attention, cutting training memory to ~30% of VGGT and allowing 15× more supervised data plus large amounts of unlabeled video; it handles static and dynamic scenes and reports a **77% improvement** over the previous best camera-estimation accuracy on Sintel. Its learned registers also improve VLA policies and align with language, framing reconstruction as a scalable proxy task for spatial understanding (see [Spatial Intelligence](./06_spatial_intelligence.md)).

### D4RT: Dynamic 4D Reconstruction and Tracking [Zhang2026]

**Efficiently Reconstructing Dynamic Scenes One D4RT at a Time** (Zhang, Le Moing, Koppula, Rocco, Momeni, Xie, Sun, Sukthankar, Barral, Hadsell, Ghahramani, Zisserman, Zhang, Sajjadi; Google DeepMind, UCL and Oxford; arXiv:2512.08924, Dec 2025) received the **CVPR 2026 Best Paper Award**, selected from more than 16,000 submissions.

**Core idea.** Earlier feed-forward models decode dense outputs for every frame through several task-specific heads (depth head, pose head, tracking head). D4RT instead **encodes the video once** with a global self-attention transformer into a latent *Global Scene Representation*, and then uses a lightweight, SRT-style decoder that can be **queried independently for the 3D position of any pixel at any time, in any camera frame**:

```
Encoder:   F = E_θ(V),              V = {I_1, ..., I_T}   (global self-attention over all frames)

Query:     q = (u, v, t_src, t_tgt, t_cam) ⊕ patch_embed(I_{t_src}, u, v)

Decoder:   P = D_φ(q, F) ∈ R^3       # 3D position of pixel (u,v) from frame t_src,
                                     # at time t_tgt, expressed in camera t_cam

Special cases of the same query interface:
  depth          : t_src = t_tgt = t_cam            → per-pixel depth for each frame
  3D tracking    : t_src fixed, t_tgt varies        → sparse/dense 3D trajectories
  point cloud    : t_tgt = t_src, t_cam = reference → world-frame reconstruction
  camera pose    : fit rigid transform between point sets decoded in different t_cam
```

Because queries are independent, they can be batched in parallel and only as many as needed are decoded, which makes training and inference markedly cheaper. The "up to **300×**" efficiency claim refers to 3D-tracking throughput: on one A100, D4RT sustains 550 full-video tracks at 60 fps against 29 for SpatialTrackerV2 (the paper quotes 18–300× overall). Camera pose runs at 200+ fps, about 9× faster than VGGT and 100× faster than MegaSaM. Accuracy also leads: on Sintel, pose ATE is **0.065** (MegaSaM 0.074, π³ 0.086, VGGT 0.168) and scale-aligned video-depth AbsRel is **0.171** (SpatialTrackerV2 0.209, π³ 0.241). It does not win everywhere: π³ stays ahead on Bonn depth, and SpatialTrackerV2 on the ADT tracking split without known intrinsics. The project page demonstrates **all-pixel tracking** (holistic world-frame 4D reconstruction from the 3D tracks of every pixel) and deduplicated dynamic point clouds. As of December 2026 the project page links no code or weights; third-party papers build on community **OpenD4RT** weights instead.

**Why it matters.** D4RT collapses depth estimation, structure-from-motion and 3D tracking into one model with a single query interface — the 4D analogue of VGGT's unification of static 3D tasks — and makes dense 4D reconstruction of ordinary video fast enough to be a practical input to robot perception and world-model training.

```mermaid
graph LR
    V[Input video] --> E[Global self-attention encoder]
    E --> F[Global Scene Representation]
    Q["Query (u, v, t_src, t_tgt, t_cam) + local patch"] --> D[Lightweight decoder]
    F --> D
    D --> P["3D point P"]
    P --> T1[Depth maps]
    P --> T2[3D tracks / all-pixel tracking]
    P --> T3[Point clouds]
    P --> T4[Camera poses]
```

**Follow-ups.** **CROSSBOW** (arXiv:2612.15486) injects frozen 2D foundation-model features into D4RT's frozen encoder to recover thin structures and sharp boundaries. **FastD4RT** (arXiv:2611.28193) needs no training: it decodes only sparse anchors and interpolates the rest, for about 5× average speed-up.

### Streaming and Long-Video 4D (Late 2026)

The open question moved from accuracy on short clips to **bounded memory over long streams**. Three approaches recur:

- **Better recurrent state.** **Delta3R** (arXiv:2612.31363) updates a fixed-size state with content-adaptive write strengths plus anchored local attention. **HIST3R** (NeurIPS 2026, arXiv:2611.12011) shows that existing training-free fixes to CUT3R change only the size of a state update, not its direction, and corrects both.
- **Separating motion from static structure.** **Stream4D** (ACM Multimedia 2026, arXiv:2610.31320) reads motion cues from the KV cache of causal transformers and masks dynamic regions, which reduces pose drift without retraining.
- **Renderable output.** **DynStream** (arXiv:2610.09720) reconstructs 4D *Gaussians* online from long unposed video by fusing local windows, without per-scene optimization.

A related line forecasts instead of reconstructing: the **Video-Point Model** (arXiv:2610.28594) jointly predicts future multi-view video and 3D point trajectories, and also serves as a robot policy.

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|-------|---------|------|-------|-----------------|
| D-NeRF: Neural Radiance Fields for Dynamic Scenes | Pumarola, Corona, Pons-Moll, Moreno-Noguer | 2021 | CVPR | First canonical-deformation NeRF; introduced D-NeRF benchmark dataset |
| Nerfies: Deformable Neural Radiance Fields | Park, Sinha, Barron, Bouaziz, Goldman, Seitz, Martin-Brualla | 2021 | ICCV | SE(3) deformation field for casual handheld capture |
| HyperNeRF | Park, Sinha, Hedman, Barron, Bouaziz, Goldman, Martin-Brualla, Seitz | 2021 | ACM TOG (SIGGRAPH Asia) | Higher-dimensional NeRF slice for topology-varying scenes |
| 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering [Wu2024] | Wu, Yi, Fang, Xie, Zhang, Wei, Liu, Tian, Wang | 2024 | CVPR | 4D neural voxel + Gaussian deformation; real-time rendering |
| Deformable 3D Gaussians [Yang2024] | Yang, Gao, Zhou, Jiao, Zhang, Jin | 2024 | CVPR | Per-Gaussian deformation MLP; 39.51 dB PSNR on D-NeRF |
| SC-GS: Sparse-Controlled Gaussian Splatting [Huang2024] | Huang, Sun, Yang, Lyu, Cao, Qi | 2024 | CVPR | Sparse control points + skinning; supports interactive editing |
| 4Real: Towards Photorealistic 4D Scene Generation [Yang4Real24] | (4Real team) | 2024 | NeurIPS | Video diffusion prior for text-to-4D; no multi-view model needed |
| Prior-Enhanced Gaussian Splatting for Dynamic Scene Reconstruction | (SIGGRAPH Asia team) | 2025 | SIGGRAPH Asia | Depth and flow priors for monocular dynamic GS; gains on DyCheck |
| MonST3R: A Simple Approach for Estimating Geometry in the Presence of Motion | Zhang, Herrmann, Hur, Jampani, Darrell, Cole, Sun, Yang | 2025 | ICLR | Dynamic pointmaps + per-frame poses, largely feed-forward |
| Continuous 3D Perception Model with Persistent State (CUT3R) | Wang, Zhang, Holynski, Efros, Kanazawa | 2025 | CVPR (Oral) | Recurrent persistent state for online static/dynamic reconstruction |
| MegaSaM | Li, Tucker, Cole, Wang, Jin, Ye, Kanazawa, Holynski, Snavely | 2025 | CVPR | Robust cameras + consistent depth from casual dynamic videos |
| Stereo4D: Learning How Things Move in 3D from Internet Stereo Videos | (Stereo4D team) | 2025 | CVPR (Oral) | Large real-world 3D motion dataset mined from stereo video |
| VGGT: Visual Geometry Grounded Transformer | Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny | 2025 | CVPR (Best Paper) | Feed-forward cameras, depth, points and tracks from 1–100s of views |
| St4RTrack | (St4RTrack team) | 2025 | ICCV | Simultaneous world-frame 4D reconstruction and tracking |
| Efficiently Reconstructing Dynamic Scenes One D4RT at a Time [Zhang2026] | Zhang, Le Moing, Koppula, Rocco, …, Zisserman, Zhang, Sajjadi | 2026 | CVPR (Best Paper) | Encode-once, query-anywhere 4D decoder: depth, tracks, poses in one model |
| VGGT-Ω | Wang, Chen, Zhang, Karaev, Schönberger, Labatut, Bojanowski, Novotny, Vedaldi, Rupprecht | 2026 | CVPR (Best Paper Finalist) | Scaling laws for feed-forward reconstruction; register attention; static + dynamic |
| Lyra: Generative 3D Scene Reconstruction via Video Diffusion Self-Distillation | NVIDIA Spatial Intelligence Lab | 2026 | ICLR | Feed-forward 3D/4D Gaussian scene generation from one image or video |
| HIST3R | Yang, Wang | 2026 | NeurIPS; arXiv:2611.12011 | History-based correction of recurrent streaming state |
| Delta3R: Delta Memory for Streaming 3D Reconstruction | Liu, Wang, Guo, et al. | 2026 | arXiv:2612.31363 | Fixed-size recurrent state with frame-wise delta attention |
| DynStream | Xian, Zhou, Xiong, Wang, Yang | 2026 | arXiv:2610.09720 | Online 4D Gaussian reconstruction from long unposed video |
| Atlas: Autoregressive View Synthesis from Reconstruction to Generation | Atlas Team (World Labs) | 2026 | arXiv:2612.12474 | One 14B model across reconstruction, generation and dynamic view synthesis |

---

## Benchmark Performance

| Model | Dataset | Metric | Score | Notes |
|-------|---------|--------|-------|-------|
| Deformable 3D Gaussians [Yang2024] | D-NeRF (synthetic) | PSNR (dB) | 39.51 | 800×800, mean over 8 scenes |
| 4D-Rotor Gaussian Splatting | D-NeRF (synthetic) | PSNR (dB) | 34.26 | 2024, real-time capable |
| 4D-GS [Wu2024] | D-NeRF / Neu3D (multi-view) | PSNR (dB) | 34.05 / 31.15 | 82 fps at 800×800 / 30 fps at 1352×1014 |
| SC-GS [Huang2024] | D-NeRF (synthetic) | PSNR (dB) | 43.31 | At 400×400, so not comparable with the 800×800 rows |
| HyperNeRF | HyperNeRF dataset | PSNR (dB) | ~23–26 (scene-dependent) | Slower than GS methods; handles topology |
| D-NeRF | D-NeRF (synthetic) | PSNR (dB) | ~29–31 | Original baseline; NeRF-based |
| Prior-Enhanced GS | DyCheck (monocular real) | PSNR (dB) | Not publicly reported as final number | Gains over prior monocular DGS systems |
| VGGT-Ω | Sintel (dynamic) | Camera-estimation accuracy | +77% vs. previous best | Feed-forward; author-reported |
| D4RT [Zhang2026] | Sintel (dynamic) | Pose ATE ↓ | 0.065 | MegaSaM 0.074; π³ 0.086; VGGT 0.168 |
| D4RT [Zhang2026] | Sintel (dynamic) | Video-depth AbsRel, scale-aligned ↓ | 0.171 | SpatialTrackerV2 0.209; π³ 0.241; VGGT 0.318 |
| D4RT [Zhang2026] | TAPVid-3D DriveTrack, world frame | APD₃D ↑ (no given intrinsics) | 0.373 | CoTracker3 + VGGT 0.205; SpatialTrackerV2 0.101 |
| D4RT [Zhang2026] | 3D tracking on one A100 | Full-video tracks at 60 fps ↑ | 550 | SpatialTrackerV2 29; DELTA 0 |
| Depth Anything 3 | Multi-view depth + pose (5 datasets) | vs. VGGT | Outperforms (author-reported) | Also DA3-Streaming for long videos (< 12 GB) |

*Note: feed-forward 4D reconstruction is evaluated with geometric metrics (camera ATE/RPE, depth AbsRel/δ<1.25, 3D tracking APD/AJ on TAPVid-3D-style suites) rather than rendering PSNR, so the rows above are not directly comparable with the novel-view-synthesis rows.*

---

## Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| **Gaussian Splatting Representations** | Real-time rendering (30–120 fps); explicit geometry; fast training (minutes vs. hours for NeRF) | Initialization-sensitive; Gaussians can produce floaters in occluded or fast-moving regions |
| **Deformation-Field Methods (canonical space)** | Compact canonical representation; naturally handles object identity over time; supports scene editing | Fails on topological changes (object splitting/merging); deformation network can overfit to training timestamps |
| **Native 4D Representations (joint space-time)** | Handles topology changes; single unified model; no explicit canonical assumption | Larger memory footprint; training harder to converge; temporal regularization critical to avoid overfitting |
| **4D Generation (text/video prior)** | No multi-view capture required; leverages large pre-trained video models; high diversity | Lacks metric accuracy; no ground-truth geometry supervision; prone to temporal inconsistencies |
| **Monocular Reconstruction** | Practical (single camera); applicable to legacy and consumer footage | Severe depth-motion ambiguity; requires depth/flow auxiliary networks for quality results |
| **Feed-Forward 4D Reconstruction (D4RT, VGGT-Ω, CUT3R)** | Seconds per video; unified depth, pose and tracking; scales with data; good initialization for Gaussians and world models | Geometry only (no photoreal rendering); large training compute; no official D4RT weights; long-sequence drift persists |

---

## Open Problems & Research Gaps

1. **Scalable long-sequence reconstruction.** Current methods assume clips of seconds to tens of seconds. Scene-level reconstruction over minutes or hours of video — where objects appear, disappear, deform, and interact — remains unsolved. Temporal drift in deformation fields is a key bottleneck. Streaming feed-forward models (CUT3R, DA3-Streaming, Delta3R, HIST3R) bound memory and reduce drift, but loop closure for dynamic content is still missing.

2. **Physics-grounded dynamics.** Learned deformation fields are purely data-driven and do not respect physical constraints (Newton's laws, contact, inertia). Integrating differentiable physics simulators (e.g., MPM, position-based dynamics) with Gaussian primitives is an active area but not yet production-quality.

3. **Open-vocabulary articulation understanding.** SC-GS and similar methods learn motion structure unsupervisedly, but cannot yet map control points to semantic joints (elbow, wrist, hip). Connecting articulated part discovery to language-grounded body models remains open.

4. **4D generation quality and consistency.** Text-to-4D methods produce plausible motion but lack temporal consistency over more than ~2 seconds and often exhibit geometric collapse under camera motion. Achieving video-diffusion-quality dynamic NeRFs with geometric integrity is an unsolved problem.

5. **Efficiency for robotics deployment.** Real-time reconstruction from a single onboard camera with embedded compute (Jetson-class hardware) is not yet demonstrated at meaningful scene complexity. Compression and streaming of dynamic Gaussian scenes for robot perception is largely unexplored.

6. **Interaction and counterfactual modeling.** Robots need not just to observe dynamics but to predict how a scene would change under a novel action. Learning action-conditioned dynamic scene models (i.e., 4D representations conditioned on robot end-effector pose) is at the intersection of this field and world models for embodied AI.

7. **Evaluation benchmarks for real-world dynamic scenes.** The D-NeRF benchmark is synthetic; HyperNeRF and DyCheck are small-scale. Large-scale, diverse, real-world benchmarks with accurate ground-truth geometry and motion — comparable to ScanNet for static scenes — do not yet exist for dynamic scenes. Stereo4D and WorldTrack are steps forward, but evaluation of feed-forward 4D models still leans heavily on synthetic Sintel-style data.

8. **Bridging feed-forward geometry and photoreal 4D rendering.** Feed-forward models (D4RT, VGGT-Ω) output points, depth and tracks; dynamic Gaussian methods output renderable scenes but need per-scene optimization. DynStream produces renderable 4D Gaussians online, and Atlas renders new views without explicit 4D geometry; making either physically plausible remains open.

9. **Openness and reproducibility.** Several 2025–2026 landmark models are released without training code or weights (or under gated access), and VGGT-Ω had to publish a reproduction checkpoint to address concerns about its original benchmark checkpoint. Reproducible baselines are essential as the field moves to large-scale training.

---

## Further Reading

- [4D Gaussian Splatting project page (Wu et al., CVPR 2024)](https://guanjunwu.github.io/4dgs/)
- [SC-GS repository and paper (CVPR 2024)](https://github.com/CVMI-Lab/SC-GS)
- [Awesome Dynamic NeRF: curated list of dynamic scene papers](https://github.com/pdaicode/awesome-dynamic-NeRF)
- [Text-To-4D Dynamic Scene Generation (Make-A-Video3D)](https://make-a-video3d.github.io/)
- [HyperNeRF: project page and dataset](https://hypernerf.github.io/)
- [4DGaussians GitHub repository (Wu et al.)](https://github.com/hustvl/4DGaussians)
- [D4RT project page (CVPR 2026 Best Paper)](https://d4rt-paper.github.io/) and [arXiv:2512.08924](https://arxiv.org/abs/2512.08924)
- [D4RT: Teaching AI to see the world in four dimensions (Google DeepMind blog)](https://deepmind.google/blog/d4rt-teaching-ai-to-see-the-world-in-four-dimensions/)
- [VGGT (CVPR 2025 Best Paper)](https://github.com/facebookresearch/vggt) and [VGGT-Ω (arXiv:2605.15195)](https://github.com/facebookresearch/vggt-omega)
- [MonST3R](https://github.com/Junyi42/monst3r), [CUT3R](https://github.com/CUT3R/CUT3R), [MegaSaM](https://github.com/mega-sam/mega-sam) — feed-forward / hybrid dynamic reconstruction
- [Depth Anything 3 (arXiv:2511.10647)](https://github.com/ByteDance-Seed/Depth-Anything-3), [π³ (arXiv:2507.13347)](https://github.com/yyfz/Pi3), [MapAnything (arXiv:2509.13414)](https://github.com/facebookresearch/map-anything)
- [Stereo4D (arXiv:2412.09621)](https://stereo4d.github.io/) and [St4RTrack (arXiv:2504.13152)](https://st4rtrack.github.io/)
- [NVIDIA Lyra / Lyra 2.0](https://github.com/nv-tlabs/lyra) — generative 3D/4D worlds via video diffusion self-distillation
- [Delta3R (arXiv:2612.31363)](https://arxiv.org/abs/2612.31363), [HIST3R (arXiv:2611.12011)](https://arxiv.org/abs/2611.12011), [Stream4D (arXiv:2610.31320)](https://arxiv.org/abs/2610.31320), [DynStream (arXiv:2610.09720)](https://arxiv.org/abs/2610.09720) — streaming reconstruction
- [CROSSBOW (arXiv:2612.15486)](https://arxiv.org/abs/2612.15486) and [FastD4RT (arXiv:2611.28193)](https://arxiv.org/abs/2611.28193) — D4RT follow-ups
- [Atlas paper page](https://www.worldlabs.ai/blog/atlas-paper) and [Martel](https://www.worldlabs.ai/blog/martel) (World Labs); [Genie 4](https://deepmind.google/models/genie/) (Google DeepMind)
