# End-to-End Autonomous Driving: From UniAD to Neural World Models

> **Last Updated:** December 2026
> **Level:** Advanced
> **Related Sections:** [AV Stack Overview](./00_overview.md) · [Perception Stack](./01_perception_stack.md) · [Occupancy Prediction](./02_occupancy_prediction.md) · [World Models](../06_robotics_and_embodied_ai/02_world_models.md) · [VLA Models](../06_robotics_and_embodied_ai/01_vla_models.md) · [Simulation & Data](./04_simulation_and_data.md)

> **🆕 December 2026 update:**
> - **Alpamayo is now a family**: 1.5 (10B, RL post-trained, Mar 2026), **2 Super** (34B teacher, Aug 2026) and **2 Edge** (~2B, for in-vehicle use on DRIVE AGX Thor, Nov 2026). The open Alpamayo 1 weights are SFT-only.
> - Wayve's **GAIA-4** puts the driving policy in a closed loop with generated camera and radar data.
> - Benchmarks moved again: NAVSIM navtest is at 92–93 PDMS, and a **general-purpose agent** (Gemini 4 Neon in the Reins harness) reaches 94.5 Driving Score on Bench2Drive from cameras alone. A new audit finds flaws in Bench2Drive's comfort metric and navigation signals.
> - **Corrected the nuScenes planning numbers** against the original papers. UniAD's L2 at 3 s is 1.65 m (0.71 was its collision rate in %), DriveVLM-Dual scores 0.15 / 0.29 / 0.48 m, ST-P3 is 2.90 m at 3 s, and VAD-Base is 2.5× (not 4×) faster than UniAD.

> **October 2026 update:**
> - New section **"2025–2026: Driving Foundation Models and Reasoning VLAs"**: Waymo EMMA, NVIDIA Alpamayo-R1 / open Alpamayo 1 (10B), SimLingo, the latent-reasoning trend, and production VLA / world-action stacks (XPeng VLA 2.0, Li Auto, Huawei ADS 4 WEWA).
> - New section **"Diffusion and Multi-Modal Planners"**: Hydra-MDP and DiffusionDrive (88.1 PDMS on NAVSIM).
> - New section **"Beyond nuScenes: NAVSIM (v1/v2) and Bench2Drive"**, with the PDM Score, the v2 pseudo-simulation / EPDMS, and Bench2Drive closed-loop results; new benchmark rows.
> - GAIA section extended with **GAIA-2** (Mar 2025) and **GAIA-3** (Dec 2025). Tesla section updated with **FSD v14** and the unsupervised robotaxi (Austin, Jan 2026).
> - New Open Problems (reasoning faithfulness, reasoning latency, RL in world models) and Further Reading.

---

## Overview

End-to-end (E2E) autonomous driving refers to architectures that learn a direct mapping from raw sensor observations to vehicle control outputs—steering, throttle, and braking—without requiring hand-engineered intermediate representations such as 3D bounding boxes, HD map polygons, or explicit motion forecasting modules. The conceptual lineage traces to ALVINN [Pomerleau1989], which trained a shallow network on camera-to-steering mappings on Carnegie Mellon's campus, and DAVE-2 [Bojarski2016], which applied the same idea with deep CNNs at NVIDIA. Modern E2E driving differs from these precursors in scale (billions of parameters, millions of training hours), representational richness (multi-camera transformer encoders, BEV lifting, language conditioning), and task scope (full urban driving including complex interactions, not just lane-following on highways).

The architectural evolution of E2E driving over 2022–2025 can be characterized along two axes: **structural granularity** and **supervisory richness**. Early E2E systems (CILRS [Codevilla2019], Transfuser [Chitta2022]) used a single-stream backbone that collapsed perception and planning into one forward pass, with minimal intermediate supervision. This made them brittle outside training distribution and difficult to debug. The 2023 generation—epitomized by **UniAD** [Hu2023] (CVPR 2023 Best Paper Award), **VAD** [Jiang2023], and **SparseDrive**—retained task-specific query streams (detection queries, map queries, motion queries, planning queries) connected by cross-attention, enabling E2E gradient flow while preserving interpretable intermediate outputs. The 2024–2025 generation incorporates **language-conditioned reasoning** (DriveVLM [Tian2024], DriveLM [Sima2024]) and **generative world models** (GAIA-1 [Hu2023GAIA], DriveDreamer, MAGICDRIVE) that can simulate future sensor frames conditioned on ego-actions, enabling closed-loop self-play training without real-world data. The **2025–2026 generation** goes further in two directions. First, it builds on *pretrained multimodal foundation models*: MLLM-native planners such as EMMA [Hwang2024EMMA] and reasoning VLAs such as the Alpamayo family [Wang2025Alpamayo], trained with supervised fine-tuning on reasoning traces followed by RL post-training. Second, it replaces regression heads with *generative trajectory decoders* (diffusion / flow matching) that represent multi-modal futures. Evaluation has meanwhile shifted from nuScenes open-loop L2 to NAVSIM and Bench2Drive.

The shift from modular to E2E systems in production is most visibly represented by **Tesla FSD v12** (2024), which replaced approximately 300,000 lines of C++ rule-based code with a single large neural network trained by imitation learning on ~10 million labeled driving video clips [Tesla2024]. The engineering significance is that FSD v12 required no module-level specification, no hand-written corner-case handlers, and improved rapidly with additional data—demonstrating the data-scalability advantage of E2E architectures that the academic community had theorized but production teams had not previously validated at this scale.

---

## The Modular-to-E2E Transition: Structural Analysis

The modular stack factors the driving policy as a product of independently optimized components. Let $x_t$ be the sensor observation at time $t$, $s_t$ the latent scene state, and $a_t$ the control action. The modular decomposition is:

$$p(a_t \mid x_t) = \int p(a_t \mid s_t) \cdot p(s_t \mid x_t)\; ds_t$$

where $p(s_t \mid x_t)$ is the perception module and $p(a_t \mid s_t)$ is the planning module, each optimized with a separate loss $\mathcal{L}_\text{perc}$ and $\mathcal{L}_\text{plan}$.

The pathology of this decomposition is **information bottleneck**: $s_t$ must be expressive enough to fully determine $a_t$, but any information in $x_t$ not captured by the chosen representation $s_t$ is permanently discarded. Soft failures—ambiguous observations, unusual geometries, partially occluded agents—that fall outside the specification of $s_t$ produce errors that compound silently downstream.

E2E systems optimize $p(a_t \mid x_t)$ jointly:

$$\theta^* = \arg\min_\theta \mathbb{E}_{(x, a^*) \sim \mathcal{D}} \left[ \mathcal{L}(f_\theta(x), a^*) \right]$$

The gradient $\partial \mathcal{L} / \partial x$ flows through all layers simultaneously, allowing perceptual representations to specialize for planning-relevant features. The practical consequence is that E2E systems implicitly learn scene features the designer did not specify—e.g., road wetness affecting braking distance, or the behavioral pattern of a specific pedestrian type.

---

## UniAD: Planning-Oriented End-to-End Driving (CVPR 2023 Best Paper)

**UniAD** (*Unified Autonomous Driving*) [Hu2023UniAD, arXiv:2212.10156] from OpenDriveLab (SenseTime + Shanghai AI Lab) won the CVPR 2023 Best Paper Award. It represents the clearest architectural statement of the **structured E2E** paradigm: a sequence of transformer decoder modules, each solving a standard driving sub-task, connected by shared query interfaces.

### Architecture

```
Camera images (surround-view)
        ↓
BEV Encoder (BEVFormer backbone)
        ↓
TrackFormer  →  MapFormer  →  MotionFormer  →  OccFormer  →  PlanFormer
(detection+   (online HD    (multi-agent      (occupancy     (ego trajectory
 tracking)     mapping)      forecasting)      flow)          planning)
```

Each module outputs a set of typed query embeddings that flow forward. Crucially, all five modules share a common BEV feature representation and are **jointly trained end-to-end** with task-specific losses at each intermediate output:

$$\mathcal{L}_\text{total} = \lambda_1 \mathcal{L}_\text{track} + \lambda_2 \mathcal{L}_\text{map} + \lambda_3 \mathcal{L}_\text{motion} + \lambda_4 \mathcal{L}_\text{occ} + \lambda_5 \mathcal{L}_\text{plan}$$

### Performance on nuScenes

Compared to prior camera-based end-to-end methods, the paper reports:
- **+6.5 points AMOTA** in multi-object tracking vs. MUTR3D
- **+7.4 points lane IoU** in online mapping vs. BEVFormer
- **−38.3% minADE** in motion forecasting vs. PnPNet-vision
- **−51.2% average planning L2 and −56.3% average collision rate** vs. ST-P3
- **Planning L2 at 1/2/3 s**: 0.48 / 0.96 / 1.65 m, with an average collision rate of 0.31% (0.71% at 3 s)

UniAD demonstrates that **joint optimization improves every sub-task simultaneously**, not just planning—validating the theoretical argument that shared representations benefit all modules.

---

## VAD: Vectorized Autonomous Driving (ICCV 2023)

**VAD** (*Vectorized Autonomous Driving*) [Jiang2023VAD, arXiv:2303.12077] proposes a fully vectorized scene representation for E2E driving, replacing rasterized BEV feature maps with sparse instance-level vector representations:

- **Agent instances**: Represented as polyline tokens (sampled trajectory points).
- **Map elements**: Represented as polyline tokens (lane centerlines, road boundaries, crosswalks).
- **Ego query**: A single learnable token interacting with all agent and map vectors via attention.

The vectorized approach eliminates the high computational cost of dense BEV grids while preserving geometric relationships via relative position encodings. VAD achieves:
- **L2 error** at 1s/2s/3s: 0.41 / 0.70 / 1.05 m
- **Average collision rate**: 0.22%
- **2.5× faster inference** than UniAD with better planning scores (VAD-Base); the lightweight VAD-Tiny is 9.3× faster

VAD's key insight is that planning does not require pixel-level BEV features; the structural topology of agent interactions is the relevant information, and vectors encode topology more efficiently than grids.

---

## DriveVLM: Vision-Language Models for Autonomous Driving

**DriveVLM** [Tian2024DriveVLM, arXiv:2402.12289] from Tsinghua MARS Lab and Li Auto integrates large vision-language models (VLMs) into the driving pipeline to handle **complex and rare scenarios** that standard E2E networks fail to reason about explicitly. The key architectural insight is a **dual-system design**:

- **DriveVLM-Dual**: A slow VLM reasoning system handles scene understanding and meta-action generation (e.g., "there is a child chasing a ball near the crosswalk; apply anticipatory braking"); a fast spatial E2E module handles standard trajectory planning.
- **SUP task**: DriveVLM formally defines *Scene Understanding and Planning* (SUP) as a new benchmark task, with evaluation metrics for both descriptive correctness and planning trajectory quality.

On nuScenes validation, DriveVLM-Dual achieves:
- **L2 at 1s/2s/3s**: 0.15 / 0.29 / 0.48 m (the VLM alone: 0.18 / 0.34 / 0.68 m)
- **Avg collision rate**: 0.10% (the VLM alone: 0.27%)

The VLM component provides **chain-of-thought reasoning** about unusual scenarios, improving few-shot generalization to novel scenes not in the training distribution—addressing the long-tail problem that pure imitation learning cannot solve.

---

## GAIA-1: Generative World Model for Autonomous Driving (Wayve)

**GAIA-1** (*Generative AI for Autonomy*) [Hu2023GAIA, arXiv:2309.17080] from Wayve represents a fundamental architectural shift: rather than training an E2E policy directly, GAIA-1 trains a **generative world model** that can predict future video frames conditioned on ego-vehicle actions and text/image conditioning.

### Architecture

GAIA-1 casts world modeling as unsupervised sequence prediction by tokenizing all inputs:
- **Video tokens**: VQ-VAE tokenization of each camera frame → discrete tokens.
- **Action tokens**: Ego vehicle state (speed, steering, acceleration) → discretized tokens.
- **Text tokens**: Scene description (weather, location type, hazards) → BPE tokens.

A large autoregressive transformer (GPT-style) predicts the next token jointly over video, actions, and text:

$$p(v_{t+1}, a_{t+1} \mid v_{1:t}, a_{1:t}, \text{text})$$

**Key properties**:
- **Emergent scene dynamics**: Despite no explicit physics supervision, GAIA-1 learns coherent vehicle motion, occlusion handling, and scene consistency across frames.
- **Controllable generation**: By conditioning on different action sequences, users can synthesize rare scenarios (near-misses, adversarial pedestrians, edge-case lighting).
- **Training data**: ~4,700 hours of proprietary driving footage collected in London (2019–2023) at 25 Hz; ~420 million unique frames.
- **Scale**: Base model; later scaled to **9 billion parameters** [Wayve2024Scaling].

GAIA-1 is not itself a driving policy; it is a **simulator** that can be used to augment training data, evaluate policies in closed-loop without real-world deployment, and potentially as a reward model for RL-based policy training. This positions it as a neural alternative to physics-based simulators like CARLA.

### GAIA-2, GAIA-3 and GAIA-4 (2025–2026)

**GAIA-2** [Russell2025GAIA2] (arXiv 2503.20523, March 2025) replaces GAIA-1's discrete-token autoregressive world model with a **latent diffusion** world model. It generates up to five spatially and temporally consistent camera streams (448×960). Generation is conditioned on structured inputs: ego dynamics, the position, orientation and size of other agents, road semantics, geography (UK/US/Germany), weather and time of day. It can also condition on external latents such as CLIP embeddings or a proprietary driving embedding. **GAIA-3** (December 2025) was presented by Wayve as a ~15B-parameter model trained on roughly 10× more data than GAIA-2, with a 2× larger video tokenizer. It is explicitly positioned as **evaluation infrastructure**: Wayve reports that policy rankings computed inside GAIA-3 correlate closely with rankings from physical road testing (a company claim, not independently verified). **GAIA-4** (August 2026) closes the loop: the driving model's own actions now change the sensor data it sees next. Three design choices stand out. *World-on-rails* mode replays every other road user exactly as logged, so the simulator cannot invent a forgiving future; a *reactive-agents* mode relaxes this for merges and negotiation. The model generates **radar with Doppler** together with camera video. And Wayve scores the simulator on behaviour (do outcomes and planned trajectories match the road?), not only on visual quality. Wayve gives no quantitative correlation with road results and no independent evaluation. The line from GAIA-1 to GAIA-4 mirrors the field's move from "world model as data generator" to "world model as validator".

---

## 2025–2026: Driving Foundation Models and Reasoning VLAs

### EMMA (Waymo)

**EMMA** [Hwang2024EMMA] (arXiv 2410.23262) builds an E2E driving model on a Gemini-based multimodal LLM. Camera images go in; all other inputs (navigation command, ego history) and outputs (planner trajectory waypoints, 3D boxes, road-graph polylines) are serialised as **plain text**. Task selection is done by prompting. EMMA reported state-of-the-art motion planning on nuScenes and competitive results on the Waymo Open Motion Dataset and camera-only 3D detection on WOD. Joint training on planning, detection and road-graph tasks improved all three, echoing UniAD's multi-task finding inside an MLLM. Its stated limitations (few frames, no LiDAR/radar, high inference cost) define the agenda for production-grade VLAs.

### The Alpamayo Family (NVIDIA)

**Alpamayo-R1** [Wang2025Alpamayo] (arXiv 2511.00088) targets the long tail with explicit causal reasoning:

- **Chain of Causation (CoC) dataset**: decision-grounded, causally linked reasoning traces produced by a hybrid auto-labeling + human-in-the-loop pipeline.
- **Architecture**: a **Cosmos-Reason** VLM backbone (NVIDIA's physical-AI reasoning VLM) produces reasoning, and a **diffusion-based trajectory decoder** generates dynamically feasible plans in real time.
- **Training**: SFT for reasoning, then **RL post-training** that rewards reasoning quality and reasoning-action consistency.
- **Reported results**: up to 12% better planning accuracy on hard cases vs. a trajectory-only baseline; 35% fewer close encounters in closed-loop simulation; RL improves reasoning quality by 45% and reasoning-action consistency by 37%; on-vehicle road tests at 99 ms latency.

At CES (5 January 2026) NVIDIA renamed the model **Alpamayo 1** and presented it as an open 10B-parameter VLA, together with the **AlpaSim** closed-loop simulator and >1,700 h of open driving data. The released weights are the supervised (SFT) model. The RL post-training, route conditioning and VQA described in the paper are not in that checkpoint. Later releases filled those gaps:

| Model | Date | Size / backbone | What changed | NVIDIA-reported results |
|-------|------|-----------------|--------------|-------------------------|
| Alpamayo 1 | Dec 2025 / Jan 2026 | 10B, Cosmos-Reason | First open reasoning VLA for driving; SFT weights | See paper results above |
| Alpamayo 1.5 | Mar 2026 | 10B, Cosmos-Reason2 | RL post-trained; navigation input; variable camera count; VQA | AlpaSim score 1.37; minADE₆ 0.916 m at 6.4 s |
| Alpamayo 2 Super | Aug 2026 | 34B, Cosmos 3 | Teacher and auto-labeler; surround view; meta-actions; 2D grounding | AlpaSim score 1.50; minADE₆ 0.911 m at 6.4 s |
| Alpamayo 2 Edge | Nov 2026 | ~2B, Cosmos 3 Edge | In-vehicle model for DRIVE AGX Thor; direct fine-tuning without distillation | 15.15 km per at-fault incident in AlpaSim |

The two Alpamayo 2 models were trained on roughly 115,000 h of driving video and 3.7M Chain-of-Causation traces. Edge is evaluated on a different scenario set and metric from the others, so its number is not comparable with the AlpaSim scores. The pattern is clear: a large cloud model reasons and labels, and a small one drives.

### Language-Grounded Closed-Loop Driving: SimLingo

**SimLingo** [Renz2025SimLingo] (CVPR 2025) is a camera-only VLA for CARLA. It jointly performs driving, VQA and instruction following, and introduces "Action Dreaming" to enforce *alignment between language instructions and actions*. Its predecessor CarLLaVA won the 2024 CARLA Autonomous Driving Challenge, the first time a VLM-based driver topped the official closed-loop leaderboard.

### Latent Reasoning and Production VLAs

Explicit text reasoning is expensive at 10–30 Hz. A 2026 trend is **latent or one-step reasoning**: the model reasons in a compact latent space and decodes language only on demand for explanation. Examples include Xiaomi's OneVL (arXiv 2604.18486) and TacitVLA (arXiv 2610.17540), alongside work on accelerating Alpamayo 1's trajectory generation (arXiv 2605.08975). The opposite view also has support: **Coarse-to-Refine** (arXiv 2612.04922, NeurIPS 2026) first predicts a coarse trajectory, reasons explicitly about *that trajectory*, then refines it, all in one autoregressive pass. It reports 92.1 PDMS on NAVSIM v1, the best VLA result its authors list. NIO's WorldModel 3.0 (November 2026) sits closer to the Huawei camp, with RL loops in both observation and latent space. In production, XPeng's **VLA 2.0** integrates perception, reasoning and action in a single model and removes the intermediate language layer to cut latency. It runs vision-only on in-house Turing chips (robotaxi road tests from March 2026; global deliveries planned for 2027). **Li Auto** ships a VLA driver model (MindVLA lineage). **Huawei** ADS 4 instead adopts a **World Engine + World Action (WEWA)** design that maps sensors directly to actions, with no language bottleneck. A cloud diffusion "world engine" generates hard scenarios for training; Huawei claims about 50% lower end-to-end latency, 20% higher traffic efficiency and 30% fewer hard-braking events (company figures).

### Agentic Driving with General-Purpose Models (Late 2026)

**Reins** [Kirby2026] (valeo.ai, arXiv 2612.22840) asks whether a frontier agent can drive without any driving-specific training. The agent sees the cameras, calls perception tools, writes its own code and commits to a trajectory. On Bench2Drive, Gemini 4 Neon reaches **94.5 Driving Score / 83.2% success**, above every camera-only policy the paper lists; GPT-6.2 Sol reaches 87.1 and Claude Opus 5.5 82.9. It also leads the long-tail Fail2Drive benchmark. The catch is time: the simulator waits while the agent reasons, so this is evidence about driving *knowledge* in general models, not a deployable stack. The same pattern appeared in robot manipulation benchmarks in the same months (see [3D & Robotics Datasets](../11_datasets_and_benchmarks/02_3d_and_robotics_datasets.md)).

---

## Diffusion and Multi-Modal Planners

Imitation with an L2/L1 regression head averages over modes (e.g., "pass left" and "pass right" average into a collision). Two families address this:

- **Scoring a trajectory vocabulary.** **Hydra-MDP** [Li2024HydraMDP] (NVIDIA) scores a large fixed vocabulary of candidate trajectories with multiple heads. Each head is distilled from a rule-based teacher (the PDM sub-scores: collision, drivable area, TTC, progress, comfort) as well as from human demonstrations. It won the CVPR 2024 NAVSIM challenge.
- **Truncated diffusion.** **DiffusionDrive** [Liao2025DiffusionDrive] (CVPR 2025) denoises from an *anchored* Gaussian mixture centred on clustered trajectory anchors rather than pure noise. Only **2 denoising steps** are needed. It reaches **88.1 PDMS** on NAVSIM navtest at ~45 FPS (RTX 4090), above the TransFuser baseline (84.0).
- **Better supervision instead of a new decoder.** By late 2026 the gains come from what the planner is taught. **SpecDrive** [Cho2026] (arXiv 2612.40291) distils frozen detection and mapping specialists into a camera-only planner, transferring only the features that affect planning decisions. With the same ResNet-34 backbone as DiffusionDrive it reports **93.2 PDMS** on NAVSIM v1.

The same generative decoder now appears inside VLAs (Alpamayo-R1's diffusion decoder; flow-matching action heads borrowed from robotics, see [VLA Models](../06_robotics_and_embodied_ai/01_vla_models.md)).

```
DiffusionDrive (truncated diffusion):
  anchors {a_k} ──► add small noise ──► x_T  (T ≪ 1000)
  x_T ──► denoiser(BEV/scene feats, ego status) ──► x_{T-1} ──► … ──► x_0
  x_0 + per-anchor confidence ──► select trajectory
```

---

## Tesla FSD v12: Production End-to-End Neural Driving

Tesla FSD v12 (released early 2024) and its successors remain the highest-profile production E2E AV system as of December 2026. Key technical details:

- **Input**: Eight cameras (360° surround, 120–250 m range), no LiDAR at inference.
- **Output**: Direct vehicle control (steering angle, throttle, braking torque) at ~10–20 Hz.
- **Architecture**: A large transformer network; internal architectural details not published. The system involves 48 distinct neural network components [FredPope2024], though whether these are truly independent or constitute heads within a shared architecture is not publicly clarified.
- **Training**: Imitation learning from ~10 million human driving clips; human interventions serve as negative samples; fleet data provides pseudo-labels via offline labeling. Trained mainly on NVIDIA GPU clusters; Dojo carried only part of the load and was wound down in 2025.
- **Capability uplift**: FSD v12 demonstrated qualitative improvements in "natural driving behavior"—smoother lane changes, better yielding, reduced abrupt braking—compared to the rule-based FSD v11. These are difficult to quantify from public data; Tesla does not publish per-maneuver evaluation metrics.

**Update: FSD v13–v14 and the robotaxi (2025–2026).** FSD v14 began rolling out in October 2025, adding features such as emergency-vehicle yielding and rerouting around blocked roads. Musk had originally promised a ~10× larger network for v14. Later reporting indicates the shipped v14.x line still runs a refined "small" model (reportedly ~1B parameters), with the large model deferred to v15; these figures come from Musk statements relayed by enthusiast press, not technical documentation. Tesla's robotaxi service launched in Austin on 22 June 2025 with in-car safety monitors. **Unsupervised public rides** (no one in the car, remote monitoring) began on 22 January 2026 using a dedicated "unsupervised" FSD v14 branch, and by November 2026 the service covered five Texas cities plus Miami, Orlando and Tampa. In September 2026 the same approach moved into the **Cybercab**, which has no steering wheel or pedals for a fallback driver. These are the first driverless deployments of a camera-only E2E policy. The fleet is growing (1,841 vehicles authorised in Texas on 1 December), but reported driverless mileage remains a small fraction of Waymo's. NHTSA is reviewing both the Cybercab's certification and alleged speeding in school zones.

**Critical limitation**: Tesla does not publish formal safety statistics (miles per disengagement, accident rates per distance, comparison to human baseline) that would allow academic or regulatory evaluation. Safety claims are based on quarterly accident reports filed with NHTSA and voluntary corporate reporting.

---

## nuScenes Planning Metrics

The nuScenes planning benchmark evaluates E2E driving planners on a held-out set of 150 real driving scenarios using two primary metrics computed over multi-horizon predictions:

1. **L2 displacement error**: Average Euclidean distance between predicted ego-trajectory and expert trajectory at $t \in \{1, 2, 3\}$ seconds.

$$\text{L2}(t) = \frac{1}{N}\sum_{i=1}^N \|\hat{p}_i^t - p_i^{t*}\|_2$$

2. **Collision rate**: Proportion of predicted trajectories that intersect with any annotated agent bounding box at any predicted timestep.

| Model | L2 @1s | L2 @2s | L2 @3s | Collision Rate (avg) |
|-------|--------|--------|--------|----------------------|
| FF (LiDAR) [Hu2021] | 0.55 | 1.20 | 2.54 | 0.43% |
| ST-P3 [Hu2022] | 1.33 | 2.11 | 2.90 | 0.71% |
| UniAD [Hu2023] | 0.48 | 0.96 | 1.65 | 0.31% |
| VAD-Base [Jiang2023] | 0.41 | 0.70 | 1.05 | 0.22% |
| DriveVLM-Dual [Tian2024] | 0.15 | 0.29 | 0.48 | 0.10% |

*Numbers are as published in the UniAD, VAD and DriveVLM papers. Later papers often list lower values for the same models, because some report the error at exactly 3 s and others average over all steps up to 3 s. DriveVLM's paper compares itself with the ego-status version of VAD-Base (0.17 / 0.34 / 0.60 m), not the version above. Check the protocol before comparing.*

*Note: nuScenes open-loop planning metrics are criticized for not reflecting closed-loop driving quality; low L2 can be achieved by following the expert trajectory without safety reasoning. AD-MLP [Zhai2023] and Li et al. [Li2024EgoStatus] (CVPR 2024) showed that a model using only **ego status** (velocity, acceleration, history), with no camera input, matches or beats UniAD/VAD on these metrics. Treat these numbers as relative comparisons, not absolute safety indicators.*

---

## Beyond nuScenes: NAVSIM (v1/v2) and Bench2Drive

### NAVSIM

**NAVSIM** [Dauner2024NAVSIM] (NeurIPS 2024 Datasets & Benchmarks) sits between open-loop and full closed-loop evaluation. Built on OpenScene (a redistribution of nuPlan), it runs a **non-reactive simulation** of the planned 4 s trajectory using an LQR controller and a kinematic bicycle model. It scores the result with the **PDM Score (PDMS)**, which aggregates rule-based sub-metrics:

$$\text{PDMS} = \underbrace{\text{NC} \times \text{DAC}}_{\text{multiplicative penalties}} \times \frac{5\,\text{TTC} + 2\,\text{C} + 5\,\text{EP}}{12}$$

Here NC is no at-fault collision, DAC drivable-area compliance, TTC time-to-collision, C comfort and EP ego progress. The `navtest` split filters out trivial scenes (e.g., constant-velocity-solvable), which removes much of the ego-status shortcut. **NAVSIM v2** ("pseudo-simulation", CoRL 2025) adds synthetic follow-up observations, rendered with 3D Gaussian splatting from perturbed start states, so a planner is scored on how it *recovers* from its own deviations. It also introduces the **Extended PDM Score (EPDMS)**, which adds terms for lane keeping, driving-direction compliance, traffic-light compliance and extended comfort. Since 2024 NAVSIM has served as the benchmark for the end-to-end driving track of the CVPR Autonomous Grand Challenge. By December 2026 `navtest` is close to its ceiling (SpecDrive: 93.2 PDMS on v1 and 92.3 EPDMS on v2), while the harder `navhard` split still separates methods (45.7 EPDMS for the same model). One caution: the v2 evaluator had a bug that has since been fixed, so EPDMS values from the original and corrected code differ by several points and must not be mixed.

### Bench2Drive

**Bench2Drive** [Jia2024Bench2Drive] (NeurIPS 2024 Datasets & Benchmarks) is a closed-loop benchmark in CARLA v2. It has an official training set of ~2M annotated frames, and evaluation covers **220 short routes** across **44 interactive scenarios** (cut-ins, overtaking, detours, emergency braking, give-way). Metrics are Driving Score, Success Rate, Efficiency, Comfortness and per-ability "Multi-Ability" scores. Its baseline results exposed how weak 2023 nuScenes-trained E2E stacks are in closed loop: UniAD-Base reached a Driving Score of 45.81 and VAD 42.35, below expert-distillation methods such as ThinkTwice and DriveAdapter. Since then VLM-based and diffusion-based planners (SimLingo, and many 2025 methods) have pushed Bench2Drive scores substantially higher. SimLingo reaches 85.1, camera-only VLAs of 2026 reach 90–93, and the agentic Reins system reaches 94.5. The benchmark is now the default closed-loop check for academic E2E papers, and it is starting to show its limits. An October 2026 audit, *"Comfortably Stuck"* (arXiv 2610.21741), finds that its comfort metric mostly rewards standing still (correlation 0.97 with stationary time). It also finds that the default controller can replace a model's own steering with an angle toward the route target.

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|-------|---------|------|-------|-----------------|
| UniAD | Hu et al. | 2023 | CVPR (Best Paper) | Planning-oriented E2E; joint optimization of full AV task stack |
| VAD | Jiang et al. | 2023 | ICCV | Vectorized scene representation; 2.5× faster than UniAD (VAD-Base) |
| DriveVLM | Tian et al. | 2024 | CoRL | VLM + E2E dual system; superior few-shot generalization |
| GAIA-1 | Hu et al. | 2023 | arXiv | Generative world model; 9B parameters; 4,700h training data |
| Transfuser | Chitta et al. | 2022 | TPAMI | Sensor fusion transformer; strong CARLA benchmark baseline |
| CILRS | Codevilla et al. | 2019 | ICCV | Conditional imitation learning; established E2E benchmark |
| ST-P3 | Hu et al. | 2022 | ECCV | First camera-only E2E planning on nuScenes; BEV + safety cost |
| DriveLM | Sima et al. | 2024 | ECCV | Graph VQA for driving; language-grounded E2E planning |
| EMMA | Hwang et al. (Waymo) | 2024 | arXiv 2410.23262 | Gemini-based MLLM driving; trajectories, boxes and road graph as text |
| Hydra-MDP | Li et al. (NVIDIA) | 2024 | arXiv / CVPR 2024 challenge | Multi-target distillation from rule-based scorers; NAVSIM challenge winner |
| NAVSIM | Dauner et al. | 2024 | NeurIPS (D&B) | Non-reactive simulation benchmark; PDM Score |
| Bench2Drive | Jia et al. | 2024 | NeurIPS (D&B) | Multi-ability closed-loop E2E benchmark in CARLA v2 |
| GAIA-2 | Russell et al. (Wayve) | 2025 | arXiv 2503.20523 | Multi-camera controllable latent-diffusion world model |
| DiffusionDrive | Liao et al. | 2025 | CVPR | Truncated diffusion planner; 88.1 PDMS on NAVSIM at real-time speed |
| SimLingo | Renz et al. | 2025 | CVPR | Camera-only VLA with language-action alignment; CARLA challenge lineage |
| Alpamayo-R1 | Wang et al. (NVIDIA) | 2025 | arXiv 2511.00088 | Reasoning VLA (Chain of Causation + RL); released openly as Alpamayo 1 (10B, SFT weights) |
| Coarse-to-Refine | Chen et al. | 2026 | NeurIPS (arXiv 2612.04922) | Reasons over its own coarse trajectory, then refines it in one autoregressive pass; 92.1 PDMS |
| SpecDrive | Cho et al. | 2026 | arXiv 2612.40291 | Selective distillation from perception specialists; 93.2 PDMS with ResNet-34 |
| Reins | Kirby et al. (valeo.ai) | 2026 | arXiv 2612.22840 | General-purpose agents drive closed-loop benchmarks from cameras and tools |
| Comfortably Stuck | Aghajanzadeh et al. | 2026 | arXiv 2610.21741 | Audit of Bench2Drive's comfort metric and navigation signals |

---

## Benchmark Performance

| Model | Dataset | Metric | Score | Notes |
|-------|---------|--------|-------|-------|
| UniAD | nuScenes val | Planning L2 @3s | 1.65 m | CVPR 2023 Best Paper |
| VAD | nuScenes val | Planning L2 @3s | 1.05 m | Vectorized; faster inference |
| DriveVLM-Dual | nuScenes val | Planning L2 @3s | 0.48 m | VLM reasoning cooperating with VAD |
| Transfuser | CARLA Town05 Short | Driving Score | 54.5 | Camera + LiDAR fusion; as listed in the VAD paper |
| UniAD | nuScenes val | Avg collision rate | 0.31% | VAD-Base reaches 0.22%; ego-status caveat applies |
| TransFuser | NAVSIM navtest | PDMS | 84.0 | NAVSIM reference baseline |
| DiffusionDrive | NAVSIM navtest | PDMS | 88.1 | 2-step truncated diffusion; ~45 FPS |
| SpecDrive | NAVSIM navtest | PDMS | 93.2 | ResNet-34, camera-only; Dec 2026 |
| SpecDrive | NAVSIM v2 navhard | EPDMS | 45.7 | Corrected evaluator |
| UniAD-Base | Bench2Drive | Driving Score | 45.81 | Closed-loop; Bench2Drive paper baseline |
| VAD | Bench2Drive | Driving Score | 42.35 | Closed-loop; Bench2Drive paper baseline |
| SimLingo | Bench2Drive | Driving Score | 85.07 | Camera-only VLA; 67.3% success rate |
| Reins + Gemini 4 Neon | Bench2Drive | Driving Score | 94.52 | General-purpose agent, not real-time; 83.2% success rate |

---

## Pros & Cons

| Aspect | End-to-End Neural | Modular Stack |
|--------|-----------------|---------------|
| Joint optimization | Full gradient through all tasks | Independent per-module optimization |
| Data scalability | Scales with raw driving footage | Requires per-module annotations |
| Interpretability | Opaque intermediate representations | Explicit outputs at each stage |
| Failure mode diagnosis | Difficult — which stage failed? | Module-level logging and replay |
| Regulatory validation | Immature safety case methodology | Established independent verification |
| Generalization to novel scenes | Better with VLM integration | Limited by hand-written rules |

---

## Open Problems & Research Gaps

- **Open-loop vs. closed-loop gap**: nuScenes L2/collision metrics use open-loop evaluation; a model that mimics the expert trajectory but cannot avoid a newly inserted obstacle will score well but fail in deployment. Closed-loop evaluation (nuPlan, CARLA, Waymax) is necessary but expensive.
- **Long-tail generalization**: E2E systems trained on imitation learning are bounded by the training distribution; adversarial or novel scenarios (black-swan events) require either massive dataset coverage or principled out-of-distribution detection.
- **Causal confounding in imitation learning**: The agent learns spurious correlations from demonstration data (e.g., always slowing near schools because the expert does, not because the agent understands why). Causal interventional training is an open research direction.
- **VLM latency for real-time control**: Large VLMs (7B+ parameters) cannot run at real-time inference rates on automotive hardware; the DriveVLM dual-system approach is a workaround, not a solution. Hardware-efficient VLM architectures for AV are needed.
- **Safety certification of neural policies**: No accepted methodology exists for formally bounding the probability of catastrophic failure of a large neural network policy. This is the central obstacle to L4 deployment without human oversight.
- **Multi-agent interaction modeling**: Current E2E systems model other agents as obstacles to avoid rather than rational agents with goals; explicit theory-of-mind and multi-agent game-theoretic planning is nascent.
- **Reward signal for RL-based E2E**: Imitation learning converges to average behavior; RL can optimize for safety-critical scenarios but requires a reliable reward signal. World models like GAIA-1 as RL environments are a promising but immature direction. By 2026, RL post-training of VLAs (Alpamayo-R1) and world-model-based evaluation (GAIA-4, AlpaSim, and NVIDIA's AlpaGym closed-loop RL framework) have made this mainstream, but reward hacking against imperfect simulators is a live concern.
- **Faithfulness of reasoning**: Reasoning VLAs output human-readable causal explanations, but 2026 studies probe whether these explanations actually determine the trajectory. Examples are *"Is VLA Reasoning Faithful? Probing Safety of Chain-of-Causation"* (arXiv 2605.17268), and *"Lost in Fog"* (arXiv 2605.21446), which finds that sensor perturbations expose reasoning fragility. Unfaithful explanations are worse than none for safety cases.
- **Reasoning latency vs. benefit**: Explicit chain-of-thought adds hundreds of tokens per decision. Whether latent or one-step reasoning (OneVL, TacitVLA) keeps the long-tail gains without the latency is unresolved.
- **Benchmark saturation and validity**: NAVSIM navtest and Bench2Drive scores rose rapidly in 2025–2026 and now sit above 90. Pseudo-simulation (NAVSIM v2) and generative-world-model evaluation aim to close the remaining gap to reactive closed-loop testing, but none is yet validated against real-world safety outcomes.

---

## Further Reading

- [arXiv:2212.10156 UniAD](https://arxiv.org/abs/2212.10156) — CVPR 2023 Best Paper
- [arXiv:2309.17080 GAIA-1](https://arxiv.org/abs/2309.17080) — Wayve world model
- [arXiv:2402.12289 DriveVLM](https://arxiv.org/abs/2402.12289) — VLM integration
- [OpenDriveLab/UniAD GitHub](https://github.com/OpenDriveLab/UniAD) — official code
- [arXiv:2401.08658 E2E Planning Survey 2022-2023](https://arxiv.org/abs/2401.08658) — comprehensive survey
- [Wayve scaling GAIA-1 blog post](https://wayve.ai/thinking/scaling-gaia-1/) — 9B parameter results
- [arXiv:2410.23262 EMMA](https://arxiv.org/abs/2410.23262) — Waymo MLLM-based E2E driving
- [Alpamayo 2 Super model card](https://huggingface.co/nvidia/Alpamayo2-Super) — 34B teacher model
- [Alpamayo 2 Edge model card](https://huggingface.co/nvidia/Alpamayo2-Edge) — ~2B in-vehicle model
- [GAIA-4 (Wayve, Aug 2026)](https://wayve.ai/thinking/gaia-4/) — closed-loop multimodal world model
- [arXiv:2612.22840 Reins](https://arxiv.org/abs/2612.22840) — agentic autonomous driving
- [arXiv:2610.21741 Comfortably Stuck](https://arxiv.org/abs/2610.21741) — pitfalls in Bench2Drive's protocol
- [arXiv:2511.00088 Alpamayo-R1](https://arxiv.org/abs/2511.00088) — reasoning VLA with Chain of Causation
- [arXiv:2503.20523 GAIA-2](https://arxiv.org/abs/2503.20523) — multi-camera controllable world model
- [NAVSIM GitHub](https://github.com/autonomousvision/navsim) — benchmark code, v1/v2 and leaderboards
- [Bench2Drive GitHub](https://github.com/Thinklab-SJTU/Bench2Drive) — closed-loop multi-ability benchmark
- [DiffusionDrive GitHub](https://github.com/hustvl/DiffusionDrive) — truncated diffusion planner
