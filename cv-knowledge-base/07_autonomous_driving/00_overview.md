# Autonomous Driving: Stack Overview, Levels of Autonomy, and Key Players

> **Last Updated:** December 2026
> **Level:** Advanced
> **Related Sections:** [Perception Stack](./01_perception_stack.md) · [End-to-End Driving](./03_end_to_end_driving.md) · [Simulation & Data](./04_simulation_and_data.md) · [Robotics World Models](../06_robotics_and_embodied_ai/02_world_models.md) · [VLA Models](../06_robotics_and_embodied_ai/01_vla_models.md)

> **🆕 December 2026 update:**
> - **Waymo ended 2026 at 925,000+ rides per week in 15 US cities** (7,000+ vehicles), just short of its 1M target. It has offered no driverless freeway rides since 11 November, when the California DMV restricted them after construction-zone incidents.
> - **Tesla** put the wheel-less Cybercab into paid service in Austin (3 September) and Dallas (19 November). Texas listed 1,841 authorised Tesla robotaxis on 1 December, against 1,458 for Waymo. NHTSA is auditing how the Cybercab was certified.
> - Added **Alpamayo 1.5 and the Alpamayo 2 family** (34B Super, 2B Edge for in-vehicle use), Wayve's **GAIA-4** and Mercedes-Benz production deal, NIO WorldModel 3.0, and Q3 figures for Pony.ai, WeRide and Apollo Go.
> - Corrected benchmark rows against the original papers: UniAD planning L2 at 3 s is **1.65 m**, not 0.71 m (0.71% is its collision rate); BEVFusion scores 72.9 NDS; CenterPoint scores 71.8 / 66.4 mAPH.

> **October 2026 update:**
> - **Key Players table rewritten for October 2026**: Waymo at ~500k paid rides/week across 10+ US metros, with a stated 1M/week target for end-2026; Tesla unsupervised robotaxi rides (Austin from Jan 2026, then Florida cities), and Cybercab production started; Zoox paid service in Las Vegas under the first NHTSA exemption for a purpose-built robotaxi; Cruise wound down; Wayve–Uber supervised rides in London.
> - New section **"Industry Landscape, October 2026"** covering US, Chinese (Baidu Apollo Go, Pony.ai, WeRide, XPeng, Li Auto, Huawei, Momenta) and European players.
> - New section on the **"driving foundation model / VLA" turn**: Waymo EMMA, NVIDIA Alpamayo-R1 / Alpamayo 1, XPeng VLA 2.0, Li Auto's VLA, and Huawei's "world-action" (WEWA) counter-position.
> - SAE section updated: Mercedes DRIVE PILOT at 95 km/h in Germany, BMW Personal Pilot L3, first conditional L3 approvals in China.
> - New Key Papers, Open Problems (VLA reasoning faithfulness, remote assistance at scale) and Further Reading.

---

## Overview

Autonomous driving (AD) is the grand integration challenge of modern computer vision, combining real-time perception, structured prediction, motion planning, and low-level vehicle control under extreme safety requirements. The canonical decomposition of the stack—perception → prediction → planning → control—emerged from the DARPA Grand Challenge and Urban Challenge era [Thrun2006] and remained the dominant engineering philosophy in deployed systems at Waymo, Mobileye, and Cruise (until GM wound down Cruise's robotaxi program in December 2024). Each module solves a well-scoped sub-problem: perception answers *what is around me*, prediction answers *where will it go*, planning answers *what should I do*, and control answers *how do I actuate it*. The principal attraction of modular stacks is interpretability and safety certifiability; each component can be independently tested, logged, and formally verified to a bounded error specification.

The last five years have witnessed sustained pressure against the modular paradigm from *end-to-end* (E2E) approaches that collapse the entire chain into a single differentiable network trained from raw sensors to control outputs [Chen2023UniAD, Hu2023GAIA1]. The theoretical advantage is joint optimization—gradient information from planning failures back-propagates directly to perceptual representations, eliminating the information-theoretic bottleneck of hand-designed intermediate representations such as 3D bounding boxes or HD map polygons. Tesla's Full Self-Driving v12 (released 2024) is the highest-profile production example: FSD v12 replaced approximately 300,000 lines of C++ rule-based code with neural networks trained end to end, processing eight camera streams and outputting steering, throttle, and brake torques directly [Elon2024FSD]. The empirical performance uplift was immediate and visible, yet formal safety guarantees remain an open research challenge. Through 2025–2026 the E2E line moved further toward **driving foundation models**: multimodal-LLM-based planners such as Waymo's EMMA [Hwang2024EMMA], reasoning vision-language-action (VLA) models such as NVIDIA's Alpamayo family [Wang2025Alpamayo], and production "VLA" or "world-action" systems from Chinese OEMs (XPeng, Li Auto, Huawei). Tesla's FSD v14 (Oct 2025) now powers unsupervised robotaxi rides in a handful of US cities. At the same time, the deployment frontier is still led by a LiDAR-equipped, structured (not purely end-to-end) stack: in December 2026 Waymo reported more than 925,000 rides in a single week.

A critical architectural tension also exists along the sensor axis. Camera-only systems (Tesla, XPeng; Wayve adds radar) rely on monocular depth estimation and BEV lifting operators, offering cost scalability and dense semantic texture but lacking metric depth precision. LiDAR-centric systems (Waymo, Zoox) provide sub-centimeter range accuracy and weather-degraded operation but carry cost and mechanical complexity. Radar is underutilized relative to its all-weather range capability; emerging 4D imaging radar (e.g., Arbe Robotics, Continental ARS 548) may close the gap. Multi-modal fusion—particularly LiDAR-camera BEV fusion as in BEVFusion [Liu2022BEVFusion]—currently provides the best overall accuracy on public benchmarks.

---

## The AV Stack: Modules and Data Flow

```mermaid
flowchart TD
    subgraph Sensors
        CAM["Cameras\n(6-8 × surround)"]
        LID["LiDAR\n(1-5 × spinning/solid-state)"]
        RAD["Radar\n(4D imaging / corner)"]
        GPS["GPS / IMU\n(localization prior)"]
    end

    subgraph Perception
        OD["3D Object Detection\n(PointPillars, CenterPoint, BEVFusion)"]
        BEV["BEV Feature Extraction\n(LSS, BEVFormer, BEVFusion)"]
        MAP["Online Mapping\n(MapTR, HDMapNet)"]
        OCC["Occupancy Prediction\n(TPVFormer, SurroundOcc)"]
        TRK["Multi-Object Tracking\n(CenterTrack, MUTR3D)"]
    end

    subgraph Prediction
        MOT["Motion Forecasting\n(MTR, MotionDiffuser)"]
        OCC2["Occupancy Flow\n(future occupancy)"]
    end

    subgraph Planning
        PLAN["Trajectory Planning\n(PDM, UniAD, VAD)"]
        RISK["Risk Assessment\n& Decision Making"]
    end

    subgraph Control
        MPC["MPC / PID\nLow-level Control"]
        ACT["Throttle / Brake / Steer"]
    end

    CAM --> BEV
    LID --> OD
    RAD --> OD
    GPS --> BEV
    BEV --> MAP
    BEV --> OCC
    OD --> TRK
    TRK --> MOT
    OCC --> OCC2
    MAP --> PLAN
    MOT --> PLAN
    OCC2 --> PLAN
    PLAN --> RISK
    RISK --> MPC
    MPC --> ACT
```

The BEV (Bird's-Eye View) representation has become the lingua franca of the modern perception stack because it provides a unified coordinate frame amenable to downstream planning, free of the perspective distortions of image-space representations [Li2022BEVFormer]. Temporal fusion over BEV features allows the network to exploit the static structure of the environment across multiple frames, effectively increasing the effective range of camera-based systems without explicit depth sensors.

---

## SAE Levels of Driving Automation

The Society of Automotive Engineers standard **SAE J 3016-2021** defines six levels of driving automation [SAE2021]:

| Level | Name | Human Role | Example |
|-------|------|-----------|---------|
| 0 | No Automation | Full control at all times | Standard vehicle |
| 1 | Driver Assistance | Monitors driving environment; controls one function | Adaptive cruise control |
| 2 | Partial Automation | Monitors environment; system controls steering + speed | Tesla Autopilot, GM Super Cruise |
| 3 | Conditional Automation | Must intervene on request | Mercedes DRIVE PILOT, BMW Personal Pilot L3 (limited ODD) |
| 4 | High Automation | No intervention within ODD | Waymo, Zoox, Baidu Apollo Go, Pony.ai (geo-fenced robotaxis) |
| 5 | Full Automation | No human needed ever | Not yet deployed at scale |

The distinction between L2 and L3 is legally and liability-critical: at L3 the system (not the driver) assumes primary responsibility within its Operational Design Domain (ODD), while L2 keeps the human in the loop at all times. As of December 2026, certified consumer L3 remains narrow. Mercedes-Benz DRIVE PILOT is approved in Germany (where the KBA approved raising the limit to 95 km/h on the Autobahn in December 2024), California and Nevada. BMW offers Personal Pilot L3 on the 7 Series in Germany. China's MIIT issued its first conditional L3 product approvals in December 2025, restricted to designated roads. Note that most "unsupervised" consumer marketing (e.g., Tesla FSD (Supervised)) is still legally L2. Robotaxis are L4 within their geofence, but in practice they rely on **remote assistance** operators who can advise or temporarily take over in ambiguous situations.

---

## Sensor Suites

### Camera

Surround-view camera systems (typically 6–8 cameras, 60°–120° FOV, 8 MP) provide dense semantic texture, object recognition, and lane-level scene understanding. The principal challenge is metric depth recovery, which requires either explicit depth estimation (BEVDepth [Li2022BEVDepth]) or probabilistic view lifting (LSS [Philion2020LSS]). Cameras are low-cost, do not degrade with speed, but performance degrades in rain, fog, and direct sunlight.

### LiDAR

Spinning LiDARs (Velodyne HDL-64E, Hesai QT128) produce dense 3D point clouds at 10–20 Hz with centimeter-level range accuracy up to 200 m. Solid-state LiDARs (Livox, Ouster OS2) are emerging as cost-reduced alternatives. LiDAR is robust to lighting but sensitive to retroreflective and transparent surfaces, and exhibits degradation in heavy precipitation.

### Radar

Corner radars (4 × automotive radar, 77 GHz) provide velocity-resolved detections through rain, fog, and darkness with $\lesssim 0.1\,\text{m/s}$ Doppler precision. Traditional radar resolution is coarse (~5° azimuth), but 4D imaging radar (Arbe Phoenix: 0.7° azimuth, 1.6° elevation) approaches LiDAR point density. Radar is underexploited in published perception literature relative to its production importance.

### HD Maps vs. Sensor-Only

First-generation AV stacks assumed pre-built, centimeter-accurate HD maps for localization and lane-level planning. Online mapping research (MapTR [Liao2023MapTR], HDMapNet) aims to eliminate offline map dependency, increasing operational flexibility and reducing maintenance cost. A fully map-free stack is a key open problem.

---

## Key Players

| Company | Approach | Sensor Suite | Deployment Status (Dec 2026) |
|---------|----------|-------------|-------------------------------|
| Waymo | Foundation-model-based, structured; LiDAR-primary | LiDAR + Camera + Radar (6th-gen: 13 cam, 4 LiDAR, 6 radar) | L4 robotaxi in 15 US cities; 925k+ rides/week and 7,000+ vehicles (Dec 2026); driverless freeway rides suspended since Nov 2026; Tokyo and Madrid announced for 2027, London testing |
| Tesla | End-to-end neural, camera-only | 8 × Camera | FSD (Supervised) v14 = L2 for consumers; unsupervised robotaxi rides since Jan 2026, now in five Texas and three Florida cities; Cybercab in service in Austin (Sep 2026) and Dallas (Nov 2026) |
| Zoox (Amazon) | Purpose-built bidirectional robotaxi | LiDAR + Camera + Radar | First NHTSA exemption for a purpose-built robotaxi (Jul 2026); paid rides in Las Vegas from Aug 2026 |
| Mobileye | Modular + RSS safety layer | Camera + LiDAR + Radar | L2+ ADAS; L4 pilot (Moovit) |
| Cruise (GM) | Modular, LiDAR-primary | LiDAR + Camera + Radar | Robotaxi program ended Dec 2024; tech folded into GM personal-vehicle ADAS |
| Wayve | End-to-end, camera-first | Camera + Radar | Supervised robotaxi rides with Uber in London (Sep 2026); production deals with Nissan, Stellantis and Mercedes-Benz, first cars on sale from early 2028; GAIA-4 closed-loop simulator |
| NVIDIA | Platform + open models | Full suite | DRIVE Thor/Hyperion supplier; open Alpamayo VLA family (1, 1.5, 2 Super 34B, 2 Edge 2B), AlpaSim and AV datasets |
| Baidu Apollo Go | Modular hybrid | Full suite | L4 robotaxi in Wuhan, Shenzhen and other Chinese cities; footprint of 30 cities worldwide (Oct 2026); fully driverless commercial service in Dubai, testing in London with Uber and Lyft |
| Pony.ai | Modular/E2E hybrid | Full suite | Gen-7 robotaxis in fully driverless commercial operation in Beijing, Guangzhou and Shenzhen; 2,768 robotaxis at 30 Sep 2026, target 3,500 by year-end |
| WeRide | Modular/E2E hybrid | Full suite | ~4,100 L4 vehicles incl. >2,300 robotaxis (Oct 2026); ~600 vehicles in the Middle East; >90% of robotaxi revenue from overseas |
| XPeng | VLA (VLA 2.0), vision-only | Camera (no LiDAR) + Turing SoCs | L2+ city NGP; VLA 2.0 robotaxi public-road testing since Mar 2026 |
| Huawei (Qiankun ADS 4) | "World-action" (WEWA) E2E | Camera + LiDAR + radar | L2+ on HIMA (Harmony Intelligent Mobility) brands; ADS 4 positioned toward L3 |
| NIO | World-model-based E2E (NWM 3.0) | Varies by brand and model | L2+; NIO WorldModel 3.0 announced Nov 2026, rollout from Dec 2026 subject to regulatory clearance |
| Momenta | Data-driven E2E | Camera + LiDAR | ADAS supplier to many OEMs; L4 testing with Uber in Munich planned for 2026 |

---

## Industry Landscape, December 2026

**United States.** The robotaxi market moved from pilots to scaled commercial operations in 2025–2026. **Waymo** grew its commercial service from 5 to **15 US cities** during 2026, adding Dallas, Denver, Houston, Las Vegas, Miami, Nashville, Orlando, San Antonio, San Diego and Tampa. Its year-end review reports **more than 925,000 rides in one week**, over 7,000 vehicles, 7M+ miles per week and 420M+ lifetime driverless miles. That falls just short of co-CEO Tekedra Mawakana's target of 1M paid weekly rides by end-2026, but it is up from ~500k in the spring. On safety, Waymo reports 84% fewer injury-causing and 95% fewer serious-injury crashes than human benchmarks through September 2026 (eleven cities). A Swiss Re study of liability claims, done in partnership with Waymo, covers 220.7M miles and finds 95.2% fewer bodily-injury claims than human drivers in the same zip codes. The year also exposed a clear ODD limit: **freeway construction zones**. Waymo paused freeway rides from May to July 2026. It stopped them nationwide on 11 November, when the California DMV restricted its driverless freeway operations as an "imminent hazard" after repeat incursions. No restart date has been given. **Tesla** launched a robotaxi service in Austin in June 2025, initially with in-car safety monitors. It began unsupervised public rides (no one in the vehicle, remote monitoring) on 22 January 2026 using a dedicated "unsupervised" FSD v14 branch. Unsupervised service then spread to Dallas and Houston (April), Miami, Orlando and Tampa (July), and Fort Worth and San Antonio (November). The two-seat **Cybercab**, which has no steering wheel or pedals, began paid rides in Austin on 3 September 2026 and in Dallas on 19 November. Texas DMV records list 1,841 authorised Tesla robotaxis on 1 December 2026, against 1,458 for Waymo; authorised vehicles are not necessarily in service. Unlike Zoox, Tesla did not seek an exemption: it self-certified the Cybercab, and NHTSA opened an audit of that certification on 3 September. A second NHTSA review concerns speeding in school zones. On 16 December Tesla applied for a California driverless *testing* permit. It still publishes no disengagement statistics. **Zoox** received NHTSA's first exemption for a purpose-built vehicle without steering wheel or pedals (30 July 2026; ≤2,500 vehicles/year for two years) and began charging fares in Las Vegas in August 2026.

**China.** China is the second large robotaxi market and the most aggressive adopter of VLA-style consumer ADAS. **Baidu Apollo Go** reports a footprint of 30 cities (October 2026) and about 34M autonomous km in Q3 2026. It runs a fully driverless commercial service in Dubai and is testing in London. **Pony.ai** reached city-wide unit-economics break-even for its Gen-7 robotaxi in Guangzhou. Its fleet reached 2,768 vehicles on 30 September 2026, with a year-end target of 3,500, and robotaxi revenue rose 165% year on year in Q3. **WeRide** counts more than 2,300 robotaxis within an L4 fleet of ~4,100 and earns over 90% of its robotaxi revenue outside China. On the consumer side, **XPeng** ships "VLA 2.0", a vision-only model running on its in-house Turing chips. Its VLA 2.0 robotaxi (4 Turing chips, no LiDAR, no HD map) entered public-road testing in March 2026, and Volkswagen is announced as the first external VLA 2.0 customer. **Li Auto** shipped its VLA driver model (MindVLA lineage) with the i8 in 2025. **Huawei** Qiankun ADS 4 explicitly rejects the language-in-the-loop VLA design in favour of a **"World Engine + World Action" (WEWA)** architecture: a cloud diffusion-based scenario generator plus an on-vehicle world-action model that maps sensors directly to actions. **NIO** announced WorldModel 3.0 in November 2026. It combines tubelet-based 4D compression on the vehicle (NIO claims 36× less attention compute) with RL in two closed loops, one in observation space and one in latent space. NIO reports 40% fewer driver interventions than the previous version. **Momenta** supplies E2E ADAS to many OEMs and plans L4 testing with Uber in Munich from 2026.

**Europe and Japan.** **Wayve** raised about US$1.5B in February 2026 (investors include Uber, Mercedes-Benz, Stellantis and Nissan). With Uber, it launched supervised robotaxi rides in London on 3 September 2026 with a small fleet (<20 vehicles). It licenses the same "AI Driver" to Nissan, Stellantis and, under a definitive production agreement, Mercedes-Benz; the first L2++ cars are due on sale from early 2028. Waymo is testing in London, where it has not yet opened to the public. With GO and Nihon Kotsu it plans a commercial driverless service in Tokyo in 2027, and in October 2026 it announced Madrid for 2027. All UK, EU and Japanese timelines depend on regulatory authorisation.

---

## The Driving Foundation Model / VLA Turn (2025–2026)

The 2023 debate of modular vs. E2E has been partly superseded by a question of *how much general-purpose pre-training* to put in the loop:

- **MLLM-native planners.** EMMA [Hwang2024EMMA] (Waymo) builds on a Gemini-class multimodal LLM. It represents all non-sensor inputs and outputs (navigation commands, ego history, trajectories, 3D boxes, road-graph elements) as text, and switches tasks via prompts. It reported state-of-the-art nuScenes planning and competitive camera-only 3D detection on WOD. Its stated limitations are few input frames, no LiDAR/radar, and high compute.
- **Reasoning VLAs.** NVIDIA's Alpamayo-R1 [Wang2025Alpamayo] (released openly as **Alpamayo 1**, a 10B-parameter VLA, at CES on 5 January 2026) couples a Cosmos-Reason VLM backbone with a diffusion-based trajectory decoder. It is trained on "Chain of Causation" reasoning traces and RL post-training that aligns reasoning with action. The family then grew quickly. Alpamayo 1.5 (10B, March 2026) added RL post-training, navigation input and flexible camera counts. **Alpamayo 2 Super** (34B, August 2026, on Cosmos 3) is the *teacher* and auto-labeling model. **Alpamayo 2 Edge** (~2B, November 2026) is built to run in the vehicle on DRIVE AGX Thor.
- **Production VLA / world-action models.** XPeng VLA 2.0, Li Auto's VLA driver and Huawei's WEWA show the industrial split. One camp (Li Auto) routes decisions through language-like reasoning tokens; the other (Huawei, XPeng's VLA 2.0 and to a degree Tesla) argues language is an unnecessary latency bottleneck and maps sensors directly to actions, with a learned world model used for training and evaluation.
- **World models as simulators.** Waymo's **Waymo World Model** (February 2026) is built on Google DeepMind's Genie 3 and generates both camera and LiDAR data. Wayve's **GAIA-4** (August 2026) puts the driving model in a closed loop with generated camera *and radar* data. Together with NVIDIA Cosmos/AlpaSim, these systems turn generative world models into evaluation infrastructure (see [Simulation & Data](./04_simulation_and_data.md)).

```mermaid
flowchart LR
    S["Sensors\n(cameras ± LiDAR/radar)"] --> ENC["Pretrained encoder\n(ViT / sensor-fusion)"]
    ENC --> R{"Reasoning path"}
    R -->|"VLA (language tokens)"| VLM["VLM reasoning\n(chain-of-causation)"]
    R -->|"World-action (no language)"| WA["Latent world-action model"]
    VLM --> DEC["Trajectory decoder\n(diffusion / flow / AR)"]
    WA --> DEC
    DEC --> CTRL["Control"]
    WM["Generative world model\n(Genie 3 / GAIA / Cosmos)"] -.->|"closed-loop training & eval"| DEC
```

---

## Modular vs. End-to-End: Architectural Trade-offs

The modular stack dominates production deployments primarily because **interpretability** and **independent validation** are tractable. Safety engineers can write formal specifications for each module and test them in isolation. Regulatory bodies (UNECE WP.29, NHTSA) currently favor modular architectures with interpretable decision logs.

End-to-end systems offer three structural advantages: **(1) joint optimization** removes the information bottleneck between stages; **(2) implicit world modeling** allows the network to retain information not captured by explicit representations (e.g., soft occlusions, sensor uncertainty); **(3) scalability with data**—E2E systems improve smoothly with more training data, while modular systems require per-module annotation pipelines.

The hybrid approach—exemplified by UniAD [Hu2023UniAD]—uses structured intermediate representations (BEV queries, object queries, map queries) as soft interfaces between sub-networks, retaining interpretability while enabling E2E training. This hybrid paradigm is likely the production trajectory for the next generation of deployed systems.

Formally, the modular stack factors the driving policy as:

$$\pi(a \mid o) = \pi_c(a \mid p) \cdot \pi_p(p \mid f) \cdot \pi_f(f \mid o)$$

where $o$ is the raw sensor observation, $f$ the perceptual features, $p$ the prediction output, and $a$ the control action. Each factor is optimized independently, breaking the joint Bayesian optimal policy. E2E collapses this to a direct $\pi(a \mid o)$ mapping optimized with a single objective.

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|-------|---------|------|-------|-----------------|
| Stanley (DARPA Grand Challenge winner) | Thrun et al. | 2006 | Journal of Field Robotics | Established modular AV stack architecture |
| BEVFormer | Li et al. | 2022 | ECCV | Spatial-temporal BEV via deformable attention; 56.9% NDS camera-only on nuScenes |
| BEVFusion | Liu et al. | 2022 | ICRA 2023 | Unified BEV for LiDAR-camera fusion; SOTA nuScenes detection |
| UniAD | Hu et al. | 2023 | CVPR (Best Paper) | Planning-oriented E2E: detection→tracking→mapping→motion→planning in one network |
| GAIA-1 | Hu et al. | 2023 | arXiv 2309.17080 | Generative world model for AV; video token prediction; 9B parameter scaling |
| Lift, Splat, Shoot | Philion & Fidler | 2020 | ECCV | Learned depth distribution for BEV projection; foundational camera-BEV method |
| PointPillars | Lang et al. | 2019 | CVPR | Fast LiDAR detection via pillar-based encoding; real-time 3D detection baseline |
| CenterPoint | Yin et al. | 2021 | CVPR | Center-based heatmap detection; 71.8 / 66.4 L2 mAPH (vehicle / pedestrian) on Waymo |
| EMMA | Hwang et al. (Waymo) | 2024 | arXiv 2410.23262 | Multimodal-LLM (Gemini-based) E2E driving; planning, 3D detection and road graph as text outputs |
| NAVSIM | Dauner et al. | 2024 | NeurIPS (D&B) | Non-reactive "pseudo-closed-loop" planning benchmark with the PDM Score; de facto E2E benchmark of 2025 |
| Bench2Drive | Jia et al. | 2024 | NeurIPS (D&B) | Multi-ability closed-loop E2E benchmark in CARLA v2 (220 routes, 44 interactive scenarios) |
| GAIA-2 | Russell et al. (Wayve) | 2025 | arXiv 2503.20523 | Controllable multi-camera latent-diffusion world model for driving simulation |
| Alpamayo-R1 | Wang et al. (NVIDIA) | 2025 | arXiv 2511.00088 | Reasoning VLA with Chain-of-Causation data, diffusion trajectory decoder, RL alignment; open release as Alpamayo 1 (10B, SFT weights only) |

---

## Benchmark Performance

| Model | Dataset | Metric | Score | Notes |
|-------|---------|--------|-------|-------|
| BEVFormer | nuScenes test | NDS | 56.9% | Camera-only; ECCV 2022 |
| BEVFusion (MIT) | nuScenes test | NDS | 72.9% | LiDAR-camera; ICRA 2023 (71.4% on val) |
| CenterPoint | Waymo test | mAPH L2 | 71.8 / 66.4 | LiDAR-only; vehicle / pedestrian; 2021 |
| UniAD | nuScenes val | Planning L2 (3s) | 1.65 m | Full E2E stack; collision rate 0.71% at 3 s; CVPR 2023 Best Paper |
| VAD | nuScenes val | Avg Collision Rate | 0.22% | Vectorized E2E; ICCV 2023 |
| TransFuser (baseline) | NAVSIM navtest | PDMS | 84.0 | NAVSIM reference baseline |
| DiffusionDrive | NAVSIM navtest | PDMS | 88.1 | Truncated diffusion planner; CVPR 2025 |
| SpecDrive | NAVSIM navtest | PDMS | 93.2 | Distils frozen detection and mapping teachers; ResNet-34; arXiv 2612.40291 (Dec 2026) |
| UniAD-Base | Bench2Drive | Driving Score | 45.81 | Closed-loop CARLA v2; reported in Bench2Drive paper |

*Note: since 2025 the community has largely moved from nuScenes open-loop L2 to NAVSIM (PDMS/EPDMS) and Bench2Drive (closed-loop Driving Score / Success Rate); see [End-to-End Driving](./03_end_to_end_driving.md).*

---

## Pros & Cons

| Aspect | Modular Stack | End-to-End Stack |
|--------|--------------|-----------------|
| Interpretability | High — each module has explicit outputs | Low — latent representations opaque |
| Joint optimization | No — sequential error propagation | Yes — single gradient through full stack |
| Annotation cost | High — per-module labels required | Moderate — can use driving logs |
| Regulatory acceptance | Favored by current frameworks | Immature safety case methodology |
| Data scalability | Limited by annotation bottleneck | Scales with raw driving video |
| Edge case handling | Explicit rules cover known cases | Better generalization; unknown failures |

---

## Open Problems & Research Gaps

- **Long-tail safety**: Neural stacks fail on rare distributions (construction zones, adversarial pedestrians) that are under-represented in training data. How to achieve $10^{-9}$ failure-per-mile safety targets with learned models remains unresolved.
- **Sensor fusion in adverse weather**: Rain, snow, and fog degrade all modalities differently; robust multi-modal fusion under sensor degradation lacks principled treatment.
- **Map-free localization at scale**: Eliminating HD map dependency while maintaining centimeter-level ego-localization in GPS-denied environments (tunnels, urban canyons) is unsolved.
- **Causal reasoning vs. statistical correlation**: Current models implicitly conflate correlation with causal structure in driving scenarios; they may fail when environment statistics shift (new city, new country).
- **Closed-loop evaluation at scale**: Open-loop metrics (L2, mAP) are poor proxies for real-world safety; scalable, photorealistic closed-loop benchmarks that test full sensor stacks are nascent.
- **Formal verification of neural policies**: Methods for bounding worst-case behavior of large neural networks in the state space relevant to driving remain largely theoretical.
- **V2X and cooperative perception**: Infrastructure-to-vehicle communication and cooperative perception between vehicles is underexplored in deployed systems despite clear safety benefits.
- **Faithfulness of VLA reasoning**: Reasoning VLAs (Alpamayo-R1, XPeng/Li Auto VLAs) produce human-readable rationales, but 2026 probing work questions whether the stated chain of causation actually drives the trajectory. Explanations that are not causally faithful could create false confidence in safety cases.
- **Freeway and construction-zone ODD**: Waymo's two 2026 freeway suspensions show that temporary road layouts and police traffic breaks still defeat the most mature L4 stack at highway speed. Detecting that the ODD has ended, and stopping safely, is a perception problem as much as a planning one.
- **Remote assistance and operations at scale**: L4 fleets depend on remote-assistance staff. How operator-to-vehicle ratios, latency and failure handling scale to millions of weekly rides is a socio-technical problem with little published data.
- **Validating with generative world models**: Waymo World Model, GAIA-4 and Cosmos/AlpaSim are increasingly used for evaluation. We have no established methodology for showing that a generated scenario distribution and its sensor realism are adequate evidence for a safety case.

---

## Further Reading

- [Waymo 2026 year in review](https://waymo.com/blog/2026/12/2026-year-in-review/) — cities, rides, fleet and safety figures (Dec 2026)
- [Swiss Re study over 220.7M Waymo miles (Dec 2026)](https://waymo.com/blog/2026/12/swissre220milestudy/) — liability-claims view of safety
- [TechCrunch: Waymo suspends freeway rides nationwide (Nov 2026)](https://techcrunch.com/2026/11/17/waymo-suspends-freeway-rides-nationwide-after-california-dmv-order/) — the California DMV order
- [Texas DMV automated-vehicle authorisation report (1 Dec 2026)](https://www.txdmv.gov/sites/default/files/body-files/AV_Program_Report_12012026.pdf) — authorised fleet by company
- [NHTSA audit AQ26002: Cybercab FMVSS certification](https://static.nhtsa.gov/odi/inv/2026/INOA-AQ26002-17078.pdf) — opening document
- [NVIDIA Alpamayo developer hub](https://github.com/NVlabs/alpamayo-recipes) — models, recipes, simulators and datasets
- [Waymo Safety Report (2023)](https://waymo.com/safety/) — industry safety methodology reference
- [Tesla AI Day 2022 technical presentation](https://www.youtube.com/watch?v=ODSJsviD_SU) — occupancy networks, Dojo supercomputer
- [OpenDriveLab/UniAD GitHub](https://github.com/OpenDriveLab/UniAD) — official implementation, CVPR 2023 Best Paper
- [arXiv:2401.08658 — End-to-End Planning of AV in Industry and Academia 2022-2023](https://arxiv.org/abs/2401.08658) — comprehensive survey
- [SAE J 3016-2021 taxonomy](https://blog.ansi.org/ansi/sae-levels-driving-automation-j-3016-2021/) — official levels definition
- [nuScenes benchmark leaderboard](https://nuscenes.org/object-detection) — live performance tracking
- [arXiv:2410.23262 — EMMA (Waymo)](https://arxiv.org/abs/2410.23262) — multimodal-LLM end-to-end driving
- [arXiv:2511.00088 — Alpamayo-R1 (NVIDIA)](https://arxiv.org/abs/2511.00088) — reasoning VLA for long-tail driving
- [NVIDIA Alpamayo announcement (Jan 2026)](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Alpamayo-Family-of-Open-Source-AI-Models-and-Tools-to-Accelerate-Safe-Reasoning-Based-Autonomous-Vehicle-Development/) — Alpamayo 1, AlpaSim, open AV datasets
- [The Waymo World Model (Feb 2026)](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation) — Genie 3-based driving simulator
- [TechCrunch: Zoox clears final federal hurdle (Jul 2026)](https://techcrunch.com/2026/07/30/zoox-clears-final-federal-hurdle-to-launch-paid-robotaxi-service/) — first NHTSA purpose-built robotaxi exemption
- [XPeng newsroom](https://www.xpeng.com/pressroom/news/019cae5e67b99c0960ee8a028129016a) — VLA 2.0 robotaxi road testing (Mar 2026)
