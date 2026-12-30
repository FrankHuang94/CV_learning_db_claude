# Key Labs & Research Groups

> **Last Updated:** December 2026
> **Level:** Foundational
> **Related Sections:**
> - [Embodied AI Overview & Roadmap](../06_robotics_and_embodied_ai/00_overview_roadmap.md)
> - [PhD Study Guide](./04_phd_study_guide.md)
> - [Key Papers](./00_key_papers.md)

> **🆕 December 2026 update:**
> - **AMD bought World Labs** (announced 28 Sept, completed 16 Nov 2026; ~$8.2B in stock as reported). **Fei-Fei Li** is now AMD's EVP and Chief Scientist; Justin Johnson and Ben Mildenhall lead the World Labs team inside AMD, which released Atlas (Sept) and Martel (Dec). **NVIDIA agreed to buy Hugging Face** (3 Sept 2026, about $12.9B); that deal has not closed and is expected to in the first half of 2027.
> - **Physical Intelligence** released **π1** and, according to Reuters and Forbes sources, raised about $1.5B at $20.6B on the same day (16 Dec). **Figure** followed Helix 2.5 with The Loop, a 400-robot real-world RL facility (22 Dec).
> - Industry labs refreshed: Google DeepMind (Gemini 4, Gemini Robotics 2.5, Genie 4), NVIDIA (GR00T 2, Cosmos 3), OpenAI (GPT-6; Sora discontinued), Meta (the Muse model family under Superintelligence Labs), Ai2 (Molmo 3) and the Chinese labs (Qwen4, RynnUnify, Hy3D 3.6).
> - Confirmed: AMI Labs' $1.03B seed (10 Mar 2026), the end of the Figure–OpenAI collaboration, and Kaiming He's MIT position (he also works part-time at Google DeepMind). Corrected: GR00T N1.7's *weights* use the NVIDIA Open Model License (only the code is Apache-2.0), and AMI Labs dates from December 2025.

> **October 2026 update:**
> - **Meta** consolidated its AI research under Meta Superintelligence Labs (2025). Its 2025–2026 vision releases include SAM 3 / SAM 3.1, SAM 3D, DINOv3 and V-JEPA 2 / 2.1. **Yann LeCun left Meta** at the end of 2025 and founded **AMI Labs**, a JEPA-style world-model startup with a large reported 2026 raise.
> - **Google DeepMind:** Genie 3, Gemini Robotics 1.5 / ER 1.5, Gemini 3, Veo 3.x, and the CVPR 2026 Best Paper D4RT (with Oxford VGG). **NVIDIA:** GR00T N1.6 → N1.7, Cosmos Reason 2, and the Newton physics engine (with Google DeepMind and Disney Research, now a Linux Foundation project).
> - Academic highlights: **Oxford VGG** won back-to-back CVPR Best Papers (VGGT 2025, D4RT 2026); **CMU** won the ICCV 2025 Marr Prize (BrickGPT); **Imperial** won the ECCV 2026 Best Paper (HKTex); **Tsinghua/Microsoft** won the CVPR 2026 Best Student Paper (TRELLIS.2).
> - Startup changes: π₀.₅ / π\*₀.₆ (Physical Intelligence), Figure 03 and the end of the Figure–OpenAI collaboration, 1X NEO consumer preorders, World Labs Marble, and Covariant's founders moving to Amazon. Chinese industry labs (Qwen, ByteDance Seed) added.

---

## Overview

Computer vision research is produced by a relatively concentrated set of industry labs and academic groups whose output disproportionately shapes the field's direction. Knowing who works where—and what each group's research program and "house style" is—is practically valuable for a PhD student: it informs who to read, whose code to trust, where to apply for internships, and how to interpret the provenance and likely follow-up of a given paper. The landscape bifurcates into **industry research labs** (FAIR/Meta, Google DeepMind, OpenAI, NVIDIA, Microsoft Research), which increasingly drive frontier-scale work requiring large compute, and **academic groups** (Berkeley BAIR, Stanford, CMU, MIT, Oxford VGG, and others), which contribute foundational ideas, train the field's researchers, and often partner with industry.

A defining feature of the 2024–2026 period is the rise of **embodied-AI startups**—Physical Intelligence, Figure AI, 1X, Skild AI, World Labs—often spun out of the academic groups below and absorbing their faculty and students (see [Embodied AI Overview](../06_robotics_and_embodied_ai/00_overview_roadmap.md)). This file maps the major groups, their focus areas, and representative contributions. (Personnel move frequently; affiliations below reflect the field as of December 2026 and should be verified for current status.) The 2025–2026 period also brought **frontier-lab reorganizations** (Meta Superintelligence Labs), senior departures to found startups (LeCun → AMI Labs), faculty moves from industry to academia (Kaiming He to MIT in 2024), and the first large acquisition of a vision-native startup (World Labs by AMD).

---

## Industry Research Labs

- **FAIR / Meta AI** — open-research powerhouse; SAM/SAM 2/SAM 3 (concept segmentation, Nov 2025; SAM 3.1 Object Multiplex, Mar 2026), SAM 3D (CVPR 2026 Best Paper honorable mention), DINO/DINOv2/DINOv3 (Aug 2025), MAE, ImageBind, V-JEPA/V-JEPA 2 (Jun 2025)/V-JEPA 2.1 (Mar 2026), VGGT (with Oxford), MapAnything, Llama. Strong commitment to open weights and self-supervised learning (see [Self-Supervised Learning](../03_architectures/03_self_supervised_learning.md)). In 2025 Meta reorganized its AI efforts under **Meta Superintelligence Labs (MSL)**, with FAIR (Fundamental AI Research) inside it. Check the byline: SAM 3 and SAM 3D are credited to MSL, DINOv3 and V-JEPA 2 to FAIR. MSL's product line is now the **Muse** family (Muse Spark, Apr 2026; Muse Image 2 / Video 2, Dec 2026), published on the separate research.meta.ai blog. It is partly closed, but Muse Spark Open and Muse Glimmer ship open weights. SAM 3.1, DINOv3 and V-JEPA 2.1 remain the newest of their lines. Yann LeCun, the architect of the JEPA world-model agenda, **left Meta at the end of 2025** to found AMI Labs (below).
- **Google DeepMind** — merged Google Brain + DeepMind; RT-1/2/X, Gemini (Gemini 3, Nov 2025; Gemini 4 Argon, announced 30 Sept 2026), Gemini Robotics (1.5 in Sept 2025; 2 in Jul 2026; **2.5** in Nov 2026, with an Apollo 2 pilot at Mercedes-Benz), Genie/Genie 2/Genie 3 (Aug 2025; the basis of the Waymo World Model, 2026) and **Genie 4** (Oct 2026, native audio), Gemini Omni, Veo 3.x, Imagen, ViT, Flamingo, and D4RT (CVPR 2026 Best Paper, with Oxford VGG/UCL). Co-initiator of the Newton physics engine and maintainer of MuJoCo / MuJoCo Warp. Spans foundation VLMs, robotics, and world models.
- **OpenAI** — GPT-4V/4o/GPT-5, the GPT-6 family (2026), DALL·E and ChatGPT Images, CLIP (origin), Sora / Sora 2 (discontinued: app Apr 2026, API Sept 2026). Aditya Ramesh, who built the DALL·E and Sora teams, now leads its "Worldsim" group and a new robotics effort. Its earlier humanoid collaboration with Figure ended in Feb 2025, when Figure moved to its in-house Helix VLA.
- **NVIDIA Research** — Cosmos (Predict 2.5, Transfer, Reason / Reason 2, and the unified **Cosmos 3** family since May 2026), GR00T N1 → N1.5 → N1.6 → N1.7 (open 3B VLA: Apache-2.0 code, weights under the NVIDIA Open Model License; Cosmos-Reason2 / Qwen3-VL backbone, pretrained with 20k hours of EgoScale human video) → **GR00T 2** (Nov 2026; a 2B world action model built on Cosmos, weights not yet downloadable), RoboTTT and GRAIL (CoRL 2026 Best Student Paper and finalist), Isaac Sim (6.x in 2026)/Isaac Lab 3.x, Newton (co-initiated with Google DeepMind and Disney Research; now a Linux Foundation project), NitroGen (CVPR 2026 honorable mention), FoundationPose, StyleGAN lineage, Instant-NGP; the dominant force in robot simulation and physical-AI infrastructure (see [Simulation and Data](../06_robotics_and_embodied_ai/05_simulation_and_data.md)). In September 2026 NVIDIA agreed to acquire **Hugging Face**, the hub where most open vision and robotics weights are distributed (about $11.9B to stockholders plus up to about $1.0B for retention). Closing is expected in the first half of 2027, subject to regulators; NVIDIA has committed to keep the platform open and hardware-neutral.
- **Microsoft Research** — Swin Transformer, BEiT, LayoutLM, Florence, CvT, TRELLIS / TRELLIS.2 (CVPR 2026 Best Student Paper, with Tsinghua and USTC); strong document AI, backbone and 3D-generation work.
- **Apple, Allen Institute for AI (Ai2)** — MobileViT/efficient models (Apple); OLMo, ProcTHOR, Molmo → **Molmo 3** (Dec 2026; open 4B/8B weights with 3D grounding), MolmoAct / MolmoAct2 open action-reasoning models (now integrated in LeRobot), embodied benchmarks (Ai2).
- **Chinese industry labs** — Alibaba **Qwen** (Qwen2.5-VL → Qwen3-VL, a widely used open VLM backbone that NVIDIA's Cosmos-Reason2 also builds on → natively multimodal Qwen4-35B-A3B, Dec 2026) and **DAMO Academy** (RynnUnify); **ByteDance Seed** (Seedance video generation, Depth Anything 3, robot VLAs); **Tencent** (Hy3D 3D generation, WeVisOne-VL); SenseTime (SenseNova); Shanghai AI Lab (InternVL). These labs supply many of the open-weight VLM backbones that academic VLA work now builds on.

## Academic Groups (Robotics-CV focus)

- **UC Berkeley (BAIR)** — Sergey Levine, Pieter Abbeel, Trevor Darrell, Alyosha Efros, Jitendra Malik. Robot learning (BridgeData, OpenVLA co-development, SuperMimic: CoRL 2026 Best Paper), generative models, representation learning—arguably the most influential academic CV/robotics group.
- **Stanford** — Fei-Fei Li (ImageNet, spatial intelligence; AMD Chief Scientist since Nov 2026, still listed on the Stanford faculty), Chelsea Finn (ALOHA, π₀ co-founder, meta-learning), Jiajun Wu, Karen Liu. Vision + robot learning + 3D.
- **CMU** — Robotics Institute; Deepak Pathak, Abhinav Gupta, Shubham Tulsiani, Deva Ramanan, Jun-Yan Zhu, Changliu Liu. Self-supervised robot learning, 3D, Genesis simulator (1.0 released May 2026); ICCV 2025 Marr Prize (BrickGPT).
- **MIT** — CSAIL; Russ Tedrake (model-based control, Diffusion Policy; also founding a physical-AI startup, still in stealth), Antonio Torralba, Phillip Isola, Vincent Sitzmann (neural fields), Bill Freeman, Kaiming He (joined MIT EECS in 2024 from FAIR, now tenured; part-time Distinguished Scientist at Google DeepMind; ResNet, Mask R-CNN, MAE).
- **Oxford VGG** — Andrew Zisserman, Andrea Vedaldi, and others. Won consecutive CVPR Best Papers: VGGT (2025, with Meta) and D4RT (2026, with Google DeepMind/UCL). It is the leading academic group in feed-forward 3D/4D reconstruction.
- **Other notable** — Imperial College London (HKTex, ECCV 2026 Best Paper; Zafeiriou, Birdal), Tsinghua (TRELLIS.2), Technion (FlowEdit, ICCV 2025 Best Student Paper), University of Toronto/Vector, Princeton, NYU, Tübingen, ETH Zürich, Shanghai AI Lab (InternVL/InternImage), HUST (Vision Mamba).

## Embodied-AI Startups (2024–2026)

- **Physical Intelligence (π)** — Karol Hausman, Sergey Levine, Chelsea Finn, Brian Ichter; π₀/π₀-FAST/π₀.₅ flow-matching VLAs (π₀.₅ weights open in openpi, with PyTorch support since Sept 2025), π\*₀.₆ (Nov 2025), which adds RL from experience on top of the VLA, π0.7 (Apr 2026), and **π1** (16 Dec 2026), an 8B-backbone model that treats actions as a pretraining modality. π1 is offered to partners through an API, not as open weights. Funding: about $1.5B at a $20.6B valuation (Dec 2026, per Reuters and Forbes sources; not announced by the company), against $5.6B in Nov 2025.
- **Figure AI** — Figure 02 and Figure 03 (Oct 2025) humanoids; Helix VLAs (in-house since the end of the OpenAI collaboration in Feb 2025), most recently **Helix 2.5** (Sept 2026), where pretraining on the Index human-behavior dataset raised zero-shot success from 9% to 56% in 30 unseen homes (company evaluation). BMW deployment with Figure 03; **The Loop** (Dec 2026), a 400-robot fleet doing real-world RL on dishwashing, with no success rates published yet.
- **1X Technologies** — NEO humanoid; OpenAI-backed; consumer home robots, with NEO preorders opened in Oct 2025, a factory in Hayward, California, tendon-driven 25-DoF hands and an in-house World Model Lab (2026). We found no confirmation of broad customer deliveries by late December 2026.
- **World Labs (part of AMD since 16 Nov 2026)** — Fei-Fei Li, Justin Johnson, Ben Mildenhall and Christoph Lassner; spatial intelligence and 3D world models. **Marble** (Nov 2025) generates persistent, exportable 3D worlds from text, images or video; **Atlas** (Sept 2026) unifies generation and reconstruction in one autoregressive diffusion model; **Martel** (Dec 2026) turns a single image into a 3D world as Gaussian splats or textured meshes. AMD paid about $8.2B in stock as reported and says the team will keep doing foundational model research and help shape its hardware.
- **AMI Labs (Advanced Machine Intelligence)** — Paris-based; founded in Dec 2025 by Yann LeCun (executive chairman) after he left Meta, with Alexandre LeBrun as CEO and Saining Xie (NYU; ConvNeXt, DiT) as chief science officer. It announced a **$1.03B seed round** on 10 Mar 2026 at a reported $3.5B pre-money valuation. It pursues JEPA-style predictive world models rather than generative LLM scaling. Expect it to compete for the same self-supervised video and world-model talent as Meta, Google DeepMind and NVIDIA (see [World Models](../06_robotics_and_embodied_ai/02_world_models.md)).
- **Skild AI, Covariant (Pieter Abbeel), Wayve** — manipulation foundation models (Skild Brain, 2025), AV end-to-end driving (Wayve's GAIA-4 world model; a production agreement with Mercedes-Benz in 2026). Covariant's founders (Abbeel, Peter Chen, Rocky Duan) joined Amazon in 2024 under a licensing deal, an example of the "acqui-hire" route by which robot-learning startups end up inside big tech.

---

## Group Comparison

| Group | Type | Focus | Representative work |
|-------|------|-------|---------------------|
| FAIR / Meta (MSL) | Industry | SSL, open foundation, world models | SAM 3, DINOv3, V-JEPA 2, Muse |
| Google DeepMind | Industry | VLMs, robotics, world models | Gemini 4, Gemini Robotics 2.5, Genie 4 |
| NVIDIA | Industry | Simulation, physical AI | Cosmos 3, GR00T N1.7 / GR00T 2, Isaac, Newton |
| Oxford VGG | Academic | 3D/4D reconstruction, video | VGGT, D4RT |
| Berkeley BAIR | Academic | Robot learning, gen models | OpenVLA, BridgeData, SuperMimic |
| Stanford | Academic | Vision, robot learning, 3D | ImageNet, ALOHA |
| Physical Intelligence | Startup | Manipulation VLAs | π₀, π₀.₅, π\*₀.₆, π1 |
| World Labs | Industry (AMD) | Spatial intelligence, 3D worlds | Marble, Atlas, Martel |
| AMI Labs | Startup | JEPA world models | (founded Dec 2025; early stage) |

---

## Pros & Cons (industry vs. academia for a PhD)

| Aspect | Industry lab | Academic group |
|--------|--------------|-----------------|
| Compute/data | Abundant; frontier scale | Limited; forces cleverness |
| Freedom | Product/strategy constraints | Open problem choice |
| Mentorship | Senior researchers, fast feedback | Long-term advising, teaching |
| Openness | Variable (some closed) | Generally open publication |

---

## Open Problems & Research Gaps (meta)

- **Compute divide.** Frontier results increasingly require industry-scale resources, narrowing what academia can pursue.
- **Brain drain.** Faculty and students flowing to startups/industry reshapes academic capacity.
- **Reproducibility of closed work.** Key results (Gemini Robotics, GPT-4o) cannot be independently replicated.
- **Open vs. closed tension.** The field's open-source tradition is in tension with commercial consolidation.
- **Talent concentration.** A few groups dominate, raising questions about diversity of ideas.
- **Data moats.** Robot-data collection advantages may entrench incumbents (see [Pros, Cons & Roadmaps](../06_robotics_and_embodied_ai/07_pros_cons_roadmaps.md)).
- **Lab instability.** Frequent reorganizations (e.g., Meta's MSL restructuring and 2025 layoffs) and founder departures make lab "house style" and code maintenance less predictable. Check whether a repository is still maintained before building on it.
- **Startup capture.** Acqui-hires and licensing deals (Covariant → Amazon), outright acquisitions (World Labs → AMD) and nine-to-ten-figure startup raises (Physical Intelligence, Skild AI, AMI Labs) pull senior researchers out of open publication.
- **Platform dependence.** If the Hugging Face deal closes, one company will own the main distribution hub for open weights, the leading GPUs, and much of the robot-simulation stack. NVIDIA promises neutrality, and regulators have yet to decide; keep independent copies of the checkpoints a thesis depends on.
- **Weights lag announcements.** GR00T 2, π1 and Gemini Robotics 2.5 were all announced in Nov–Dec 2026 without downloadable weights. Academic groups still build on GR00T N1.7, π₀.₅ and the open world-action models, one generation behind the published claims.

---

## Further Reading

- [BAIR Blog](https://bair.berkeley.edu/blog/) — Berkeley AI Research
- [Meta AI Research](https://ai.meta.com/research/) — FAIR publications
- [Google DeepMind](https://deepmind.google/research/) — research index
- [Physical Intelligence](https://www.physicalintelligence.company/) — π₀ and robot foundation models
- [Stanford Vision & Learning Lab (SVL)](https://svl.stanford.edu/) — vision + robotics
- [Oxford Visual Geometry Group](https://www.robots.ox.ac.uk/~vgg/) — VGGT, D4RT
- [World Labs](https://www.worldlabs.ai/) — Marble, Atlas, Martel and spatial-intelligence research
- [AMD Completes Acquisition of World Labs](https://ir.amd.com/news-events/press-releases/detail/1306/amd-completes-acquisition-of-world-labs) — press release, 16 Nov 2026
- [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) — open humanoid VLA releases (N1.5 → N1.7); [GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) project page
- [NVIDIA to acquire Hugging Face](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/) — announcement (Sept 2026); terms and timing in NVIDIA's [Form 8-K](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000078/nvda-20260902.htm)
- [AMI Labs raises $1.03B (SiliconANGLE)](https://siliconangle.com/2026/03/10/yann-lecuns-new-startup-ami-labs-raises-1-03b-train-world-models/) — seed round, Mar 2026
- [Physical Intelligence raises $1.5B at $20.6B (The Next Web)](https://thenextweb.com/news/physical-intelligence-1-5bn-20-6bn-valuation-pi1) — reported round and π1 launch, Dec 2026
- [Newton physics engine](https://github.com/newton-physics/newton) — Linux Foundation project initiated by Disney Research, Google DeepMind and NVIDIA
