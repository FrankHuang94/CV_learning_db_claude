# Key Venues in Computer Vision Research

> **Last Updated:** December 2026
> **Level:** Foundational
> **Related Sections:**
> - [PhD Study Guide](./04_phd_study_guide.md)
> - [Key Papers](./00_key_papers.md)
> - [Key Labs & Groups](./02_key_labs_and_groups.md)

> **🆕 December 2026 update:**
> - **CoRL 2026** (Austin): 687 of 2,094 submissions accepted (~33%), nearly 5,000 attendees. Best Paper: SuperMimic; Best Student Paper: RoboTTT (award results as reported by the tech press).
> - **NeurIPS 2026** (Sydney, Atlanta, Paris): 30,709 main-track submissions (+42%), 7,899 accepted (25.7%). The vision- and robotics-related awards are listed below.
> - **ECCV 2026 confirmed:** 10,473 submissions, 2,834 accepted (27.1%); Best Paper HKTex, honorable mentions LSRM and Poppy.
> - **New rules for the 2027 cycle:** submission caps, reciprocal-reviewer quotas, mandatory AI-use statements, and per-paper submission fees (ICML 2027: $20, paid to OpenReview).
> - Calendar rolled forward: the CVPR 2027, ICLR 2027 and RSS 2027 stage-1 deadlines have passed; **ICML 2027 (22 Jan)** and **ICCV 2027 (11 Mar)** are next. Corrected ICLR's acceptance rate (27.4% in 2026) and the RSS/CoRL home of RT-1 and Diffusion Policy.

> **October 2026 update:**
> - **CVPR 2026** (Denver, 3–7 June) set records: 16,092 submissions (+24% year on year), 4,089 accepted (~25.4%), and ~12,200 registrants. Best Paper went to D4RT and Best Student Paper to TRELLIS.2.
> - Recent results added: **ICCV 2025** (Honolulu; ~11.2k submissions, ~2.7k accepted; Marr Prize to BrickGPT) and **ECCV 2026** (Malmö; reported ~10.5k submissions, ~2.9k accepted; Best Paper to HKTex, Imperial).
> - New **upcoming-venue calendar**: CVPR 2027 Seattle (paper deadline mid-Nov 2026), ICLR 2027 San Francisco, ICCV 2027 Hong Kong, NeurIPS 2026 Sydney (with Atlanta and Paris satellites), CoRL 2026 Austin, RSS 2027 Athens (reported).
> - Venue comparison table refreshed with the latest acceptance figures. Papers With Code entry updated (sunset in July 2025; data archived on Hugging Face).

---

## Overview

Computer vision research is published across a tight cluster of highly competitive conferences and a small set of archival journals, with the field's center of gravity firmly on **conferences** rather than journals—a cultural inheritance from the fast-moving nature of the field where a 6–12 month journal cycle is often too slow. Understanding the venue landscape is essential for a PhD student: it determines where to submit, what to read, how to calibrate the novelty bar, and how to interpret a paper's pedigree. The three "vision-native" conferences (CVPR, ICCV, ECCV) anchor the field, the "learning" conferences (NeurIPS, ICLR, ICML) host the more theoretical and methodological work, and the robotics venues (CoRL, RSS, ICRA, IROS) have become essential as embodied AI rose to prominence (see [VLA Models](../06_robotics_and_embodied_ai/01_vla_models.md)).

Two structural facts shape the landscape. First, **acceptance rates are low and falling**—typically 20–27% for the top conferences amid exploding submission volumes—making publication highly competitive and reviewing quality variable. Second, **venue does not equal impact**: many of the most cited works (CLIP, SAM, Stable Diffusion) had outsized influence regardless of venue, and arXiv preprints increasingly set the agenda before formal publication. This file maps the major venues, their scope, selectivity, and the kind of work each rewards, to guide submission and reading strategy (see [PhD Study Guide](./04_phd_study_guide.md)).

---

## Vision-Native Conferences

- **CVPR** (IEEE/CVF Conference on Computer Vision and Pattern Recognition) — the flagship, held annually in June. The largest and most influential CV venue; broad scope; ~22–27% acceptance with thousands of papers. Hosts the most workshops, tutorials, and challenges. CVPR 2026 (Denver) received 16,092 submissions, more than double the volume of five years earlier, and accepted 4,089 (~25.4%). CVPR 2027 is in Seattle (20–24 June 2027; main conference 22–24 June); its paper deadline was 16 Nov 2026.
- **ICCV** (International Conference on Computer Vision) — biennial (odd years), the premier international CV conference alongside CVPR; comparable selectivity and prestige. Home of the Marr Prize (best paper). ICCV 2025 (Honolulu, Oct 2025) accepted ~2.7k of ~11.2k submissions (~24%). ICCV 2027 is at the Hong Kong Convention and Exhibition Centre (2–8 Oct 2027; main conference 5–7 Oct), with papers due 11 Mar 2027.
- **ECCV** (European Conference on Computer Vision) — biennial (even years), the European counterpart; slightly more theory-friendly reputation; Springer LNCS proceedings. ECCV 2026 was held in Malmö, Sweden (8–12 Sept 2026; main conference 10–12 Sept), with 10,473 valid submissions, 2,834 acceptances (27.1%) and 163 orals.

Together CVPR/ICCV/ECCV form the "big three" and publish the bulk of canonical CV work.

## Machine-Learning Conferences

- **NeurIPS** — the largest ML venue; hosts learning-theoretic, generative, and foundational work, plus a large **Evaluations & Datasets** track (the former Datasets & Benchmarks track, renamed in 2026 to recognise evaluation methodology as research in its own right). Note: NeurIPS reviewing/format conventions evolve year to year. NeurIPS has become **multi-site**: 2025 ran in San Diego and Mexico City, and 2026 in Sydney (8–10 Dec), Atlanta and Paris (both 9–11 Dec). In 2026 the main track accepted 7,899 of 30,709 submissions (25.7%; 112 orals) and the Evaluations & Datasets track 970 of 3,757 (25.8%).
- **ICLR** — focused on representation learning and deep learning; fully open-review (OpenReview); fast-moving, favors methods and empirical insight. ICLR 2026 was held in Rio de Janeiro (April 2026) and accepted 5,355 of 19,525 valid submissions (27.4%). ICLR 2027 is in San Francisco (26–30 April 2027); decisions were due on 16 Dec 2026. Its official statistics are not out yet; an independent preprint counts 40,458 reviewed papers, about twice the 2026 volume ([arXiv 2611.40199](https://arxiv.org/abs/2611.40199)).
- **ICML** — broad ML theory and methods; strong for optimization, generative models, and learning theory. ICML 2026 was held in Seoul (July 2026). ICML 2027 is in Rio de Janeiro (31 July–6 Aug 2027), with papers due 22 Jan 2027, a new two-stage review and a $20 submission fee.

Vision work with a strong learning/methodology contribution (ViT, MAE, diffusion theory) often targets these.

## Robotics & Graphics Venues

- **CoRL** (Conference on Robot Learning) — the premier robot-learning venue; home of RT-2 and OpenVLA (see [VLA Models](../06_robotics_and_embodied_ai/01_vla_models.md)). CoRL 2025 was in Seoul (Sept 2025). CoRL 2026 (Austin, Texas, 9–12 Nov 2026) accepted 687 of 2,094 submissions (~33%), with only 21 orals and nearly 5,000 attendees; Chinese tech press puts the 2025 submission count at 737, so volume almost tripled in a year. CoRL 2027 dates had not been announced as of late December.
- **RSS** (Robotics: Science and Systems) — single-track, highly selective; systems + theory; home of RT-1, Diffusion Policy, ALOHA, UMI, DROID. RSS 2026 was in Sydney (13–17 July 2026). RSS 2027 is in Athens (6–11 July 2027) and uses a staged submission: a 6-page extended abstract (closed 4 Dec 2026), two decision rounds in February, then the final paper on 16 April 2027 for the authors who are invited to continue.
- **ICRA / IROS** — large IEEE robotics conferences; broad robotics scope including perception and manipulation.
- **SIGGRAPH / SIGGRAPH Asia** — premier graphics venues; home of 3D Gaussian Splatting and rendering/generation work (see [Gaussian Splatting](../04_3d_vision_and_scene/02_gaussian_splatting.md)).

## Archival Journals

- **TPAMI** (IEEE Transactions on Pattern Analysis and Machine Intelligence) — the most prestigious CV journal; extended/definitive versions, surveys, rigorous evaluation.
- **IJCV** (International Journal of Computer Vision) — Springer; comparable prestige; longer-form contributions.
- **JMLR**, **TMLR** — machine-learning journals; TMLR (Transactions on Machine Learning Research) is increasingly used for solid contributions without the novelty-bar pressure of conferences (DINOv2, CoCa appeared in TMLR).

---

## Venue Comparison

| Venue | Type | Cadence | Approx. acceptance | Best for |
|-------|------|---------|--------------------|----------|
| CVPR | Conf | Annual (Jun) | ~22–27% (2026: 25.4% of 16,092) | Broad CV, flagship |
| ICCV | Conf | Biennial (odd) | ~24–26% (2025: ~2.7k of ~11.2k) | Broad CV, international |
| ECCV | Conf | Biennial (even) | ~25–28% (2026: 27.1% of 10,473) | CV, theory-leaning |
| NeurIPS | Conf | Annual (Dec; multi-site since 2025) | ~25% (2026: 25.7% of 30,709) | Learning, generative, datasets |
| ICLR | Conf | Annual (Apr/May) | ~27–32% (2026: 27.4% of 19,525) | Representation/deep learning |
| ICML | Conf | Annual (Jul) | ~26% | ML theory & methods |
| CoRL | Conf | Annual (autumn) | ~30–35% (2026: 32.8% of 2,094) | Robot learning |
| RSS | Conf | Annual | ~25–30% | Robotics systems, single-track |
| TPAMI | Journal | Rolling | n/a (rigorous) | Definitive/survey |

*Acceptance rates are approximate and vary year to year.*

---

## Recent Awards (2025–2026)

| Venue | Award | Paper | Affiliation |
|-------|-------|-------|-------------|
| CVPR 2025 (Nashville) | Best Paper | VGGT: Visual Geometry Grounded Transformer | Oxford VGG / Meta |
| ICCV 2025 (Honolulu) | Best Paper (Marr Prize) | Generating Physically Stable and Buildable Brick Structures from Text (BrickGPT) | CMU |
| ICCV 2025 | Best Student Paper | FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models | Technion |
| ICCV 2025 | Best Paper Hon. Mentions | Spatially-Varying Autofocus; RayZer: A Self-supervised Large View Synthesis Model | CMU (autofocus); multi-institution (RayZer) |
| NeurIPS 2025 | Test of Time | Faster R-CNN (Ren, He, Girshick, Sun, 2015) | Microsoft Research (at the time) |
| ICLR 2026 (Rio de Janeiro) | Test of Time | DCGAN (Radford, Metz, Chintala, ICLR 2016), alongside the DDPG paper | indico Research / Facebook AI Research (at the time) |
| CVPR 2026 (Denver) | Best Paper | Efficiently Reconstructing Dynamic Scenes One D4RT at a Time | Google DeepMind / Oxford VGG / UCL |
| CVPR 2026 | Best Student Paper | Native and Compact Structured Latents for 3D Generation (TRELLIS.2) | Tsinghua / Microsoft / USTC |
| CVPR 2026 | Best Paper Hon. Mentions | NitroGen (open gaming-agent foundation model); SAM 3D: 3Dfy Anything in Images | NVIDIA et al.; Meta |
| ICML 2026 (Seoul) | Outstanding Paper Hon. Mention (vision-related) | Motion Attribution for Video Generation (Motive) | NVIDIA et al. |
| ECCV 2026 (Malmö) | Best Paper | Heat Kernel Textures: the Geodesic Gaussians That Do Not Splat | Imperial College London |
| ECCV 2026 | Best Paper Hon. Mentions | LSRM: High-Fidelity Object-Centric Reconstruction via Scaled Context Windows; Poppy: Polarization-Based Plug-and-Play Guidance for Enhancing Surface Normal Estimation | Meta Reality Labs Research; Stony Brook |
| CoRL 2026 (Austin) | Best Paper | SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model | UC Berkeley |
| CoRL 2026 | Best Student Paper | RoboTTT: Context Scaling for Robot Policies | NVIDIA / Stanford / UT Austin |
| NeurIPS 2026 | Best Papers (vision-related, two of four) | Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds; Targeted Review for AI-Assisted Biodiversity Surveys (camera traps) | Cayco-Gajic, Pellegrino; Haucke, Harrell, Kay, Clapp, Beery |
| NeurIPS 2026 | Evaluations & Datasets Track | Best Paper: MOVEBENCH (wildlife movement forecasting); runner-up (robotics): HABIT human-aware manipulation dataset | Kay et al.; Song et al. |
| NeurIPS 2026 | Test of Time | Equality of Opportunity in Supervised Learning (2016) | Hardt, Price, Srebro |

Three trends are visible in the 2025–2026 awards: **feed-forward 3D/4D reconstruction** (VGGT, D4RT, LSRM), **3D generation and representation** (TRELLIS.2, SAM 3D, BrickGPT, HKTex), and **efficiency and long context in robot learning** (SuperMimic, RoboTTT). See [Key Papers](./00_key_papers.md) for the watch list.

## Upcoming Venues (as of late December 2026)

| Venue | Dates | Location | Key deadline (verify on the official site) |
|-------|-------|----------|--------------------------------------------|
| ICLR 2027 | 26–30 Apr 2027 (main 26–28) | San Francisco, USA | Submission closed 25 Sept 2026; decisions 16 Dec 2026; workshop papers ~1 Feb 2027 |
| CVPR 2027 | 20–24 Jun 2027 (main 22–24) | Seattle, USA | Submission closed 16 Nov 2026; reviews and rebuttal 25 Jan–1 Feb; decisions 25 Feb 2027 |
| RSS 2027 | 6–11 Jul 2027 | Athens, Greece | Extended abstract closed 4 Dec 2026; final paper 16 Apr; notification 30 Apr 2027 |
| ICML 2027 | 31 Jul–6 Aug 2027 (main 2–4 Aug) | Rio de Janeiro, Brazil | **Abstract 14 Jan, paper 22 Jan 2027**; $20 fee due by 28 Jan |
| ICCV 2027 | 2–8 Oct 2027 (main 5–7) | Hong Kong | **Paper enrollment 4 Mar, paper 11 Mar 2027**; decisions 9 Jun 2027 |
| NeurIPS 2027 | TBA | TBA | TBA (the 2026 deadline was in early May) |
| CoRL 2027 | TBA | TBA | TBA (the 2026 deadline was in late May) |

*Checked on 29 Dec 2026 against the official CVPR, ICCV, ICLR, ICML and RSS pages, plus the CVF upcoming-conference list. Deadlines are anywhere-on-earth. Official calls for papers take precedence.*

### Submission Rules That Changed for 2027

- **Per-author caps.** CVPR 2027 desk-rejects anything beyond 25 papers per author; ICLR 2027 and ICML 2027 cap authors at 20.
- **Reciprocal-reviewer quota.** At all three venues an author may appear on at most *one* paper that has no co-author eligible to review (roughly, someone with a prior main-track paper at a recognised venue). First-time authors therefore need an experienced co-author, or must choose their single submission carefully.
- **AI-use statements.** CVPR 2027 desk-rejects papers without an LLM Usage Statement, even if the statement only says that no tools were used. ICML 2027 also requires an AI disclosure.
- **Conference-side LLMs.** CVPR 2027 uses approved LLM tools inside OpenReview for parts of the process, without a per-paper opt-out; the conference states that LLMs will not score papers or decide acceptance. NeurIPS 2026 ran a randomised opt-in trial of AI-assisted reviewing (5,836 submissions, 11,115 reviews).
- **Fees.** OpenReview announced on 15 Dec 2026 that it is moving to per-submission funding. ICML 2027 is the first to apply it ($20 per paper, with waivers or a $10 rate for authors from lower-income countries); NeurIPS has said it will announce how its 2027 fee is paid.
- **Early rejection.** ICML 2027 lets area chairs reject clearly unready papers before full review.

---

## Pros & Cons (Conference vs. Journal)

| Aspect | Conference | Journal |
|--------|-----------|---------|
| Speed | Fast (months); fits CV's pace | Slow (often >1 year) |
| Prestige | Primary currency in CV | High for TPAMI/IJCV; secondary overall |
| Review | Variable quality; rebuttal phase | More thorough, multiple revision rounds |
| Length/depth | Page-limited | Room for full detail, ablations, surveys |

---

## Open Problems & Research Gaps (meta)

- **Reviewing scalability.** Exploding submission volumes strain reviewer quality and consistency. CVPR submissions more than doubled in five years (16,092 in 2026), NeurIPS grew 42% in one year, and venues now require authors to serve as reviewers. Rules on LLM use are hard to enforce: in ICML 2026's own survey, 22.5% of reviewers assigned to the no-LLM policy admitted using one.
- **Review confidentiality.** An OpenReview API bug, reported on 27 Nov 2025, let attackers scrape author and reviewer identities for more than 10,000 ICLR 2026 submissions (about 45%). ICLR reverted review scores to their pre-discussion state and reassigned area chairs after reports of harassment and attempted collusion. It showed how fragile double-blind infrastructure is.
- **Geographic access.** Multi-site conferences (NeurIPS 2025 in San Diego and Mexico City; NeurIPS 2026 in Sydney, Atlanta and Paris) respond to visa and travel barriers, but they fragment the community.
- **Compute access.** CVPR 2026's mandatory compute disclosures (16,034 papers) show accepted papers reporting a median of 4 GPUs and 2,000 development hours, against 2 GPUs and 1,200 hours for rejected ones. The data are self-reported and correlational.
- **arXiv vs. peer review.** Preprints increasingly set the agenda before/without formal review, raising questions about quality control.
- **Reproducibility.** Inconsistent code/data release despite improving norms (see [Software Tools](./03_software_tools.md)).
- **Novelty bias.** Conferences reward novelty over rigor/replication; negative results are under-published.
- **Venue inflation.** Pressure to publish at "big three" distorts incentives and timelines.
- **Benchmark saturation.** Leaderboard chasing on saturated datasets crowds out problem-finding.

---

## Further Reading

- [CVF Open Access](https://openaccess.thecvf.com/) — free CVPR/ICCV/ECCV proceedings
- [OpenReview](https://openreview.net/) — ICLR/NeurIPS reviews and submissions
- [Papers With Code archive](https://huggingface.co/datasets/pwc-archive/evaluation-tables) — the original site was sunset in July 2025; its data dumps (papers, code links, evaluation tables) are archived on Hugging Face
- [PMLR](https://proceedings.mlr.press/) — ICML/CoRL/AISTATS proceedings
- [Robotics Proceedings (RSS)](https://www.roboticsproceedings.org/) — RSS archive
- [CVPR 2026 closing release](https://cvpr.thecvf.com/Conferences/2026/News/Closing) — 2026 statistics and awards
- [CVPR 2026 Compute Report](https://computereport.github.io/cvpr2026/) — GPU access versus acceptance (Oct 2026)
- [CVPR 2027 Author Guidelines](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) and [dates](https://cvpr.thecvf.com/Conferences/2027/Dates) — caps, LLM policy, desk-rejection list
- [ECCV 2026 awards](https://eccv.ecva.net/virtual/2026/awards_detail) and [Imperial's announcement](https://www.imperial.ac.uk/news/articles/engineering/computing/2026/) — HKTex, LSRM, Poppy
- [NeurIPS 2026 Best Papers](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) and [main-track review statistics](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-main-track-review-process/)
- [UT Austin on CoRL 2026](https://www.cs.utexas.edu/news/2026/ut-computer-science-puts-austin-center-global-robotics-corl-2026) — attendance and acceptance figures
- [ICML 2027 peer-review policies](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/) and [submission fees](https://blog.icml.cc/2026/12/15/introducing-icml-submission-fees/)
- [CVF upcoming conferences](https://www.thecvf.com/?cat=2) — official CVPR/ICCV/WACV dates and locations
- [ccf-deadlines](https://github.com/ccfddl/ccf-deadlines) and [Hugging Face AI Deadlines](https://huggingface.co/spaces/huggingface/ai-deadlines) — community-maintained deadline trackers
