# PhD Study Guide for Computer Vision Research

> **Last Updated:** December 2026
> **Level:** Foundational
> **Related Sections:** [Key Venues](./01_key_venues.md) · [Key Papers](./00_key_papers.md) · [Software Tools](./03_software_tools.md) · [Research Frontier 2024–2026](../12_research_frontier_2024_2026/00_overview_latest.md)

> **🆕 December 2026 update:**
> - **Planning for 2027:** CVPR 2027 and RSS 2027 stage-1 submissions have closed. The next deadlines are ICML 2027 (22 Jan) and ICCV 2027 (11 Mar). New rules on submission caps, reciprocal reviewers, AI-use statements and fees change what a first-time author can submit.
> - **Rebuttal and code-release advice corrected.** CVPR 2027 tells authors *not* to add new experimental results to the one-page rebuttal unless reviewers ask, and forbids external links; anonymised code belongs in the supplementary material. Rules differ at ICLR, ICML and NeurIPS.
> - **"Staying current"** now covers world action models (GR00T 2, FLUX 3 Action, Praxis-1), π1, SuperMimic and RoboTTT, and Genie 4. Sora 2 is marked as discontinued.
> - **Affiliations:** Fei-Fei Li is Chief Scientist at AMD; Kaiming He is tenured at MIT and part-time at Google DeepMind; Ross Girshick left Ai2 to co-found Vercept (acquired in early 2026).
> - **Errors fixed:** "Vision Transformers Need Registers" appeared at ICLR 2024 (not NeurIPS), arXiv's daily deadline, MLSS dates, and several social-media handles that could not be confirmed.

> **October 2026 update:**
> - **Venue logistics refreshed:** CVPR 2026 statistics (16,092 submissions, 25.4% acceptance), the ECCV 2026 outcome (Malmö), and the upcoming cycle: CVPR 2027 Seattle (deadline ~mid-Nov 2026), ICLR 2027 San Francisco, ICCV 2027 Hong Kong, NeurIPS 2026 Sydney (+ Atlanta and Paris satellites), CoRL 2026 Austin.
> - **"Staying current"** now covers the 2025–2026 shifts: SAM 3 and DINOv3, feed-forward 3D/4D reconstruction (VGGT → D4RT), open 3D generation (TRELLIS.2, SAM 3D), Genie 3, and RL-refined VLAs (π\*₀.₆, GR00T N1.7 with human-video pretraining).
> - **People and affiliations corrected:** Kaiming He has been at MIT since 2024, and Yann LeCun left Meta to found AMI Labs.
> - Tool notes updated (Trackio, W&B under CoreWeave, the Papers With Code sunset), and a review-integrity note added (Nov 2025 OpenReview reviewer-identity exposure).

---

## Overview

A PhD in computer vision is not a straight line from courses to papers to degree. It is an iterative process of building taste — the ability to distinguish between work that matters and work that merely executes — and then developing the technical fluency to pursue the problems you care about. Most students arrive capable of implementing ideas from papers but uncertain how to generate their own. The gap between consumer and producer of research is the central challenge of a PhD, and closing it requires deliberate habits around reading, writing, problem selection, and community engagement that are rarely taught explicitly.

This guide is a practical reference for that transition. It covers the mechanics of reading and critiquing papers, the harder craft of identifying good research directions, and the logistics of publishing in a field where the state of the art can shift within a month. It also addresses the community infrastructure of computer vision: which venues matter and why, who to follow, where to go to learn, and how to build a presence as the field becomes increasingly aware of open-source as a form of scientific communication.

The guide is written for computer vision specifically but draws on broader research methodology literature — Keshav's three-pass reading method, Hamming's "You and Your Research" talk on problem selection, Andrej Karpathy's PhD survival notes, and Chris Olah's writing on research taste. These sources are referenced throughout rather than summarized in isolation, because the goal is to show how they apply to the specific rhythms of CV research in 2024–2026 (updated through December 2026): a moment when the field is advancing faster than annual conference cycles, when the most important papers sometimes appear on arXiv weeks before any review, and when the clearest signal of a research group's impact is often a GitHub repository rather than a citation count.

---

## 1. How to Read Papers

### The Three-Pass Method

S. Keshav's paper "How to Read a Paper" (ACM SIGCOMM Computer Communication Review, 37(3):83–84, 2007; freely available at [dl.acm.org/doi/10.1145/1273445.1273458](https://dl.acm.org/doi/10.1145/1273445.1273458)) describes a three-pass method that remains the best practical framework for the volume and density of CV literature.

**First pass (5–10 minutes):** Read the title, abstract, introduction, section headings, and conclusion. Ignore figures, proofs, and implementation details. The goal is to answer five questions: (1) category — is this a new architecture, a new dataset, a new task formulation, a systems paper? (2) context — which prior work does it build on? (3) correctness — do the assumptions seem plausible? (4) contributions — what does the paper claim to add? (5) clarity — is it written well enough to warrant a second pass? In a fast-moving field, the first pass alone is sufficient for most papers on your reading list. Do it every morning with the previous day's relevant arXiv submissions.

**Second pass (up to one hour):** Read the paper carefully, but skip dense derivations. Pay attention to figures — in computer vision, a good figure conveys the key insight in five seconds; a bad figure signals that the authors have not yet understood their own contribution. Annotate: underline claims you cannot verify, circle undefined notation, note wherever a design choice seems arbitrary. By the end you should be able to summarize the paper's one central claim and its experimental support in two sentences.

**Third pass (several hours):** Attempt to virtually re-implement the paper from scratch: what data would you collect, what baseline would you start from, what ablation would you run first? This is the pass that builds genuine technical understanding. For the papers that will form the core of your related work — typically 10–20 per project — the third pass is non-negotiable.

### Building Intuition vs. Technical Understanding

Many PhD students spend too much time in second-pass reading and not enough time in third-pass doing. The mental model you need for research is not the ability to reproduce a paper's proof, but the ability to predict what will happen when you change a design choice. That predictive intuition only comes from implementing. Within your first year, replicate at least one significant result — not using a released checkpoint, but training from scratch (or near-scratch) on the same data. The experience of watching validation loss curves, diagnosing training instabilities, and finding that the paper omitted a crucial implementation detail is worth more than reading fifty papers in second-pass mode.

Good CV papers have two layers: the surface claim (e.g., "our method achieves X% on benchmark Y") and the structural insight (e.g., "spatial attention at high resolution requires local windows or the memory cost is prohibitive"). The surface claim becomes stale within a year; the structural insight survives. Train yourself to extract the insight by asking: "If I forget the numbers, what do I still know that I did not know before?"

### Organizing What You Read

Use [Zotero](https://www.zotero.org/) (free, open-source) for bibliography management. The Zotero browser extension saves PDF metadata in one click. For the note layer, write one paragraph per paper after your second pass: the contribution, the key insight, the limitations, and one question the paper leaves open. That paragraph is what you will actually use when writing your related work section — not the paper itself.

---

## 2. Identifying Good Research Problems

### Derivative vs. Paradigm-Shifting Work

Richard Hamming's 1986 Bell Labs talk "You and Your Research" (transcript at [cs.virginia.edu/~robins/YouAndYourResearch.html](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)) poses the question that should haunt every PhD student: "What are the most important problems in your field, and why aren't you working on them?" Most research is derivative: it applies an existing technique to a new domain, swaps one component of a known architecture, or benchmarks a method on a new dataset. Derivative work is necessary — science progresses incrementally — but it rarely produces the papers that define a career or a field. Paradigm-shifting work changes the vocabulary of the field: it introduces a new task framing, a new architecture family, or a new training regime that makes a class of prior methods obsolete.

The distinction between the two is not always obvious in advance. Residual connections looked like a minor implementation trick; they turned out to restructure how depth could be traded for expressivity. Vision Transformers were initially dismissed as "not better than CNNs for vision"; they became the dominant paradigm. The clearest retrospective marker of paradigm-shifting work is that it enables things that were literally impossible before, not merely better on existing benchmarks.

### The "Taste" Question

Chris Olah's essay "Research Taste Exercises" ([colah.github.io/notes/taste/](https://colah.github.io/notes/taste/)) frames taste as a trainable skill: the ability to tell whether a research problem is interesting versus merely tractable. Tractable problems are everywhere — the literature is full of gaps that could be filled. Interesting problems are those where the answer, whatever it turns out to be, would force a conceptual update on how we think about vision, learning, or intelligence.

Practical test: imagine writing the paper. If the paper could be titled "X Method Applied to Y Problem" and the main contribution is the application, it is likely tractable but not interesting. If the paper would require inventing a new section heading in a survey to place it, it is more likely interesting. Another test due to Andrej Karpathy (in his 2016 PhD survival guide at [karpathy.github.io/2016/09/07/phd/](http://karpathy.github.io/2016/09/07/phd/)): the best research problems are ones your advisor has not thought of yet. If your contribution is implementing your advisor's idea better than their previous student, you are executing, not researching.

### Finding Gaps

In computer vision, the most productive way to find gaps is to look for *inconsistencies between what a model claims to understand and what it demonstrably fails at*. Every new benchmark reveals a gap: MME, MMMU, and RealWorldQA all exposed that strong zero-shot CLIP performance on ImageNet classification does not transfer to spatial reasoning, object counting, or fine-grained attribute discrimination. Each such inconsistency is a candidate research problem.

A second productive approach is to follow what the best robotics and autonomy groups are actually deploying: when practitioners abandon an approach that the academic community still treats as unsolved, that abandonment contains information. Conversely, when practitioners report that a problem thought to be solved in the lab fails in deployment, that is a gap. The gap between lab SOTA and real-world deployment is arguably the defining gap of 2024–2026 vision research (see [Research Frontier Overview](../12_research_frontier_2024_2026/00_overview_latest.md)).

---

## 3. Research Taste: Interesting vs. Incremental

A useful heuristic: reviewers and area chairs reward papers that (a) identify a problem that was not previously recognized, (b) provide an explanation — not just an empirical demonstration — for why a method works, and (c) suggest what to do next. Incremental papers typically offer a better number and little on any of the three. First impressions matter most: a large-scale analysis of ICLR 2024–2025 reviews ([arxiv.org/abs/2511.15462](https://arxiv.org/abs/2511.15462)) found that initial scores and co-reviewers' ratings are the strongest predictors of score changes during the rebuttal.

In CV specifically, "incremental" almost always means one of: (1) a new backbone swap (replacing ResNet with ViT in a two-stage detector and claiming it as a contribution), (2) a dataset that is essentially a harder version of an existing dataset with no new annotations beyond difficulty, or (3) an ablation published as a full paper. By contrast, papers that *explain* a phenomenon — why dense prediction benefits from register tokens in ViT (Darcet et al., arXiv 2023; ICLR 2024), why training on synthetic data from a world model does not transfer the way you expect (a still-open question in 2025–2026) — have lasting value.

The conference program committees have become more explicit about this since 2024. NeurIPS 2026 introduced **contribution types** (for example "use-inspired" or "concept and feasibility"), each with its own review criteria, and ICML 2027 adopts a similar list that includes negative results. NeurIPS 2026 also asked area chairs for an *initial meta-review* before the author response, so authors know which concerns will decide the paper. Choose the contribution type early and write to its criteria. Understanding these norms is part of doing good work, not separate from it.

The 2025–2026 award winners are a useful taste calibration. The CVPR 2025 Best Paper (VGGT) and CVPR 2026 Best Paper (D4RT) both *removed* pipeline stages (iterative SfM, separate depth/tracking/pose models) instead of adding components. The ECCV 2026 Best Paper (Heat Kernel Textures) replaced a decades-old convention (UV unwrapping) with a cleaner geometric primitive. The NeurIPS 2025 Best Paper on diffusion memorization *explained* a phenomenon rather than improving a benchmark. The CoRL 2026 Best Paper (SuperMimic) replaced cluster-scale reinforcement learning with three hours on one GPU, and HKTex's authors note that they worked with a single consumer-grade GPU. Simplification, explanation and efficiency are what committees reward (see [Key Papers](./00_key_papers.md#watch-list-20252026-award-winners--likely-canon-additions)).

---

## 4. Conference vs. Journal Strategy

### The Main Venues

For CV PhD students, the primary publishing venues form a clear hierarchy:

**Top CV conferences (CVPR / ICCV / ECCV):** CVPR is the highest-volume, highest-impact venue; Google Scholar ranks it second overall across all academic fields by h5-index. CVPR 2026 (Denver) received 16,092 submissions and accepted 4,089 (~25.4%). CVPR 2027 (Seattle, 20–24 June 2027) closed on 16 November 2026; reviews and the rebuttal run from 25 January to 1 February, with decisions on 25 February 2027. The next vision deadline is ICCV 2027 (Hong Kong, 2–8 Oct 2027): enrollment by 4 March, papers by 11 March. ICCV (odd years) and ECCV (even years; ECCV 2026 in Malmö accepted 2,834 of 10,473 submissions, 27.1%) are comparably prestigious with similar acceptance rates. Orals are rare: 163 at ECCV 2026, about 1.6% of submissions. These venues have 3–4 month cycles from submission to acceptance notification, with an author rebuttal period (typically one week) in between. **Read the rebuttal rules.** CVPR 2027 allows one anonymous page, without links; it tells authors not to include new contributions or experimental results, especially when reviewers did not ask for them, and tells reviewers not to request significant new experiments. Use the page to correct factual misreadings and to answer the single most substantive objection from evidence already in the paper or supplement, not to defend every peripheral comment.

**Learning-heavy work (NeurIPS / ICLR / ICML):** If your CV contribution is architecturally or theoretically heavy — new training objectives, new attention mechanisms, scaling analyses, theoretical convergence guarantees — NeurIPS, ICLR, and ICML are appropriate co-targets. The review culture is somewhat more theoretical and the PC is more comfortable with negative results. ICLR in particular has a fully open review system on OpenReview, which means reviews are public after the decision. Rebuttal formats change almost every year, so check the current author FAQ before each cycle. Three developments matter for planning. NeurIPS is now **multi-site** (2025: San Diego + Mexico City; 2026: Sydney, Atlanta and Paris), so check which site your visa situation allows. In November 2025 an OpenReview vulnerability exposed the identities behind more than 10,000 ICLR 2026 submissions, a reminder that double-blind review depends on fragile infrastructure. And volumes keep rising: NeurIPS 2026 handled 30,709 main-track submissions (25.7% accepted). ICLR 2027 (San Francisco, 26–30 April 2027) released its decisions in mid-December 2026. The next deadline is **ICML 2027** (Rio de Janeiro, 31 July–6 August 2027): abstract by 14 January, paper by 22 January.

**New constraints in the 2027 cycle.** CVPR 2027 caps authors at 25 submissions, ICLR and ICML 2027 at 20. More important for a new PhD student, all three allow an author at most *one* paper without a co-author who qualifies as a reciprocal reviewer (someone with a recognised main-track publication). CVPR 2027 desk-rejects papers that lack an LLM Usage Statement, and ICML 2027 charges $20 per submission, with waivers for low-income countries. See [Key Venues](./01_key_venues.md) for the full list.

**Robotics-first work (CoRL / RSS):** For work in embodied AI, VLA models, or robot manipulation, Conference on Robot Learning (CoRL 2026, Austin, Nov 2026: 687 of 2,094 submissions accepted; the 2027 deadline is not announced, but the 2026 one was in late May) and Robotics: Science and Systems (RSS 2027 is in Athens, 6–11 July 2027; its extended-abstract stage closed on 4 December 2026) are the right primary targets. These communities evaluate contributions differently from pure CV — they care heavily about real robot experiments, sim-to-real transfer, and deployment practicality. A paper accepted at RSS with compelling robot results will often be more influential in the robotics community than the same paper published at CVPR.

**Journals (TPAMI / IJCV):** IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI, impact factor approximately 20.8) and International Journal of Computer Vision (IJCV, impact factor approximately 11.6) are the prestige journals for CV. In practice, journal submissions are used for: (1) extended versions of conference papers with substantial new content (typically +30% new material), (2) survey papers, and (3) work that requires more pages than a conference format allows. Review cycles are 3–6 months per round. Do not plan your PhD timeline around TPAMI acceptances as primary outputs; use conferences for cadence and journals for consolidation.

### The Rebuttal

Write your rebuttal assuming the reviewer will spend ten minutes on it. Lead with what you did, not with what they misunderstood. Where the venue permits new results (or the reviewer explicitly asked for them), "We ran the ablation the reviewer requested; results in Table R1 show that removing component X drops performance by 3.2 pp, confirming its importance" is actionable. "We believe the reviewer misread our method" is not. For borderline papers, the area chair reads the rebuttal to decide whether to upgrade a weak accept to accept; give them a clear reason to do so.

---

## 5. Open Source as Research Currency

Releasing code, models, and datasets is no longer optional for CV research with empirical claims. Since roughly 2021, the community has converged on an expectation that any paper claiming a new SOTA result will have an associated public repository, and that any new dataset paper will include a download link. Papers Without Code — the inverse of [Papers With Code](https://paperswithcode.com) (Meta sunset the original site in July 2025; its data dumps are archived on Hugging Face as `pwc-archive`, and Hugging Face's Trending Papers now fills much of its discovery role) — are increasingly penalized at review.

Practically: have the code ready before submission, not after acceptance. During review, put an anonymized archive in the supplementary material rather than a link: CVPR 2027 encourages (but does not require) code upload there and rejects papers whose external links expand the submission. Publish the repository when the paper is public. Releasing a clean, documented repository consistently generates more long-term citation traffic than the paper alone.

**What to release:**
- Model weights (on [Hugging Face Hub](https://huggingface.co/) — the standard distribution channel for CV model weights as of 2024–2026).
- Training code with a reproducibility script that achieves within 0.5% of your reported number.
- Evaluation code that runs on standard benchmarks without manual setup.
- A model card describing training data, intended use, known failure modes, and compute requirements.

For dataset releases, the community standard has converged on Hugging Face Datasets for small-to-medium datasets and AWS/GCS public buckets for large ones. Include a datasheet (following Gebru et al., 2018) as part of the release.

---

## 6. Tools

### Experiment Tracking

[Weights & Biases (W&B)](https://wandb.ai) is the dominant experiment tracking tool for CV research as of 2026 (the company was acquired by CoreWeave in 2025; the product and academic plans continue). It provides run logging, hyperparameter sweep management (Sweeps), artifact versioning, and collaborative dashboards. The free tier is sufficient for individual PhD students. For teams or large sweeps, the academic plan is available. Hugging Face released [Trackio](https://huggingface.co/docs/trackio) in 2025 as a lightweight, open-source, local-first alternative native to the Hub with a W&B-style API — useful for small experiments where W&B's overhead is not warranted.

### Paper Discovery

- **[arXiv](https://arxiv.org/) (cs.CV, cs.RO, cs.LG, cs.AI):** The primary distribution channel for CV preprints. Subscribe to the daily email digest for cs.CV. The cutoff is 14:00 US Eastern time on weekdays, and new papers are announced at 20:00 Eastern, Sunday to Thursday.
- **[arXiv-sanity-lite](https://arxiv-sanity-lite.com/):** Andrej Karpathy's SVM+TF-IDF recommendation tool, rewritten as a lightweight personal recommender. Tag papers you like; it surfaces similar new papers. Run locally or use the hosted instance.
- **[Semantic Scholar](https://www.semanticscholar.org/):** AI-assisted literature search with citation graph, author disambiguation, and an API for programmatic access to 200M+ papers. Better than Google Scholar for finding all versions of a preprint and for citation context.
- **[Connected Papers](https://www.connectedpapers.com/):** Builds a force-directed visual graph of papers related to a seed paper, using Semantic Scholar as its backend. Excellent for mapping an unfamiliar subfield quickly. Free tier allows two graphs per month; paid tier is unrestricted.
- **[Hugging Face Daily Papers](https://huggingface.co/papers/trending):** Community-curated arXiv highlights, updated daily. Better signal-to-noise than raw arXiv for identifying which preprints are drawing community attention.

### Reference Management

[Zotero](https://www.zotero.org/) (free, open-source) with the Better BibTeX plugin for clean `.bib` export is the standard choice. The browser extension saves PDFs and metadata in one click. Use collections for per-project organization and tags for cross-project themes (e.g., "3DGS", "VLA", "benchmark"). Sync via Zotero's free 300MB cloud or self-host WebDAV for larger libraries. Avoid Mendeley (owned by Elsevier; privacy concerns). Note that the Better Notes plugin adds structured annotation workflows inside Zotero, useful for building per-paper summaries.

### Code and Compute

- **[Hugging Face Hub](https://huggingface.co/):** Model weights, datasets, and Spaces (demo hosting). The standard distribution channel for open CV models.
- **GitHub + Git LFS:** For code versioning and large file storage. Tag your code at submission time to produce a permanent snapshot that matches the paper.
- **[W&B Artifacts](https://docs.wandb.ai/guides/artifacts):** For versioning intermediate training checkpoints and evaluation results.

---

## 7. Writing

### Structure That Works

The best CV papers have a single, well-stated problem in the abstract and introduction, and every subsequent section exists to support the answer. Write the abstract last; write the introduction second-to-last. The introduction's job is to (1) convince the reader the problem is real and important, (2) explain why prior work does not solve it, and (3) preview your contribution and its evidence. Every sentence in the introduction should be doing one of those three things.

**Related work:** Do not write related work as a catalog of who did what. Write it as a narrative that places your contribution in context. For each cluster of prior work, explain what they collectively got right and what gap they collectively left open — and make the gap your paper's contribution. Use [Semantic Scholar](https://www.semanticscholar.org/) and [Connected Papers](https://www.connectedpapers.com/) to ensure completeness.

**Ablation studies:** Design ablations before you run the main experiments, not after. An ablation answers: "What is the evidence that each component of my method is necessary?" Good ablations are minimal — remove one thing at a time — and the components they test are the same ones claimed in the contribution. Reviewers check whether the ablation table actually supports the claims in the abstract; an ablation that was added post-hoc to pass review is usually detectable.

**Figures:** In CV papers, the first figure is critical. It should convey your problem setup and the key result in one glance — ideally a side-by-side showing what prior work produces versus what your method produces on a representative example. Spend disproportionate time on this figure. Use LaTeX/TikZ or a vector graphics tool (Inkscape, Adobe Illustrator) rather than rasterized screenshots; reviewers on high-DPI monitors will notice.

### The Rebuttal (Writing Side)

See Section 4 for strategy. On mechanics: stay within the word/character limit, use a table for new experimental results (compact, easy to scan), and address all reviewers, not just the most critical one (and only add new experimental results where the venue allows them). Do not argue about taste ("we believe our contribution is more significant than the reviewer thinks"); argue about facts ("the reviewer claims X; experiment R2 in the rebuttal tests this directly").

---

## 8. Community

### Researchers to Follow

The following researchers are worth following for CV research directions. X (formerly Twitter) handles are given only where we are confident of them; for the others, follow their homepages and papers. This is a representative list, not exhaustive:

- **Andrej Karpathy** (@karpathy) — architecture thinking, scaling laws, training insights
- **Kaiming He** — foundational architecture work (ResNet, Mask R-CNN, MAE); at MIT since 2024 (previously Meta FAIR), now a tenured associate professor and part-time Distinguished Scientist at Google DeepMind. Faster R-CNN and ResNet, which he co-authored, won ten-year awards at NeurIPS 2025 and CVPR 2026
- **Fei-Fei Li** (@drfeifei) — spatial intelligence, embodied AI; EVP and Chief Scientist at AMD since it acquired World Labs in Nov 2026, and Stanford professor
- **Ross Girshick** — object detection, large-scale vision systems (Meta FAIR until 2023, then Ai2; co-founded Vercept, acquired in early 2026)
- **Ilya Sutskever** (@ilyasut) — representation learning, language-vision intersection; co-founder of Safe Superintelligence (SSI)
- **Aditya Ramesh** (@model_mechanic) — generative vision (DALL·E, Sora); now leads OpenAI's Worldsim group and its new robotics effort
- **Alexei Efros** — image synthesis, visual correspondence, research taste
- **Deva Ramanan** — video understanding, pose, efficient inference
- **Justin Johnson** — multimodal, 3D and world models; World Labs co-founder, now co-leading the team inside AMD

For robotics-CV: **Sergey Levine** (@svlevine), **Chelsea Finn** (@chelseabfinn), and **Pieter Abbeel** (@pabbeel) post heavily about VLA and embodied AI directions; **Russ Tedrake** (MIT) is the reference voice for model-based control and is founding a physical-AI startup. For world models, **Yann LeCun** (@ylecun) left Meta at the end of 2025 to found AMI Labs around JEPA-style world models; his posts are the clearest statement of the "non-generative world model" position.

### Discord, Slack, and Reading Groups

The [Hugging Face Discord](https://discord.gg/hugging-face) has active #papers and #computer-vision channels. Many top CV labs maintain public arXiv reading groups; Mila, Stanford SAIL, CMU Robotics, and UC Berkeley BAIR run seminar series with public streams and YouTube archives.

Within your institution, starting or joining a weekly paper reading group is probably the highest-ROI time investment in your first year. The norm for productive reading groups: one presenter responsible for a third-pass understanding of one paper per week, followed by open discussion. Rotate presenters.

### Summer Schools

- **[MLSS (Machine Learning Summer School)](https://mlss2026.is.tuebingen.mpg.de/):** The flagship series, run by the Max Planck Institute for Intelligent Systems and rotating hosts. In 2026 it ran in Melbourne (February), New York (June) and Tübingen (31 August–11 September; recordings are online). The next one listed on [mlss.cc](http://mlss.cc/) is in Okinawa, Japan (1–12 March 2027). Highly selective; applications usually close months ahead. The program combines lectures, tutorials, and labs on current ML frontiers including vision and embodied AI.
- **[Awesome MLSS](https://github.com/awesome-mlss/awesome-mlss):** Community-maintained list of all upcoming MLSS-style summer schools globally.
- **CVPR and ICCV Tutorials:** Half-day and full-day tutorials at CVPR and ICCV are taught by active researchers on current-frontier topics (in 2025–2026: world models, VLAs, 3D Gaussian Splatting extensions, feed-forward 3D/4D reconstruction, video generation). These are the fastest way to get up to speed on a new subfield from practitioners who are building it. Tutorial slide decks and recordings are typically posted on the conference website within two weeks.
- **[DeepMind Research Retreat / Google Brain Residency programs](https://research.google/programs-and-events/):** Competitive but worth applying to in years 2–4 of a PhD for exposure to large-scale compute and collaborative research culture.

---

## 9. Staying Current in a Fast Field

### The Pace Problem

CV is unusual among technical fields in that the state of the art in many subfields turns over faster than the 12-month conference review cycle. From early 2024 through December 2026, the field has seen:

- the consolidation of VLMs around the SigLIP+LLM architecture, with open backbones such as Qwen3-VL now reused inside robot models;
- the emergence of diffusion- and flow-based robot policies (π₀/π₀.₅, the GR00T N1 series through N1.7) as the dominant VLA paradigm, followed by RL fine-tuning from deployment experience (π\*₀.₆) and, in late 2026, by **world action models** that predict video and actions together (GR00T 2, FLUX 3 Action, Praxis-1);
- the mainstreaming of 3D Gaussian Splatting for scene representation;
- feed-forward 3D/4D reconstruction (VGGT at CVPR 2025, D4RT at CVPR 2026) displacing optimization-based pipelines;
- concept-level segmentation (SAM 3) and a new generation of self-supervised backbones (DINOv3);
- open, high-quality 3D generation (TRELLIS.2, SAM 3D);
- video generation and interactive world models (Veo 3, Cosmos, Wan, Genie 3 → Genie 4) as proto-world models. Sora 2, a reference point in 2025, was shut down in 2026, a warning against building a thesis on a closed API.

None of these were predictable 18 months earlier. Managing the pace requires a structured reading practice, not just willingness to work hard.

### Practical Workflow

1. **Daily (10 minutes):** Scan the cs.CV arXiv feed (email digest or [arXiv-sanity-lite](https://arxiv-sanity-lite.com/)). Do a first pass on 3–5 papers per day. Flag 1–2 for second pass.
2. **Weekly (2 hours):** Second-pass the flagged papers. Add notes to Zotero. Check [Hugging Face Daily Papers](https://huggingface.co/papers/trending) for community-highlighted work you may have missed.
3. **Monthly:** Do a third-pass deep read of one paper central to your research direction. Attempt a partial re-implementation.
4. **Per conference cycle:** Read all accepted papers in your core subfield from CVPR/ICCV/ECCV (typically 50–100 papers per subfield per year). Most conference papers are posted on arXiv before the camera-ready deadline, so you rarely need to wait for the proceedings.

### Semantic Scholar Alerts

Semantic Scholar supports email alerts for new papers citing a given paper or by a given author. Set alerts for the 10–15 papers that are closest to your research direction. When a new paper cites all of them, it is likely directly relevant.

### The 2024–2026 VLA and World Model Frontier

If your research touches embodied AI, robotics, or autonomous systems, the frontier to track as of December 2026 is the intersection of three questions: (1) Can world models generate physically plausible synthetic training data that transfers to real robot policies? (NVIDIA Cosmos 3, Genie 3/4 and the Genie-3-based Waymo World Model, V-JEPA 2/2.1, AMI Labs' JEPA agenda); (2) Can VLA models generalize across embodiments without per-robot fine-tuning? (Octo, OpenVLA, GR00T N1.x — N1.7 pretrains on 20k hours of human egocentric video with a relative end-effector action space shared by humans and robots — π₀/π₀.₅/π1, Gemini Robotics 2.5, and GR00T 2, for which NVIDIA reports 40% zero-shot success on 50 held-out tasks); (3) Can spatial intelligence models (see [Spatial Intelligence](../12_research_frontier_2024_2026/06_spatial_intelligence.md)) provide the 3D scene understanding that both VLAs and autonomous driving systems currently lack in open-world settings?

These three questions are converging: the answer to all three likely involves a world model that provides both the training data (synthetic diverse trajectories) and the planning substrate (latent-space rollouts) for a universal embodied policy. The key open problems are data coverage (how to cover the long tail of real-world situations; human video is the main 2026 bet), evaluation (how to benchmark generalization without deploying real robots at scale), architecture (whether VLAs or world action models built on video backbones will dominate at scale), memory (RoboTTT's test-time training extends policy context to 8K timesteps), and post-training (how much RL from real-world experience adds on top of imitation pretraining). Practically, [LeRobot](https://huggingface.co/docs/lerobot/index) now exposes most open VLAs (π₀/π₀.₅, GR00T N1.7, SmolVLA, X-VLA, MolmoAct2) and open world action models (FLUX 3 Action, Cosmos 3, Praxis-1) behind one interface, so a first-year student can compare policies on a low-cost arm without re-implementing each one. For a deeper map of this frontier, see [Research Frontier Overview](../12_research_frontier_2024_2026/00_overview_latest.md) and [VLA/Embodied 2025–2026](../12_research_frontier_2024_2026/04_vla_embodied_2025_2026.md).

---

## Further Reading

1. **S. Keshav, "How to Read a Paper"** — ACM SIGCOMM CCR, 2007. The canonical three-pass method. [dl.acm.org/doi/10.1145/1273445.1273458](https://dl.acm.org/doi/10.1145/1273445.1273458)

2. **Richard Hamming, "You and Your Research"** — 1986 Bell Labs talk, transcript maintained at UVA. The foundational text on why scientists choose the problems they do and how to choose better ones. [cs.virginia.edu/~robins/YouAndYourResearch.html](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)

3. **Andrej Karpathy, "A Survival Guide to a PhD"** — 2016 blog post. Specific, honest, opinionated advice on research productivity, advisor relationships, and the psychology of the PhD. [karpathy.github.io/2016/09/07/phd/](http://karpathy.github.io/2016/09/07/phd/)

4. **Chris Olah, "Research Taste Exercises"** — Rough notes on how to train the ability to evaluate whether a research direction is worth pursuing. [colah.github.io/notes/taste/](https://colah.github.io/notes/taste/)

5. **CVPR 2027 Author Guidelines and ICML 2027 Call for Papers** — Current rebuttal norms, submission caps, LLM policy and fees. Check the equivalent page before each submission cycle. [cvpr.thecvf.com/Conferences/2027/AuthorGuidelines](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) · [icml.cc/Conferences/2027/CallForPapers](https://icml.cc/Conferences/2027/CallForPapers)

6. **NeurIPS Paper Checklist** — Community standards for claims, code and data release; a de facto standard that also suits CV submissions. [neurips.cc/public/guides/PaperChecklist](https://neurips.cc/public/guides/PaperChecklist)

7. **CVPR 2026 closing release and Compute Report** — Submission statistics, the 2026 award winners (D4RT, TRELLIS.2, SAM 3D, NitroGen), and what accepted authors say they spent: a median of 4 GPUs and 2,000 development hours. Useful for calibrating the current bar. [cvpr.thecvf.com/Conferences/2026/News/Closing](https://cvpr.thecvf.com/Conferences/2026/News/Closing) · [computereport.github.io/cvpr2026](https://computereport.github.io/cvpr2026/)

8. **CVF upcoming conferences and community deadline trackers** — Official CVPR/ICCV dates plus community-maintained deadline calendars for planning the year. [thecvf.com](https://www.thecvf.com/?cat=2) · [ccf-deadlines](https://github.com/ccfddl/ccf-deadlines) · [Hugging Face AI Deadlines](https://huggingface.co/spaces/huggingface/ai-deadlines)
