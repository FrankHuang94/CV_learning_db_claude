# Video Generation: From Sora to Open-Source World Simulators

> **Last Updated:** December 2026
> **Level:** Advanced
> **Related Sections:** [Diffusion Models](./01_diffusion_models.md) | [GANs and VAEs](./00_gans_and_vaes.md) | [World Models](../06_robotics_and_embodied_ai/02_world_models.md) | [Evaluation and Safety](./04_evaluation_and_safety.md)

> **🆕 December 2026 update:**
> - **Sora is discontinued** (web and app 26 Apr 2026, API 24 Sep 2026); it is kept here as history only.
> - Proprietary frontier refreshed: Gemini Omni 1.2 Flash, Kling 4.0, Seedance 2.5, FLUX 3 / 3.1 Video, Muse Video 2. Single-pass length has doubled from ~15 s to ~30 s in 2026.
> - Open weights now include native audio at scale: MiniMax H3 (33B), LTX-2.5 (22B), MAGI-2 (482B MoE), Kandinsky 6.0 Video, Vidu S3.
> - Streaming section extended with Wave Forcing, DuoMatching, Speculative/Semantic Forcing and Genie 4; new counter-evidence on "video models as reasoners" (VideoGym).
> - Specs previously marked "reported" (Kling 2.6/3.0, Seedance 1.5/2.0, LTX-2) are now confirmed from primary sources. Corrected: VBench totals, HunyuanVideo VAE ratio, SVD base model, Veo 2 and Movie Gen claims.

> **October 2026 update:**
> - Corrected the Sora 2 timeline (released 30 Sep 2025, not 2026) and added Veo 3.1 (Oct 2025) and Google's Gemini Omni (I/O, May 2026; Omni Flash developer preview Jun 2026).
> - New section on **native audio-video generation** (Veo 3/3.1, Sora 2, Kling 2.6, Wan 2.5, LTX-2) and a section on **Seedance** (ByteDance).
> - New section on **autoregressive, few-step and real-time video** (CausVid, Self Forcing, MAGI-1, Seaweed-APT) and the link to interactive world models (Genie 3).
> - New section on **video models as zero-shot visual reasoners** (Veo 3); comparison table, Key Papers, Open Problems and Further Reading updated.

---

## Overview

Video generation occupies a qualitatively different difficulty tier from image synthesis: temporal coherence, physics plausibility, camera motion, long-range dependencies, and multi-second duration all impose demands that cannot be addressed by independently generating frames. The dominant paradigm prior to 2024 — recurrent networks, video GANs, or autoregressive models over frame sequences — struggled to produce more than a few seconds of visually consistent footage. The release of OpenAI's Sora in early 2024 demonstrated that a single architecture (Diffusion Transformer operating on spacetime patches) trained at scale could generate up to 60 seconds of photorealistic, physically plausible video from text or image prompts, fundamentally changing expectations for the field.

The core architectural insight behind the modern generation of models is the unification of spatial and temporal compression into a shared 3D latent space (via a 3D causal VAE), followed by a Transformer-based diffusion process operating on "spacetime patches" — contiguous 3D tokens spanning a few frames and a spatial tile. Because patches can be extracted from videos of any resolution, duration, and aspect ratio without re-architecture, the same model handles a wide variety of generation tasks. Peebles and Xie [Peebles2023] first demonstrated that replacing the U-Net backbone with a Transformer (DiT — Diffusion Transformer) scaled more cleanly than U-Net on image generation; Sora and its successors extended DiT to the spatiotemporal domain.

As of December 2026, the video generation landscape splits into proprietary closed models (Google's Veo 3.1 and Gemini Omni 1.2 Flash, Kling 4.0, Seedance 2.5, FLUX 3.1 Video, Muse Video 2, Runway Gen-4.5) and a fast-moving open-weight ecosystem (MiniMax H3, MAGI-2, LTX-2.5, Kandinsky 6.0 Video, Vidu S3, alongside the older Wan 2.2, HunyuanVideo 1.5 and CogVideoX). OpenAI, whose Sora opened this era, has left the market: Sora's app closed in April 2026 and its API in September 2026. The defining shift of 2025–2026 is **native, synchronized audio** — dialogue, sound effects and music generated jointly with the frames — pioneered at scale by Veo 3 (May 2025) and Sora 2 (Sep 2025). A second shift is **real-time, autoregressive generation** (Self Forcing, Wave Forcing, Genie 3/4), which blurs the line between video generators and interactive world models. A third is **task unification**: text-, image-, reference- and audio-conditioned generation, editing and extension are now served by one model. Open weights reached joint audio-video at 2K in July 2026 (MiniMax H3), so the gap to the proprietary frontier is months rather than years, although the most capable open releases carry restrictive licences. Almost all major systems use a spacetime-patch DiT trained with flow matching rather than DDPM, reflecting the influence of SD3/FLUX lessons on video.

---

## Core Architecture: Spacetime Patch DiT

The Sora-style architecture decomposes a video $V \in \mathbb{R}^{T \times H \times W \times 3}$ into spatiotemporal patches via a 3D convolution:

```
Video V (T x H x W x 3)
  --> 3D Causal VAE Encoder
  --> Latent L (T/t_c x H/s x W/s x C)    [t_c=4, s=8 typical]
  --> Patchify (p_t x p_h x p_w tokens)
  --> Flatten to sequence of N tokens
  --> Transformer layers (self-attention over all N tokens)
  --> Unpatchify
  --> 3D Causal VAE Decoder
  --> Output video

N = (T/t_c / p_t) * (H/s / p_h) * (W/s / p_w)

For 480p, 5s @ 24fps:
  T=120, H=480, W=854
  After VAE: 30 x 60 x 107 x C
  With patch (1,2,2): N = 30*30*54 = 48,600 tokens
```

The Transformer applies full spatiotemporal self-attention with 3D RoPE positional encoding (HunyuanVideo, Wan), or efficient approximations (sparse / sliding-window attention in long-video and distilled real-time variants). Text conditioning is injected via cross-attention to encoder embeddings, or by placing text tokens in the same sequence as the video tokens. T5-XXL was the usual encoder through 2025; the 2026 open models use large language or vision-language models instead (Qwen3-VL-32B in MiniMax H3, Qwen3.5-27B in MAGI-2, Gemma 4 12B in LTX-2.5). The 3D causal VAE is critical: "causal" means that the encoding of a frame depends only on that frame and earlier ones, allowing streaming generation and temporal consistency.

---

## Sora (OpenAI, 2024–2026, discontinued)

OpenAI's Sora [OpenAI2024] used a DiT operating on spacetime patches of video latent codes. The product no longer exists, but its design set the template for the field. Key properties:

- **Architecture**: Diffusion Transformer (DiT) with variable-resolution and variable-duration spacetime patches; text conditioning via recaptioned DALL-E-style descriptions.
- **Duration**: Up to 60 seconds in the 2024 research preview. **Sora 2** (released 30 Sep 2025 together with a social iOS "Sora" app) generated synchronized dialogue and sound effects, followed multi-shot instructions, and introduced consent-based "cameos" (users could insert a verified likeness of themselves); clips were initially 10 s, later extended to 15 s (25 s for Pro storyboards). Sora 2 outputs carried a visible moving watermark plus C2PA metadata (see [Evaluation and Safety](./04_evaluation_and_safety.md)).
- **Spacetime patches**: Patches are 3D tokens spanning multiple frames and spatial regions simultaneously, making the model agnostic to aspect ratio, resolution, and frame rate — no separate encoders for different formats.
- **Physics and 3D consistency**: Sora exhibits emergent 3D consistency, object permanence, and some physical plausibility (fluid dynamics, collisions) without explicit physics simulation, attributed to scale of training data.
- **Training data**: Not publicly disclosed; estimated to involve tens of millions of video clips with synthetic re-captioning for text alignment.
- **Discontinuation**: OpenAI announced the shutdown on 24 March 2026, closed the web and app experiences on 26 April 2026 and the API on 24 September 2026. The three-year Disney character-licensing deal signed in December 2025 ended with it. Any pipeline that still calls the Sora API needs migrating.

OpenAI published a technical report rather than a full research paper; many architectural details were never disclosed.

---

## Stable Video Diffusion (SVD)

Stable Video Diffusion [Blattmann2023] adapts Stable Diffusion 2.1 to video by:
1. Training a video-specific 3D U-Net (temporal attention layers inserted into spatial U-Net).
2. Image-to-video conditioning: a given reference frame conditions generation of 14–25 frames at 512×512 to 1024×576.
3. Three-stage curriculum: image pretraining → video pretraining → high-quality video fine-tuning.

SVD does not support text prompts in the base version; motion amplitude is controlled via `motion_bucket_id` and `augmentation_level`. SVD-XT extends output to 25 frames.

---

## Runway Gen-3 Alpha and Kling

**Runway Gen-3 Alpha** (2024) is a proprietary model supporting up to 10-second, 1280×768 clips from text or image prompts, emphasizing cinematic camera motion and director-style control through natural language. **Gen-4.5** (late 2025) ranked first on the Artificial Analysis text-to-video leaderboard at release and is still listed as Runway's current video generator in December 2026.

**Kling** (Kuaishou, June 2024) combines a 3D VAE with a diffusion transformer using full spatiotemporal attention. Its releases track the field's priorities:
- **Kling 2.6** (3 Dec 2025): first Kling to generate speech, sound effects and ambience together with the picture. The **Kling-Omni** technical report [KlingTeam2025] (Dec 2025) describes the underlying move to one model for generation, reference and editing, conditioned on a unified multimodal input.
- **Kling 3.0** (5 Feb 2026): clips up to 15 s, multi-shot storyboards with per-shot control, and multilingual multi-speaker audio; native 4K output followed on 23 April 2026.
- **Kling 4.0** (Oct 2026): single generations up to 30 s, up to 10 keyframes and 15 mixed references, stereo audio; 10-bit HDR was announced as a follow-up. A **Kling 4.5 Preview** aimed at 2D animation opened on 28 December 2026.

---

## Veo 2 and Veo 3

**Veo 2** (Google DeepMind, 2024): Successor to VideoPoet, uses a latent diffusion model with video-specific transformer backbone. Google announced output up to 4K and lengths extending to minutes, with lens and camera-motion control specified in natural language, and reported state-of-the-art results in head-to-head human ratings against leading models at release.

**Veo 3** (Google I/O, May 2025): Added native audio generation synchronized to video (dialogue with lip-sync, ambient sound, effects); architecture details not publicly disclosed. Supports up to 8-second clips at 1080p with audio; extend feature allows multi-minute assembly.

**Veo 3.1** (Oct 2025): Richer audio, stronger prompt adherence, reference-image ("ingredients") conditioning, first/last-frame interpolation and scene extension, exposed through Google's Flow filmmaking tool and the Gemini API (including a cheaper Veo 3.1 Fast tier). Output is offered at 1080p and 4K. Veo 3.1 is still the current Veo model in December 2026; newer Google video work ships under the Omni name.

**Gemini Omni** (Google I/O, May 2026): Google's any-to-video model that turns combinations of text, images and audio into video and supports conversational, multi-turn video editing; a **Gemini Omni Flash** developer preview opened on 30 Jun 2026 (initially 10-second generations in the API). **Gemini Omni 1.2 Flash** (5 Nov 2026) is generally available, generates 3–15 s natively at 720p with upscaling to 1080p or 4K, keeps multi-turn edits consistent over the full clip, and is priced at $0.07 per second. The line marks the absorption of video generation into the general multimodal Gemini line, analogous to how Nano Banana absorbed image generation (see [Diffusion Models](./01_diffusion_models.md)).

---

## CogVideoX (Tsinghua / Zhipu AI)

CogVideoX [Yang2024] is a fully open-source (Apache 2.0) video generation model built on a 3D causal VAE + Expert Transformer architecture:
- **CogVideoX-5B**: 5B parameters; generates 720×480, 6-second clips at 8fps; English prompts up to 226 tokens; 12GB VRAM minimum.
- **Architecture**: Expert Transformer with 3D RoPE; full-frame (temporal + spatial) attention.
- The model achieved competitive FVD scores on UCF-101 and demonstrated strong text-to-video alignment on VBench.

---

## Movie Gen (Meta, 2024)

Meta's Movie Gen [Polyak2024] is a 30B-parameter foundation model for video and audio generation:
- Text-to-video at 1080p, 16 seconds @ 16fps; audio co-generation model (13B params).
- Trained on ~1 billion video-text pairs; personalized generation via image conditioning.
- Architecture: Transformer-based temporal autoencoder + flow-matching diffusion; in Meta's human evaluation it clearly beat Runway Gen-3 on overall quality (35% net win rate) and was on par with Kling 1.5 (3.9%).
- Not open-source; detailed technical report published.

---

## Wan 2.x (Alibaba)

Wan [WanTeam2025] is a family of open-source video generation models from Alibaba:
- **Wan 2.1** (February 2025): First open-source model to match proprietary quality on several benchmarks; text-to-video and image-to-video at 720p.
- **Wan 2.2** (July 2025): Mixture-of-Experts (MoE) architecture — the A14B models route *high-noise* denoising steps (global layout) and *low-noise* steps (detail) to two separate ~14B experts, so per-step compute and VRAM stay at the 2.1 level; trained on significantly expanded image+video data with cinematic aesthetic labels. A dense **TI2V-5B** model uses a high-compression 16×16×4 VAE to produce 720p@24fps on a single consumer GPU. Leads open-source models in photorealism for human subjects (facial detail, skin texture, hair).
- **Wan 2.5** (Sept 2025, preview): Adds native audio-visual generation (voice, sound effects, lip-sync); initially offered through Alibaba Cloud rather than as open weights.
- **Wan 2.7, Wan 3.0 and HappyWan** (2026): API-only successors on Alibaba Cloud. Wan 3.0 takes text, image, video and audio references and generates up to 30 s; HappyWan (Dec 2026) lists up to 45 s at 1080p. The newest *open* Wan weights are still 2.2 derivatives (e.g. Wan2.2-Animate-2, July 2026), so "Wan is open source" now holds only for older versions.

---

## HunyuanVideo (Tencent)

HunyuanVideo [KongTeam2024] is the largest publicly-released open-source video model at initial release:
- **13B parameters** base; 3D causal VAE compresses video 8× spatially and 4× temporally into 16 channels.
- Architecture: Full Transformer with 3D RoPE; dual-stream text conditioning (CLIP + LLM).
- **HunyuanVideo 1.5** (Nov 2025): Trimmed to 8.3B parameters with a 16×16×4 VAE and a super-resolution stage to 1080p; runs on 14GB VRAM with offloading; excels at physics (fluid dynamics, cloth simulation).
- Human preference evaluations show it competes with closed models on motion quality.

---

## Native Audio-Video Generation (2025–2026)

The 2025–2026 frontier treats a clip as a joint audio-visual signal. Published designs fall into two families, both with temporally aligned positional encodings so that lip motion and impact sounds line up:

- **Dual-stream**: separate video and audio DiT streams (on spectrogram or audio-codec latents) exchange information through bidirectional cross-attention or a joint module. LTX-2 is deliberately asymmetric (14B video, 5B audio); Seedance 1.5 pro and Kandinsky 6.0 Video follow the same pattern. A pretrained silent video model can be reused as one stream.
- **Single-stream**: video, audio, text and reference tokens form one packed sequence processed by shared layers. MiniMax H3 (33B dense, modality-specific parameters only in input/output and AdaLN layers) and MAGI-2 (482B mixture-of-experts, about 27B active per token) take this route, which makes arbitrary mixed references and editing a matter of sequence layout rather than new modules.

```
Joint audio-video flow matching (schematic, dual-stream form):
  z_v ~ video latent (T_v x H x W x C_v),  z_a ~ audio latent (T_a x C_a)
  x_t = (z_v,t , z_a,t) = (1 - t) * (z_v, z_a) + t * (eps_v, eps_a)
  L = E || v_theta^V(x_t, t, c) - (eps_v - z_v) ||^2
    + lambda_a * E || v_theta^A(x_t, t, c) - (eps_a - z_a) ||^2
  Cross-modal sync: shared time-aligned RoPE so frame k <-> audio window [k*T_a/T_v, (k+1)*T_a/T_v]
```

| System | Released | Audio capability | Notes |
|--------|----------|------------------|-------|
| Veo 3 / 3.1 | May / Oct 2025 | Dialogue, SFX, ambience | First widely deployed joint audio-video model |
| Sora 2 | Sep 2025 | Dialogue, SFX | Cameos (consented likeness); social app distribution; **discontinued in 2026** |
| Wan 2.5 | Sep 2025 (preview) | Voice, SFX, lip-sync | Alibaba Cloud service |
| Kling 2.6 → 4.0 | 3 Dec 2025 → Oct 2026 | Speech, SFX, ambience; stereo in 4.0 | Kling 2.6 was Kuaishou's first native-audio model |
| Seedance 1.5 pro / 2.0 / 2.5 | Dec 2025 / Feb 2026 / Jul 2026 | Joint audio-video, multilingual and dialect lip-sync | ByteDance; audio clips accepted as references from 2.0 |
| LTX-2 / LTX-2.5 | Jan / Jul 2026 (open weights) | Synchronized stereo audio | Lightricks; LTX-2 generates up to 20 s; LTX-2.5 is 22B; community licence |
| Gemini Omni | May 2026 | Audio as input and output | Any-to-video with conversational editing |
| MiniMax H3 | Jul 2026 (open weights) | Native 32 kHz stereo; 11 dialogue languages | 4–15 s at 768p, 2K through a second regeneration pass; community licence |
| FLUX 3 / 3.1 Video | Aug / Dec 2026 | Multilingual speech, effects, ambience | One model trained on image, video and audio; up to 8 mixed references in 3.1 |
| Kandinsky 6.0 Video | Oct 2026 (open source) | 44 kHz audio with lip-sync | 3B Lite and 29B Pro; 5 s clips, super-resolution to 1080p |
| MAGI-2 | Nov 2026 (weights 20 Dec) | 44.1 kHz stereo | Sand AI; 540p/720p in 16 steps without CFG; non-commercial licence; bf16 inference needs 8 GPUs with ~240 GB each |

---

## Seedance (ByteDance)

**Seedance 1.0** [Seedance2025] (June 2025) is ByteDance Seed's video foundation model. Its technical report emphasizes (i) multi-source data curation with precise dense video captions, (ii) a DiT with decoupled spatial and temporal layers and interleaved multimodal positional encoding that natively supports **multi-shot** generation (consistent subjects across cuts) for both text-to-video and image-to-video, (iii) video-specific RLHF with multiple reward models, and (iv) multi-stage distillation plus system-level optimizations, reporting roughly 10× inference acceleration (a 5-second 1080p clip in ~41 s on an NVIDIA L20). At release Seedance 1.0 led third-party text-to-video and image-to-video arenas. **Seedance 1.5 pro** [Seedance15] (Dec 2025) moved to a dual-branch DiT with native joint audio. **Seedance 2.0** [Seedance20] (Feb 2026 in China; model card Apr 2026) unified the architecture and accepts text, up to 9 images, 3 video clips and 3 audio clips, generating 4–15 s natively at 480p or 720p. **Seedance 2.5** (31 Jul 2026) doubled single-pass length to 30 s with multi-round extension to several minutes, raised the reference budget to 30 images, 10 videos and 10 audio clips, and added timestamp-level editing. After the 2.0 launch, viral clips featuring celebrities and copyrighted characters triggered public objections from Hollywood studios and industry bodies, illustrating the likeness and copyright issues discussed in [Evaluation and Safety](./04_evaluation_and_safety.md).

---

## Autoregressive, Few-Step and Real-Time Video

Bidirectional DiTs denoise the whole clip jointly, so latency scales with clip length and nothing can be shown until the end. A 2025–2026 line of work converts them into **causal, streaming generators**:

- **CausVid** [Yin2025CausVid] (CVPR 2025) distills a bidirectional teacher into a block-causal autoregressive student with DMD, using KV-caching to stream frames.
- **Self Forcing** [Huang2025SelfForcing] (NeurIPS 2025) trains the autoregressive student on its *own* rolled-out context (rather than ground-truth frames) with a holistic video-level distribution-matching loss, closing the train-test exposure-bias gap and reaching real-time streaming on a single GPU.
- **MAGI-1** (Sand AI, 2025) is an open (up to 24B), chunk-wise autoregressive video diffusion model designed for streaming and unbounded extension.
- **Seaweed-APT** [Lin2025APT] shows that adversarial post-training can produce *one-step* 720p video generation (see [GANs and VAEs](./00_gans_and_vaes.md)).
- **DuoMatching** [Zhan2026DuoMatching] (Oct 2026) keeps the joint, video-level matching of Self Forcing and adds a *marginal* term: individual frames are also matched to a stronger image generator through a learned bridge between the two latent spaces. In its own evaluation the 4-step chunk-wise student scores VBench 83.51 versus 81.52 for Self Forcing.
- **Wave Forcing** [Jin2026WaveForcing] (Nov 2026) removes the serial bottleneck across chunks: each denoising stage runs on its own model replica, and a chunk may attend to earlier chunks that are cleaner but not yet finished. On eight H200 GPUs a 4-step Wan2.1-1.3B student reaches 134.8 end-to-end FPS at 832×480, 7× the single-GPU baseline.
- Two complementary ideas from the same months: **Speculative Forcing** [Choi2026SpecForcing] freezes each token once its draft is good enough instead of running every token through every step, and **Semantic Forcing** [He2026SemanticForcing] adds a language-model planner whose semantic tokens guide the causal renderer when instructions change mid-stream.

```
Self Forcing (schematic):
  for chunk k = 1..K:
      x^k ~ G_theta( . | x^{<k}_generated , c )   # few-step denoise, KV cache of own past outputs
  L = D( p_theta(x^{1:K}) || p_data(x^{1:K}) )     # video-level DMD / GAN / SiD objective
  => no teacher forcing; errors seen during training match those at inference
```

```
Serial chunk-wise AR:  chunk k needs S denoising passes + 1 cache refresh before chunk k+1 can start
Wave Forcing:          in round r, replica s runs stage s on chunk (r - s), all replicas in parallel
  => once the pipeline is full, every round emits one finished chunk
  => 7x speed on 8 GPUs lowers latency; the GPU cost per frame does not fall
```

Real-time generation is also reaching products. **Vidu S3** [Zhang2026ViduS3] (Dec 2026, open weights under a community licence) streams 1080p on multiple consumer GPUs for three tasks: talking characters, live video editing, and re-rendering the low-fidelity output of a code-driven game engine. The last use is an instance of a wider shift that a December 2026 survey calls *generative rendering* [Li2026GenRender]: an external program, engine or 3D proxy decides what happens, and the video model fills in appearance.

The same ingredients underpin **interactive world models**: DeepMind's **Genie 3** (Aug 2025) generates navigable 720p environments at 24 fps in real time with minute-scale consistency and promptable world events, and a broader "Project Genie" access followed in early 2026. **Genie 4** (27 Oct 2026) adds native audio and lets the user steer the scene by natural language while it runs; Google says Gemini Omni anchors its real-world appearance. These systems are covered in [World Models](../06_robotics_and_embodied_ai/02_world_models.md).

---

## Video Models as Zero-Shot Visual Reasoners

Wiedemer et al. [Wiedemer2025] ("Video models are zero-shot learners and reasoners") prompt Veo 3 with an input image and a text instruction and read the answer from the generated video. Without task-specific training, Veo 3 performs segmentation, edge detection, physical-property reasoning, image editing, and simple visual reasoning such as maze solving and symmetry completion — with large gains over Veo 2. The authors argue that video models may become general-purpose vision foundation models in the same way LLMs did for language ("chain-of-frames" as the analogue of chain-of-thought). Physics-focused benchmarks such as Physics-IQ, however, show that visual realism and physical understanding remain poorly correlated (see [Evaluation and Safety](./04_evaluation_and_safety.md)).

Later evidence separates *perception* from *reasoning*. For perception the claim holds up: Google's Vision Banana [Gabeur2026] and its reproducible counterpart Open Vision Banana [Jadon2026] turn image generators into zero-shot segmentation and depth models that rival specialists (73.9 mIoU on Cityscapes for the open version). For reasoning it does not, so far: VideoGym [Chen2026VideoGym] (Dec 2026) verifies whole videos frame by frame and finds that base models score near zero, while supervised or reinforcement-learning post-training helps only on familiar task patterns and falls back to near zero on unseen tasks or new rule combinations.

---

## Model Comparison Table

| Model | Organization | Open | Max Length | Max Res | Architecture | Audio | Key Strength |
|-------|-------------|------|-----------|---------|-------------|-------|-------------|
| Veo 3.1 | Google DeepMind | No | 8s (+extend) | 1080p / 4K | LDM Transformer | Yes | Camera control, audio sync, reference images |
| Gemini Omni 1.2 Flash | Google DeepMind | No | 15s | 720p native, upscaled to 4K | Multimodal Gemini (undisclosed) | Yes | Any-to-video, conversational editing, price |
| Runway Gen-4 | Runway | No | 10s | 1280×768 | Proprietary DiT | No | Cinematic motion; succeeded by Gen-4.5 |
| Kling 4.0 | Kuaishou | No | 30s | 4K (vendor-stated) | DiT, unified multimodal (undisclosed) | Yes (stereo) | 10 keyframes, 15 references, multi-shot |
| Seedance 2.5 | ByteDance | No | 30s (+extend) | n/d (2.0: 720p) | Joint audio-video (undisclosed) | Yes | Long single-pass narrative, large reference budget |
| FLUX 3.1 Video | Black Forest Labs | No | 20s (FLUX 3) | up to 4K | Joint image-video-audio model | Yes | Mixed references, unified editing |
| Muse Video 2 | Meta | No | 30s | 720p | n/d | Yes | Image, video and audio references; clip continuation (Dec 2026) |
| MiniMax H3 | MiniMax | Weights (community licence) | 15s | 768p; 2K via regeneration | 33B single-stream DiT | Yes (stereo) | Mixed references; common base for late-2026 open work |
| MAGI-2 | Sand AI | Weights (non-commercial) | n/d | 720p | 482B MoE DiT (~27B active) | Yes (stereo) | Sparse MoE at very large scale; 16 steps, no CFG |
| LTX-2 / 2.5 | Lightricks | Weights (community licence) | 20s (LTX-2) | 1080p; 4K via upscaling | 14B video + 5B audio streams; 2.5 is 22B | Yes (stereo) | Speed, LoRA ecosystem |
| Kandinsky 6.0 Video | Kandinsky Lab | Yes | 5s | 1080p via super-resolution | 3B / 29B dual-stream CrossDiT | Yes | Small open audio-video model |
| HunyuanVideo 1.5 | Tencent | Yes | 5s (121 frames) | 720p; 1080p via super-resolution | 8.3B DiT + 3D VAE | No | Runs in 14 GB with offloading |
| Wan 2.2 | Alibaba | Yes (Apache-2.0) | 5s | 720p | MoE DiT | No | Photorealistic humans, ecosystem |
| CogVideoX-5B | Zhipu AI | Yes | 6s | 720×480 | 5B Expert Transformer | No | Lightweight, accessible |
| Movie Gen (research, 2024) | Meta | No | 16s | 1080p | 30B Flow Transformer | Yes | Detailed public report |
| Sora 2 (discontinued 2026) | OpenAI | No | 10–25s | 1080p | DiT spacetime patches | Yes | Historical reference |

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|-------|---------|------|-------|-----------------|
| Scalable Diffusion Models with Transformers (DiT) | Peebles & Xie | 2023 | ICCV | Replaced U-Net with Transformer; showed ViT scaling laws apply to diffusion |
| Video generation models as world simulators (Sora) | OpenAI | 2024 | Technical Report | Spacetime patches; variable-res/-dur generation; 60s video |
| Stable Video Diffusion (SVD) | Blattmann et al. | 2023 | arXiv | Image-to-video with temporal U-Net; 3-stage training curriculum |
| CogVideo | Hong et al. | 2022 | ICLR | First large-scale text-to-video pretrained transformer |
| CogVideoX | Yang et al. | 2024 | arXiv | Open expert transformer; 3D causal VAE; competitive FVD |
| Movie Gen | Polyak et al. (Meta) | 2024 | arXiv | 30B model; joint video+audio; 1080p 16s |
| HunyuanVideo | Kong et al. (Tencent) | 2024 | arXiv | 13B open model; dual-stream conditioning; 3D RoPE |
| HunyuanVideo 1.5 | Wu et al. (Tencent) | 2025 | arXiv (2511.18870) | 8.3B open model; 16×16×4 VAE; selective and sliding tile attention; super-resolution stage |
| Emu Video | Girdhar et al. (Meta) | 2023 | CVPR 2024 | Factorized text+image-to-video; temporal consistency |
| From Slow Bidirectional to Fast Autoregressive Video Diffusion (CausVid) | Yin et al. | 2025 | CVPR | DMD distillation into block-causal streaming generator |
| Wan: Open and Advanced Large-Scale Video Generative Models | Wan Team (Alibaba) | 2025 | arXiv | Technical report for Wan 2.1 (14B/1.3B); Wan-VAE; open weights |
| Seedance 1.0 | ByteDance Seed | 2025 | arXiv | Native multi-shot T2V/I2V; video RLHF; ~10× distilled inference |
| Self Forcing | Huang et al. | 2025 | NeurIPS | Train AR video diffusion on own rollouts; real-time streaming |
| Diffusion Adversarial Post-Training (Seaweed-APT) | Lin et al. (ByteDance) | 2025 | ICML | One-step video generation via adversarial post-training |
| Video models are zero-shot learners and reasoners | Wiedemer et al. (Google DeepMind) | 2025 | arXiv | Veo 3 solves perception/manipulation/reasoning tasks zero-shot; "chain-of-frames" |
| Kling-Omni Technical Report | Kling Team | 2025 | arXiv (2512.16776) | One generalist model for generation, reference and editing from multimodal input |
| LTX-2: Efficient Joint Audio-Visual Foundation Model | HaCohen et al. | 2026 | arXiv (2601.03233) | Asymmetric 14B video + 5B audio streams; open weights; up to 20 s with stereo audio |
| Seedance 2.0 | Team Seedance (ByteDance) | 2026 | arXiv (2604.14148) | Unified audio-video generation from text, image, video and audio references; 4–15 s |
| DuoMatching | Zhan et al. | 2026 | arXiv (2610.03543) | Joint video-level + marginal frame-level distribution matching with an image teacher |
| Wave Forcing | Jin et al. | 2026 | arXiv (2611.00859) | Staggered denoising across model replicas; one chunk per forward round |
| Vidu S3 | Zhang et al. | 2026 | arXiv (2612.05429) | Open-weight real-time 1080p avatars, video editing and game rendering |
| Can Video Generation Models Really Learn to Reason? (VideoGym) | Chen et al. | 2026 | arXiv (2612.19990) | Post-trained video models do not generalize to unseen tasks or rule combinations |

---

## Benchmark Performance

| Model | Dataset | Metric | Score | Notes |
|-------|---------|--------|-------|-------|
| Sora | UCF-101 | FVD | not publicly reported | Technical report; no FVD disclosed |
| SVD | UCF-101 | FVD | 242 | 14 frames, 256px |
| CogVideoX1.5-5B | VBench Total | Score | 80.3 | Long-prompt VBench, all three rows measured in the SkyReels-V2 paper |
| HunyuanVideo-13B | VBench Total | Score | 82.7 | Same protocol (quality 84.4, semantic 76.2) |
| Wan2.1-14B | VBench Total | Score | 83.7 | Same protocol (quality 84.2, semantic 81.4) |
| HiDream-O1-Video | VBench leaderboard Total | Score | 89.74 | Self-reported first place, Dec 2026 (2612.22396); different prompts, not comparable with the rows above |
| Movie Gen | Human preference vs Kling 1.5 | Net win rate | 3.9% | Meta evaluation; statistically on par (35% vs Runway Gen-3) |
| Veo 2 | EvalCrafter | Overall | not publicly reported | Google evaluation on proprietary benchmark |
| Seedance 1.0 | Artificial Analysis Video Arena (T2V, I2V) | Rank | #1 at release (Jun 2025) | Third-party human-preference arena; rankings change frequently |
| Self Forcing (Wan-1.3B base) | Streaming latency | Throughput | 17.0 FPS on one H100 | 0.69 s first-frame latency, chunk-wise variant |
| Wave Forcing (Wan2.1-1.3B base) | Streaming, 832×480 | Throughput | 134.8 FPS end-to-end on eight H200 | 4-step; VBench Total 80.7 (81.6 with 5 steps) |

---

## Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| **Spacetime DiT** | Unified architecture handles any resolution/duration; strong temporal consistency; scales well with compute | Quadratic attention over long sequences expensive; long videos require windowed attention approximations |
| **Open-weight models** | MiniMax H3, LTX-2.5 and MAGI-2 offer native audio and mixed references; large community; fine-tunable | "Open" often means a restrictive community or non-commercial licence; hardware needs range from 14 GB (HunyuanVideo 1.5) to eight ~240 GB GPUs (MAGI-2) |
| **Flow matching for video** | Faster sampling, better consistency than DDPM; SD3/FLUX lessons transfer | Training instability at very long sequences; motion ODE integration error accumulates over time |
| **Text conditioning** | Natural language control; zero-shot generalization to new concepts | Precise motion, trajectory, or timing control via text is unreliable; "camera zooms slowly" semantics unclear |
| **Proprietary frontier** | Veo, Gemini Omni, Kling and Seedance achieve near-photographic realism with audio | Closed weights; no community fine-tuning; black-box failure modes; products can be withdrawn (Sora, 2026) |

---

## Open Problems & Research Gaps

- **Long video coherence**: Maintaining consistent identity, lighting, and scene layout much beyond 30 seconds remains unsolved for cinematic generators: about 30 s is the usual 2026 single-pass limit (HappyWan lists 45 s), and longer pieces are built by repeated extension. Interactive world models (Genie 3) reach minute-scale consistency at 720p, but via autoregressive memory that still drifts; explicit scene memory (3D caches, retrieval of past frames) versus implicit context remains an open design question. WorldAtlas [Tian2026WorldAtlas] measured the drift across 19 models: going from 30 s to 60 s rollouts, action accuracy fell for 18 of them.
- **Exposure bias in autoregressive video**: Self Forcing-style training reduces, but does not eliminate, error accumulation over long rollouts; combining real-time causal generation with the quality of bidirectional teachers is open.
- **Physics accuracy**: Current models exhibit emergent physics plausibility but fail predictably on rigid-body collisions, fluid splashing, and deformable-body dynamics. Integrating differentiable physics simulators or physics-informed losses is an active direction.
- **Camera trajectory control**: Natural language camera instructions ("slowly push in", "180° arc") are poorly grounded. Explicit camera conditioning (extrinsic matrix sequences) is being explored in video models, analogous to ControlNet for images.
- **Efficient long-video generation**: Generating 5+ minute videos at 1080p requires either hierarchical latent representations or streaming architectures. Open streaming models exist (MAGI-1, Self Forcing, Vidu S3), but their quality still trails bidirectional generators. Memory requirements grow linearly with duration at current token densities.
- **Audio-visual synchronization**: Veo 3/3.1, Kling, Seedance, LTX-2 and MiniMax H3 show that joint audio-video generation is feasible and commercially viable, but precise phoneme-viseme alignment, multi-speaker dialogue attribution and diegetic sound-source binding remain imprecise, and there is no standard benchmark for audio-visual sync quality.
- **Likeness, consent and copyright**: Consent-gated cameos (pioneered by the now-closed Sora 2) and studio objections to Seedance 2.0 outputs show that controlling generation of real people and protected characters is now a first-order product constraint; technical means (identity filters, likeness registries, provenance) are immature.
- **Evaluation**: VBench and EvalCrafter capture some dimensions of quality, but no benchmark adequately measures physical realism, 3D consistency, or fine-grained temporal faithfulness. See [World Models](../06_robotics_and_embodied_ai/02_world_models.md) for discussion of video generation as world modeling.
- **Personalization and consistency**: Maintaining subject identity (a specific person, object) across shots without fine-tuning requires robust reference-image conditioning that generalizes better than IP-Adapter-style approaches.

---

## Further Reading

- [OpenAI Sora Technical Report (2024)](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Peebles & Xie (2023), "Scalable Diffusion Models with Transformers," ICCV 2023](https://arxiv.org/abs/2212.09748)
- [Kong et al. (2024), "HunyuanVideo: A Systematic Framework For Large Video Generation Model"](https://arxiv.org/abs/2412.03603)
- [Polyak et al. (2024), "Movie Gen: A Cast of Media Foundation Models," Meta arXiv](https://arxiv.org/abs/2410.13720)
- [Yang et al. (2024), "CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer"](https://arxiv.org/abs/2408.06072)
- [Blattmann et al. (2023), "Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets"](https://arxiv.org/abs/2311.15127)
- [OpenAI (2025), "Sora 2 is here"](https://openai.com/index/sora-2/) (historical) and [OpenAI Help Center (2026), "What to know about the Sora discontinuation"](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation)
- [Google DeepMind, Veo model page](https://deepmind.google/models/veo/)
- [TechCrunch (2026), "Google's Gemini Omni turns images, audio, and text into video"](https://techcrunch.com/2026/05/19/googles-gemini-omni-turns-images-audio-and-text-into-video-and-thats-just-the-start/) and [Google (2026), "Start building with Nano Banana 2 Lite and Gemini Omni Flash"](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni-flash-nano-banana-2-lite/)
- [Wan Team (2025), "Wan: Open and Advanced Large-Scale Video Generative Models"](https://arxiv.org/abs/2503.20314) and [Wan 2.2 repository](https://github.com/Wan-Video/Wan2.2)
- [ByteDance Seed (2025), "Seedance 1.0: Exploring the Boundaries of Video Generation Models"](https://arxiv.org/abs/2506.09113)
- [Yin et al. (2025), "From Slow Bidirectional to Fast Autoregressive Video Diffusion Models" (CausVid), CVPR 2025](https://arxiv.org/abs/2412.07772)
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
