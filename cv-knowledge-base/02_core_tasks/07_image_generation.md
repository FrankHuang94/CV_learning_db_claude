# Image Generation: GANs, VAEs, Diffusion Models, and Controllable Synthesis

> **Last Updated:** December 2026
> **Level:** Advanced
> **Related Sections:** [Diffusion Models](../10_generative_vision/01_diffusion_models.md) | [GANs and VAEs](../10_generative_vision/00_gans_and_vaes.md) | [Video Generation](../10_generative_vision/02_video_generation.md) | [Video Understanding](./08_video_understanding.md) | [Research Frontier 2024–2026](../12_research_frontier_2024_2026/02_any_model_paradigm.md)

> **🆕 December 2026 update:**
> - Proprietary models refreshed: **Nano Banana 3** (Google, 8 Dec), **Images 2.6** (OpenAI, 4 Nov) and **Seedream 5.5** (ByteDance, Nov). They compete on editability: layers, transparent (RGBA) output, SVG export and edits that leave the rest of the image untouched.
> - New open weights: **Qwen-Image-2.1** (7B, Sep), **FLUX 3 Image Klein** (5.6B, Oct) and **MiniMax-H3-Image** (Nov). The first two are far smaller than the 20–80B models of 2025.
> - Pixel-space diffusion: JiT (now CVPR 2026) FID scores added (1.82 at 256 px, 1.78 at 512 px), plus Nitro-P, an open pixel-space text-to-image model.
> - **Sora is discontinued** (app 26 Apr 2026, API 24 Sep 2026), and EU machine-readable marking rules now apply to generators.

> **October 2026 update:**
> - New section on the 2025–2026 frontier systems. Open weights: **FLUX.1 Kontext** and **FLUX.2** (32B [dev], Nov 2025; [klein] 4B/9B, Jan 2026), **Qwen-Image** (20B MMDiT, Aug 2025, then Edit, Layered and 2512 versions; Qwen-Image-2.0 announced Feb 2026), **HunyuanImage 3.0** (80B-total MoE, native multimodal autoregressive) and **Z-Image** (6B single-stream DiT, 8-step Turbo). Proprietary: GPT-4o native image generation, Google's Nano Banana family and Seedream 4.0.
> - Unified generation and editing (instruction/multi-reference editing in one model) has replaced the separate "generator + adapter" pipeline as the default product pattern.
> - New research section: next-scale autoregression (VAR), representation alignment and representation autoencoders (REPA, RAE), pixel-space "x-prediction" diffusion (JiT) and one-step MeanFlow.
> - Updated Key Papers, Benchmarks, Pros & Cons and Open Problems (video generation: Sora 2, Veo 3.x, Wan 2.2; provenance/watermarking).

---

## Overview

Image generation — producing photorealistic or stylistically controlled images from noise, text, or partial observations — has undergone three major paradigm shifts since 2014. The first was the **Generative Adversarial Network (GAN)** era: adversarial training between a generator and discriminator produced the first sharp, diverse images, culminating in the StyleGAN family [Karras2019, Karras2020] which achieved unprecedented realism and disentanglement for high-resolution faces. In parallel, **Variational Autoencoders (VAEs)** [Kingma2014] offered tractable likelihoods and smooth latent spaces but historically produced blurrier outputs than GANs. A hybrid turning point was VQGAN+Transformer [Esser2021], which learned discrete visual codebooks with VQ-VAEs and then modeled their distribution autoregressively with transformers, enabling high-resolution synthesis from text or layout conditions.

The second paradigm shift came with **Denoising Diffusion Probabilistic Models (DDPM)** [Ho2020] and subsequent work, which reframed generation as iterative denoising of Gaussian noise. Diffusion models surpassed GANs on FID within two years. The key efficiency breakthrough was **Latent Diffusion Models (LDM)** [Rombach2022], which moved the diffusion process into the compressed latent space of a pretrained VAE encoder, which cuts the number of values to denoise about 48-fold for a 512×512 image and enables text-conditioned synthesis at scale. Stable Diffusion (based on LDM) democratized image generation. SDXL [Podell2023] further improved quality with a 3× larger UNet and multi-encoder text conditioning.

The third paradigm is **flow-matching foundation models** (FLUX.1 [Black Forest Labs 2024]) and integrated text-image architectures. FLUX uses rectified flow matching — a simpler, straighter ODE trajectory from noise to data — with a hybrid multimodal transformer (MM-DiT) processing text and image tokens jointly at 12B parameters. These models set a new quality bar for photorealism and prompt adherence. Controllable generation through adapters (ControlNet [Zhang2023], IP-Adapter [Ye2023]) has transformed generation from an open-ended creative tool to a precise design instrument.

A fourth phase, **unified multimodal generation and editing** (2025–2026), now defines the frontier. OpenAI's GPT-4o native image generation (Mar 2025) and Google's Gemini-based "Nano Banana" models (Aug 2025 onward) showed that an LLM-centred multimodal model can generate and edit images conversationally, with strong world knowledge, text rendering and multi-image consistency. Open-weight systems followed. FLUX.1 Kontext and FLUX.2 add in-context and multi-reference editing to rectified-flow transformers. Qwen-Image (20B MMDiT) stood out on text rendering, especially Chinese. HunyuanImage 3.0 is an 80B-parameter MoE that generates natively inside an autoregressive multimodal LLM. Research also revisited the foundations: representation-aligned latent spaces (REPA, RAE), pixel-space diffusion (JiT), next-scale autoregression (VAR) and one-step flow models (MeanFlow). By late 2026 the products had converged on production editing: outputs are layered, transparent or vector files, and dozens of edits can be chained without drift.

---

## Generative Adversarial Networks

### GAN Fundamentals

A GAN [Goodfellow2014] consists of a generator G: ℤ → 𝒳 and discriminator D: 𝒳 → [0,1] trained via a minimax game:

```latex
\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}\!\left[\log D(x)\right] + \mathbb{E}_{z \sim p_z}\!\left[\log(1 - D(G(z)))\right]
```

In practice, non-saturating loss is used for G. Training is notoriously unstable: mode collapse (G produces limited diversity), vanishing gradients (D too strong), and checkerboard artifacts from transposed convolutions.

### StyleGAN (Karras 2019)

StyleGAN [Karras2019] (CVPR 2019) introduced a **style-based generator** that disentangles high-level attributes (pose, age) from stochastic details (hair strands, pores):

1. **Mapping network f: ℤ → 𝒲**: 8-layer MLP maps the input noise z to an intermediate latent space 𝒲, which is more disentangled than Z.
2. **Adaptive Instance Normalization (AdaIN):** At each synthesis network layer, style vectors w ∈ 𝒲 are transformed into scale/bias via learned affine transforms:

```latex
\text{AdaIN}(x_i, y) = y_{s,i} \frac{x_i - \mu(x_i)}{\sigma(x_i)} + y_{b,i}
```

3. **Stochastic noise inputs:** Per-pixel independent noise is added to each synthesis layer, controlling fine-grained texture.

StyleGAN achieves FID of 4.40 on FFHQ 1024×1024. StyleGAN2 [Karras2020] (CVPR 2020) eliminates characteristic "water droplet" artifacts via weight demodulation and introduces path-length regularization for better perceptual path-length.

---

## Variational Autoencoders

VAEs [Kingma2014] parameterize a probabilistic encoder q_φ(z|x) and decoder p_θ(x|z) and maximize the ELBO:

```latex
\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right] - D_{\text{KL}}\!\left(q_\phi(z|x) \| p(z)\right)
```

The reparameterization trick z = μ + σ ⊙ ε, ε ~ N(0,I) enables gradient flow through the sampling operation. VAEs produce continuous, interpolatable latent spaces but blurry reconstructions due to the MSE reconstruction term. The KL divergence enforces a structured prior, enabling generation by sampling from p(z) = N(0,I).

**VQ-VAE** [van den Oord2017] replaces the continuous latent with a discrete codebook of embeddings, learning a vocabulary of visual tokens. VQGAN [Esser2021] adds an adversarial discriminator to the VQ-VAE objective, dramatically sharpening reconstructions and enabling codebook usage at higher compression rates. The Transformer then models the discrete token sequence autoregressively, supporting conditioned generation at megapixel resolution.

---

## Diffusion Models

### DDPM (Ho 2020)

DDPM [Ho2020] (NeurIPS 2020) defines a **forward process** that gradually corrupts data with Gaussian noise over T steps:

```latex
q(x_t | x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1-\beta_t}\, x_{t-1},\; \beta_t \mathbf{I}\right)
```

with variance schedule β_1,...,β_T. By the reparameterization trick, sampling x_t directly from x_0:

```latex
q(x_t | x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar{\alpha}_t}\, x_0,\; (1 - \bar{\alpha}_t) \mathbf{I}\right), \quad \bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)
```

A U-Net ε_θ(x_t, t) is trained to predict the added noise ε at each step, minimizing:

```latex
\mathcal{L}_{\text{DDPM}} = \mathbb{E}_{x_0, \epsilon, t}\!\left[\|\epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon,\; t)\|^2\right]
```

Generation proceeds by iterative denoising from x_T ~ N(0,I) using the reverse process q(x_{t-1}|x_t).

### Latent Diffusion Models (Rombach 2022)

LDM [Rombach2022] (CVPR 2022) operates in the latent space z = E(x) of a pre-trained VQ-regularized autoencoder, reducing spatial dimensions by factor f ∈ {4, 8, 16}. The diffusion model ε_θ(z_t, t, c) is conditioned on context c (text, segmentation, etc.) via cross-attention:

```latex
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V, \quad Q = z_t W_Q,\; K = \tau_\theta(c) W_K,\; V = \tau_\theta(c) W_V
```

where τ_θ is a domain-specific encoder (CLIP text encoder for text-to-image). LDM achieves competitive FID with pixel-space DDPM while training at least 2.7× faster (measured on inpainting).

```mermaid
graph LR
    subgraph Training
        X[Real Image x] --> E[VAE Encoder E]
        E --> Z[Latent z]
        Z --> FW[Forward Diffusion: add noise]
        FW --> Zt[Noisy Latent z_t]
        C[Text Condition c] --> TE[CLIP Text Encoder τ_θ]
        TE --> UNET[LDM U-Net ε_θ]
        Zt --> UNET
        UNET --> eps[Predicted ε]
    end
    subgraph Inference
        ZT[z_T ~ N(0,I)] --> REV[Reverse Denoising T→0]
        C2[Text Prompt] --> TE2[CLIP Encoder]
        TE2 --> REV
        REV --> Z0[Latent z_0]
        Z0 --> D[VAE Decoder D]
        D --> Xhat[Generated Image]
    end
```

### SDXL (Podell 2023)

SDXL [Podell2023] improves LDM by: (1) a 3× larger U-Net backbone with more attention blocks; (2) two text encoders (OpenCLIP ViT-G + CLIP ViT-L) for richer conditioning; (3) multi-aspect-ratio training; (4) a secondary **refiner model** that applies a high-noise-level diffusion pass on generated latents, sharpening fine details without changing composition.

### FLUX.1 (Black Forest Labs 2024)

FLUX.1 [BlackForestLabs2024] is a 12B-parameter text-to-image model using **rectified flow matching** — training the model to predict the straightest possible path from noise to data by targeting the flow vector field:

```latex
\mathcal{L}_{\text{flow}} = \mathbb{E}_{t, x_0, x_1}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right], \quad x_t = (1-t)x_0 + t x_1
```

The architecture is a **hybrid multimodal transformer (MM-DiT)** that processes text and image tokens jointly in the same attention layers, replacing the cross-attention bottleneck. FLUX achieves state-of-the-art text-to-image fidelity on GenEval and other human preference benchmarks as of 2024. FLUX.1 Kontext (2025) extends this to unified generation and editing.

---

## Frontier Text-to-Image and Editing Systems (2025–2026)

### FLUX.1 Kontext and FLUX.2 (Black Forest Labs)

**FLUX.1 Kontext** [BlackForestLabs2025] (May 2025) performs **in-context generation and editing** in latent space. Context-image tokens are concatenated with target tokens in the same flow-matching transformer sequence, so one model handles text-to-image, local and global instruction edits, and character/style consistency across multiple editing turns. **FLUX.2** (Nov 25, 2025) scales the recipe. FLUX.2 [dev] is a **32B-parameter flow-matching transformer** with a new FLUX.2 autoencoder and a Mistral Small 3.2 (24B) vision-language model used for text encoding and prompt upsampling. It supports text-to-image plus single- and **multi-reference editing** in one checkpoint. The distilled **FLUX.2 [klein]** family (4B and 9B, Jan 15, 2026) targets real-time generation. The 4B models are Apache 2.0; the 9B and [dev] models use non-commercial licenses.

**FLUX 3** (2026) replaces the image-only line with one model trained jointly on image, video and audio. **FLUX 3 Image** (1 Oct 2026) accepts up to ten references and explicit **bounding boxes** in the prompt to place, move or resize elements, and outputs up to 4K. **FLUX 3 Image Klein** (15 Oct 2026) is the open-weight 5.6B version (FLUX Kommunity License; runs on an RTX 3090), in a 16-step distilled and a base variant. **FLUX 3.1 Image** (3 Dec 2026, API) adds painted masks and web grounding.

### Qwen-Image Family (Alibaba Qwen)

**Qwen-Image** [QwenTeam2025] (Aug 2025, tech report arXiv 2508.02324) is a **20B MMDiT** conditioned on a Qwen2.5-VL multimodal encoder. Its main strength is complex text rendering, especially multi-line Chinese and mixed-script layouts, achieved with a progressive curriculum from non-text to paragraph-level text. Monthly iterations added **Qwen-Image-Edit** (Aug 2025; Edit-2509 with multi-image input; Edit-2511 with better identity consistency), **Qwen-Image-Layered** (Dec 2025, decomposition into editable RGBA layers) and **Qwen-Image-2512** (Dec 2025, more realistic humans and textures). All are Apache 2.0. **Qwen-Image-2.0** was announced in Feb 2026 with native 2K output, long (~1K-token) typography instructions and unified generation and editing.

Later 2026 releases split into large API models (**Qwen-Image-3.0**, Jul 2026) and a compact open line. **Qwen-Image-2.1** (Sep 2026) cuts the visual generator to **7B parameters** (32 single-stream DiT layers) and merges the separate Edit and Layered models into one. It takes up to 10 reference images, accepts circles, painted marks or masks for local edits, and generates and edits transparent RGBA images natively. Text uses a token-level causal mask and images a chunk-level mask, so prompts and reference images are computed once and cached. Its weights carry a Qwen research license, not the Apache 2.0 of 2025. Qwen-Image-Layered appeared at CVPR 2026.

### HunyuanImage 3.0: Native Multimodal Autoregression (Tencent)

HunyuanImage 3.0 [Tencent2025] (Sep 28, 2025, arXiv 2509.23951) departs from DiT pipelines. Understanding and generation are unified in **one autoregressive multimodal MoE LLM** with 64 experts, **80B total and about 13B active parameters**. Image generation happens natively inside the language model, which lets it use world knowledge and expand sparse prompts by reasoning. At release it was the largest open-weight image-generation MoE. Instruct and distilled (8-step) variants with reasoning-based prompt rewriting and image-to-image editing followed in Jan 2026. Serving needs at least 3×80 GB GPUs for the base model, which illustrates the cost of the "generate inside the LLM" approach.

### Z-Image and Few-Step Distillation (Alibaba Tongyi)

**Z-Image** (arXiv 2511.22699, Nov 2025) shows that a compact model can compete with much larger ones. It is a **6B Scalable Single-Stream DiT (S3-DiT)** that concatenates text, visual-semantic and VAE tokens into one sequence. **Z-Image-Turbo** is distilled with Decoupled-DMD plus RL (DMDR) to **8 NFEs**, runs in under a second on an H800, and fits in 16 GB consumer GPUs. It was the top-ranked open-weight model on the Artificial Analysis text-to-image leaderboard in Dec 2025.

### Proprietary Frontier

- **OpenAI:** GPT-4o image generation (Mar 2025; API as `gpt-image-1`) introduced native generation inside a multimodal LLM. GPT Image 2 (Apr 2026) and 2.5 (Sep) followed. **Images 2.6** (4 Nov 2026) is about 50% faster than its predecessor. The API offers a fast *Flare* model (as little as 6 s at low quality) and a higher-quality *Sunburst* model, plus region markup, SVG export, looping GIFs and a "complexity" setting that controls how much the model plans.
- **Google:** Nano Banana (Gemini 2.5 Flash Image, Aug 2025), Nano Banana Pro (Gemini 3 Pro, Nov 2025), then 2 and 2.1 during 2026. **Nano Banana 3** (8 Dec 2026) isolates any object from a tap or a sentence, splits a flat image into background, object and text layers while filling in what was hidden, edits by exact hex colour, and outputs transparent images or SVG with live text. Native output is 1K/2K, with upscaling to 8K. Every image carries SynthID and C2PA credentials.
- **ByteDance:** Seedream 4.0 (Sep 2025) unified generation and editing at up to 4K. **Seedream 5.5** (Nov 2026) is trained to keep unedited regions identical at pixel level, which ByteDance demonstrates over 100 successive edits. It generates RGBA images directly and reports a 0.4% severe text-corruption rate in its own tests.
- **Others:** Meta's Muse Image 2 (15 Dec 2026) and Microsoft's MAI-Image-2.7 (Nov 2026) also rank among the top ten models on Artificial Analysis.

| System | Developer | Released | Architecture | Open weights |
|---|---|---|---|---|
| FLUX.1 Kontext | Black Forest Labs | May 2025 | Rectified-flow MM-DiT, in-context editing | [dev] non-commercial |
| Qwen-Image | Alibaba Qwen | Aug 2025 | 20B MMDiT + Qwen2.5-VL encoder | Yes (Apache 2.0) |
| HunyuanImage 3.0 | Tencent | Sep 2025 | 80B-total / 13B-active AR MoE multimodal LLM | Yes (community license) |
| FLUX.2 [dev] | Black Forest Labs | Nov 2025 | 32B flow transformer + Mistral Small 3.2 VLM | Non-commercial |
| Z-Image(-Turbo) | Alibaba Tongyi | Nov 2025 | 6B single-stream DiT; 8-step distilled | Yes |
| FLUX.2 [klein] | Black Forest Labs | Jan 2026 | 4B / 9B distilled | 4B Apache 2.0 |
| Qwen-Image-2.1 | Alibaba Qwen | Sep 2026 | 7B single-stream DiT; unified editing and RGBA | Research license |
| FLUX 3 Image Klein | Black Forest Labs | Oct 2026 | 5.6B; bounding-box layout control; up to 10 references | Yes (FLUX Kommunity License) |
| MiniMax-H3-Image | MiniMax | Nov 2026 | Image model built on H3 (video); 4K in under 10 s (vendor) | Yes (community license) |
| GPT-4o image gen → Images 2.6 | OpenAI | Mar 2025 → Nov 2026 | Native multimodal LLM generation | No |
| Nano Banana → Nano Banana 3 | Google DeepMind | Aug 2025 → Dec 2026 | Gemini-based image generation; layers, SVG | No |
| Seedream 5.5 | ByteDance Seed | Nov 2026 | Pixel-preserving multi-turn editing; native RGBA | No |

---

## Research Directions: Tokenizers, Latent Spaces and Few-Step Generation

### Next-Scale Autoregression (VAR)

VAR [Tian2024] (NeurIPS 2024 Best Paper) replaces raster-order next-token prediction with **next-scale prediction**. A multi-scale VQ tokenizer represents an image as token maps of increasing resolution, and a GPT-style transformer predicts each whole scale in parallel, conditioned on all coarser scales. This gave the first GPT-style autoregressive model to beat strong diffusion transformers on ImageNet FID with much faster sampling, and the paper showed clean power-law scaling.

### Representation Alignment and Representation Autoencoders

**REPA** [Yu2025] (ICLR 2025) adds a regularizer that aligns intermediate DiT hidden states with features from a frozen self-supervised encoder (e.g. DINOv2). This speeds up DiT/SiT training substantially. **RAE** [Zheng2025] (NYU, ICLR 2026, arXiv 2510.11690) goes further and replaces the VAE altogether. A **frozen pretrained representation encoder** (DINOv2, SigLIP2) is paired with a trained ViT decoder, and diffusion runs in this semantic latent space using a wide, shallow "DDT head" (DiT^DH). With a DINOv2-B encoder, the authors report reconstruction rFID of 0.57 and generation gFID of 2.16 after only 80 epochs (DiT^DH-XL); with longer training and guidance it reaches 1.13 on ImageNet 256×256. Their argument is that semantically structured latents are easier to model than reconstruction-only VAE latents.

```latex
% REPA: align projected DiT hidden state h_t (noisy input) with frozen encoder features y* of the clean image
\mathcal{L} = \mathcal{L}_{\text{flow}} + \lambda\, \mathbb{E}\Big[-\tfrac{1}{N}\textstyle\sum_{n} \mathrm{sim}\big(y^*_{n},\, g_\phi(h_{t,n})\big)\Big]
```

### Pixel-Space Diffusion: "Let Denoising Models Denoise" (JiT)

JiT [Li2025] (Tianhong Li and Kaiming He, CVPR 2026, arXiv 2511.13720) revisits **pixel-space** diffusion with plain large-patch ViTs ("Just image Transformers", e.g. 16×16 or 32×32 patches at 256–512 px) and no tokenizer, pre-training or auxiliary losses. Its key argument is that the network should **predict the clean image (x-prediction)** rather than noise or velocity. Natural images lie on a low-dimensional manifold, while noise does not, so high-dimensional patch tokens are only tractable with x-prediction. This challenges the assumption that latent autoencoders are necessary for high-resolution diffusion. JiT-G (2B parameters) reports an FID of **1.82 at 256×256 and 1.78 at 512×512**, at the same token count and nearly the same compute for both resolutions. That is close to SiT with a VAE (2.06 / 2.62) but behind latent models that use pretrained DINOv2 features (RAE: 1.13).

The idea is moving into text-to-image. **Nitro-P** (AMD, Nov 2026; open weights and training code) pairs a transformer that plans at patch level with a light U-Net that restores pixels. AMD reports GenEval 0.88 at 512×512 and a distilled one-step version.

### One-Step Generation: MeanFlow

MeanFlow [Geng2025] (Geng, Deng, Bai, Kolter, He; NeurIPS 2025 Oral, arXiv 2505.13447) trains a network to predict the **average velocity** over an interval instead of the instantaneous velocity of flow matching. This allows one-step (1-NFE) sampling without distillation:

```latex
% Average velocity over [r, t] and the MeanFlow identity used as training target
u(z_t, r, t) = \frac{1}{t-r}\int_r^t v(z_\tau, \tau)\, d\tau, \qquad
u(z_t, r, t) = v(z_t, t) - (t-r)\, \frac{d}{dt} u(z_t, r, t)
```

Trained from scratch, MeanFlow reports an FID of 3.43 with a single function evaluation on ImageNet 256×256. Together with consistency models and DMD-style distillation (as used in Z-Image-Turbo), it narrows the gap between one-step and many-step generation.

---

## Controllable Generation

### ControlNet (Zhang 2023)

ControlNet [Zhang2023] (ICCV 2023) adds spatial conditioning (edges, depth maps, segmentation, human pose, normals) to frozen pretrained diffusion models by cloning the encoder of the U-Net and connecting it to the original through **zero-initialized convolutions**:

```latex
\mathbf{y}_c = \mathcal{F}(x; \Theta) + \mathcal{Z}(\mathcal{F}(x + \mathcal{Z}(c; \Theta_{z1}); \Theta_c); \Theta_{z2})
```

where Z(·; ·) is a zero-convolution layer (initialized to zero weight and bias). During early training, the zero convolutions produce zero output, ensuring no harmful gradients corrupt the pretrained backbone. ControlNet enables pixel-precise control (e.g., conditioning on a Canny edge map or human keypoint skeleton) while preserving generalization from the base model.

### IP-Adapter (Ye 2023)

IP-Adapter [Ye2023] (arXiv 2023) achieves image-prompt conditioning for frozen text-to-image models with only 22M additional parameters. A **decoupled cross-attention** mechanism adds image-feature cross-attention layers (separate from the text cross-attention) to each U-Net block:

```latex
\text{Attn}(Q, K_{\text{text}}, V_{\text{text}}) + \lambda \cdot \text{Attn}(Q, K_{\text{img}}, V_{\text{img}})
```

Image features are extracted via a frozen CLIP image encoder and projected to match the U-Net's cross-attention dimension. IP-Adapter generalizes across custom fine-tuned models sharing the same base and is composable with ControlNet.

---

## Evaluation Metrics

### FID (Fréchet Inception Distance)

FID [Heusel2017] measures the distance between feature distributions of real and generated images in the InceptionV3 feature space:

```latex
\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)
```

Lower FID → more realistic distribution. FID is sensitive to sample size and image resolution; comparisons require identical evaluation protocols. Common thresholds: FID < 5 is considered excellent for unconditional generation.

### Inception Score (IS)

```latex
\text{IS} = \exp\!\left(\mathbb{E}_{x}\left[D_{\text{KL}}\!\left(p(y|x) \| p(y)\right)\right]\right)
```

IS rewards high conditional confidence (sharp images) and high marginal entropy (diversity). IS is less reliable than FID and sensitive to Inception model choice.

### CLIPScore

For text-to-image, CLIPScore [Hessel2021] measures cosine similarity between CLIP embeddings of generated image and text prompt:

```latex
\text{CLIPScore}(I, T) = \max(100 \cdot \cos(\mathbf{e}_I, \mathbf{e}_T), 0)
```

Higher CLIPScore → better text-image alignment. Limitations: CLIP has known biases and cannot capture spatial or compositional accuracy.

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|---|---|---|---|---|
| Generative Adversarial Networks | Goodfellow, Pouget-Abadie, Mirza et al. | 2014 | NeurIPS | Minimax adversarial training for implicit generative models |
| Auto-Encoding Variational Bayes (VAE) | Kingma, Welling | 2014 | ICLR | ELBO objective; reparameterization trick; continuous latent space generation |
| A Style-Based Generator Architecture for GANs (StyleGAN) | Karras, Laine, Aila | 2019 | CVPR | Mapping network; AdaIN; disentangled 𝒲 space; stochastic noise |
| Taming Transformers for High-Resolution Image Synthesis (VQGAN) | Esser, Rombach, Ommer | 2021 | CVPR (Oral) | VQ codebook + adversarial training + autoregressive transformer |
| Denoising Diffusion Probabilistic Models (DDPM) | Ho, Jain, Abbeel | 2020 | NeurIPS | Markovian diffusion forward process; noise-prediction U-Net; surpassed GANs |
| High-Resolution Image Synthesis with Latent Diffusion Models (LDM/SD) | Rombach, Blattmann, Lorenz, Esser, Ommer | 2022 | CVPR | Diffusion in VAE latent space; cross-attention conditioning; at least 2.7× training speed-up over pixel space |
| SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis | Podell, English, Lacey et al. | 2023 | arXiv | 3× larger U-Net; dual text encoders; refiner stage |
| Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet) | Zhang, Rao, Agrawala | 2023 | ICCV | Zero-convolution spatial conditioning adapters for frozen diffusion models |
| IP-Adapter: Text Compatible Image Prompt Adapter | Ye, Zhang, Liu, Han, Yang | 2023 | arXiv | Decoupled cross-attention for image prompt conditioning; 22M parameters |
| Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction (VAR) | Tian, Jiang, Yuan, Peng, Wang | 2024 | NeurIPS (Best Paper) | Coarse-to-fine next-scale prediction; GPT-style AR surpasses DiT on ImageNet |
| Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think (REPA) | Yu et al. | 2025 | ICLR | Align DiT hidden states with frozen SSL features; much faster convergence |
| FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space | Black Forest Labs | 2025 | arXiv | Sequence-concatenated context tokens; unified generation and multi-turn editing |
| Mean Flows for One-step Generative Modeling (MeanFlow) | Geng, Deng, Bai, Kolter, He | 2025 | NeurIPS (Oral) | Average-velocity training; 1-NFE FID 3.43 on ImageNet 256 from scratch |
| Qwen-Image Technical Report | Qwen Team (Alibaba) | 2025 | arXiv 2508.02324 | 20B MMDiT; state-of-the-art complex and Chinese text rendering; editing variants |
| HunyuanImage 3.0 Technical Report | Tencent Hunyuan | 2025 | arXiv 2509.23951 | 80B-total MoE native multimodal autoregressive generation |
| Diffusion Transformers with Representation Autoencoders (RAE) | Zheng, Ma, Tong, Xie | 2025 | ICLR 2026 | Frozen DINOv2/SigLIP2 encoder + ViT decoder as diffusion latent space |
| Back to Basics: Let Denoising Generative Models Denoise (JiT) | Li, He | 2025 | CVPR 2026 | Pixel-space large-patch ViT diffusion with x-prediction; no tokenizer |
| Z-Image (technical report) | Tongyi-MAI (Alibaba) | 2025 | arXiv 2511.22699 | 6B single-stream DiT; 8-step Turbo via Decoupled-DMD + RL |

---

## Benchmark Performance

| Model | Dataset/Benchmark | Metric | Score | Notes |
|---|---|---|---|---|
| StyleGAN2 | FFHQ 256×256 | FID ↓ | 3.8 | Unconditional; as reported [Karras2020] |
| StyleGAN2 | FFHQ 1024×1024 | FID ↓ | 2.84 | Uncond high-res generation |
| DDPM | CIFAR-10 uncond | FID ↓ | 3.17 | Pixel-space; 1000 diffusion steps |
| LDM (f=4) | CelebA-HQ 256 | FID ↓ | 5.11 | Latent diffusion; 200 DDIM steps |
| Stable Diffusion 2.1 | COCO (30K val) | CLIPScore ↑ | 31.9 | Text-to-image; CLIP ViT-L/14 |
| SDXL | PartiPrompts | FID ↓ | ~14.0 | Not publicly reported at exact protocol; indicative |
| FLUX.1-dev | GenEval Overall | Accuracy ↑ | 0.66 | Prompt-following benchmark; 12B params |
| ControlNet (SD1.5) | COCO val2017 | FID ↓ | ~16.0 | Canny-conditioned; indicative, protocol-sensitive |
| MeanFlow (XL) | ImageNet 256 class-cond. | FID ↓ (1-NFE) | 3.43 | One step, trained from scratch [Geng2025] |
| RAE: DiT^DH-XL + DINOv2-B | ImageNet class-cond. | gFID ↓ | 2.16 | Only 80 epochs; rFID 0.57 (official repo); 1.13 with full training and guidance [Zheng2025] |
| JiT-G/16 (pixel space) | ImageNet 256 class-cond. | FID ↓ | 1.82 | 2B params; no tokenizer or pre-training; 1.78 at 512 px (JiT-G/32) [Li2025] |
| Z-Image-Turbo | Artificial Analysis T2I Arena | Rank | #8 overall, #1 open-weight | Dec 2025; Elo-based human preference; #80 on the Dec 2026 board |
| GPT Image 2.6 Sunburst | Artificial Analysis T2I v2.1 | Elo ↑ | 1265 (#1) | 29 Dec 2026; Nano Banana 3: 1214 (#5); Seedream 5.5: 1134 (#18) |
| Ming-Image-0.2-Design | Artificial Analysis T2I v2.1 | Elo ↑ | 1094 (#27) | Best open-weight model on 29 Dec 2026; then H3-Image (1064) and Qwen-Image-2.1 (1046) |

*Note: many FLUX and SDXL scores are not reported under standardized FID protocols; human preference evaluations (ELO ratings, user studies) are increasingly preferred. By 2026, frontier text-to-image systems are compared mainly on public preference arenas (e.g. Artificial Analysis, LMArena) and on compositional or text-rendering suites (GenEval, DPG-Bench, OneIG-Bench, LongText-Bench), where vendor-reported numbers often use non-identical protocols.*

---

## Pros & Cons

| Aspect | Pros | Cons |
|---|---|---|
| GAN-based generation (StyleGAN) | Very fast inference (single forward pass); excellent high-resolution face quality; controllable latent space | Training instability; mode collapse risk; limited generalization to diverse prompts |
| VAE/VQGAN | Tractable likelihood; smooth interpolation; discrete tokens enable LLM-style modeling | Lower visual quality than GANs/diffusion without adversarial component; codebook collapse |
| Diffusion models (LDM/SD/SDXL) | High diversity; excellent text-image alignment; stable training; composable with adapters | Slow iterative inference (10–50 steps); memory intensive; harder to control spatial layout precisely |
| Flow matching (FLUX) | Straighter ODE paths → fewer inference steps; better scaling; multimodal joint attention | Extremely large models (12B+); high VRAM requirement; proprietary details not fully published |
| Unified generation + editing (FLUX.2, Qwen-Image-Edit, Nano Banana) | One model for T2I, instruction edits and multi-reference composition; strong identity consistency | 20–32B+ parameters; edit locality and identity drift over many turns; licensing varies |
| Native multimodal AR generation (HunyuanImage 3.0, GPT-4o) | World knowledge and reasoning inside generation; conversational editing | Very expensive serving (≥3×80 GB GPUs for 80B MoE); slower than distilled DiTs |
| Few-step / compact models (Z-Image-Turbo, MeanFlow, FLUX.2 [klein], Qwen-Image-2.1, FLUX 3 Klein) | Sub-second generation on consumer GPUs; cheap deployment | Diversity loss from distillation; quality ceiling below largest models on hard prompts |

---

## Open Problems & Research Gaps

- **Compositional generation failure:** Current text-to-image models struggle with attribute binding (e.g., "a red cube next to a blue sphere"), negation, and spatial relationships; structured scene-graph conditioning is an active direction.
- **Inference acceleration without quality loss:** Distillation (consistency models, SDXL-Lightning, TurboEdit) achieves 1–4 step generation but still lags quality of full diffusion at high guidance scales; flow-matching models partially address this.
- **3D consistency and multi-view generation:** Generating consistent images from multiple viewpoints (required for 3D reconstruction and NeRF initialization) remains challenging; score distillation sampling (SDS) approaches suffer from over-saturation and blurriness.
- **Fine-grained controllability beyond adapters:** ControlNet provides structural control but joint optimization of content, style, identity, and spatial layout simultaneously without artifacts remains unsolved.
- **Evaluation beyond FID:** FID correlates poorly with human preference for text-to-image; better metrics capturing attribute binding, counting accuracy, and compositional understanding are needed.
- **Memorization and copyright:** Large diffusion models memorize training samples; quantifying and mitigating unintended reproduction is an unresolved technical and legal challenge.
- **Video generation consistency:** Extending image generation to temporally consistent video while keeping per-frame quality and long-range coherence remains the frontier challenge. Veo 3/3.1 and Gemini Omni (Google), Seedance 2.5 (ByteDance; 30 s in one pass) and open-weight models such as Wan 2.2 and MiniMax H3 have greatly improved physics and audio-visual sync, but minute-long consistency and controllability remain open. OpenAI's Sora 2, a landmark of late 2025, was shut down in 2026 (see [Video Generation](../10_generative_vision/02_video_generation.md)).
- **Which latent space?** RAE, REPA and JiT challenge the standard VAE latent. It is unsettled whether generation should happen in semantic encoder spaces, reconstruction latents or raw pixels, and how this choice interacts with text rendering and fine-detail fidelity.
- **Drift over many edits:** Vendors now advertise 100-round editing (Seedream 5.5) and layer-exact changes (Nano Banana 3), but the evidence so far is mostly their own demonstrations and tests, not a shared benchmark of cumulative damage to unedited regions.
- **Long-form typography and layout:** Short text rendering is now largely solved (Qwen-Image, Nano Banana, GPT Image). Dense multi-paragraph layouts, infographics and exact multilingual typesetting from ~1K-token instructions remain error-prone.
- **Provenance and misuse:** Photorealistic, identity-preserving editing at consumer scale raises deepfake and attribution concerns. Watermarking (e.g. SynthID) and C2PA metadata are deployed by some vendors but are not robust to all transformations and are absent from most open-weight models. Law is catching up: Article 50(2) of the EU AI Act requires machine-readable marking of synthetic images. It has applied to new systems since 2 Aug 2026 and, after a grace period, to systems already on the market since 2 Dec 2026.

---

## Further Reading

- [LDM / Stable Diffusion paper (arXiv:2112.10752)](https://arxiv.org/abs/2112.10752) — CVPR 2022 [Rombach2022]
- [DDPM project page (Ho et al.)](https://hojonathanho.github.io/diffusion/) — NeurIPS 2020 [Ho2020]
- [ControlNet paper (arXiv:2302.05543)](https://arxiv.org/abs/2302.05543) — ICCV 2023 [Zhang2023]
- [FLUX.1 official GitHub (black-forest-labs)](https://github.com/black-forest-labs/flux) — Official inference code and model cards
- [Taming Transformers / VQGAN project page](https://compvis.github.io/taming-transformers/) — CVPR 2021 [Esser2021]
- [IP-Adapter GitHub (tencent-ailab)](https://github.com/tencent-ailab/IP-Adapter) — Official implementation [Ye2023]
- [FLUX.2 GitHub (black-forest-labs)](https://github.com/black-forest-labs/flux2) — FLUX.2 [dev] and [klein] inference code
- [Qwen-Image GitHub (QwenLM)](https://github.com/QwenLM/Qwen-Image) — Qwen-Image, Edit, Layered, 2512 [QwenTeam2025]
- [HunyuanImage-3.0 GitHub (Tencent-Hunyuan)](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0) — Native multimodal AR MoE [Tencent2025]
- [Z-Image GitHub (Tongyi-MAI)](https://github.com/Tongyi-MAI/Z-Image) — 6B single-stream DiT and Turbo
- [RAE GitHub](https://github.com/bytetriper/RAE) — Representation autoencoders [Zheng2025]
- [JiT GitHub](https://github.com/LTH14/JiT) — Pixel-space x-prediction diffusion [Li2025]
- [Nano Banana 3](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · [Images 2.6](https://openai.com/index/introducing-images-2-6/) · [Seedream 5.5](https://seed.bytedance.com/en/blog/more-realistic-images-more-stable-editing-across-100-rounds-introducing-seedream-5-5) — Late-2026 vendor announcements
- [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) · [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) · [FLUX release notes](https://docs.bfl.ml/release-notes) — Late-2026 open weights
- [Artificial Analysis text-to-image leaderboard](https://artificialanalysis.ai/image/leaderboard/text-to-image) — Elo from pairwise human votes
- [MeanFlow GitHub](https://github.com/Gsunshine/meanflow) — One-step generative modeling [Geng2025]
- [VAR paper (arXiv:2404.02905)](https://arxiv.org/abs/2404.02905) — NeurIPS 2024 Best Paper [Tian2024]
