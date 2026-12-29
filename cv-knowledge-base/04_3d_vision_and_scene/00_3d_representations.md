# 3D Representations: Point Clouds, Voxels, Meshes, Implicit Surfaces, and Neural Fields

> **Last Updated:** December 2026
> **Level:** Advanced
> **Related Sections:** [NeRF and Variants](./01_nerf_and_variants.md) · [Gaussian Splatting](./02_gaussian_splatting.md) · [SfM and SLAM](./03_sfm_and_slam.md) · [3D Generation](./04_3d_generation.md)

> **🆕 December 2026 update:**
> - New section on two ways of storing a scene without storing its geometry: **posed views** (World Labs' Atlas) and **programs** ("3D as code").
> - **HKTex** is now described with numbers from the paper (arXiv 2609.07557). It is compact (~97 KB per asset) but renders far slower than a UV texture, so its speed entry in the trade-off table was corrected.
> - Pointmap section: VGGT-Ω drops the pointmap head altogether and keeps only cameras and depth.

> **October 2026 update:**
> - New section on **pointmaps and ray maps as a learned 3D representation**, the output format of feed-forward reconstructors such as VGGT (CVPR 2025 Best Paper), π³, MapAnything and Depth Anything 3.
> - New section on **intrinsic surface textures**: Heat Kernel Textures (HKTex), the ECCV 2026 Best Paper, which replaces UV atlases with anisotropic heat kernels ("geodesic Gaussians") defined directly on the mesh.
> - New section on **structured sparse-voxel latents** (TRELLIS SLAT and TRELLIS.2's O-Voxel, the CVPR 2026 Best Student Paper) as the representation now behind state-of-the-art 3D generation.
> - 3DGS became a standard interchange format with the ratified Khronos `KHR_gaussian_splatting` glTF extension. Ray-traced primitive variants (3DGRT/3DGUT, EVER, Radiant Foam) blur the line between splats and volumes.
> - Trade-off table, Key Papers, Benchmark, Open Problems and Further Reading extended accordingly.

---

## Overview

The choice of 3D representation is the foundational architectural decision in any 3D vision system. Each representation makes fundamentally different trade-offs among memory footprint, geometric fidelity, rendering speed, editability, and learnability. Over the past decade, the field has moved from classical discrete representations (point clouds, voxels, meshes) toward continuous implicit functions (SDFs, occupancy fields) and, more recently, toward neural fields (NeRF) and explicit probabilistic primitives (3D Gaussian Splatting). Understanding these trade-offs at a rigorous level is essential for selecting the right backbone for tasks ranging from robotic manipulation to photorealistic content creation.

The taxonomy of 3D representations divides broadly into **explicit** and **implicit** paradigms. Explicit representations (point clouds, voxels, meshes, Gaussians) directly store geometric primitives in memory, affording fast rendering and easy manipulation but limited resolution-efficiency trade-offs. Implicit representations encode geometry as the level-set of a learned or analytic scalar field — signed distance functions, occupancy probabilities, or radiance fields — enabling theoretically unlimited resolution at the cost of expensive query operations. The boundary between these categories has blurred considerably with the advent of hybrid approaches such as Instant-NGP [MüllerEtAl2022], which embeds implicit MLP queries into explicit hash-grid lookups.

A crucial but often underappreciated dimension is **supervision signal compatibility**: point clouds arise naturally from LiDAR and stereo, voxels from CT/MRI, meshes from artist pipelines and MVS marching cubes, while implicit neural fields are trained directly from posed RGB images. This diversity of acquisition pathways means that real-world 3D vision pipelines frequently must transcode between representations — e.g., fitting a NeRF from images, then extracting a mesh for physics simulation, then converting to a point cloud for downstream learning.

---

## Point Clouds

A point cloud is the most primitive 3D representation: an unordered set $\mathcal{P} = \{p_i \in \mathbb{R}^d\}_{i=1}^N$ where each point carries at minimum $(x, y, z)$ coordinates and optionally color, normal, and semantic attributes. Point clouds are the direct output of LiDAR sensors and stereo/depth reconstruction algorithms and require no connectivity information.

### PointNet and PointNet++ [Qi2017a, Qi2017b]

The seminal breakthrough for deep learning on point clouds was PointNet [Qi2017a], published at CVPR 2017 by Charles R. Qi, Hao Su, Kaichun Mo, and Leonidas J. Guibas (Stanford). PointNet addresses the core challenge of **permutation invariance**: a point cloud $\{p_1, \ldots, p_N\}$ represents the same shape regardless of the ordering of points, which standard convolutions cannot handle. PointNet's solution is architecturally elegant: apply a shared MLP pointwise to lift each point to a high-dimensional feature, then aggregate with a symmetric function (global max pooling) to obtain an order-invariant global descriptor.

```
# PointNet global feature extraction (pseudocode)
for p_i in point_cloud:
    f_i = MLP(p_i)           # shared weights, point-independent
global_feat = maxpool({f_i}) # symmetric aggregation
```

A critical regularizer is the **T-Net** (mini-PointNet producing a 3×3 then 64×64 alignment matrix), which learns to canonicalize the input before feature extraction. PointNet achieves strong classification and part-segmentation on ModelNet40 and ShapeNet Part respectively, but lacks a mechanism to capture local geometric structure.

PointNet++ [Qi2017b], published at NeurIPS 2017 by the same group, addresses this by recursively applying PointNet on nested local neighborhoods. The architecture introduces **farthest point sampling** (FPS) to select representative centroids, **ball query** to group neighbors within radius $r$, and a **multi-scale grouping** (MSG) strategy for non-uniform density. Formally, a set abstraction level maps $\{(x_i, f_i)\}$ to $\{(y_j, g_j)\}$ where $y_j$ are subsampled centroids and $g_j$ are features aggregated from local neighborhoods.

**Limitations of point clouds:** No intrinsic topology, making surface rendering expensive (e.g., requires splatting or meshing); storage scales linearly with scene complexity; fixed density creates artifacts near boundaries; and deep networks operating on points face $O(N^2)$ attention or $O(N \log N)$ nearest-neighbor costs at scale.

---

## Voxel Grids and Sparse Voxels

Voxel representations discretize 3D space into a regular grid of cubic cells, enabling straightforward application of 3D convolutions. A dense voxel grid at resolution $V^3$ requires $O(V^3)$ memory — $64^3 = 262,144$ cells, $256^3 = 16.7M$ cells — which becomes prohibitive for large scenes or high-resolution geometry.

### MinkowskiNet [Choy2019]

Choy, Gwak, and Savarese at CVPR 2019 introduced **4D Spatio-Temporal ConvNets (MinkowskiNet)**, which operationalizes **sparse convolutions** via the Minkowski Engine. Rather than allocating memory for all $V^3$ voxels, only occupied voxels are stored as a sparse tensor indexed by integer coordinates. Generalized sparse convolutions apply standard kernels only at occupied sites, achieving dramatic memory and compute savings for real-world 3D data (which is typically less than 1% occupied). The library handles automatic differentiation for backpropagation through sparse operations and was essential for enabling large-scale outdoor 3D semantic segmentation (e.g., on SemanticKITTI).

**VoxNet, Occupancy Grid, and TSDF:** Earlier works (Maturana & Scherer 2015, ICRA) operated on dense occupancy voxel grids for object detection. The **Truncated Signed Distance Function (TSDF)** — a voxel grid where each cell stores the truncated distance to the nearest surface — is the standard dense 3D map format in RGB-D SLAM (e.g., KinectFusion, InfiniTAM).

---

## Polygon Meshes

A triangle mesh $\mathcal{M} = (\mathcal{V}, \mathcal{F})$ with vertex set $\mathcal{V} \subset \mathbb{R}^3$ and face set $\mathcal{F} \subset \mathbb{N}^3$ is the dominant representation in computer graphics, animation, and physical simulation. Meshes are compact, GPU-rasterizable, and support UV texturing. However, mesh generation from raw sensor data or neural optimization is notoriously difficult due to topological constraints — differentiable mesh extraction typically requires knowing the topology in advance or using marching cubes post-hoc.

**Differentiable Rendering with Meshes:** PyTorch3D (Ravi et al. 2020) and SoftRas (Liu et al. 2019) introduced differentiable rasterizers that allow gradients to flow back to vertex positions from rendered images, enabling mesh-based inverse rendering. **NMR (Neural Mesh Renderer)** [Kato 2018] was an early approximation. MeshGPT [Siddiqui2024, CVPR 2024] revisits meshes from a generative perspective, training a decoder-only GPT-style transformer to autoregressively generate triangle sequences, directly producing compact, artist-quality meshes rather than density fields.

---

## Implicit Representations: SDF and Occupancy Networks

### DeepSDF [Park2019]

Park, Florence, Straub, Newcombe, and Lovegrove (Facebook Reality Labs) introduced **DeepSDF** at CVPR 2019. A signed distance function $f: \mathbb{R}^3 \to \mathbb{R}$ maps each query point $x$ to its signed distance to the nearest surface: negative inside, positive outside, zero on the surface. The surface is the zero level-set $\mathcal{S} = \{x : f(x) = 0\}$.

DeepSDF parameterizes $f_\theta(x, z)$ as a feed-forward MLP conditioned on a latent code $z \in \mathbb{R}^{256}$ via a **probabilistic auto-decoder**: latent codes and decoder weights are jointly optimized at training time; at test time, $z$ is inferred by gradient descent to minimize reconstruction loss on the observed surface. This auto-decoder design (no encoder needed at training) achieves better generalization than encoder-decoder architectures.

```
# SDF surface condition
f(x) = 0   ← surface
f(x) < 0   ← inside
f(x) > 0   ← outside

# Eikonal constraint for valid SDF:
||∇_x f(x)|| = 1   (almost everywhere)
```

### Occupancy Networks [Mescheder2019]

Mescheder, Oechsle, Niemeyer, Nowozin, and Geiger (Max Planck / University of Tübingen) presented **Occupancy Networks** at CVPR 2019 concurrently with DeepSDF. Rather than signed distance, they predict a binary occupancy probability $o_\theta(x, z) \in [0, 1]$ — whether point $x$ is inside the shape given latent $z$. The surface is the $0.5$ iso-surface. A 5-block ResNet processes $(x, z)$ jointly. Surfaces are extracted at inference via multiresolution MISE (Marching Cubes with adaptive subdivision).

**Key difference from DeepSDF:** Occupancy is easier to supervise (binary labels) and naturally handles non-watertight surfaces, but DeepSDF's signed distance provides richer geometric information (gradients give surface normals directly).

---

## Neural Radiance Fields (NeRF)

NeRF [Mildenhall2020, ECCV 2020] redefines scene representation as a continuous volumetric function mapping 5D input $(x, y, z, \theta, \phi)$ — 3D position and 2D viewing direction — to volume density $\sigma$ and view-dependent color $c = (r, g, b)$. Novel views are synthesized via differentiable volume rendering (see [01_nerf_and_variants.md](./01_nerf_and_variants.md) for the full rendering equation). NeRF's key properties are: (1) implicit representation requiring no explicit geometry; (2) view-dependent appearance from the directional input; (3) training purely from posed RGB images via photometric loss; (4) continuity enabling arbitrary-resolution rendering.

The main weaknesses are slow training (hours to days per scene) and slow rendering (seconds per frame), motivating the acceleration line Instant-NGP → Zip-NeRF → and eventually 3DGS which replaces the implicit field entirely with explicit Gaussian primitives.

---

## 3D Gaussian Splatting (3DGS)

Kerbl, Kopanas, Leimkühler, and Drettakis (INRIA) introduced **3D Gaussian Splatting** at SIGGRAPH 2023, representing a scene as a set of anisotropic 3D Gaussians — each defined by a mean $\mu \in \mathbb{R}^3$, a covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized via rotation $R$ and scale $S$ for positive semi-definiteness), opacity $\alpha$, and spherical harmonic coefficients for view-dependent color. Rendering proceeds via tile-based differentiable rasterization (splatting) rather than volume marching, achieving 100+ FPS at 1080p. See [02_gaussian_splatting.md](./02_gaussian_splatting.md) for full details.

**3DGS as an interchange format (2026).** By 2026, Gaussian splats had moved from a research artefact to a standard asset type. The Khronos Group ratified the `KHR_gaussian_splatting` glTF 2.0 extension, with contributors from Cesium, Niantic Spatial, Esri, NVIDIA, Huawei and Autodesk. It stores each splat as a `POINTS` primitive with `POSITION`, a unit-quaternion `ROTATION`, a linear `SCALE`, a linear `OPACITY`, and SH coefficients up to degree 3. Separately, ray-traced Gaussian/ellipsoid variants (3DGRT [MoenneLoccoz2024], 3DGUT [Wu2025, CVPR 2025 Oral], EVER [Mai2024]) and Radiant Foam's ray-traced Delaunay/Voronoi mesh [Govindarajan2025] show that the same primitives can be rendered *exactly* (volumetrically) rather than by approximate splatting. That narrows the conceptual gap between 3DGS and NeRF-style volumes.

---

## Pointmaps and Ray Maps: Learned Per-Pixel Geometry

A representation that has become central since 2024 is the **pointmap**: a dense image-aligned tensor $X \in \mathbb{R}^{H \times W \times 3}$ that assigns a 3D point, expressed in a chosen reference frame, to every pixel. DUSt3R [Wang2024] introduced pointmaps as a regression target. Because cameras, depth and correspondences can all be read off a pointmap, the representation unifies tasks that classical pipelines treat separately (see [03_sfm_and_slam.md](./03_sfm_and_slam.md)).

From 2025, a family of large feed-forward models made pointmaps (and their factorized variants) the default output of multi-view 3D perception:

- **VGGT** [Wang2025, CVPR 2025 Best Paper] (Oxford VGG + Meta AI) is a ~1B-parameter transformer. From one to hundreds of views it predicts camera intrinsics/extrinsics, depth maps, pointmaps and 3D point tracks in a single forward pass, typically in under a second.
- **π³** [Wang2025b, ICLR 2026] removes the fixed reference view. A fully permutation-equivariant architecture predicts affine-invariant camera poses and scale-invariant *local* pointmaps.
- **MapAnything** [Keetha2026, 3DV 2026] (Meta Reality Labs + CMU) factorizes geometry into per-view **depth maps, local ray maps (per-pixel ray directions), camera poses and a single metric scale factor**. It accepts optional intrinsics, poses or depth as extra inputs and covers 12+ reconstruction tasks with one model.
- **Depth Anything 3** [Lin2026, ICLR 2026] (ByteDance Seed) argues for a minimal design: a plain DINO-style ViT backbone with a single **depth-ray** prediction target.
- **VGGT-Ω** [Wang2026, CVPR 2026 Oral] (Oxford VGG + Meta AI) removes VGGT's separate pointmap output. Its authors conclude that camera parameters plus depth maps are sufficient and more compact targets, and unproject them when a pointmap is needed.

```
# Factorized "depth + ray" representation (MapAnything / DA3 style)
For pixel (u,v) in view i:
  r_i(u,v) ∈ S^2       ← unit ray direction in camera frame (encodes intrinsics)
  d_i(u,v) ∈ R_+       ← depth along the ray
  X_i^cam(u,v) = d_i(u,v) · r_i(u,v)           ← local pointmap
  X_i^world(u,v) = s · (R_i X_i^cam(u,v) + t_i) ← global metric pointmap
  (R_i, t_i) ∈ SE(3) per view, s ∈ R_+ shared metric scale
```

Compared with classical sparse SfM points, pointmaps are dense, differentiable and directly predictable by a network. However, they are view-dependent: each view carries its own redundant copy of the surface. They also need fusion (TSDF, Gaussians, meshing) before they become a single consistent scene representation.

---

## Intrinsic Surface Textures: Heat Kernel Textures (ECCV 2026 Best Paper)

Classical meshes carry appearance through a **UV atlas**, i.e. a parameterization of the surface into the plane. UV unwrapping introduces seams, distortion, wasted atlas space, duplicated vertices and uneven texel density. **Heat Kernel Textures (HKTex)** [Foti2026] by Simone Foti, Caner Korkmaz, Stefanos Zafeiriou and Tolga Birdal (Imperial College London) won the **ECCV 2026 Best Paper Award** for an intrinsic alternative. Appearance is modelled as a sum of **anisotropic heat kernels on the mesh surface**, which are the geodesic analogues of Gaussians. Kernel placement, optimization, pruning and densification all happen on the surface itself, in the spirit of 3DGS's adaptive density control, but without projecting ("splatting") to the image plane. Hence the subtitle, "the Geodesic Gaussians That Do Not Splat".

```
# Heat kernel on a Riemannian surface M (isotropic case)
∂u/∂t = Δ_M u ,   u(x, 0) = δ_y(x)
k_t(x, y) = Σ_i exp(-λ_i t) φ_i(x) φ_i(y)      ← (Laplace–Beltrami eigenpairs λ_i, φ_i)

# On flat R^2:  k_t(x,y) = (4πt)^{-1} exp(-||x - y||^2 / 4t)   ← a Gaussian
# Schematic HKTex-style texture (illustrative; see paper for exact parameterization):
#   c(x) = Σ_j w_j · k^{aniso}_{t_j}(x, y_j) · a_j
#   y_j ∈ M learnable kernel centres; anisotropy/scale t_j and appearance a_j learnable
```

According to the authors, the method needs no UV unwrapping, fits textures either from an existing textured mesh or from multi-view images, plugs into differentiable and physically based renderers (e.g., Mitsuba), and runs on a single consumer GPU. Code is released under MIT.

On 313 Objaverse meshes with about 4.8K kernels each, the paper reports 44.8 dB PSNR and 0.013 LPIPS in 97 KB, against 48.4 dB and 0.023 for a downsampled UV texture of 116 KB. When fitting from multi-view images, HKTex beats the vertex-colour and neural baselines on every image metric. The price is speed: about 785 ms per render in Mitsuba 3, versus 34 ms for the UV texture. Only albedo has been tested so far.

 A follow-up preprint has already proposed accelerating HKTex without computing mesh eigensystems. HKTex marks a broader trend: ideas proven in 3DGS (explicit, adaptively densified, differentiable primitives) are being moved back onto classical surface representations.

---

## Structured Sparse-Voxel Latents for Generation

3D generative models need a representation that is regular enough for transformers yet sparse enough to scale. Two Microsoft Research / Tsinghua / USTC works defined the current standard:

- **SLAT (Structured LATent)** in TRELLIS [Xiang2025, CVPR 2025 Spotlight] attaches latent features, aggregated from dense multi-view DINOv2 features, to the active voxels of a sparse $64^3$ grid. The same latent decodes to radiance fields, 3D Gaussians or meshes.
- **O-Voxel** in TRELLIS.2 [Xiang2026, CVPR 2026 Best Student Paper, "Native and Compact Structured Latents for 3D Generation"] is a "field-free" sparse voxel structure that jointly encodes geometry and **PBR material** attributes. It handles open surfaces, non-manifold geometry and enclosed interior structures, which SDF/occupancy fields cannot represent. A sparse compression VAE turns it into a compact latent space for ~4B-parameter flow-matching transformers that generate assets at $512^3$ to $1536^3$.

These latents are a hybrid in the taxonomy above. They are explicit (sparse voxels), but each voxel carries a learned code that a decoder turns into whichever downstream representation is required. See [04_3d_generation.md](./04_3d_generation.md).

---

## Posed Views and Programs: Representations Without Stored Geometry (Late 2026)

Everything above stores geometry or a latent that decodes to it. Two alternatives gained ground in the second half of 2026.

- **Posed views.** Atlas [AtlasTeam2026] (World Labs, 14B parameters) represents a world as a set of images, each tagged with a camera pose, a timestamp, or both, and generates new views autoregressively by diffusion. The representation adds little inductive bias and can be trained on ordinary image and video data. The costs are a large network in the render loop and no guarantee of exact consistency. See [01_nerf_and_variants.md](./01_nerf_and_variants.md).
- **Programs.** Meshes, splats and latents store the *result* of modelling. A program stores its *construction*: parts, dimensions, attachments and repetition, which a host such as Blender or a CAD kernel executes into geometry. CAD feature trees are an old idea; what changed is that language models can now write such programs from images or text [He2026]. Programs are tiny, exactly editable and suited to engineering, but unwieldy for foliage, cloth and captured scenes. See [04_3d_generation.md](./04_3d_generation.md).

---

## Representation Trade-off Summary

```
Representation | Memory     | Rendering Speed | Geometry Quality | Learnability | Editability
---------------------------------------------------------------------------
Point Cloud    | O(N)       | Medium (splat)  | Medium           | High         | High
Voxel (dense)  | O(V^3)     | Fast (raster)   | Medium           | High         | Medium
Voxel (sparse) | O(N_occ)   | Fast            | Medium-High      | High         | Medium
Mesh           | O(V+F)     | Very Fast (GPU) | High             | Medium       | Very High
DeepSDF/OccNet | O(θ)       | Slow (query)    | Very High        | High         | Low
NeRF           | O(θ)       | Very Slow       | High             | High         | Low
3DGS           | O(N_gauss) | Very Fast       | High             | Medium       | Medium
Pointmap/Ray   | O(K·H·W)   | Fast (points)   | Medium-High      | Very High    | Low
HKTex (on mesh)| O(V+F+N_k) | Slow (~0.8 s)   | High (mesh)      | Medium       | High
Sparse-voxel   | O(N_occ·C) | Decoder-dependent| High            | Very High    | Medium
  latent (SLAT/O-Voxel)
Posed views    | O(K·H·W)   | Slow (diffusion)| Implicit         | Very High    | Low
Program (code) | O(tokens)  | After execution | High (primitives)| High (LLM)   | Very High
```

*K = number of views; N_k = number of heat kernels; C = latent channels per active voxel.*

---

## Key Papers

| Paper | Authors | Year | Venue | Key Contribution |
|-------|---------|------|-------|-----------------|
| PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation | Qi, Su, Mo, Guibas | 2017 | CVPR | First permutation-invariant deep network on raw point clouds via shared MLP + global max pooling |
| PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space | Qi, Yi, Su, Guibas | 2017 | NeurIPS | Hierarchical feature learning with farthest-point sampling and ball-query grouping |
| 4D Spatio-Temporal ConvNets: Minkowski Convolutional Neural Networks | Choy, Gwak, Savarese | 2019 | CVPR | Sparse 3D/4D convolutions via Minkowski Engine enabling large-scale voxel learning |
| DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation | Park, Florence, Straub, Newcombe, Lovegrove | 2019 | CVPR | Auto-decoder for class-conditional continuous SDF; latent shape interpolation |
| Occupancy Networks: Learning 3D Reconstruction in Function Space | Mescheder, Oechsle, Niemeyer, Nowozin, Geiger | 2019 | CVPR | Implicit occupancy field; MISE-based mesh extraction at arbitrary resolution |
| NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis | Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng | 2020 | ECCV | 5D radiance field + differentiable volume rendering for photorealistic novel view synthesis |
| 3D Gaussian Splatting for Real-Time Radiance Field Rendering | Kerbl, Kopanas, Leimkühler, Drettakis | 2023 | SIGGRAPH | Anisotropic 3D Gaussians + tile rasterization; real-time novel view synthesis at 100+ FPS |
| MeshGPT: Generating Triangle Meshes with Decoder-Only Transformers | Siddiqui, Alliegro, Artemov et al. | 2024 | CVPR | Autoregressive triangle mesh generation via GPT-style transformer on learned mesh vocabulary |
| DUSt3R: Geometric 3D Vision Made Easy | Wang, Leroy, Cabon, Chidlovskii, Revaud | 2024 | CVPR | Pointmap regression as a unified 3D representation for pose, depth and matching |
| VGGT: Visual Geometry Grounded Transformer | Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny | 2025 | CVPR (Best Paper) | ~1B feed-forward transformer predicting cameras, depth, pointmaps and tracks from 1 to 100s of views |
| Structured 3D Latents for Scalable and Versatile 3D Generation (TRELLIS) | Xiang, Lv, Xu, Deng, Wang, Zhang, Chen, Tong, Yang | 2025 | CVPR (Spotlight) | SLAT sparse-voxel latent decodable to Gaussians, radiance fields or meshes |
| MapAnything: Universal Feed-Forward Metric 3D Reconstruction | Keetha et al. (Meta, CMU) | 2026 | 3DV | Factorized depth + ray map + pose + metric scale; 12+ tasks in one model |
| Native and Compact Structured Latents for 3D Generation (TRELLIS.2) | Xiang et al. (Tsinghua, MSR, USTC, Microsoft AI) | 2026 | CVPR (Best Student Paper) | O-Voxel: field-free sparse voxels with PBR attributes; arbitrary topology |
| Heat Kernel Textures: the Geodesic Gaussians That Do Not Splat | Foti, Korkmaz, Zafeiriou, Birdal | 2026 | ECCV (Best Paper) | UV-free intrinsic mesh textures from anisotropic surface heat kernels |
| Atlas: Autoregressive View Synthesis from Reconstruction to Generation | Atlas Team (World Labs) | 2026 | arXiv 2612.12474 | Worlds as posed images; one autoregressive diffusion model for reconstruction and generation |
| 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications | He, Ma, Xiao, Hu, Li, Yin et al. | 2026 | arXiv 2612.17181 | Survey and taxonomy of 3D content as executable programs; 50 datasets, 71 benchmarks |

---

## Benchmark Performance

| Model | Dataset | Metric | Score | Notes |
|-------|---------|--------|-------|-------|
| PointNet++ (MSG) | ModelNet40 | Classification Acc. | 91.9% | Outperforms PointNet (89.2%) |
| MinkowskiNet | SemanticKITTI | mIoU | 65.4% | Sparse 3D conv, 21 classes |
| DeepSDF | ShapeNet Cars | Chamfer-L1 | — | Better interpolation than AtlasNet |
| OccNet | ShapeNet | IoU (3D) | 0.761 | vs voxel baselines ~0.66 |
| NeRF | NeRF-Synthetic | PSNR | 31.01 dB | 8 scenes, hours training per scene |
| Instant-NGP | NeRF-Synthetic | PSNR | 33.18 dB | ~5 min training; SIGGRAPH Best Paper 2022 |
| 3DGS | Tanks & Temples | PSNR | 23.14 dB | Real-time rendering, 1080p |
| Mip-Splatting | Mip-NeRF 360 | PSNR | 27.92 dB | CVPR 2024 Best Student Paper |
| VGGT (1B) | Co3D | Camera pose AUC@30 | ≈90 | Feed-forward pointmap/camera prediction; per official repo |
| TRELLIS.2 (4B) | — | Generation time (H100) | ~3 s @512³, ~17 s @1024³, ~60 s @1536³ | O-Voxel latent; per official repo |
| HKTex (~4.8K kernels) | 313 Objaverse meshes (UV-texture fitting) | PSNR / LPIPS / storage | 44.8 dB / 0.013 / 97 KB | Low-res UV texture: 48.4 dB / 0.023 / 116 KB; render 785 ms vs 34 ms |

---

## Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Point Clouds | Direct LiDAR/stereo output; permutation-invariant learning (PointNet++); easy streaming | No connectivity; rendering requires splatting or reconstruction; density varies |
| Implicit Neural (SDF/OccNet) | Unlimited resolution; smooth geometry; compact (MLP weights); analytically differentiable | Slow per-point queries; no direct rendering; meshing step loses continuity |
| 3D Gaussian Splatting | Real-time rendering; fast optimization; high PSNR; easy densification/pruning | No surface normals by default; large memory per scene; floater artifacts; limited topology |
| Pointmaps / Ray Maps | Directly predictable by feed-forward networks; unify pose, depth and matching; dense | Per-view redundancy; needs fusion into a consistent scene; scale/frame ambiguities unless metric heads are used |
| Intrinsic textures (HKTex) | No UV seams or distortion; adaptive resolution on the surface; differentiable | Requires a good mesh first; kernel evaluation ~20× slower than texel lookup in the paper; albedo only so far; young ecosystem |
| Sparse-voxel latents (SLAT/O-Voxel) | Scalable for transformers; one latent decodes to multiple outputs; handles arbitrary topology (O-Voxel) | Requires large 3D datasets and a learned decoder; resolution capped by voxel grid |
| Programs (3D as code) | Compact; exact parameters; editable and reusable; easy to pass to CAD and simulation | Weak on organic or captured geometry; output may fail to execute; benchmarks not yet comparable |

---

## Open Problems & Research Gaps

- **Representation unification:** No single representation dominates all metrics simultaneously. Active research investigates hybrid representations (e.g., Gaussian primitives anchored to mesh surfaces) that combine rendering speed with geometric precision.
- **Scaling to city-scale:** Current methods (NeRF, 3DGS) scale poorly beyond bounded scenes. City-scale neural representations require hierarchical or streaming designs — an unsolved engineering and algorithmic challenge.
- **Dynamic scene representation:** Extending static representations to 4D (space-time) without exponential memory growth remains open. Current 4D-GS [Wu2023] and SC-GS [Huang2024] work on short monocular clips but struggle with long-horizon, multi-object dynamics.
- **Physics-aware representations:** Representations that jointly encode geometry and physical properties (material, deformability) for simulation are nascent. Neural SDFs can be coupled with elasticity solvers but the training pipeline is complex.
- **Generalization across scenes:** Per-scene fitting methods (NeRF, 3DGS) do not generalize, so each scene needs a new optimization. Feed-forward models are closing the gap: LRM [Hong2023] and TripoSR [Tochilkin2024] for objects, and VGGT, π³, MapAnything and Depth Anything 3 (2025–2026) for scene geometry. Per-scene optimization now keeps only a narrow lead on photometric fidelity, and mainly with dense views: with all views of a Mip-NeRF 360 scene, Zip-NeRF still has lower LPIPS than Atlas (0.135 vs. 0.143), while Atlas leads in the sparser settings. The open question is which representation a single network should output: pointmaps, Gaussians, latents, posed views or code.
- **Bridging surfaces and primitives:** HKTex (ECCV 2026 Best Paper) shows that 3DGS-style adaptive primitives can live *on* a mesh. Whether geometry, not only appearance, can be represented the same way, and how such intrinsic representations interact with deformation and remeshing, is open.
- **Standardization and streaming:** With `KHR_gaussian_splatting` ratified, compression (beyond SH truncation), level-of-detail and streaming profiles for splats are the next standardization gaps. As of December 2026, no splat-compression extension appears among the in-progress items in the Khronos glTF registry.
- **Semantic and editable representations:** Adding semantic fields (LangSplat [Qin2023]) or edit-friendly structure (Scaffold-GS [Lu2023]) to neural representations without sacrificing rendering quality is an active area.
- **Topology changes and non-rigid:** Implicit representations and Gaussians both struggle with large topological changes (e.g., a object being torn). Neural deformable representations that handle topology change are an open problem.

---

## Further Reading

- [NeRF Project Page (Mildenhall et al.)](https://www.matthewtancik.com/nerf) — original NeRF with videos and pretrained models
- [3D Gaussian Splatting Official Repo (Kerbl et al.)](https://github.com/graphdeco-inria/gaussian-splatting) — reference implementation
- [Neural Fields in Visual Computing (Xie et al. 2022)](https://arxiv.org/abs/2111.11426) — comprehensive survey of implicit neural representations
- [PointNet Project Page (Qi et al.)](https://stanford.edu/~rqi/pointnet/) — Stanford project page with code and data
- [Occupancy Networks Blog (Autonomous Vision Group)](https://autonomousvision.github.io/occupancy-networks/) — accessible overview
- [Open3D Documentation](http://www.open3d.org/docs/release/) — standard library for point cloud and mesh processing
- [VGGT GitHub (Meta / Oxford VGG)](https://github.com/facebookresearch/vggt) — CVPR 2025 Best Paper; code, checkpoints, COLMAP export
- [MapAnything GitHub (Meta)](https://github.com/facebookresearch/map-anything) — factorized metric reconstruction; wraps DUSt3R, MASt3R, VGGT, π³, DA3
- [HKTex GitHub (Imperial College London)](https://github.com/circle-group/hktex) — Heat Kernel Textures, ECCV 2026 Best Paper (MIT)
- [TRELLIS.2 GitHub (Microsoft)](https://github.com/microsoft/TRELLIS.2) — O-Voxel structured latents, CVPR 2026 Best Student Paper
- [KHR_gaussian_splatting specification (Khronos)](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting) — ratified glTF extension for Gaussian splats
- [HKTex paper (arXiv 2609.07557)](https://arxiv.org/abs/2609.07557) — full evaluation tables and implementation details
- [Atlas technical report (World Labs)](https://www.worldlabs.ai/blog/atlas-paper) — worlds as posed images, RICE camera encoding
