[![Zero-Shot Image Editing](https://img.shields.io/badge/zero%20shot-image%20editing-Green)]([https://github.com/topics/video-editing](https://github.com/topics/text-guided-image-editing))
[![Python](https://img.shields.io/badge/python-3.8+-blue?python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/downloads/release/python-38/)
![PyTorch](https://img.shields.io/badge/torch-2.0.0-red?PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

# FlowEdit

[Project](https://matankleiner.github.io/flowedit/) | [Arxiv](https://arxiv.org/abs/2412.08629) | [Proceedings](https://openaccess.thecvf.com/content/ICCV2025/html/Kulikov_FlowEdit_Inversion-Free_Text-Based_Editing_Using_Pre-Trained_Flow_Models_ICCV_2025_paper.html) | [Demo](https://huggingface.co/spaces/fallenshock/FlowEdit) | [ComfyUI](#comfyui-implementation-for-different-models) | [Data](https://github.com/fallenshock/FlowEdit/tree/main/Data)

#### [Recorded Talk](https://www.youtube.com/live/2fEDy-uTAII?si=_NRbANcqgX9wyvcI&t=17998)

### [ICCV 2025 Best Student Paper] Official Pytorch implementation of the paper: "FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models"


![](imgs/teaser.png)

## Installation
1. Clone the repository

2. Install the required dependencies using `pip install torch diffusers transformers accelerate sentencepiece protobuf` <br>
	* New version of diffusers may have compatibility issues, try install `diffusers==0.30.1`
 	* Tested with CUDA version 12.4 and diffusers 0.30.0

## Running examples
Run editing with Stable Diffusion 3: `python run_script.py --exp_yaml SD3_exp.yaml`

Run editing with Flux: `python run_script.py --exp_yaml FLUX_exp.yaml`

### Annealed multi-view FlowEdit

Multi-view experiments use `input_imgs` instead of `input_img` in the dataset YAML. The views are encoded and edited as one logical batch, while `mv_view_batch_size` bounds GPU memory during VAE and transformer evaluation. VGGT jointly predicts source-view depth, cameras, and confidence before the diffusion model is loaded. Three-dimensional projective warps, depth occlusion tests, and forward--backward cycle checks then define the matrix-free WLS constraints. No optical flow or ground-truth camera data is used.

The included bear-to-stone-lion example uses the nine RL3DEdit source views:

```bash
python run_script.py --exp_yaml MV_FLUX_exp.yaml
```

The main experiment options are:

```yaml
mv_enabled: true
mv_edges: all                      # adjacent or all; all is the VGGT default
mv_gamma_schedule: [20, 10, 3, 0]
mv_alpha_schedule: [1, 0.7, 0.3, 0]
mv_pcg_iters: 20
mv_pcg_tol: 1.0e-5
mv_view_batch_size: 1
mv_vggt_image_size: 518
mv_cycle_threshold: 2.0
mv_depth_relative_tolerance: 0.08
mv_lowfreq_residual: true
mv_lowfreq_radius: 0.25            # normalized to per-axis Nyquist
```

Schedules are equally spaced knots over early-to-late active direct-FlowEdit progress. Optional CLI overrides are `--mv-gamma-schedule`, `--mv-alpha-schedule`, `--mv-lowfreq-residual`, `--mv-lowfreq-radius`, and `--mv-lowfreq-radius-schedule`. Set `gamma=0`, `alpha=0`, or disable `mv_enabled` to recover the unprojected FlowEdit field.

#### Experimental FLUX Anchor K/V

`MV_FLUX_anchor_exp.yaml` enables target-only anchor K/V sharing on FLUX double blocks. It automatically chooses a VGGT camera-medoid/high-visibility anchor, captures its target image K/V first, and blends anchor attention into the other target views while leaving source velocities, text-token outputs, and VGGT-WLS unchanged. It requires `mv_view_batch_size: 1`.

```yaml
mv_semantic_coupling: anchor_kv
mv_anchor_view: auto
mv_anchor_kv_layers: [4, 14]
mv_anchor_kv_max_tokens: 512
mv_anchor_kv_beta_schedule: [0.30, 0.25, 0.10, 0.0]
mv_target_guidance_schedule: [6.5, 6.5, 5.5, 5.5]
```

On the bear-to-lion example this improved foreground CLIP mode consistency from `0.8472` to `0.8592`, but reduced CLIP-Dir from `0.0223` to `0.0044`; it therefore remains an explicit experimental option rather than the default.

#### Experimental causal projection

`MV_FLUX_causal_exp.yaml` replaces symmetric WLS with a frozen-parent directed solve. With order `[0,1,...,8]`, view 0 is never modified, view 1 reads only view 0, and each later view reads all previously finalized views. There is no adjoint and no backward influence on parents.

```yaml
mv_projection_mode: causal
mv_causal_order: [0, 1, 2, 3, 4, 5, 6, 7, 8]
```

`MV_FLUX_causal_norm_exp.yaml` enables confidence-normalized causal aggregation with
`mv_causal_confidence_tau: 1.0`. Its gamma knots `[3,1,0.333,0]` correspond at full
reliability to consensus fractions `[0.75,0.50,0.25,0]`, preventing later views from
receiving stronger coupling solely because they have more finalized parents.

On bear-to-lion it improved CLIP-Dir from `0.0223` to `0.0733` and global Ph-Loss from `0.1512` to `0.1460`, but reduced foreground ModeCons from `0.8472` to `0.7922` and increased Edit-Ph from `0.0861` to `0.0978`.

## Usage - your own examples

* Upload images to `example_images` folder. 

* Create an edits file that specifies: (a) a path to the input image, (b) a source prompt, (c) target prompts, and (d) target codes. The target codes summarize the changes between the source and target prompts and will appear in the output filename. <br>
See `edits.yaml` for example.

* Create an experiment file containing the hyperparamaters needed for running FlowEdit, such as `n_max`, `n_min`. This file also includes the path to the `edits.yaml` file<br>
See `FLUX_exp.yaml` for FLUX usage example and `SD3_exp.yaml` for Stable Diffusion 3 usage example. <br>
For a detailed discussion on the impact of different hyperparameters and the values we used, please refer to our paper.

Run `python run_script.py --exp_yaml <path to your experiment yaml>`

## ComfyUI implementation for different models 

* [FLUX](https://github.com/logtd/ComfyUI-Fluxtapoz)
* [HunyuanLoom](https://github.com/logtd/ComfyUI-HunyuanLoom)

Implemented by [logtd](https://x.com/logtdx/status/1869095838016012462?s=48&t=6Yj6BZKooDOmH_JWRWjtHg)

LTX-Video ComfyUI implementation can be found in LTX-Video [official repository](https://github.com/Lightricks/ComfyUI-LTXVideo/tree/master?tab=readme-ov-file#flow-edit).

## Community and Follow-Up Work

* [Training-Free-WAN-Editing🤗](https://github.com/KyujinHan/Awesome-Training-Free-WAN2.1-Editing), combines [WAN2.1](https://github.com/Wan-Video/Wan2.1) with FlowEdit to extend training-free to video editing. If you are interested in video editing, please feel free to take a look. Implemented by [Kyujinpy](https://github.com/KyujinHan).

* DNAEdit refines the Gaussian noise in the noise domain, improving image and video editing (NeurIPS 2025 Spotlight). [Project](https://xiechenxi99.github.io/DNAEdit/) | [Code](https://github.com/xiechenxi99/DNAEdit_code) | [Arxiv](https://arxiv.org/abs/2506.01430) | [Proceedings](https://neurips.cc/virtual/2025/loc/san-diego/poster/118684)

* FlowAlign add optimal control-based trajectory control to the inversion free process (ICLR 2026). [Code](https://github.com/FlowAlign/FlowAlign) | [Arxiv](https://arxiv.org/abs/2505.23145) | [Proceedings](https://openreview.net/forum?id=nyttIJfwW7) 

* DynaEdit extened FlowEdit for dynmaic video editing. [Project](https://dynaedit.github.io/) | [Arxiv](https://arxiv.org/abs/2603.17989)
  
## License
This project is licensed under the [MIT License](LICENSE).


### Citation
If you use this code for your research, please cite our paper:

```
@inproceedings{kulikov2025flowedit,
  title={Flowedit: Inversion-free text-based editing using pre-trained flow models},
  author={Kulikov, Vladimir and Kleiner, Matan and Huberman-Spiegelglas, Inbar and Michaeli, Tomer},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={19721--19730},
  year={2025}
}
```
