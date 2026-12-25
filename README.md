<!-- SECOURSES:START -->
<div align="center">

# TripoSR Premium: Fast Image to 3D Mesh App for Windows

**Turn a single picture into a GLB or OBJ mesh in moments. The SECourses TripoSR app adds seven quality settings and a 1-click install for RTX 1000 to 5000 GPUs.**

<a href="https://www.patreon.com/posts/141896910"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="TripoSR Premium Gradio App: Fast Image to 3D With 1-Click Installers"></a>
<a href="https://furkangozukara.com/apps/triposr-premium-gradio-app-fast-image-to-3d-with-1-click-installers/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[TripoSR Premium Gradio App: Fast Image to 3D With 1-Click Installers](https://www.patreon.com/posts/141896910)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [jclarkk/TripoSR](https://github.com/jclarkk/TripoSR)

TripoSR by Tripo AI and Stability AI reconstructs a 3D object from one picture in a single pass, which makes it one of the quick options for drafts, props and tests.

This fork holds the improved Gradio app from SECourses. Values that were fixed in the original code are now sliders, and the same options work on the command line through `run.py`. The Patreon installer sets up the matching libraries, torchmcubes included, on Windows, RunPod and Massed Compute.

## What you get

- Marching cubes resolution up to 512 for finer detail
- Sliders for chunk size, density threshold, number of faces, smoothing and remeshing
- Optional background removal and control of the object size in the frame
- Preview in the browser, with GLB and OBJ downloads
- Suggested settings for 4 to 6 GB, 8 to 12 GB and 24 GB cards in [PARAMETERS_EXPOSED.md](PARAMETERS_EXPOSED.md)

## 📖 Guides on furkangozukara.com

- [TripoSR Premium Gradio App: Fast Image to 3D With 1-Click Installers](https://furkangozukara.com/apps/triposr-premium-gradio-app-fast-image-to-3d-with-1-click-installers/): TripoSR premium app makes fast feedforward 3D reconstruction from a single image, significantly improved over the official VAST-AI-Research repo app.
- [Image to 3D Model with Local AI: Pixal3D vs TRELLIS.2 Tested](https://furkangozukara.com/guides/image-to-3d-model-ai-local/): Turn one photo into a 3D model on your own GPU: Pixal3D vs TRELLIS.2 in ComfyUI and our Hi3DGen app, tested with times, VRAM, print fixes and texturing.
- [Image to 3D Generation Apps](https://furkangozukara.com/topics/image-to-3d/): Generate 3D meshes from images: TRELLIS, TRELLIS 2, Hi3DGen, Hunyuan3D, TripoSR, TripoSF and SAM 3D Objects, with installers and tutorials.
- [AI Requirements Installer for Windows and Ubuntu: Python, CUDA and C++ in One Run](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/): The AI requirements installer sets up Windows or Ubuntu for local AI apps in one run: Python 3.10-3.14, CUDA 12.9 and 13.2, cuDNN 9.20, C++ tools and FFmpeg.

## 🧩 Related SECourses apps and posts

- **[TRELLIS 2 App: Image to 3D Mesh & Texture With UniRig Auto Rigging](https://www.patreon.com/posts/147686623)**: Microsoft TRELLIS 2 premium app generates top quality 3D models with mesh and texture from images, with libraries precompiled for RTX 1000 to 5000 series GPUs. ([guide](https://furkangozukara.com/apps/trellis-2-app-image-to-3d-mesh-texture-with-unirig-auto-rigging/))
- **[Hi3DGen Image to 3D Mesh Generator App: 1-Click Windows & Cloud](https://www.patreon.com/posts/130766890)**: Hi3DGen turns a single image into a detailed, UV-unwrapped 3D mesh on your own PC; on an RTX 5090 our dwarf example became a 344,622-face mesh in 1 minute. ([guide](https://furkangozukara.com/apps/hi3dgen-image-to-3d-mesh-generator-app-1-click-windows-cloud/))
- **[TRELLIS Image to 3D: 1-Click Installers With Multi-Image Input](https://www.patreon.com/posts/117470976)**: TRELLIS V10 turns one image or 2 to 4 views of an object into a textured GLB mesh, a Gaussian splat PLY and an MP4 turntable preview, with low VRAM presets. ([guide](https://furkangozukara.com/apps/trellis-image-to-3d-1-click-installers-with-multi-image-input/))

## ❓ Questions and answers

**Where do I get the TripoSR installer?**

Download the zip from the [TripoSR Premium post on Patreon](https://www.patreon.com/posts/141896910) and run `Windows_Install_or_Update.bat`. It installs the app and downloads the models.

**How do I fix "torchmcubes was not compiled with CUDA support"?**

This error comes from a torchmcubes build without CUDA. Our installer uses a ready compiled CUDA version, so you do not build it yourself.

**How do I get more detail out of TripoSR?**

Raise the marching cubes resolution to 512, lower the density threshold and allow more faces. If the memory runs out, lower the chunk size.

**Which app gives better 3D quality than TripoSR?**

For final assets try [Hi3DGen](https://www.patreon.com/posts/130766890) for detailed geometry or [TRELLIS 2](https://www.patreon.com/posts/147686623) for shape and texture. TripoSR is the light and fast choice.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

## Original project README

<!-- SECOURSES:END -->

# TripoSR <a href="https://huggingface.co/stabilityai/TripoSR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model_Card-Huggingface-orange"></a> <a href="https://huggingface.co/spaces/stabilityai/TripoSR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Gradio%20Demo-Huggingface-orange"></a> <a href="https://huggingface.co/papers/2403.02151"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Paper-Huggingface-orange"></a> <a href="https://arxiv.org/abs/2403.02151"><img src="https://img.shields.io/badge/Arxiv-2403.02151-B31B1B.svg"></a> <a href="https://discord.gg/mvS9mCfMnQ"><img src="https://img.shields.io/badge/Discord-%235865F2.svg?logo=discord&logoColor=white"></a>

<div align="center">
  <img src="figures/teaser800.gif" alt="Teaser Video">
</div>

This is the official codebase for **TripoSR**, a state-of-the-art open-source model for **fast** feedforward 3D reconstruction from a single image, collaboratively developed by [Tripo AI](https://www.tripo3d.ai/) and [Stability AI](https://stability.ai/).
<br><br>
Leveraging the principles of the [Large Reconstruction Model (LRM)](https://yiconghong.me/LRM/), TripoSR brings to the table key advancements that significantly boost both the speed and quality of 3D reconstruction. Our model is distinguished by its ability to rapidly process inputs, generating high-quality 3D models in less than 0.5 seconds on an NVIDIA A100 GPU. TripoSR has exhibited superior performance in both qualitative and quantitative evaluations, outperforming other open-source alternatives across multiple public datasets. The figures below illustrate visual comparisons and metrics showcasing TripoSR's performance relative to other leading models. Details about the model architecture, training process, and comparisons can be found in this [technical report](https://arxiv.org/abs/2403.02151).

<!--
<div align="center">
  <img src="figures/comparison800.gif" alt="Teaser Video">
</div>
-->
<p align="center">
    <img width="800" src="figures/visual_comparisons.jpg"/>
</p>

<p align="center">
    <img width="450" src="figures/scatter-comparison.png"/>
</p>


The model is released under the MIT license, which includes the source code, pretrained models, and an interactive online demo. Our goal is to empower researchers, developers, and creatives to push the boundaries of what's possible in 3D generative AI and 3D content creation.

## Getting Started
### Installation
- Python >= 3.8
- Install CUDA if available
- Install PyTorch according to your platform: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) **[Please make sure that the locally-installed CUDA major version matches the PyTorch-shipped CUDA major version. For example if you have CUDA 11.x installed, make sure to install PyTorch compiled with CUDA 11.x.]**
- Update setuptools by `pip install --upgrade setuptools`
- Install other dependencies by `pip install -r requirements.txt`

### Manual Inference
```sh
python run.py examples/chair.png --output-dir output/
```
This will save the reconstructed 3D model to `output/`. You can also specify more than one image path separated by spaces. The default options takes about **6GB VRAM** for a single image input.

If you would like to output a texture instead of vertex colors, use the `--bake-texture` option. You may also use `--texture-resolution` to specify the resolution in pixels of the output texture.

For detailed usage of this script, use `python run.py --help`.

### Local Gradio App
```sh
python gradio_app.py
```

## Troubleshooting
> AttributeError: module 'torchmcubes_module' has no attribute 'mcubes_cuda'

or

> torchmcubes was not compiled with CUDA support, use CPU version instead.

This is because `torchmcubes` is compiled without CUDA support. Please make sure that 

- The locally-installed CUDA major version matches the PyTorch-shipped CUDA major version. For example if you have CUDA 11.x installed, make sure to install PyTorch compiled with CUDA 11.x.
- `setuptools>=49.6.0`. If not, upgrade by `pip install --upgrade setuptools`.

Then re-install `torchmcubes` by:

```sh
pip uninstall torchmcubes
pip install git+https://github.com/tatsy/torchmcubes.git
```

## Citation
```BibTeX
@article{TripoSR2024,
  title={TripoSR: Fast 3D Object Reconstruction from a Single Image},
  author={Tochilkin, Dmitry and Pankratz, David and Liu, Zexiang and Huang, Zixuan and and Letts, Adam and Li, Yangguang and Liang, Ding and Laforte, Christian and Jampani, Varun and Cao, Yan-Pei},
  journal={arXiv preprint arXiv:2403.02151},
  year={2024}
}
```
