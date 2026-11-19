# EmbedForgeAI

[![CI](https://github.com/GabryDX/EmbedForgeAI/actions/workflows/ci.yml/badge.svg)](https://github.com/GabryDX/EmbedForgeAI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/🤗%20Diffusers-0.20+-orange.svg)](https://github.com/huggingface/diffusers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**EmbedForgeAI** is a desktop GUI toolkit and pipeline designed to prepare custom image datasets and train high-quality **Textual Inversion** embeddings (`<custom_token>`) for **Stable Diffusion 1.5** and **SDXL 1.0**.

Whether you want to train a custom concept, an art style, or a character face embedding, EmbedForgeAI automates the entire workflow: from square padding, subject detection, cropping, normalization, and captioning, all the way to model training and exporting ComfyUI / Automatic1111-compatible `.safetensors` embeddings.

---

## ✨ Key Features

- 🖼 **Automated 5-Step Data Preparation**:
  - **Step 1: Square Padding**: Pads varied aspect ratio images into square frames without distortion.
  - **Step 2: Face & Body Identification & Crop**: Detects subjects with Haar Cascades or YOLOv8 (nano to xlarge) and Dlib face models. Offers tight square, expanded square, and maximum available crop modes.
  - **Step 3: Normalization**: Resizes images to standardized training dimensions (512x512, 768x768, or 1024x1024 for SDXL) with unified padding.
  - **Step 4: AI Caption Generation**: Automatically generates rich descriptive or concise captions using BLIP / BLIP-2 models, with custom token replacement (e.g. replacing `"man"` with `"<my_token>"`).
  - **Streaming Pipeline ($O(1)$ RAM)**: Sequential image-by-image processing ensures low, flat memory usage even on datasets with thousands of high-resolution images.
- 🖥️ **Responsive Desktop GUI & System Diagnostics**:
  - Built with Tkinter and asynchronous daemon worker threads. The UI never locks up during heavy AI inference.
  - Live progress bars, dynamic step indicators, real-time EMA loss and raw loss plotting, and cooperative **Stop / Cancel** support.
  - Integrated **System & GPU Diagnostics** with live CUDA detection, VRAM headroom reporting, and disk usage analysis.
  - One-click native folder openers for output directories on Windows, Linux, and macOS.
- 🚀 **CLI Entrypoint & Packaging**:
  - Direct global command: run `embedforge` from any terminal after installation (`pip install -e .`).
  - Native automated environment loading (`.env`) without shell code injection risks.
- 🧠 **Dual Architecture Support (SD 1.5 & SDXL)**:
  - **Stable Diffusion 1.5**: Single CLIP-ViT-L text encoder.
  - **SDXL 1.0**: Full dual text encoder training (CLIP-ViT-L + OpenCLIP-bigG) with pooled prompt conditioning.
- ⚡ **Optimized Memory & Training**:
  - **Non-placeholder Gradient Masking**: Zeroes out gradients for all 49,400+ unmodified vocabulary tokens prior to optimizer step, eliminating unwanted optimizer momentum updates across the dictionary.
  - **Mixed Precision**: Automatic Mixed Precision (`fp16` / `bf16`) with gradient scaling.
  - **Flexible Schedulers**: Cosine with restarts, linear, warmup, and constant learning rate schedules.
- 💾 **Universal Export Compatibility**:
  - Exports learned embeddings as modern **`.safetensors`** files alongside standard `.pt` checkpoints.
  - Drop-in compatible with **Automatic1111 / WebUI Forge**, **ComfyUI**, **SD.Next**, and **Diffusers**.

---

## 🛠️ Installation

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- NVIDIA GPU with CUDA support recommended (8GB+ VRAM for SD 1.5, 12GB+ for SDXL)

### 2. Clone and Setup Virtual Environment
```bash
git clone https://github.com/GabryDX/EmbedForgeAI.git
cd EmbedForgeAI

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

Choose the dependency profile matching your hardware:

**Option A: Standard / Modern Environments (Generic)**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```
> [!TIP]
> If you wish to pair PyTorch with a specific CUDA wheel (e.g. CUDA 12.6 or 12.8) or ROCm, you can install PyTorch from PyTorch's official index prior to installing requirements:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
> pip install -r requirements.txt
> ```

**Option B: Legacy NVIDIA Pascal GPUs (GTX 1080 Ti / 1080 / 1070 / 1060 series)**:
```bash
pip install --upgrade pip
pip install -r requirements-pascal.txt
pip install -e .
```

**Option C: Minimal Unpinned Dependencies**:
```bash
pip install -r requirements-simple.txt
pip install -e .
```

### 4. Configure Environment
Copy `.env.example` to `.env` and set your optional Hugging Face token (useful for gated models and higher rate limits):
```bash
cp .env.example .env
```

---

## 🚀 Quick Start

### Graphical User Interface (GUI)
Launch the main application dashboard:
```bash
# Direct CLI command (if installed via pip install -e .)
embedforge

# Linux / macOS launcher
./run.sh

# Windows launcher
run.bat

# Or directly via Python
python main.py
```

From the dashboard:
1. Open **Step 1: Data Preparation UI** to select your raw image folder, configure cropping and captioning settings, and generate your training set.
2. Open **Step 2: Training UI** to select your prepared dataset, set your placeholder token (e.g. `<my_token>`), choose your base model (SD 1.5 or SDXL), and start training.

### Command-Line Interface (CLI)
You can also run the full end-to-end automated pipeline via script:
```bash
./run_manual.sh -f /path/to/raw_images -e my_concept -p "<my_token>" -i "photo"
```

CLI options:
- `-f <folder_path>`: Input image directory (required).
- `-r <req_file>`: Specify requirements file (default: auto-detected, chooses `requirements-pascal.txt` on GTX 10-series/Pascal GPUs, or `requirements.txt`).
- `-s`: Skip pip dependency installation.
- `-e <name>`: Embedding output name (default: `myembedding`).
- `-p <token>`: Placeholder token (default: `<custom_token>`).
- `-i <token>`: Initializer token (default: `photo`).
- `-m <family>`: Target model family: `sd15` or `sdxl` (default: `sd15`).

Or execute individual pipeline steps directly:
```bash
# Step 1: Square padding
python -m src.logic.step1_square_padding /path/to/images

# Step 2: YOLO detection & crop
python -m src.logic.step2_identification_yolo /path/to/images_squared --crop-type square

# Step 3: Normalize resolution (512, 768, or 1024)
python -m src.logic.step3_normalize /path/to/cropped 1024

# Step 4: Captioning with BLIP
python -m src.logic.step4_create_captions /path/to/train_set --mode concise --model blip-large

# Step 5: Training
python -m src.logic.textual_inversion.sd15 --dataset_dir /path/to/train_set --placeholder_token "<my_token>"
# Or for SDXL:
python -m src.logic.textual_inversion.sdxl --dataset_dir /path/to/train_set --placeholder_token "<my_token>" --resolution 1024
```

---

## 📸 Dataset Best Practices

For training custom subject or character embeddings:
- **Quantity**: 10 to 20 varied, high-quality images.
- **Composition**:
  - ~60-70% close-up / headshots
  - ~20-30% medium / torso shots
  - ~10% full-body shots
- **Diversity**: Use diverse backgrounds, lighting conditions, angles, and clothing.
- **Avoid**: Motion blur, heavy compression artifacts, or occluded faces.

---

## 📂 Project Structure

```text
EmbedForgeAI/
├── main.py                     # Main application entry point
├── pyproject.toml              # Project packaging configuration
├── requirements.txt            # Pinned CUDA dependencies
├── requirements-simple.txt     # Platform-agnostic dependencies
├── run.sh / run.bat            # Cross-platform launch scripts
├── run_manual.sh               # CLI automated pipeline script
├── src/
│   ├── logic/                  # Pipeline and training engines
│   │   ├── data_preparation.py # Unified 4-step pipeline coordinator
│   │   ├── image_utils.py      # Geometry and square cropping utilities
│   │   ├── step1_square_padding.py
│   │   ├── step2_identification_simple.py
│   │   ├── step2_identification_yolo.py
│   │   ├── step3_normalize.py
│   │   ├── step4_create_captions.py
│   │   └── textual_inversion/  # Textual inversion training
│   │       ├── common.py       # Core loop, loss EMA, gradient scaling
│   │       ├── sd15.py         # SD 1.5 training engine
│   │       ├── sdxl.py         # SDXL dual-encoder training engine
│   │       └── training_runner.py # Background thread runner
│   └── ui/                     # Tkinter UI components
│       ├── ui_main.py          # Dashboard manager
│       ├── ui_data_preparation.py # Threaded data prep interface
│       └── textual_inversion/  # Training UI, live loss plotter, settings
├── docs/                       # Documentation and FAQ guides
└── tests/                      # Automated unit tests
```

---

## 🔌 Using Your Embeddings

Saved embeddings are placed in `output_<token>/embeddings/` as both `.safetensors` and `.pt`.

- **Automatic1111 / WebUI Forge**:
  Copy the `.safetensors` or `.pt` file into your `embeddings/` folder. Use it in prompts by typing the filename or token name.
- **ComfyUI**:
  Place the file in `ComfyUI/models/embeddings/`. Reference it in prompt text as `embedding:filename`.

---

## 📚 References & Resources

- [Hugging Face Diffusers Textual Inversion Guide](https://huggingface.co/docs/diffusers/training/text_inversion)
- [An Image is Worth One Word: Personalizing Text-to-Image Generation (Gal et al.)](https://arxiv.org/abs/2208.01618)
- [SD WebUI Forge Discussion](https://github.com/Haoming02/sd-webui-forge-classic/discussions/133)
- [How to train Stable Diffusion on your own face](https://www.reallyar.com/stable-diffusion-train-own-face/)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
