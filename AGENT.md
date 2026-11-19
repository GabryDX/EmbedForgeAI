# EmbedForgeAI — AI Agent & Developer Guide (`AGENT.md`)

Welcome to **EmbedForgeAI**. This document serves as the primary technical specification, operational reference, and implementation guide for autonomous AI agents, coding assistants, and contributors interacting with this codebase.

---

## 1. Project Overview & Philosophy

**EmbedForgeAI** is a desktop toolkit and processing pipeline designed to prepare image datasets and train custom **Textual Inversion** (`<placeholder_token>`) embeddings for:
- **Stable Diffusion 1.5** (single text encoder: `CLIP-ViT-L/14`)
- **SDXL 1.0** (dual text encoder: `CLIP-ViT-L/14` + `OpenCLIP-ViT-bigG/14` with pooled prompt conditioning)

### Key Architectural Tenets
1. **Separation of Logic and Interface**: All core logic lives in `src/logic/` and is strictly decoupled from the UI (`src/ui/`). Logic modules can be run headlessly via CLI or scripted directly.
2. **Asynchronous Non-Blocking Execution**: Heavy computational workloads (YOLO inference, BLIP captioning, PyTorch diffusion training) run on background daemon threads. The Tkinter GUI must never freeze.
3. **Safe Inter-Thread UI Marshaling**: Tkinter widgets must never be updated directly from a background thread. All UI updates are marshaled back to the main thread via `root.after(0, ...)`.
4. **Universal Export Compatibility**: Learned embeddings are exported simultaneously as modern, safe **`.safetensors`** (standardized for ComfyUI, Automatic1111, Forge, InvokeAI) and `.pt` (PyTorch dictionary format).
5. **Zero Gradient Pollution**: EmbedForgeAI strictly zeroes out optimizer gradients for all 49,400+ unmodified vocabulary tokens prior to each optimizer step, preventing drift in the base text encoder.

---

## 2. Repository Layout

```text
EmbedForgeAI/
├── main.py                             # GUI launcher (Tkinter root)
├── pyproject.toml                      # Package metadata, scripts & dependencies
├── requirements.txt                    # Generic dependencies (platform & CUDA-agnostic)
├── requirements-pascal.txt             # Pinned CUDA dependencies for NVIDIA Pascal GPUs (GTX 1080 Ti)
├── requirements-simple.txt             # Minimal unpinned dependencies
├── run.sh                              # Linux/macOS portable launcher
├── run.bat                             # Windows launcher
├── run_manual.sh                       # CLI automated pipeline script
├── LICENSE                             # MIT License
├── README.md                           # User documentation
├── AGENT.md                            # Agent instructions and technical guide (this file)
├── SECURITY.md                         # Security policy and vulnerability reporting
├── src/
│   ├── logic/                          # Headless computational engines
│   │   ├── image_utils.py              # PIL geometry, safe image loading, square crops
│   │   ├── data_preparation.py         # 4-step pipeline coordinator
│   │   ├── step1_square_padding.py     # Canvas expansion with aspect preservation
│   │   ├── step2_identification_simple.py # OpenCV Haar cascade body/face detector
│   │   ├── step2_identification_yolo.py   # Ultralytics YOLOv8 & Dlib detector
│   │   ├── step3_normalize.py          # Resizing & standardization (512, 768, 1024)
│   │   ├── step4_create_captions.py    # BLIP/BLIP-2 AI caption generation & token substitution
│   │   └── textual_inversion/          # Textual Inversion training subsystem
│   │       ├── common.py               # BaseTextualInversionTrainer, EMA loss, grad scaling
│   │       ├── sd15.py                 # SD 1.5 training engine
│   │       ├── sdxl.py                 # SDXL dual-encoder training engine
│   │       ├── training_runner.py      # Threaded runner with cooperative stop support
│   │       └── training_utils.py       # LR schedulers, CaptionedImageDataset, RepeatedDataset
│   └── ui/                             # Graphical interface layer (Tkinter)
│       ├── markdown_formatter.py       # RichText markdown renderer for Help/FAQ
│       ├── ui_main.py                  # Main dashboard window
│       ├── ui_data_preparation.py      # 5-step data preparation GUI
│       └── textual_inversion/          # Training UI package
│           ├── defaults.py             # Default hyperparameter values
│           ├── fields.py               # Form field layout definitions
│           ├── lr.py                   # LR synchronization & live matplotlib preview
│           ├── settings.py             # JSON settings persistence & argument builder
│           ├── training_session.py     # Real-time loss plotting, preview display, callbacks
│           └── training_ui.py          # Training dashboard manager
├── docs/                               # End-user and audit documentation
│   ├── help_faq_data_preparation.md
│   ├── help_faq_train_textual_inversion.md
│   └── SECURITY_AUDIT.md               # Technical security audit report
└── tests/                              # Automated test suite (unittest / pytest)
    ├── test_image_geometry.py
    ├── test_image_utils.py
    ├── test_caption_processing.py
    ├── test_training_utils.py
    └── test_markdown_formatter.py
```

---

## 3. Data Preparation Pipeline (Steps 1 to 4)

The pipeline is orchestrated by `DataPreparationPipeline` in [src/logic/data_preparation.py](file:///home/trollo/Projects/Python/EmbedForgeAI/src/logic/data_preparation.py):

```mermaid
flowchart LR
    A[Raw Images] --> B[Step 1: Square Padding]
    B --> C[Step 2: Subject Identification & Crop]
    C --> D[Step 3: Normalization 512 / 1024]
    D --> E[Step 4: AI Captioning & Token Injection]
    E --> F[Ready Dataset for Training]
```

### Step 1: Square Padding (`src.logic.step1_square_padding`)
- Adds padding borders around rectangular images to prevent aspect ratio distortion prior to detection.
- **Background coloring**:
  - `RGBA` / `LA` modes: transparent `(0, 0, 0, 0)`.
  - RGB modes: white `(255, 255, 255)` to harmonize with Step 3 normalization.

### Step 2: Body and Face Cropping (`src.logic.step2_identification_*`)
- **Engines**:
  - `simple`: OpenCV Haar Cascades (`haarcascade_fullbody.xml`, `haarcascade_frontalface_default.xml`).
  - `yolo`: Ultralytics YOLOv8 (`yolov8n` to `yolov8x`) for person detection and Dlib / YOLO face weights for facial bounding boxes.
- **Crop Types**:
  - `square`: Centered tight square crop. Shifts boundary coordinates if near image edges to prevent truncating into non-square rectangles.
  - `square_expand`: Multiplies base dimensions by `expand_ratio` (default `1.4`, range `1.0 - 2.0`).
  - `maxspace`: Expands the square to the largest possible size that fits within image bounds while keeping the subject centered.

### Step 3: Normalization (`src.logic.step3_normalize`)
- Resizes images to standardized square resolutions:
  - `512x512`: Standard for SD 1.5.
  - `768x768`: For SD 2.1 or fine SD 1.5 embeddings.
  - `1024x1024`: Native resolution for SDXL 1.0.
- Uses `PIL.Image.Resampling.LANCZOS` for high-fidelity downscaling.

### Step 4: Caption Generation (`src.logic.step4_create_captions`)
- Vision-language models: `Salesforce/blip-image-captioning-base`, `blip-image-captioning-large`, or BLIP-2 (`flan-t5-xl`, `opt-2.7b`, `opt-6.7b`).
- **Token Replacement**: `replace_caption_word()` safely substitutes whole words (using regex `\b<word>\b`) with your target placeholder token (e.g. replacing `"man"` with `"<my_token>"`).

---

## 4. Textual Inversion Subsystem

### SD 1.5 Engine (`SD15TextualInversionTrainer`)
- Base pipeline: `StableDiffusionPipeline` (`runwayml/stable-diffusion-v1-5`).
- Single text encoder: `CLIPTextModel` with FP32 embeddings layer.
- Trainable parameter: `text_encoder.get_input_embeddings().weight[token_id]`.

### SDXL Engine (`SDXLTextualInversionTrainer`)
- Base pipeline: `StableDiffusionXLPipeline` (`stabilityai/stable-diffusion-xl-base-1.0`).
- Dual text encoders:
  - `text_encoder`: CLIP-ViT-L/14 (768 dimensions).
  - `text_encoder_2`: OpenCLIP-ViT-bigG/14 (1280 dimensions).
- Forward conditioning includes `prompt_embeds` (concatenation of hidden states), `pooled_prompt_embeds` (from text encoder 2), and `add_time_ids` (resolution and crop coordinates).

### Non-Placeholder Gradient Masking
Standard PyTorch optimizers update all momentum buffers for any parameter tensor with active gradients. To preserve base vocabulary integrity, EmbedForgeAI zeroes gradients for all tokens except the placeholder token:
```python
def zero_non_placeholder_grads(self):
    if self.embedding_layer.weight.grad is not None:
        mask = torch.ones(
            self.embedding_layer.weight.shape[0],
            dtype=torch.bool,
            device=self.embedding_layer.weight.grad.device,
        )
        mask[self.token_id] = False
        self.embedding_layer.weight.grad[mask] = 0.0
```
After the optimizer step, `restore_non_placeholder_embeddings()` also enforces that unmodified vocabulary weights match their original cloned snapshot.

### Learning Rate Schedulers & Synchronized Math
- Schedulers supported: `constant`, `constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts`, `polynomial`.
- Absolute LR values (`lr_start`, `lr_end`, `lr_warmup_start`) and relative factor values (`lr_start_factor`, etc.) are kept in two-way mathematical synchronization in the UI via `sync_all_abs_from_base_and_factors()`.

---

## 5. Development Workflows & Conventions

### Environment Setup
Always use the virtual environment located at `.venv`:
```bash
# Activation
source .venv/bin/activate

# Running the test suite
.venv/bin/python -m unittest discover tests

# Launching GUI
./run.sh
```

### Code Style & Standards
- **Python Version**: Minimum Python 3.10+ (tested on Python 3.10, 3.11, 3.12, 3.13).
- **Type Annotations**: Use modern PEP 585 / PEP 604 type annotations (`list[str]`, `dict[str, Any]`, `X | None`).
- **Resource Management**: Never leave file descriptors open. Always use context managers when opening files or PIL images:
  ```python
  with Image.open(path) as img:
      img.load()
      processed = img.copy()
  ```
- **Timezone Awareness**: Use `datetime.now(timezone.utc).isoformat()` instead of deprecated `datetime.utcnow()`.
- **Tkinter Threading**: Do not perform long-running blocking operations in Tkinter event callbacks. Offload them to `threading.Thread(daemon=True)` and communicate via thread-safe callbacks wrapped in `root.after(0, ...)`.

---

## 6. Testing Guide

The automated test suite resides in `tests/`:
- `tests/test_image_geometry.py`: Tests square cropping, border clamping, and normalization math.
- `tests/test_image_utils.py`: Tests safe image reading, file descriptor cleanup, and boundary handling.
- `tests/test_caption_processing.py`: Tests word replacement, case sensitivity, and boundary regex.
- `tests/test_training_utils.py`: Tests learning rate schedules, decay lambdas, and dataset repetition wrappers.
- `tests/test_markdown_formatter.py`: Tests markdown tag configurations and rendering.

To run all unit tests:
```bash
.venv/bin/python -m unittest discover tests
```

---

## 7. Common Pitfalls & Agent Troubleshooting

1. **Broken `.venv/bin/python` Symlink**:
   On Debian/Ubuntu systems without `python-is-python3`, creating a venv may link to `/usr/bin/python` which does not exist. Verify that `.venv/bin/python` points to `/usr/bin/python3`.
2. **Missing `python3-tk` on Headless Linux**:
   Tkinter requires `python3-tk` installed at the OS level (`sudo apt install python3-tk`). Headless tests are designed to gracefully skip display-dependent tests if Tkinter or `$DISPLAY` is unavailable.
3. **Out-of-Memory (OOM) during SDXL Training**:
   SDXL requires substantial VRAM. Ensure `mixed_precision="fp16"` (or `"bf16"` on Ampere+), `enable_attention_slicing=True`, `gradient_accumulation_steps >= 2`, and `train_batch_size=1` or `2`.
4. **Token Collision in Custom Concepts**:
   Placeholder tokens should be unique and enclosed in angle brackets (e.g. `<my_concept_v1>`) to avoid colliding with standard English vocabulary words.
