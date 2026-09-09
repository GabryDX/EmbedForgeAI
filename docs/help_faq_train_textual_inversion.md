# Textual Inversion Training - Help / FAQ

## Overview

This screen lets you configure and run textual inversion training for a custom placeholder token. It includes:

- dataset and model selection
- optimizer and training settings
- learning-rate scheduler controls
- projected learning-rate preview
- preview image generation settings
- logging and checkpoint controls
- training utilities and runtime controls

This document explains every field, option, and button in the UI, with practical guidance and common recommendations.

---

## Step 1: Setup

This section explains every field and button in the training setup panel in detail, including what it does, how to choose a value, and common recommendations.

---

### Model Family
**What it is:**
Selects the base architecture and training pipeline:
- **`sd15`**: Stable Diffusion 1.5. Uses a single CLIP-ViT-L/14 text encoder (768-dimensional token embeddings). Standard resolution is `512`.
- **`sdxl`**: Stable Diffusion XL 1.0. Uses dual text encoders simultaneously:
  - Text Encoder 1: CLIP-ViT-L/14 (768 dimensions)
  - Text Encoder 2: OpenCLIP-ViT-bigG/14 (1280 dimensions)
  Trains both text representations and pooled prompt conditioning. Standard resolution is `1024`.

**UI behavior:**
Selecting `sd15` or `sdxl` automatically sets the default **Pretrained Model** and default **Resolution** to match the selected architecture.

---

### Dataset Folder
**What it is:**
Path to the folder containing your training images and, optionally, matching `.txt` caption files.

**Expected contents:**
- Image files representing the concept you want to teach
- Optional caption files with the same base filename as each image

Example:
- `image01.png`
- `image01.txt`

**Supported image types:**
- `.png`
- `.jpg`
- `.jpeg`
- `.webp`
- `.bmp`

**How it is used:**
The trainer loads all supported images from this folder. If matching captions exist, they are used during training. If captions do not exist, the trainer may rely on the caption prefix or other fallback behavior depending on the script.

**Best practices:**
- Use clear, high-quality images
- Keep the concept consistent across images
- Include some variation in angle, lighting, framing, and background
- Avoid blurry, heavily compressed, or duplicate images
- For character/object concepts, use images that strongly and consistently show the target concept

**Recommendations:**
- Small concept datasets often work with a few carefully chosen images
- More images can help, but quality matters more than quantity
- If using captions, keep them accurate and relevant

**Button:**
**Browse** opens a folder picker so you can select the dataset directory.

**Related note:**
The projected LR preview can estimate total training steps from dataset size when you use epoch-based training.

---

### Output Dir
**What it is:**
The folder where training outputs will be saved.

**What gets saved there:**
- **Learned embedding files**: EmbedForgeAI exports both standard formats simultaneously:
  - `learned_embeds_<token>.safetensors`: Fast, safe, zero-copy format with standardized metadata (`format`, `sd_model`, `name`, `placeholder_token`). Compatible directly with ComfyUI, Automatic1111/Forge, and InvokeAI.
  - `learned_embeds_<token>.pt`: Serialized PyTorch dictionary containing `{<placeholder_token>: tensor}` for backward compatibility with older Diffusers and custom inference scripts.
- **Intermediate step checkpoints**: At every **Save Steps** interval (e.g., `learned_embeds_<token>_step_200.safetensors` and `.pt`).
- **Preview sample images**: Stored in a `samples/` subfolder at every **Preview Steps** interval to allow visual tracking of convergence.
- **Log files**: Detailed console and training logs.

**Where to use the saved embeddings:**
- **ComfyUI**: Copy the `.safetensors` file into `ComfyUI/models/embeddings/`. In prompts, invoke it with `embedding:<filename>` or `<token>`.
- **Automatic1111 / SD.Next / Forge**: Copy the `.safetensors` or `.pt` file into `stable-diffusion-webui/embeddings/`. In prompts, type the filename without extension (e.g., `learned_embeds_my_token`).
- **Diffusers Python pipelines**: Call `pipeline.load_textual_inversion(output_dir, weight_name="learned_embeds_my_token.safetensors")`.

**Best practices:**
- Choose a writable location with sufficient free disk space
- Use a dedicated folder for each experiment (e.g., `outputs/my_token_sd15_run01` or `outputs/my_token_sdxl_run01`)

**Button:**
**Browse** opens a folder picker for the output directory.

---

### Pretrained Model
**What it is:**
The base Stable Diffusion model used as the starting point for textual inversion training.

**Accepted values:**
- A Hugging Face model repository ID, such as:
  - `runwayml/stable-diffusion-v1-5` (for SD 1.5)
  - `stabilityai/stable-diffusion-xl-base-1.0` (for SDXL)
- A local Diffusers model folder path (containing `model_index.json`, `tokenizer/`, `text_encoder/`, `unet/`, `vae/`).

**How it affects training:**
The learned embedding is tied to the tokenizer vocabulary and text encoder projection dimension of the base model:
- **SD 1.5**: 768 dimensions (CLIP ViT-L/14).
- **SDXL 1.0**: Dual encoders (768-dim CLIP ViT-L/14 and 1280-dim OpenCLIP ViT-bigG/14).
Embeddings trained on SD 1.5 cannot be loaded into SDXL models, and vice versa.

**UI behavior:**
Selecting **Model Family** (`sd15` vs `sdxl`) automatically updates the default pretrained model to the official base model for that family.

**Recommendations:**
- If you intend to use the embedding in SD 1.5 web UIs or checkpoints, select `sd15` with `runwayml/stable-diffusion-v1-5`.
- If you intend to use the embedding in SDXL workflows, select `sdxl` with `stabilityai/stable-diffusion-xl-base-1.0`.
- Make sure local model folders contain all required diffusers subdirectories if not using a Hugging Face ID.

**Related button:**
**Select Local Model Folder** opens a folder picker to choose a local pretrained model directory.

---

### Placeholder Token
**What it is:**
The token string the model will learn to associate with your concept.

**Example values:**
- `<my_token>`
- `<my_pet>`
- `<brand_style>`
- `<charA>`

**How it is used:**
After training, you use this token in prompts to invoke the learned concept.

**Important guidance:**
- Make it unique
- Avoid common words already present in the tokenizer vocabulary
- Use a format that is easy to remember and unlikely to collide with existing terms

**Why uniqueness matters:**
If you choose a common word, the model may mix your new concept with the meaning the model already knows for that word.

**Best practices:**
- Prefer bracketed or synthetic tokens like `<my_token>`
- Keep it short and consistent
- Do not reuse the same placeholder token for unrelated concepts

**Important:**
This field is required to start training.

---

### Initializer Token
**What it is:**
An existing word/token used to initialize the new placeholder token.

**Example values:**
- `dog`
- `person`
- `style`
- `toy`

**How it works:**
Training starts from the embedding of this known token rather than from a random state. This often helps convergence and gives the model a better starting point.

**How to choose it:**
Pick a token semantically close to your concept:
- For a dog: `dog`
- For a human character: `person`
- For a plush toy: `toy`
- For a painting style: `art` or `style`

**Why it matters:**
A good initializer can make training faster and more stable. A poor initializer may still work, but it can require more steps or lead to weaker results.

**Best practices:**
- Choose a broad, relevant token
- Avoid highly specific tokens unless they truly match the concept
- If unsure, use the most general meaningful category word

**Note:**
If left blank, the UI passes `None` for this field.

---

### Learning Rate
**What it is:**
The optimizer base learning rate.

**Default:**
`5e-4`

**How it affects training:**
This controls how quickly the embedding updates during training.

**General behavior:**
- Higher learning rate:
  - learns faster
  - can become unstable
  - may overshoot or produce inconsistent results
- Lower learning rate:
  - more stable
  - slower to learn
  - may need more steps

**Recommendations:**
- Start with `5e-4`
- Lower it if training appears unstable or outputs fluctuate wildly
- Raise it slightly only if learning seems too slow and results remain weak after many steps

**Common signs to adjust it:**
- If samples become noisy, inconsistent, or degrade quickly: lower it
- If the token barely changes after many steps: consider slightly increasing it or increasing total training steps

**Important LR note:**
This is the **base** LR. The actual LR used during training can be modified by the scheduler, warmup, and LR start/end settings shown later in the UI.

---

### Train Batch Size
**What it is:**
The number of training samples processed at once.

**Available values:**
`1, 2, 4, 8, 16`

**Default guidance:**
`4` is a common starting point.

**How it affects training:**
- Larger batch size:
  - uses more GPU memory
  - can produce smoother updates
  - often improves throughput
- Smaller batch size:
  - uses less memory
  - may be slower or noisier in optimization
  - useful on lower-VRAM systems

**Recommendations:**
- Use the largest value your hardware can handle reliably
- If you get out-of-memory errors, reduce batch size
- If batch size must be very small, gradient accumulation can help simulate a larger effective batch

---

### Max Train Steps
**What it is:**
The total number of optimizer update steps to run.

**Default:**
`1000`

**How it affects training:**
This is one of the main controls for how long the concept is learned.

**General behavior:**
- Too few steps:
  - the concept may not be learned well
  - prompt results may look generic or weak
- Too many steps:
  - the concept may overfit
  - results may become too rigid, distorted, or tied too tightly to the training images

**Recommendations:**
- Start around `1000`
- Increase for:
  - larger datasets
  - more complex concepts
  - cases where the concept is underlearned
- Decrease if:
  - the concept appears overfit
  - sample previews look best earlier than the final checkpoint

**Best practice:**
Use preview images and saved checkpoints to identify the best stage rather than assuming the final step is always best.

**Important behavior:**
If this is greater than `0`, it overrides epoch-based duration.

---

### Num Train Epochs
**What it is:**
The number of training epochs to run.

**Default:**
`0`

**How it is used:**
This field is used when **Max Train Steps** is less than or equal to `0`.

**What an epoch means:**
An epoch is one pass through the effective training dataset. In this UI, the effective dataset can be expanded by **Repeats**, so epoch-based duration depends on:
- number of dataset images
- repeats
- batch size
- gradient accumulation

**General guidance:**
- Leave at `0` if you prefer step-based training
- Use a positive value if you want training duration based on epochs instead of explicit optimizer steps

**Important behavior:**
Training requires either:
- **Max Train Steps > 0**, or
- **Num Train Epochs > 0**

If both are not set to a usable value, training will not start.

---

### Repeats
**What it is:**
A virtual dataset repetition count.

**Default:**
`100`

**How it works:**
This repeats the training samples virtually, increasing how often the dataset is seen during training without needing to duplicate files on disk.

**Why it matters:**
- Higher repeats increase the effective dataset size per epoch
- This affects epoch-based training duration
- It can also affect how often the concept is reinforced during training

**Recommendations:**
- Leave the default unless you have a reason to change it
- Higher values can make very small datasets behave more like a larger repeated corpus
- When using epoch-based training, remember that repeats significantly affect total optimizer steps

---

### Early Stop Patience
**What it is:**
The number of consecutive optimizer update steps allowed without meaningful loss improvement before training stops early.

**Default:**
`0`

**How it works:**
If this is set to `0`, early stopping is disabled.
If this is set to a positive number, training monitors the loss after each optimizer step. If the loss does not improve enough for the specified number of steps in a row, training ends automatically before reaching the planned duration.

**Why it matters:**
This helps prevent wasting time when training has plateaued and is no longer improving in a useful way.

**General behavior:**
- Higher patience:
  - lets training continue longer
  - reduces the chance of stopping too early
- Lower patience:
  - stops training sooner
  - can save time if the run has clearly plateaued
  - may stop too early if loss is noisy

**Recommendations:**
- Use `0` to disable it
- Try values like `20`, `50`, or `100` if you want automatic stopping
- Use a larger patience if your loss curve is noisy or uneven

**Best practice:**
Use early stopping as a convenience tool, not as a guarantee of best quality. Preview images and saved embeddings are still important for judging when a run looks best.

---

### Early Stop Min Delta
**What it is:**
The minimum loss improvement required to count as real progress for early stopping.

**Default:**
`0.0`

**How it works:**
During training, the current loss is compared to the best loss seen so far. If the new loss improves by at least this amount, the patience counter resets. Otherwise, it counts as no meaningful improvement.

**Why it matters:**
Loss often fluctuates slightly from step to step. This setting helps ignore tiny changes that are too small to matter.

**General behavior:**
- Lower min delta:
  - more sensitive to small improvements
  - less likely to stop early
- Higher min delta:
  - requires clearer improvement
  - more likely to stop early if progress becomes very small

**Recommendations:**
- Start with `0.0` if you want every improvement to count
- Try a small value such as `0.0001` if loss is noisy and you want stricter early stopping
- Keep it small unless you have a reason to be more aggressive

**Best practice:**
If early stopping triggers too soon, increase **Early Stop Patience** or reduce **Early Stop Min Delta**.

---

### Seed
**What it is:**
The random seed used for reproducibility.

**Default:**
`42`

**Why it matters:**
Setting a fixed seed helps make training and preview generation more repeatable.

**Recommendations:**
- Use a fixed value when comparing experiments
- Change it if you want to test whether a result is robust across runs

**Important note:**
Even with a fixed seed, exact reproducibility can still vary slightly depending on hardware, libraries, precision mode, and backend behavior.

---

### Num Workers
**What it is:**
The number of dataloader worker processes used to load and prepare training data.

**How it affects training:**
More workers can improve data loading speed, especially on systems with many CPU cores and fast storage.

**General behavior:**
- Higher values:
  - can improve throughput
  - use more CPU and RAM
- Lower values:
  - more stable on some systems
  - may reduce data loading speed

**Recommendations:**
- Start low if you are unsure
- Increase if your GPU is waiting on data
- Reduce if you see dataloader crashes, freezes, or system instability

**Related button:**
**Set Workers to CPU Cores** automatically sets this value based on available CPU cores.

---

## Optimizer

### Weight Decay
**What it is:**
A regularization parameter for the optimizer.

**Default:**
`1e-2`

**What it does:**
Weight decay can help prevent overly aggressive parameter growth and may improve training stability.

**How to use it:**
For most users, the default is appropriate.

**When to change it:**
Only adjust this if you are experimenting or have a reason based on prior results. In many workflows, leaving the default is best.

---

### Adam Beta1
**What it is:**
The `beta1` parameter for the AdamW optimizer.

**Default:**
`0.9`

**What it does:**
Controls the moving average of gradients.

**Guidance:**
Most users should leave this at the default unless they are testing advanced optimizer behavior.

---

### Adam Beta2
**What it is:**
The `beta2` parameter for the AdamW optimizer.

**Default:**
`0.999`

**What it does:**
Controls the moving average of squared gradients.

**Guidance:**
Most users should leave this at the default unless they are deliberately tuning optimizer internals.

---

### Adam Epsilon
**What it is:**
The epsilon term for AdamW.

**Default:**
`1e-8`

**What it does:**
Helps numerical stability in the optimizer.

**Guidance:**
For most runs, leave this unchanged.

---

### Grad Accumulation
**What it is:**
The number of steps to accumulate gradients before performing an optimizer update.

**Available values:**
`1, 2, 4, 8, 16`

**Default:**
`1`

**Why it matters:**
Gradient accumulation lets you simulate a larger effective batch size without needing as much GPU memory in a single forward pass.

**Example:**
- Batch size = `2`
- Grad accumulation = `4`

Effective batch behavior is roughly similar to batch size `8` for optimization updates.

**When to use it:**
- If you want a larger effective batch size
- If your GPU cannot fit a larger real batch size into memory

**Tradeoff:**
It reduces memory pressure but may increase wall-clock training time per optimizer update.

---

### Max Grad Norm
**What it is:**
Gradient clipping threshold.

**Default:**
`1.0`

**What it does:**
Limits gradient magnitude to help stabilize training.

**Why it matters:**
Gradient clipping can reduce extreme updates that might otherwise destabilize optimization.

**Recommendations:**
- Leave at the default unless you are testing advanced configurations
- If training becomes unstable, this is one of several parameters that may help, along with learning rate adjustments

---

### Gradient Masking & Token Isolation
**How optimization works in Textual Inversion:**
During textual inversion, the UNet, VAE, and text encoder transformer layers are completely frozen. The *only* parameters that receive updates are the text encoder's token embedding lookup matrix.

**EmbedForgeAI's gradient masking guarantee (`zero_non_placeholder_grads`):**
To ensure that standard words and tokenizer tokens in the base model (e.g. "photo", "dog", "woman", punctuation tokens, etc.) are never accidentally perturbed or shifted during backpropagation:
- At every backward step, EmbedForgeAI creates a boolean mask across the vocabulary matrix.
- All gradients for indices other than your placeholder token are zeroed out (`grad[mask] = 0.0`) before the optimizer update step is executed.
- In addition, original non-placeholder embedding values are continually verified and restored to eliminate any floating-point drift or numerical leakage.
- In SDXL mode, this strict isolation is applied synchronously across both CLIP-ViT-L/14 and OpenCLIP-ViT-bigG/14 embedding matrices.

---

## Image / Dataset Processing

### Resolution
**What it is:**
The square resolution used for training images and model input.

**Available values:**
`256, 384, 512, 640, 768, 1024`

**Default guidance:**
- **SD 1.5 (`sd15`)**: `512` is the native training and latent resolution for Stable Diffusion 1.5.
- **SDXL (`sdxl`)**: `1024` is the native training and latent resolution for Stable Diffusion XL.

**UI behavior:**
Selecting **Model Family** automatically sets this field to `512` for `sd15` or `1024` for `sdxl`.

**How it affects training:**
- Higher resolution (`1024`):
  - Retains fine textures, sharp line work, and small facial features
  - Requires significantly more VRAM (latent spatial area is 4x that of 512x512)
  - On GPUs with <= 12GB VRAM, use batch size `1` combined with gradient accumulation (`2` or `4`) and enable memory optimizations (Attention Slicing, VAE Slicing/Tiling, xFormers)
- Standard resolution (`512`):
  - Fast, memory-efficient, and native for SD 1.5
  - Well-suited for 8GB or 12GB VRAM hardware

**Recommendations:**
- For SD 1.5, stick with `512`.
- For SDXL, stick with `1024` (or `768` if constrained by VRAM).
- Pre-process your images using the **Data Preparation** tab to match or slightly exceed the chosen training resolution.

**Important note:**
Your dataset does not necessarily need to already be at this exact resolution, but training will resize or crop images to match.

---

### Center Crop
**What it is:**
A toggle that controls whether images are center-cropped during preprocessing.

**Default:**
Off

**How it affects training:**
- Enabled:
  - images are cropped around the center before or during resizing
  - useful when your subject is usually centered
- Disabled:
  - preprocessing may preserve more of the original framing
  - can be better when important content is not centered

**Recommendations:**
- Enable it if your subject is centered consistently
- Leave it off if cropping may cut off important parts of the concept

---

### Disable Placeholder Injection
**What it is:**
A toggle that disables placeholder-token injection behavior in the captioning or prompt construction pipeline.

**Default:**
Off

**What it means in practice:**
When disabled, the training logic may handle captions more automatically by injecting the placeholder token where expected. When enabled, that automatic behavior is turned off.

**When to use it:**
- Leave it off unless you specifically know you want manual caption control
- Turn it on if your captions are already prepared exactly how you want and you do not want the script altering them

**Recommendation:**
Advanced users only, unless your workflow specifically requires it.

---

### Caption Prefix
**What it is:**
A text prefix added to captions.

**Default:**
`a photo of`

**Example usage:**
If your placeholder token is `<my_token>`, a training caption might become:
- `a photo of <my_token>`

**Why it matters:**
This helps define the context in which the concept is learned. The prefix can shape whether the token behaves more like a photographic subject, an object, a style cue, or something else.

**Recommendations:**
- For objects, people, pets, and real-world concepts, `a photo of` is a strong default
- For style training or specialized concepts, a different prefix may be more appropriate depending on the script and captioning setup
- Keep prefix wording consistent across the dataset

**Best practice:**
Do not overcomplicate the prefix. Simple, consistent phrasing usually works best.

---

### Validation Samples
**What it is:**
The number of validation samples to check.

**Default:**
`32`

**Why it matters:**
More samples can give a better picture of how well the concept generalizes, but they also take more time to process or generate, depending on the training implementation.

**Recommendations:**
- Keep the default if validation speed is acceptable
- Lower it if validation is too slow
- Increase it only if you specifically want a broader quality check

---

## Precision

### Mixed Precision
**What it is:**
The numerical precision mode used during training.

**Available values:**
- `no`
- `fp16`
- `bf16`

**What the options mean:**
- `no`
  - full precision
  - most conservative
  - highest memory usage
- `fp16`
  - lower memory usage
  - often faster on supported GPUs
  - common choice on many NVIDIA cards
- `bf16`
  - also lower memory usage
  - can be more numerically stable than `fp16` on supported hardware
  - requires appropriate hardware support

**Recommendations:**
- Use `fp16` if your hardware supports it and you want lower VRAM usage
- Use `bf16` if supported and validated in your environment
- Use `no` if you encounter precision-related issues

---

## LR Scheduler

This section controls the **actual learning-rate schedule** used over training. The base **Learning Rate** field sets the reference LR, and these settings shape how the effective LR changes over time.

The UI includes a **Projected Learning Rate Preview** panel that shows the actual LR curve derived from these settings.

---

### LR Scheduler
**What it is:**
The scheduler type used for learning-rate progression.

**Available values:**
- `constant`
- `constant_with_warmup`
- `linear`
- `cosine`
- `cosine_with_restarts`
- `polynomial`

**What they mean:**
- `constant`
  - keeps LR flat at the start LR factor
- `constant_with_warmup`
  - warmup first, then stays constant
- `linear`
  - transitions from LR start to LR end linearly
- `cosine`
  - transitions smoothly with cosine decay/interpolation
- `cosine_with_restarts`
  - repeats cosine cycles before finishing
- `polynomial`
  - transitions using polynomial interpolation

**Recommendations:**
- Start with `constant_with_warmup` if unsure
- Use `linear` or `cosine` if you want the LR to taper over time
- Use `cosine_with_restarts` only if you specifically want cyclical behavior
- Use `polynomial` if you want fine control over the curve shape

---

### LR Warmup Steps
**What it is:**
The number of warmup steps before the main schedule begins.

**Default:**
`100`

**How it works:**
During warmup, the LR moves from **LR Warmup Start** toward **LR Start**. After warmup ends, the main scheduler takes over.

**Why it matters:**
Warmup can reduce instability at the beginning of training.

**Recommendations:**
- Leave the default if unsure
- Increase warmup if the beginning of training seems unstable
- Use `0` if you do not want warmup

---

### LR Start
**What it is:**
The scheduler’s starting LR value after warmup, or at the beginning if no warmup is used.

**UI behavior:**
This field has:
- an **Abs** entry for absolute LR
- a **Factor** entry relative to the base **Learning Rate**

These two values are kept in sync.

**Example:**
If base **Learning Rate** is `0.0005`:
- factor `1.0` means absolute LR `0.0005`
- factor `0.5` means absolute LR `0.00025`
- factor `2.0` means absolute LR `0.001`

**Recommendations:**
- Use factor `1.0` to start from the base learning rate
- Lower it if you want a gentler main schedule
- Raise it only carefully

---

### LR End
**What it is:**
The scheduler’s ending LR value.

**UI behavior:**
This field also has synced **Abs** and **Factor** entries.

**How it is used:**
For schedulers like `linear`, `cosine`, and `polynomial`, this is the LR the schedule moves toward.

**Recommendations:**
- Use the same as LR Start for constant behavior
- Use a smaller value than LR Start if you want decay
- `0` or near-zero can be used for strong tapering, depending on your goal

---

### LR Warmup Start
**What it is:**
The LR value at the beginning of warmup.

**UI behavior:**
This also has synced **Abs** and **Factor** entries.

**How it is used:**
If **LR Warmup Steps** is greater than `0`, warmup begins from this value and ramps toward **LR Start**.

**Common choice:**
Start at `0.0` or a small fraction of the base LR.

**Recommendation:**
The default warmup start factor of `0.0` is a sensible choice for most users.

---

### LR Num Cycles
**What it is:**
The number of cycles used by `cosine_with_restarts`.

**Default:**
`1`

**Visibility:**
This field only matters when **LR Scheduler** is set to `cosine_with_restarts`.

**How it affects training:**
Higher values create more restart cycles across training.

**Recommendations:**
- Leave at `1` unless you intentionally want multiple cosine restarts
- Increase carefully and verify the projected LR preview

---

### LR Polynomial Power
**What it is:**
The power used by the polynomial scheduler.

**Default:**
`1.0`

**Visibility:**
This field only matters when **LR Scheduler** is set to `polynomial`.

**How it affects the curve:**
- lower values can make the curve change more quickly early
- higher values can make it change more slowly early and more strongly later

**Recommendation:**
Leave at `1.0` unless you are intentionally shaping a polynomial schedule.

---

## Projected Learning Rate Preview

This panel visualizes the **actual LR** implied by:
- base learning rate
- scheduler type
- warmup
- start/end values
- cycles
- polynomial power
- estimated total steps

**What the graph shows:**
A projected learning-rate curve over the expected training duration.

**What the summary line shows:**
It reports values such as:
- estimated total steps
- warmup start LR
- start LR
- end LR
- min LR
- max LR

**Why it is useful:**
- helps confirm the scheduler is doing what you expect
- makes factor-based LR settings easier to understand
- helps catch accidental extreme values before training starts

**Important behavior:**
The preview updates automatically when relevant LR or duration fields change.

**If matplotlib is not installed:**
The graph will not be available, and the panel will show a warning instead.

---

## Logging / Saving / Preview

### Logging Steps
**What it is:**
How often training logs are printed or updated.

**Default:**
`10`

**How it affects training:**
This does not change model quality directly. It only affects how often you see progress updates.

**Recommendations:**
- Keep it small enough to monitor progress
- Avoid extremely frequent logging if you want cleaner logs

**Related note:**
Loss values shown in the real-time graph are updated during training, so you can monitor progress visually in addition to reading the log text.

---

### Save Steps
**What it is:**
How often checkpoints or training outputs are saved.

**Default:**
`200`

**Why it matters:**
Frequent saves let you recover intermediate stages and compare results over time.

**Tradeoff:**
- More frequent saving:
  - better checkpoint coverage
  - more disk usage
- Less frequent saving:
  - fewer files
  - higher risk of missing the best training point

**Recommendations:**
`200` is a good practical default for many runs.

---

### Preview Steps
**What it is:**
How often preview/sample images are generated during training.

**Default:**
`100`

**Why it matters:**
Preview images are one of the best ways to judge whether the concept is learning properly.

**Recommendations:**
- Use regular previews to monitor training quality
- If previews are expensive or slow, increase the interval
- If you want closer monitoring, decrease the interval

---

### Preview Prompt
**What it is:**
An optional custom prompt used to generate preview images during training.

**How it is used:**
If provided, this prompt is used instead of or in addition to any default preview prompt behavior.

**Why it matters:**
A good preview prompt helps you evaluate the learned token consistently across checkpoints.

**Recommendations:**
- Include your placeholder token in the prompt
- Use a simple, consistent prompt so changes are easy to compare
- Avoid adding too many variables

**Example:**
`a portrait photo of <my_token>`

**Note:**
If left blank, the trainer may use its own default preview prompt behavior.

---

### Preview Inference Steps
**What it is:**
The number of diffusion inference steps used when generating preview images.

**Available values:**
`10, 20, 30, 50`

**Default guidance:**
`20`

**How it affects previews:**
- Lower values:
  - faster previews
  - lower image quality or consistency
- Higher values:
  - slower previews
  - often cleaner or more refined images

**Recommendations:**
- Use `20` as a balanced default
- Increase if preview quality is too rough
- Lower if previews are slowing training too much

---

### Preview Guidance Scale
**What it is:**
Classifier-free guidance scale used for preview image generation.

**Default:**
`7.5`

**How it affects previews:**
- Lower values:
  - more freedom and variety
  - less prompt adherence
- Higher values:
  - stronger prompt following
  - can become harsher or less natural if too high

**Recommendations:**
`7.5` is a standard starting value for SD 1.5 preview generation.

---

## Options

### Enable Attention Slicing
**What it is:**
A memory-optimization option for attention computation.

**Default:**
On

**Why it matters:**
Can reduce memory usage, especially on constrained hardware.

**Tradeoff:**
May slightly affect performance speed depending on environment.

**Recommendation:**
Leave enabled if you are memory-constrained or unsure.

---

### Enable VAE Slicing
**What it is:**
A memory-saving option for VAE processing.

**Default:**
Off

**When to use it:**
Useful when preview generation or VAE-related memory usage is too high.

---

### Enable VAE Tiling
**What it is:**
Another memory-oriented VAE optimization that processes data in tiles.

**Default:**
Off

**When to use it:**
Try it if VAE memory usage is a problem, especially on larger image sizes or preview workloads.

---

### Enable xFormers
**What it is:**
Enables xFormers memory-efficient attention, if available in your environment.

**Default:**
Off

**Benefits:**
Can reduce memory usage and sometimes improve speed.

**Cautions:**
- requires xFormers to be installed correctly
- compatibility depends on your environment
- if it causes issues, disable it

---

## Utilities

### Select Local Model Folder
**Purpose:**
Lets you choose a local pretrained model directory for the **Pretrained Model** field.

**When to use it:**
- if you already downloaded a Stable Diffusion model locally
- if you do not want to use a Hugging Face model ID
- if your workflow is offline or uses custom local models

---

### Set Workers to CPU Cores
**Purpose:**
Automatically sets **Num Workers** to match the number of CPU cores detected on your machine.

**When to use it:**
- as a quick starting point for dataloader performance tuning

**Caution:**
The maximum core count is not always the most stable setting on every system. If you encounter loading issues, reduce the value manually.

---

## Buttons

### Browse
Appears next to:
- Dataset Folder
- Output Dir

**Purpose:**
Opens a folder selection dialog so you can choose the directory without typing it manually.

---

### Start Training
**Purpose:**
Builds the current configuration and starts a training run.

**Before training starts, the UI validates at least:**
- dataset folder exists
- placeholder token is not blank
- pretrained model is not blank
- either max train steps or num train epochs is set to a usable value
- LR fields can be parsed successfully

**What happens next:**
- a training log window opens
- progress updates begin
- a real-time loss graph is shown
- preview images may appear during training

---

### Stop Training
**Purpose:**
Requests that the currently running training job stop.

**How it behaves:**
If training is active, the runner is asked to stop and the UI waits for it to finish cleanly.

---

### Load Settings JSON
**Purpose:**
Loads a JSON file and applies matching settings to the UI.

**What it expects:**
A JSON object whose keys correspond to supported training fields, such as:
- `dataset_dir`
- `output_dir`
- `pretrained_model_name_or_path`
- `placeholder_token`
- `learning_rate`
- scheduler fields
- preview fields
- option toggles

**Useful for:**
- restoring past experiments
- sharing configurations
- keeping reproducible presets

---

### Reset
**Purpose:**
Restores the UI to its default values.

**Useful for:**
- starting over after experiments
- returning to a known baseline
- clearing unusual scheduler or preview settings

---

### Help / FAQ
**Purpose:**
Opens this help document inside the application.

---

### Exit
**Purpose:**
Closes the main window.

**Important behavior:**
If training is still running, the UI asks whether it should stop training before exiting.

---

## Training Window

When you start training, a separate training window opens.

### What it contains
- current status text
- progress label and progress bar
- real-time loss graph
- log output area
- clear log button
- preview/sample image area

### Real-Time Loss Graph
The graph updates as loss values are reported during training.

**Why it helps:**
- shows whether loss is generally trending down
- makes instability easier to spot
- helps identify plateaus

### Progress Display
The training window shows:
- current step
- max planned steps
- percent complete

### Sample Output Area
When preview images are generated, they appear in the training window so you can visually inspect progress.

### Clear Log
Clears the visible log text in the training window without affecting the actual training run.

### Closing the training window
If training is still running and you try to close the training window, the UI asks whether to stop training and close the window.

---

## Training Flow

- Click **Start Training** to begin the run.
- Training progress and logs are shown in the training window.
- Preview images may be generated periodically according to **Preview Steps**.
- A real-time loss graph is shown in the training window during training.
- If **Early Stop Patience** is greater than `0`, training can stop automatically when loss stops improving enough according to **Early Stop Min Delta**.
- Use **Clear Log** in the training window if you want to reset the visible log output.
- Use **Reset** in the main window to restore default settings.

---

## Practical Starting Presets

If you are unsure where to begin, use these vetted starting points:

### Baseline Preset 1: Stable Diffusion 1.5 (`sd15`)
Ideal for 8GB–12GB VRAM GPUs:
- **Model Family:** `sd15`
- **Pretrained Model:** `runwayml/stable-diffusion-v1-5`
- **Placeholder Token:** `<my_token>`
- **Initializer Token:** a relevant category word (e.g., `dog`, `woman`, `style`, `toy`)
- **Learning Rate:** `5e-4`
- **Train Batch Size:** `4` (or `2` with `Grad Accumulation: 2` on 8GB VRAM)
- **Grad Accumulation:** `1`
- **Max Train Steps:** `1000` (or `Num Train Epochs: 100` with `Repeats: 1`)
- **Early Stop Patience:** `0` (or `200` to prevent overfitting)
- **Resolution:** `512`
- **Mixed Precision:** `fp16`
- **LR Scheduler:** `constant_with_warmup`
- **LR Warmup Steps:** `100`
- **Logging Steps:** `10`
- **Save Steps:** `200`
- **Preview Steps:** `100`
- **Preview Inference Steps:** `20`
- **Preview Guidance Scale:** `7.5`
- **Enable Attention Slicing:** Checked

### Baseline Preset 2: Stable Diffusion XL (`sdxl`)
Optimized for 12GB–24GB VRAM GPUs:
- **Model Family:** `sdxl`
- **Pretrained Model:** `stabilityai/stable-diffusion-xl-base-1.0`
- **Placeholder Token:** `<my_token>`
- **Initializer Token:** a relevant category word (initializes both CLIP and OpenCLIP encoders)
- **Learning Rate:** `5e-4` (or `2.5e-4` for subtle style training)
- **Train Batch Size:** `1` (or `2` on 24GB GPUs)
- **Grad Accumulation:** `4` (simulates effective batch size of 4)
- **Max Train Steps:** `1500` - `2000`
- **Early Stop Patience:** `0`
- **Resolution:** `1024`
- **Mixed Precision:** `fp16`
- **LR Scheduler:** `constant_with_warmup`
- **LR Warmup Steps:** `150`
- **Logging Steps:** `10`
- **Save Steps:** `250`
- **Preview Steps:** `100`
- **Preview Inference Steps:** `25`
- **Preview Guidance Scale:** `7.0`
- **Memory Optimizations:** Enable Attention Slicing, VAE Slicing, VAE Tiling, and xFormers (if available)

---

## Tips

- Use a unique placeholder token.
- Choose a sensible initializer token related to your concept.
- Prefer a clean, high-quality dataset over a large noisy one.
- Monitor preview images during training instead of relying only on final output.
- Use the real-time loss graph to spot plateaus, instability, or noisy training behavior.
- Use the projected LR preview to confirm your scheduler settings before starting training.
- If you enable early stopping, remember that the lowest loss does not always guarantee the visually best embedding.
- Save outputs to separate experiment folders for easier comparison.
- If VRAM is limited, reduce batch size or resolution and consider using gradient accumulation.
- If training is unstable, lower the learning rate before making large changes elsewhere.
- If using epoch-based mode, remember that dataset size and repeats affect total steps.

---

## Troubleshooting

### Missing required inputs
If training refuses to start, check that essential fields are filled in, especially:
- Dataset Folder
- Pretrained Model
- Placeholder Token

Also check that at least one training duration field is valid:
- **Max Train Steps > 0**, or
- **Num Train Epochs > 0**

---

### Invalid LR input
If training does not start because of LR parsing errors:
- check **LR Start**
- check **LR End**
- check **LR Warmup Start**
- check the corresponding factor fields

Make sure numeric fields are valid numbers and required factor fields are not blank.

---

### LR preview unavailable
Possible causes:
- `matplotlib` is not installed
- one or more LR fields contain invalid values
- base learning rate is less than or equal to zero

Try:
- installing `matplotlib`
- fixing invalid numeric entries
- using the default LR scheduler values as a baseline

---

### Out of memory errors
Try one or more of the following:
- reduce **Train Batch Size**
- reduce **Resolution**
- use `fp16` mixed precision if supported
- increase **Grad Accumulation** instead of increasing batch size
- enable memory-saving options like **Attention Slicing**
- try **VAE Slicing** or **VAE Tiling** if preview generation is part of the memory pressure
- close other GPU-heavy applications

---

### Training is too slow
Possible fixes:
- lower **Resolution**
- lower **Validation Samples**
- increase **Preview Steps** so previews happen less often
- reduce **Preview Inference Steps**
- tune **Num Workers**
- use mixed precision if supported
- disable optional features that may slow your environment if memory allows

---

### The concept is not learning well
Try:
- better dataset quality
- better captions
- a more appropriate **Initializer Token**
- more **Max Train Steps**
- using **Num Train Epochs** plus sensible repeats for very small datasets
- slight learning rate adjustment
- checking preview prompts to ensure the token is being tested properly
- reviewing the projected LR preview to make sure the schedule is not too weak or too aggressive

---

### The concept overfits or becomes too rigid
Try:
- fewer **Max Train Steps**
- lower **Learning Rate**
- reducing LR end/start if your schedule is too aggressive
- more varied training images
- reviewing earlier saved checkpoints instead of only the final one

---

### Training stops earlier than expected
Possible causes:
- **Early Stop Patience** is set too low
- **Early Stop Min Delta** is set too high
- loss is noisy and not improving consistently enough

Try:
- increase **Early Stop Patience**
- lower **Early Stop Min Delta**
- disable early stopping by setting **Early Stop Patience** to `0`
- use preview images and saved checkpoints to confirm whether stopping early was actually a problem

---

### Dataloader or worker issues
If you see freezes, crashes, or strange loading behavior:
- lower **Num Workers**
- avoid setting workers too high on unstable systems
- try `0`, `1`, `2`, or `4` and compare stability

---

### xFormers issues
If enabling xFormers causes crashes or unexpected behavior:
- disable **Enable xFormers**
- verify your xFormers installation
- confirm compatibility with your PyTorch/CUDA environment

---

## How to Choose Parameters Quickly

- **Dataset Folder:** clean, representative image set
- **Output Dir:** writable folder with enough disk space
- **Pretrained Model:** SD 1.5 model ID or valid local path
- **Placeholder Token:** unique custom token like `<my_pet>`
- **Initializer Token:** closest existing word to your concept
- **Learning Rate:** start at `5e-4`
- **Train Batch Size:** highest your GPU supports
- **Max Train Steps:** start around `1000`
- **Num Train Epochs:** use only if you want epoch-based duration
- **Repeats:** leave near default unless you know why to change it
- **Early Stop Patience:** `0` to disable, or a moderate value like `20` to `100`
- **Early Stop Min Delta:** `0.0` or a very small value if you want stricter plateau detection
- **Seed:** fixed number for repeatability
- **Num Workers:** moderate value or use CPU core shortcut
- **Weight Decay / Adam settings / Max Grad Norm:** usually leave at defaults
- **Resolution:** `512` for most SD 1.5 use cases
- **Center Crop:** on if your subject is centered
- **Caption Prefix:** `a photo of` for most object/subject concepts
- **Mixed Precision:** `fp16` if supported
- **LR Scheduler:** `constant_with_warmup` is a safe baseline
- **LR Start / End / Warmup Start Factors:** leave at defaults unless you intentionally want a custom schedule
- **Save / Preview / Logging Steps:** use defaults unless you need more or less frequent updates

---

For advanced workflows, compare results across multiple runs and keep notes on the exact settings used for each experiment.
