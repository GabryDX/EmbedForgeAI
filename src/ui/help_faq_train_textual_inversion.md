# Textual Inversion Training - Help / FAQ

## Step 1: Setup

This section explains every field and button in the training setup panel in detail, including what it does, how to choose a value, and common recommendations.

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

---

### Output Dir
**What it is:**
The folder where training outputs will be saved.

**What gets saved there:**
Depending on the training script, this may include:
- Learned embedding files
- Checkpoints
- Preview/sample images
- Logs
- Intermediate saves

**Best practices:**
- Choose a writable location
- Make sure there is enough free disk space
- Use a separate folder for each training run if you want to keep experiments organized

**Recommendations:**
A dated or named run folder is helpful, for example:
- `outputs/my_token_run_01`
- `outputs/dog_style_test`

**Button:**
**Browse** opens a folder picker for the output directory.

---

### Pretrained Model
**What it is:**
The base Stable Diffusion model used as the starting point for textual inversion training.

**Accepted values:**
- A Hugging Face model ID, such as:
  - `runwayml/stable-diffusion-v1-5`
- A local model folder path

**How it affects training:**
The learned embedding is tied to the tokenizer/text encoder setup of the base model. In practice, embeddings usually work best with the same or a closely related model family they were trained on.

**Recommendations:**
- Use a Stable Diffusion 1.5-compatible model unless you specifically need another one
- If you plan to use the embedding with SD 1.5 workflows, train on an SD 1.5 model
- Make sure the local model folder is complete and valid if not using a Hugging Face ID

**Common choice:**
`runwayml/stable-diffusion-v1-5`

**Related button:**
**Select Local Model Folder** lets you choose a local pretrained model directory instead of typing it manually.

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

---

### Learning Rate
**What it is:**
The optimizer learning rate.

**Default:**
`5e-4`

**How it affects training:**
This controls how quickly the embedding updates during training.

**General behavior:**
- Higher learning rate:
  - Learns faster
  - Can become unstable
  - May overshoot or produce inconsistent results
- Lower learning rate:
  - More stable
  - Slower to learn
  - May need more steps

**Recommendations:**
- Start with `5e-4`
- Lower it if training appears unstable or outputs fluctuate wildly
- Raise it slightly only if learning seems too slow and results remain weak after many steps

**Common signs to adjust it:**
- If samples become noisy, inconsistent, or degrade quickly: lower it
- If the token barely changes after many steps: consider slightly increasing it or increasing total training steps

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
  - Uses more GPU memory
  - Can produce smoother updates
  - Often improves throughput
- Smaller batch size:
  - Uses less memory
  - May be slower or noisier in optimization
  - Useful on lower-VRAM systems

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
  - The concept may not be learned well
  - Prompt results may look generic or weak
- Too many steps:
  - The concept may overfit
  - Results may become too rigid, distorted, or tied too tightly to the training images

**Recommendations:**
- Start around `1000`
- Increase for:
  - Larger datasets
  - More complex concepts
  - Cases where the concept is underlearned
- Decrease if:
  - The concept appears overfit
  - Sample previews look best earlier than the final checkpoint

**Best practice:**
Use preview images and saved checkpoints to identify the best stage rather than assuming the final step is always best.

---

### Early Stop Patience
**What it is:**
The number of consecutive optimizer update steps allowed without meaningful loss improvement before training stops early.

**Default:**
`0`

**How it works:**
If this is set to `0`, early stopping is disabled.
If this is set to a positive number, training monitors the loss after each optimizer step. If the loss does not improve enough for the specified number of steps in a row, training ends automatically before reaching **Max Train Steps**.

**Why it matters:**
This helps prevent wasting time when training has plateaued and is no longer improving in a useful way.

**General behavior:**
- Higher patience:
  - Lets training continue longer
  - Reduces the chance of stopping too early
- Lower patience:
  - Stops training sooner
  - Can save time if the run has clearly plateaued
  - May stop too early if loss is noisy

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
  - More sensitive to small improvements
  - Less likely to stop early
- Higher min delta:
  - Requires clearer improvement
  - More likely to stop early if progress becomes very small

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
  - Can improve throughput
  - Use more CPU and RAM
- Lower values:
  - More stable on some systems
  - May reduce data loading speed

**Recommendations:**
- Start low if you are unsure
- Increase if your GPU is waiting on data
- Reduce if you see dataloader crashes, freezes, or system instability

**Related button:**
**Set Workers to CPU Cores** automatically sets this value based on available CPU cores.

---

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
Effective batch behavior is roughly similar to batch size `8` for optimization updates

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

### Resolution
**What it is:**
The resolution used for training images.

**Available values:**
`256, 384, 512, 640, 768, 1024`

**Default guidance:**
`512` is the standard default for many SD 1.5 workflows.

**How it affects training:**
- Higher resolution:
  - More detail potential
  - More VRAM usage
  - Slower training
- Lower resolution:
  - Faster and lighter on memory
  - May lose fine details

**Recommendations:**
- Use `512` unless you have a reason to change it
- Increase only if your hardware supports it and your concept benefits from more detail
- Lower it if you are constrained by memory

**Important note:**
Your dataset does not necessarily need to already be at this exact resolution, but training will typically resize/crop images to match.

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

### Mixed Precision
**What it is:**
The numerical precision mode used during training.

**Available values:**
- `no`
- `fp16`
- `bf16`

**What the options mean:**
- `no`:
  - Full precision
  - Most conservative
  - Highest memory usage
- `fp16`:
  - Lower memory usage
  - Often faster on supported GPUs
  - Common choice on many NVIDIA cards
- `bf16`:
  - Also lower memory usage
  - Can be more numerically stable than fp16 on supported hardware
  - Requires appropriate hardware support

**Recommendations:**
- Use `fp16` if your hardware supports it and you want lower VRAM usage
- Use `bf16` if supported and validated in your environment
- Use `no` if you encounter precision-related issues

---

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
Loss values shown in the real-time graph are updated during training steps, so you can monitor progress visually in addition to reading the log text.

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
  - Better checkpoint coverage
  - More disk usage
- Less frequent saving:
  - Fewer files
  - Higher risk of missing the best training point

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
  - Faster previews
  - Lower image quality or consistency
- Higher values:
  - Slower previews
  - Often cleaner or more refined images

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
  - More freedom/variety
  - Less prompt adherence
- Higher values:
  - Stronger prompt following
  - Can become harsher or less natural if too high

**Recommendations:**
`7.5` is a standard starting value for SD 1.5 preview generation.

---

### Validation Samples
**What it is:**
The number of preview/validation samples to check.

**Default:**
`32`

**Why it matters:**
More samples can give a better picture of how well the concept generalizes, but they also take more time to generate.

**Recommendations:**
- Keep the default if validation speed is acceptable
- Lower it if preview generation is too slow
- Increase it only if you specifically want a broader quality check

---

## Buttons

### Browse
Appears next to:
- Dataset Folder
- Output Dir

**Purpose:**
Opens a folder selection dialog so you can choose the directory without typing it manually.

---

### Select Local Model Folder
**Purpose:**
Lets you choose a local pretrained model directory for the **Pretrained Model** field.

**When to use it:**
- If you already downloaded a Stable Diffusion model locally
- If you do not want to use a Hugging Face model ID
- If your workflow is offline or uses custom local models

---

### Set Workers to CPU Cores
**Purpose:**
Automatically sets **Num Workers** to match the number of CPU cores detected on your machine.

**When to use it:**
- As a quick starting point for dataloader performance tuning

**Caution:**
The maximum core count is not always the most stable setting on every system. If you encounter loading issues, reduce the value manually.

---

## Training

- Click **Start Training** to begin the run.
- Training progress and logs are shown in the log/output area or training window.
- Preview images may be generated periodically according to **Preview Steps**.
- A real-time loss graph is shown in the training window during training.
- If **Early Stop Patience** is greater than `0`, training can stop automatically when loss stops improving enough according to **Early Stop Min Delta**.
- Use **Clear Log** if available to reset the visible log output.
- Use **Reset** if available to restore default settings.

---

## Practical Starting Preset

If you are unsure where to begin, this is a safe baseline:

- **Pretrained Model:** `runwayml/stable-diffusion-v1-5`
- **Placeholder Token:** `<my_token>`
- **Initializer Token:** a relevant word like `dog`, `person`, or `toy`
- **Learning Rate:** `5e-4`
- **Train Batch Size:** `4`
- **Max Train Steps:** `1000`
- **Early Stop Patience:** `0` unless you want automatic stopping
- **Early Stop Min Delta:** `0.0`
- **Seed:** `42`
- **Num Workers:** start low or use CPU core button
- **Weight Decay:** `1e-2`
- **Grad Accumulation:** `1`
- **Max Grad Norm:** `1.0`
- **Resolution:** `512`
- **Caption Prefix:** `a photo of`
- **Mixed Precision:** `fp16` if supported, otherwise `no`
- **Logging Steps:** `10`
- **Save Steps:** `200`
- **Preview Steps:** `100`
- **Preview Inference Steps:** `20`
- **Preview Guidance Scale:** `7.5`
- **Validation Samples:** `32`

---

## Tips

- Use a unique placeholder token.
- Choose a sensible initializer token related to your concept.
- Prefer a clean, high-quality dataset over a large noisy one.
- Monitor preview images during training instead of relying only on final output.
- Use the real-time loss graph to spot plateaus, instability, or noisy training behavior.
- If you enable early stopping, remember that the lowest loss does not always guarantee the visually best embedding.
- Save outputs to separate experiment folders for easier comparison.
- If VRAM is limited, reduce batch size or resolution and consider using gradient accumulation.
- If training is unstable, lower the learning rate before making large changes elsewhere.

---

## Troubleshooting

### Missing required inputs
If training refuses to start, check that essential fields are filled in, especially:
- Dataset Folder
- Output Dir
- Pretrained Model
- Placeholder Token
- Initializer Token
depending on your script’s validation requirements

---

### Out of memory errors
Try one or more of the following:
- Reduce **Train Batch Size**
- Reduce **Resolution**
- Use **fp16** mixed precision if supported
- Increase **Grad Accumulation** instead of increasing batch size
- Close other GPU-heavy applications

---

### Training is too slow
Possible fixes:
- Lower **Resolution**
- Lower **Validation Samples**
- Increase **Preview Steps** so previews happen less often
- Reduce **Preview Inference Steps**
- Tune **Num Workers**
- Use mixed precision if supported

---

### The concept is not learning well
Try:
- Better dataset quality
- Better captions
- A more appropriate **Initializer Token**
- More **Max Train Steps**
- Slight learning rate adjustment
- Checking preview prompts to ensure the token is being tested properly

---

### The concept overfits or becomes too rigid
Try:
- Fewer **Max Train Steps**
- Lower **Learning Rate**
- More varied training images
- Reviewing earlier saved checkpoints instead of only the final one

---

### Training stops earlier than expected
Possible causes:
- **Early Stop Patience** is set too low
- **Early Stop Min Delta** is set too high
- Loss is noisy and not improving consistently enough

Try:
- Increase **Early Stop Patience**
- Lower **Early Stop Min Delta**
- Disable early stopping by setting **Early Stop Patience** to `0`
- Use preview images and saved checkpoints to confirm whether stopping early was actually a problem

---

### Dataloader or worker issues
If you see freezes, crashes, or strange loading behavior:
- Lower **Num Workers**
- Avoid setting workers too high on unstable systems
- Try `0`, `1`, `2`, or `4` and compare stability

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
- **Early Stop Patience:** `0` to disable, or a moderate value like `20` to `100`
- **Early Stop Min Delta:** `0.0` or a very small value if you want stricter plateau detection
- **Seed:** fixed number for repeatability
- **Num Workers:** moderate value or use CPU core shortcut
- **Weight Decay / Max Grad Norm:** usually leave at defaults
- **Resolution:** `512` for most SD 1.5 use cases
- **Caption Prefix:** `a photo of` for most object/subject concepts
- **Mixed Precision:** `fp16` if supported
- **Save / Preview / Logging Steps:** use defaults unless you need more or less frequent updates

---

For advanced workflows, compare results across multiple runs and keep notes on the exact settings used for each experiment.
