# Textual Inversion Data Preparation - Help / FAQ

## Step 1: Setup
- **Dataset Folder**: The directory containing your source images for training.
- **Output Folder**: Where the processed dataset will be saved.
  - If left empty, the app will automatically create a folder named `<dataset>_processed`.
  - If **Face and Body Identification** is enabled with **Detection Target = `face_only`**, the default output name will include `_face`.

## Step 2: Square Padding
- **Enable Square Padding**: Pads rectangular images to a square shape by adding borders as needed without stretching or distorting aspect ratios.
- **Padding Background**:
  - Transparent `(0, 0, 0, 0)` for images with an alpha channel (`RGBA`, `LA`).
  - Solid white `(255, 255, 255)` for standard RGB images, matching the normalization step.
- This is especially helpful before face/body detection when input images have diverse orientations (portrait, landscape).

## Step 3: Face and Body Identification
- **Enable Face and Body Identification**: Detects and crops faces and/or bodies in images.

### Crop Type
- **`square`**  
  Creates a tight square crop centered on the detected face or body. If the subject is near an image edge, the crop window automatically shifts inward to guarantee a strictly square 1:1 aspect ratio.
- **`square_expand`**  
  Creates a square crop centered on the detection with additional surrounding space controlled by the **Expand Ratio**. Shifts within image bounds to guarantee a square crop.
- **`maxspace`**  
  Creates the largest possible centered square that fits inside the image while keeping the detected subject centered. Preserves maximum background context.

### Expand Ratio
- Visible when **Crop Type = `square_expand`**.
- Multiplier applied to the bounding box dimension:
  - **`1.0`** = tight crop
  - **`1.2 - 1.4`** = balanced subject and context (recommended default: `1.4`)
  - **`1.5 - 2.0`** = wide framing with substantial context

### Detection Target
- **`body_or_face`**: Attempts to detect full/torso body first; falls back to face detection if no body is found.
- **`face_only`**: Skips body detection and crops specifically around detected faces.

### Method
- **`simple`**: Fast OpenCV Haar cascades / landmark methods. Lightweight and fast on CPU.
- **`yolo`**: Deep learning YOLOv8 detection models. Significantly higher accuracy for difficult angles, clothing, and varied poses.

### YOLO Body Model
- Selects the YOLOv8 variant for body detection (`yolov8n` nano to `yolov8x` xlarge). Larger models are more accurate but require more compute.

### YOLO Face Model
- Selects the YOLOv8 face model variant (`yolov8n-face-lindevs` to `yolov8x-face-lindevs`).

## Step 4: Normalization
- **Enable Normalization**: Standardizes all images to fixed square dimensions with Lanczos resampling.
- **Size**: Target resolution in pixels:
  - **`512`**: Standard native resolution for Stable Diffusion 1.5.
  - **`768`**: Recommended for SD 2.1 768px models or fine-detailed SD 1.5 training.
  - **`1024`**: Standard native resolution for Stable Diffusion XL (SDXL 1.0).
- If images are not yet square, they are centered and padded with matching white/transparent borders before resizing.

## Step 5: Caption Generation
- **Enable Caption Generation**: Uses AI vision-language models to generate natural language text captions (`.txt` files) alongside each image.

### Mode
- **`concise`**: Short, punchy captions (e.g. *"a photo of a person wearing a jacket"*).
- **`descriptive`**: Extended, detailed descriptions including background, lighting, and textures.

### Model
- **`blip-base`**: Fast, lightweight BLIP model suitable for lower VRAM systems.
- **`blip-large`**: High-accuracy BLIP captioning model.
- **`blip2-flan-t5-xl` / `blip2-opt-*`**: Next-generation BLIP-2 models for complex scenes (requires substantial GPU VRAM).

### Max Image Size
- Downscales large input images prior to feeding them into the captioning model (options: `512` to `2048`). Lower values (e.g. `1024`) avoid GPU Out-Of-Memory (OOM) errors during captioning.

### Skip Existing Caption `.txt` Files
- When enabled, images that already have a `.txt` file in the folder will not be re-captioned.

### Replace a Word in Generated Captions with a Custom Token
- Automatically substitutes a target generic word with your learned placeholder token across all generated caption text files.
- **Word to Replace**: The common subject word (e.g. `"woman"`, `"man"`, or `"dog"`).
- **Custom Token**: Your unique placeholder token (e.g. `"<my_token>"`).
- **Case Sensitive Replacement**: When enabled, replacement only occurs if the casing matches exactly.

## Bottom Controls & Execution

- **Generate Training Set**: Validates configuration and launches data preparation on a background daemon worker thread. The UI remains fully responsive throughout execution.
- **Live Progress & Indicators**:
  - The progress bar reflects overall pipeline progress and per-image captioning subprogress.
  - Each step frame displays real-time status: `⏸ Queued`, `⚙ Running...`, and `✓ Completed`.
- **Stop**: Gracefully requests cancellation. The pipeline stops after completing the currently processing image or step without corrupting data.
- **Reset**: Restores all fields and step options to default values.
- **Help / FAQ**: Displays this documentation.
- **Exit**: Closes the application. If processing is active, asks for confirmation before cancelling safely.

## General Tips
- You can enable or disable each processing step independently.
- If only **Step 5: Caption Generation** is enabled, the pipeline captions directly in the selected input directory without re-cropping or moving images.
- If a subject detection fails on a specific image, that image is safely skipped to avoid bad crops.
