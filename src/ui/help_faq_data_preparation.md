# Textual Inversion Data Preparation - Help / FAQ

## Step 1: Setup
- **Dataset Folder**: The folder containing your images for training.
- **Output Folder**: Where the processed dataset will be saved.
  - If left empty, the app will automatically create a folder named `<dataset>_processed`.
  - If **Face and Body Identification** is enabled with **Detection Target = `face_only`**, the default output name will include `_face`.

## Step 2: Square Padding
- **Enable Square Padding**: Pads images to a square shape by adding borders as needed.
- This is useful before normalization when your source images have inconsistent aspect ratios.

## Step 3: Face and Body Identification
- **Enable Face and Body Identification**: Detects and crops faces and/or bodies in images.

### Crop Type
- **`square`**  
  Creates a tight square crop centered on the detected face or body.

- **`square_expand`**  
  Creates a square crop centered on the detection, but with extra surrounding space.
  This is useful if the tight crop feels too close and you want more context around the subject.

- **`maxspace`**  
  Creates the largest centered square that can fit inside the image while keeping the detection centered.
  This usually keeps the most surrounding area.

### Expand Ratio
- This setting appears when **Crop Type = `square_expand`**.
- It controls how much larger the crop is compared to the detected bounding box.
- Example guidance:
  - **`1.0`** = very tight crop
  - **`1.2 - 1.4`** = moderate expansion
  - **`1.5 - 2.0`** = wider crop with more surrounding area
- If the expanded crop would go outside the image boundaries, it is automatically limited to fit inside the image.

### Detection Target
- **`body_or_face`**  
  Try detecting a body first, then fall back to face detection if no body is found.

- **`face_only`**  
  Skip body detection and only detect faces.

### Method
- **`simple`**  
  Uses OpenCV Haar cascades / basic detection methods.
  - Faster
  - Lighter on resources
  - Usually less accurate

- **`yolo`**  
  Uses YOLO-based detection models.
  - More accurate in many cases
  - Slower
  - Requires model files to be available

### YOLO Body Model
- Selects the YOLO model variant for body detection.
- Larger models are usually more accurate, but slower and more resource-intensive.

### YOLO Face Model
- Selects the YOLO model variant for face detection.
- Larger models are usually more accurate, but slower and more resource-intensive.

## Step 4: Normalization
- **Enable Normalization**: Resizes images to a fixed square size for training.
- **Size**: Target size in pixels, such as `512` or `768`.
- This step helps make the final dataset consistent for model training.

## Step 5: Caption Generation
- **Enable Caption Generation**: Generates text captions for each image.

### Mode
- **`concise`**  
  Short, simple captions.

- **`descriptive`**  
  More detailed captions.

### Model
- The model used for captioning.
- Larger models are often more accurate, but require more VRAM / RAM and may run slower.

### Max Image Size
- Limits the input image size used during caption generation.
- Larger values may preserve more detail, but increase memory usage and processing time.

### Skip Existing Caption `.txt` Files
- If enabled, existing caption files will not be overwritten.

### Replace a Word in Generated Captions with a Custom Token
- Lets you replace a word in generated captions with your training token.
- Useful for preparing captions for textual inversion or related workflows.

#### Word to Replace
- The word that should be searched for in generated captions.

#### Custom Token
- The token that will replace the selected word.

#### Case Sensitive Replacement
- If enabled, replacement only happens when letter casing matches exactly.

## General Notes
- You can enable or disable each processing step independently.
- If only **Caption Generation** is enabled, the app can caption directly from the input folder.
- Processed images are saved to the selected output folder.
- If no output folder is selected, a default folder with `_processed` appended to the dataset name is created.
- For best results:
  - use **`square`** for tight subject framing
  - use **`square_expand`** for a balanced crop with adjustable context
  - use **`maxspace`** when you want to preserve as much surrounding image area as possible
- If detection fails on some images, those images are skipped during the cropping step.
