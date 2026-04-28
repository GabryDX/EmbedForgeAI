# Textual Inversion Data Preparation - Help / FAQ

## Step 1: Setup
- **Dataset Folder**: The folder containing your images for training.

## Step 2: Square Padding
- **Enable Square Padding**: Pads images to a square shape by adding borders as needed. This is useful for models that require square inputs.

## Step 3: Face and Body Identification
- **Enable Face and Body Identification**: Detects and crops faces and/or bodies in images.
- **Crop Type:**
    - `square`: Crops a square region around the detected object.
    - `maxspace`: Crops the largest possible rectangle containing the object.
    - `both`: Produces both crop types for each detection.
- **Method:**
    - `simple`: Uses basic heuristics for detection (faster, less accurate).
    - `yolo`: Uses YOLO models for more accurate detection (slower, requires model files).
- **YOLO Body Model**: Selects the YOLO model variant for body detection. Larger models are more accurate but slower.
- **YOLO Face Model**: Selects the YOLO model variant for face detection.

## Step 4: Normalization
- **Enable Normalization**: Resizes images to a fixed size for training.
- **Size**: Target size in pixels (e.g., 512 or 768).

## Step 5: Caption Generation
- **Enable Caption Generation**: Generates text captions for each image.
- **Mode:**
    - `concise`: Short, simple captions.
    - `descriptive`: More detailed captions.
- **Model**: The model used for captioning. Larger models are more accurate but require more resources.

## General Notes
- You can enable or disable each step independently.
- The output will be saved in a new folder with `_processed` appended to the original folder name.
- For best results, review each setting based on your dataset and training goals.
