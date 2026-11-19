#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status

# Usage function
usage() {
    echo "Usage: $0 -f <folder_path> [-s] [-r <requirements_file>] [-e <embedding_name>] [-p <placeholder_token>] [-i <initializer_token>] [-m <model_family>]"
    echo "  -f <folder_path>        : Path to the input dataset folder"
    echo "  -s                      : Skip pip install steps"
    echo "  -r <requirements_file>  : Specify custom requirements file (default: auto-detected, or requirements.txt)"
    echo "  -e <embedding_name>     : Name for the embedding (default: myembedding)"
    echo "  -p <placeholder_token>  : Placeholder token (default: <custom_token>)"
    echo "  -i <initializer_token>  : Initializer token (default: photo)"
    echo "  -m <model_family>       : Model family: sd15 or sdxl (default: sd15)"
    exit 1
}

SKIP_PIP=0
REQ_FILE=""
EMBEDDING_NAME="myembedding"
PLACEHOLDER_TOKEN="<custom_token>"
INITIALIZER_TOKEN="photo"
MODEL_FAMILY="sd15"

# Parse command line arguments
while getopts "hf:sr:e:p:i:m:" opt; do
    case ${opt} in
        h ) usage
            ;;
        f ) FOLDER_PATH="$OPTARG"
            ;;
        s ) SKIP_PIP=1
            ;;
        r ) REQ_FILE="$OPTARG"
            ;;
        e ) EMBEDDING_NAME="$OPTARG"
            ;;
        p ) PLACEHOLDER_TOKEN="$OPTARG"
            ;;
        i ) INITIALIZER_TOKEN="$OPTARG"
            ;;
        m ) MODEL_FAMILY="$OPTARG"
            ;;
        * ) usage
            ;;
    esac
done

# Check for required argument
if [ -z "$FOLDER_PATH" ]; then
    usage
fi

if [ "$MODEL_FAMILY" != "sd15" ] && [ "$MODEL_FAMILY" != "sdxl" ]; then
    echo "Error: -m model_family must be 'sd15' or 'sdxl' (got: $MODEL_FAMILY)"
    exit 1
fi

# Remove trailing slash if present
FOLDER_PATH="${FOLDER_PATH%/}"

if [ ! -d "$FOLDER_PATH" ]; then
    echo "Error: folder '$FOLDER_PATH' does not exist."
    exit 1
fi

# Derive parent folder automatically
PARENT_FOLDER="$(dirname "$FOLDER_PATH")"
FOLDER_BASE="$(basename "$FOLDER_PATH")"

# Load environment variables safely from .env if present
if [ -f .env ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line#"${line%%[![:space:]]*}"}"  # Trim leading whitespace
        line="${line%"${line##*[![:space:]]}"}"  # Trim trailing whitespace
        case "$line" in
            \#*|"") continue ;;  # Skip comments and empty lines
            [A-Za-z_][A-Za-z0-9_]*=*)
                key="${line%%=*}"
                val="${line#*=}"
                # Strip optional enclosing quotes
                val="${val%\"}"
                val="${val#\"}"
                val="${val%\'}"
                val="${val#\'}"
                export "$key=$val"
                ;;
        esac
    done < .env
fi

# Activate virtual environment
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate || { echo "Failed to activate virtual environment (.venv)"; exit 1; }
elif [ -f venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate || { echo "Failed to activate virtual environment (venv)"; exit 1; }
fi

# Detect NVIDIA Pascal architecture (GTX 1080/1070/1060/Titan X Pascal, compute capability 6.x)
detect_pascal_gpu() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local gpu_info
        gpu_info=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null || true)
        if echo "$gpu_info" | grep -Ei "6\.[0-2]|1080|1070|1060|titan x|pascal" >/dev/null 2>&1; then
            return 0
        fi
    fi
    return 1
}

# Resolve requirements file
if [ -n "$REQ_FILE" ]; then
    if [ ! -f "$REQ_FILE" ]; then
        echo "Error: Specified requirements file '$REQ_FILE' does not exist."
        exit 1
    fi
else
    if detect_pascal_gpu && [ -f "requirements-pascal.txt" ]; then
        echo "Detected NVIDIA Pascal GPU architecture (Compute Cap 6.x / GTX 10-series)."
        echo "Auto-selecting requirements-pascal.txt for maximum hardware compatibility."
        REQ_FILE="requirements-pascal.txt"
    elif [ -f "requirements.txt" ]; then
        REQ_FILE="requirements.txt"
    fi
fi

# Update pip and install requirements unless skipped
if [ "$SKIP_PIP" -eq 0 ]; then
    if [ -n "$REQ_FILE" ] && [ -f "$REQ_FILE" ]; then
        echo "Installing requirements from '$REQ_FILE'..."
        pip install --upgrade pip || { echo "Failed to upgrade pip"; exit 1; }
        pip install -r "$REQ_FILE" || { echo "Failed to install requirements"; exit 1; }
    fi
else
    echo "Skipping pip install steps as requested."
fi

# Step 1: Square padding
SQUARED_DIR="${FOLDER_PATH}_squared"
if [ -d "$SQUARED_DIR" ]; then
    echo "Skipping step 1: '$SQUARED_DIR' already exists."
else
    echo "Running step 1: Square padding..."
    python -m src.logic.step1_square_padding "$FOLDER_PATH" || { echo "Error in step1_square_padding"; exit 1; }
fi

# Step 2: Identification (YOLO)
CROPPED_DIR="${FOLDER_PATH}_squared_crop"
if [ -d "$CROPPED_DIR" ]; then
    echo "Skipping step 2: '$CROPPED_DIR' already exists."
else
    echo "Running step 2: YOLO body/face identification and cropping..."
    python -m src.logic.step2_identification_yolo "$SQUARED_DIR" \
        --crop-type square \
        --model-body yolov8m \
        --model-face yolov8m-face-lindevs \
        --output-folder "$CROPPED_DIR" || { echo "Error in step2_identification_yolo"; exit 1; }
fi

# Step 3: Normalize
NORM_SIZE=512
if [ "$MODEL_FAMILY" = "sdxl" ]; then
    NORM_SIZE=1024
fi

NORMALIZED_DIR="${PARENT_FOLDER}/${FOLDER_BASE}_squared_crop_squared_${NORM_SIZE}"
if [ -d "$NORMALIZED_DIR" ]; then
    echo "Skipping step 3: '$NORMALIZED_DIR' already exists."
else
    echo "Running step 3: Normalize to ${NORM_SIZE}x${NORM_SIZE}..."
    python -m src.logic.step3_normalize "$CROPPED_DIR" "$NORM_SIZE" || { echo "Error in step3_normalize"; exit 1; }
fi

# Step 4: Copy to train_set
TRAIN_SET_PATH="$PARENT_FOLDER/train_set_${EMBEDDING_NAME}"
if [ -d "$TRAIN_SET_PATH" ] && [ "$(ls -A "$TRAIN_SET_PATH" 2>/dev/null)" ]; then
    echo "Skipping step 4: '$TRAIN_SET_PATH' already contains files."
else
    echo "Running step 4: Copying processed images to '$TRAIN_SET_PATH'..."
    mkdir -p "$TRAIN_SET_PATH" || { echo "Failed to create train_set directory"; exit 1; }
    cp -r "$NORMALIZED_DIR"/. "$TRAIN_SET_PATH" || { echo "Failed to copy files to train_set"; exit 1; }
fi

# Step 5: Create captions as .txt files
CAPTION_TXT_COUNT=$(find "$TRAIN_SET_PATH" -maxdepth 1 -type f -name "*.txt" | wc -l)
if [ "$CAPTION_TXT_COUNT" -gt 0 ]; then
    echo "Skipping step 5: Found $CAPTION_TXT_COUNT caption .txt files in train_set."
else
    echo "Running step 5: Generating captions..."
    python -m src.logic.step4_create_captions "$TRAIN_SET_PATH" --mode concise --model blip-large || { echo "Error in step4_create_captions"; exit 1; }
fi

# Step 6: Train textual inversion
OUTPUT_DIR="output_${EMBEDDING_NAME}"
if [ -d "$OUTPUT_DIR/embeddings" ] && [ "$(ls -A "$OUTPUT_DIR/embeddings" 2>/dev/null)" ]; then
    echo "Skipping step 6: Learned embedding already exists in $OUTPUT_DIR/embeddings."
else
    echo "Running step 6: Training textual inversion ($MODEL_FAMILY)..."
    if [ "$MODEL_FAMILY" = "sdxl" ]; then
        TRAINER_MODULE="src.logic.textual_inversion.sdxl"
    else
        TRAINER_MODULE="src.logic.textual_inversion.sd15"
    fi

    python -m "$TRAINER_MODULE" \
        --dataset_dir "$TRAIN_SET_PATH" \
        --output_dir "$OUTPUT_DIR" \
        --placeholder_token "$PLACEHOLDER_TOKEN" \
        --initializer_token "$INITIALIZER_TOKEN" \
        --resolution "$NORM_SIZE" || { echo "Error in textual inversion training"; exit 1; }
fi

echo "Pipeline completed successfully! Output saved in: $OUTPUT_DIR"
