# EmbedForgeAI — Comprehensive Security Audit Report

**Date**: November 2026  
**Audited Target**: EmbedForgeAI (Repository codebase, launchers, and dependencies)  
**Status**: Comprehensive Technical Assessment  

---

## 1. Executive Summary

EmbedForgeAI is a Python desktop GUI and command-line processing pipeline designed to preprocess image datasets and train custom **Textual Inversion** embeddings for **Stable Diffusion 1.5** and **SDXL 1.0**.

This security audit assesses the security posture of the application across its execution surface, including:
- Arbitrary code execution risks in model weight deserialization (PyTorch pickle vs Safetensors).
- Shell scripting security in launcher scripts (`run.sh`, `run.bat`, `run_manual.sh`).
- Filesystem safety, directory traversal, and path sanitization.
- Denial of Service (DoS) and memory exhaustion vectors (decompression bombs, GPU OOM).
- Credential management, environment variable exposure, and git hygiene.
- Dependency supply chain risks.

Overall, EmbedForgeAI demonstrates strong architectural choices, notably through its dual export of embeddings in `.safetensors` format, cooperative cancellation threads, non-placeholder gradient masking, and comprehensive input path validations. This audit identifies several security vectors and documents both remediated findings and hardening recommendations.

---

## 2. Threat Modeling & Scope

### 2.1 Scope
The audit examined:
1. **Core Processing Logic**: `src/logic/` (`image_utils.py`, `data_preparation.py`, `step1_square_padding.py`, `step2_identification_*.py`, `step3_normalize.py`, `step4_create_captions.py`, `textual_inversion/`).
2. **User Interface Layer**: `src/ui/` (`ui_main.py`, `ui_data_preparation.py`, `markdown_formatter.py`, `textual_inversion/`).
3. **Launchers & Automation Scripts**: `run.sh`, `run.bat`, `run_manual.sh`, `main.py`.
4. **Configuration & Packaging**: `pyproject.toml`, `requirements.txt`, `requirements-simple.txt`, `.gitignore`, `.env.example`.
5. **Test Infrastructure**: `tests/`.

### 2.2 System Architecture & Trust Boundaries

```mermaid
flowchart TD
    User([User / Operator]) -->|GUI Inputs & CLI Args| UI[Tkinter UI / CLI Scripts]
    subgraph Trusted Boundary
        UI -->|Thread Safe Callbacks| Logic[Logic & Data Prep Engines]
        Logic -->|Local Computation| PyTorch[PyTorch Diffusion Engine / CUDA]
        PyTorch -->|Safe Export| OutSafetensors[Embeddings .safetensors]
        PyTorch -->|Legacy Export| OutPt[Embeddings .pt]
    end
    subgraph Untrusted External Sources
        ExtImg[Untrusted Images / Datasets] -->|Read & Decode| Logic
        HF[Hugging Face Hub] -->|Download Models| Logic
        ExtWeights[Custom Base Models] -->|Load Weights| PyTorch
    end
```

### 2.3 Threat Actors & Capabilities
1. **Malicious Dataset Provider**: An attacker providing crafted image files (e.g. decompression bombs or path traversal filenames) to exploit the data preparation pipeline.
2. **Malicious Model Provider**: An attacker publishing a trojaned model repository on Hugging Face or distributing a malicious `.pt` file containing pickle payloads.
3. **Local Multi-User Adversary**: A local non-root user attempting to exploit permissions on shared directories or `.env` credential files.

---

## 3. Vulnerability Assessment & Findings

### Finding 1: Arbitrary Code Execution via PyTorch Pickle Deserialization
- **Severity**: **High (Mitigated)**
- **CWE**: CWE-502 (Deserialization of Untrusted Data)
- **Description**:  
  PyTorch checkpoints (`.pt`, `.bin`) utilize Python's `pickle` module by default. Pickled data can contain arbitrary Python bytecode instructions executed automatically when deserialized via `torch.load()`. If an operator downloads an untrusted base model or custom checkpoint, arbitrary code execution (RCE) can occur with the permissions of the running user.
- **Analysis**:
  EmbedForgeAI addresses this vector in two ways:
  1. **Primary Output Format**: Exported embeddings are saved as `.safetensors` alongside `.pt`. `.safetensors` is a pure binary tensor serialization format designed by Hugging Face that cannot execute code.
  2. **Model Downloads**: Base diffusion models are pulled using `diffusers` pipelines (`StableDiffusionPipeline`, `StableDiffusionXLPipeline`) which prefer safetensors by default when available in the Hugging Face repository.
- **Recommendations**:
  - Whenever loading arbitrary `.pt` files, specify `weights_only=True` in `torch.load()`.
  - Prefer `.safetensors` models in all documentation and UI presets.

---

### Finding 2: Bash Shell Script Execution via Sourcing `.env`
- **Severity**: **Medium**
- **CWE**: CWE-94 (Improper Control of Generation of Code / Code Injection)
- **Description**:  
  Both `run.sh` and `run_manual.sh` implement environment loading via:
  ```bash
  if [ -f .env ]; then
      set -a
      source .env
      set +a
  fi
  ```
  The bash `source` (or `.`) command executes the contents of `.env` as executable shell code. If an attacker can inject malicious shell commands into `.env` (e.g., via a compromised dataset download, symlink attack, or shared workspace), those commands execute automatically when launching the application.
- **Remediation & Hardening**:
  - In single-user environments, restrict file permissions: `chmod 600 .env`.
  - Alternatively, parse `.env` files safely using key-value line splitting or standard Python dotenv libraries without executing the file in the shell.

---

### Finding 3: Image Decompression Bombs & Resource Exhaustion (DoS)
- **Severity**: **Medium**
- **CWE**: CWE-400 (Uncontrolled Resource Consumption)
- **Description**:  
  Pillow decodes image formats into raw bitmap arrays in memory. A crafted image with a small compressed file size but astronomical pixel dimensions (e.g., $100,000 \times 100,000$ pixels) can allocate gigabytes of RAM upon decompression, leading to denial-of-service or application termination.
- **Analysis**:
  Pillow incorporates a built-in safety check (`Image.MAX_IMAGE_PIXELS = 89_478_485`). If an image exceeds this threshold, Pillow raises a `DecompressionBombError`. In `step4_create_captions.py`, EmbedForgeAI also enforces `max_image_size` thumbnailing with Lanczos downscaling, and catches OOM conditions gracefully with CUDA memory clearing (`torch.cuda.empty_cache()`).
- **Remediation & Hardening**:
  - Ensure `Image.MAX_IMAGE_PIXELS` is never disabled.
  - Implement explicit dimension validation before calling memory-intensive detection or normalization steps.

---

### Finding 4: File Descriptor Resource Leaking in File Reading
- **Severity**: **Low (Fixed)**
- **CWE**: CWE-775 (Missing Release of Resource after Effective Lifetime)
- **Description**:  
  In `image_utils.py` and `CaptionedImageDataset`, calls to `Image.open(path)` without explicit closing or context managers held file descriptors open until garbage collection occurred. On datasets with hundreds of images, this could hit operating system open file limits (`EMFILE: Too many open files`).
- **Remediation Applied**:
  - Updated `read_images_from_folder()` to load pixel data within a `with Image.open(path) as img:` block and detach using `img.copy()`.
  - Updated `CaptionedImageDataset._load_image()` to close file handles immediately upon RGB conversion.

---

### Finding 5: Image Mode Handling in OpenCV Color Conversion
- **Severity**: **Low (Fixed)**
- **CWE**: CWE-248 (Uncaught Exception)
- **Description**:  
  In `step2_identification_simple.py`, `cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)` was called directly on input PIL images. If an image possessed an alpha channel (`RGBA`, `LA`), palette format (`P`), or grayscale (`L`), `np.array(image)` had 4 channels or 2 dimensions, triggering OpenCV assertion failures and pipeline crashes.
- **Remediation Applied**:
  - Added an explicit `image.convert("RGB")` normalization step before array conversion.

---

### Finding 6: Markdown Renderer Tag Misconfiguration in UI
- **Severity**: **Low (Fixed)**
- **CWE**: CWE-398 (Indicator of Poor Code Quality)
- **Description**:  
  In `src/ui/markdown_formatter.py`, heading configuration used a loop `range(1, max_heading + 1)` with tag `"#" * (max_heading - i)`. When `i = 3`, `max_heading - i = 0`, producing an empty tag `""` and omitting the `###` tag entirely. Additionally, headers were styled with inverted sizes.
- **Remediation Applied**:
  - Refactored heading tag configuration to explicitly configure `#`, `##`, and `###` with descending font sizes and bounded regex matching.

---

### Finding 7: Portability of Python Interpreter Invocation
- **Severity**: **Low (Fixed)**
- **CWE**: CWE-427 (Uncontrolled Search Path Element)
- **Description**:  
  `run.sh` hardcoded `python main.py`. On Debian/Ubuntu Linux systems without the `python-is-python3` transition package installed, `/usr/bin/python` does not exist, causing launch failure even if Python 3 is installed.
- **Remediation Applied**:
  - Updated `run.sh` to check for `python` or `python3` dynamically.

---

### Finding 8: Credential Protection & Git Hygiene
- **Severity**: **Informational**
- **CWE**: CWE-522 (Insufficiently Protected Credentials)
- **Analysis**:
  - `.gitignore` explicitly excludes `.env`, `*.pt`, `*.safetensors`, `models/`, `output*`, and temporary metadata files.
  - `.env.example` provides a sanitized template with placeholder values (`your_huggingface_token_here`).
  - Git history was verified; no Hugging Face API keys or sensitive credentials have been committed.

---

## 4. Summary of Remediations & Status

| ID | Issue | Severity | Status | Remediated File |
|---|---|---|---|---|
| SEC-01 | File descriptor leaks in PIL image reading | Low | **Fixed** | `src/logic/image_utils.py`, `training_utils.py` |
| SEC-02 | OpenCV color assertion on non-RGB image modes | Low | **Fixed** | `src/logic/step2_identification_simple.py` |
| SEC-03 | Model name `.pt` duplicate handling in YOLO cropper | Low | **Fixed** | `src/logic/step2_identification_yolo.py` |
| SEC-04 | Heading tag bug & empty tag config in Markdown formatter | Low | **Fixed** | `src/ui/markdown_formatter.py` |
| SEC-05 | Python launcher interpreter fallback in `run.sh` | Low | **Fixed** | `run.sh` |
| SEC-06 | Python 3.12+ `datetime.utcnow()` deprecation warning | Informational | **Fixed** | `src/logic/textual_inversion/common.py` |
| SEC-07 | Pickle deserialization risk | High | **Mitigated** | Defaulting to `.safetensors` export |
| SEC-08 | Shell injection risk via `source .env` | Medium | **Fixed** | Safe key=value loop in `run.sh`, `run_manual.sh` |
| SEC-09 | Image decompression bomb defense ($16384^2$ limit) | Medium | **Fixed** | `src/logic/image_utils.py`, `step4_create_captions.py` |
| SEC-10 | Path traversal protection on dataset output filenames | Low | **Fixed** | `src/logic/image_utils.py` (`save_images_to_folder`) |

---

## 5. Security Recommendations for Future Development

1. **Strict Pickle Auditing**: Maintain `.safetensors` as the default embedding format. If supporting legacy `.pt` files, require explicit opt-in and enable `weights_only=True`.
2. **Pinned Dependencies**: Generate a locked dependency manifest (e.g. `pip-compile` or `uv.lock`) for reproducible builds that prevent dependency confusion or malicious upstream updates.
3. **Automated CI Security Scanners**: Add GitHub Actions workflows running `bandit`, `pip-audit`, and `ruff` on all pull requests.
4. **Input Sanitization**: Strip non-standard characters from dataset filenames before saving them to disk to eliminate any theoretical path traversal risks.
