# Security Policy

EmbedForgeAI takes security seriously. This document outlines our security policies, supported versions, how to report vulnerabilities, and security guidelines for users running local AI training pipelines.

---

## Supported Versions

We provide security updates and patches for the following versions:

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1.0 | :x:                |

---

## Reporting a Vulnerability

If you discover a security vulnerability in EmbedForgeAI, please report it responsibly. **Do NOT open a public issue on GitHub.**

### Disclosure Process

1. **Email Us**: Send an email to the project maintainers with the subject line `[SECURITY] Vulnerability Report: EmbedForgeAI`.
2. **Provide Details**:
   - A description of the vulnerability.
   - Step-by-step instructions or a minimal Proof of Concept (PoC) to reproduce the issue.
   - The potential impact (e.g. arbitrary code execution, denial of service, privilege escalation).
   - Your operating system, Python version, and dependency versions.
3. **Response Timeline**:
   - **Initial Response**: Within 48 hours acknowledging receipt of your report.
   - **Assessment & Fix**: We will assess the vulnerability and prepare a patch within 14 days.
   - **Public Disclosure**: Coordinated public release after the patch is published.

---

## Security Guidelines for Users & Deployments

### 1. Untrusted Model Checkpoints & Safe Formats
- **Risk**: Standard PyTorch `.pt` and `.bin` checkpoint files use Python's `pickle` serialization, which can execute arbitrary Python bytecode upon deserialization.
- **Guideline**:
  - Prefer using **`.safetensors`** format whenever possible. EmbedForgeAI exports all trained embeddings as `.safetensors` by default.
  - Never download and load `.pt` files from untrusted or anonymous sources.
  - When loading PyTorch checkpoints from external sources, always use `torch.load(..., weights_only=True)` where supported.

### 2. Environment Variables & Hugging Face Tokens
- **Risk**: Storing Hugging Face access tokens (`HF_TOKEN`) in plain text or committing them to git repositories can expose your Hugging Face account and private models.
- **Guideline**:
  - Store tokens in `.env` (which is included in `.gitignore` by default).
  - Never commit `.env` or sensitive credentials to version control.
  - Use read-only tokens when downloading public or gated models.

### 3. Image Input Sanitization & Decompression Bombs
- **Risk**: Maliciously crafted image files (e.g., zip bombs or decompression bombs with massive pixel dimensions) can cause Out-Of-Memory (OOM) denial-of-service conditions.
- **Guideline**:
  - EmbedForgeAI uses Pillow's default decompression bomb protection (`Image.MAX_IMAGE_PIXELS`).
  - Pre-filter datasets to ensure images originate from trusted sources.

### 4. Running Launch Scripts
- **Risk**: Sourcing `.env` files in bash scripts executes them with shell privileges.
- **Guideline**:
  - Ensure that your local `.env` file is only writable by your user account (`chmod 600 .env`).
  - Do not place arbitrary executable shell code in `.env`.

---

## Security Audit Documentation

For a detailed technical evaluation of EmbedForgeAI's security posture, architecture risks, and audit findings, refer to [SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md).
