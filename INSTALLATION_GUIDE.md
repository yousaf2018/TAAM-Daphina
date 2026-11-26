# TAAM (Animal Behavior Quantifier) - Windows Installation Guide

## Overview
TAAM is a PyQt6-based application for automated animal behavior analysis using YOLO and SAM3 (Segment Anything Model 3). This guide covers installation on Windows with GPU support.

**Recommended**: Use the PyPI package (`pip install taam-tracker`) for zero-config setup.

---

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (recommended: RTX 3060 12GB+ or better)
- **RAM**: 16GB+ system RAM, 8GB+ VRAM
- **Storage**: 20GB+ free space (models, datasets, outputs)

### Software Prerequisites
- **Windows 10/11** (64-bit)
- **Python 3.9+** (3.10/3.11 recommended)
- **NVIDIA Driver** 535+ (for CUDA 12.x)

---

## ⚡ Quick Install (Recommended - Zero-Clone)

### Option 1: PyPI Package (Easiest)
```cmd
# 1. Create virtual environment
python -m venv taam_env
taam_env\Scripts\activate

# 2. Install PyTorch with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install TAAM package
pip install taam-tracker

# 4. Run (first launch prompts for HF token, then caches it)
taam
```

**What happens on first run:**
1. Downloads TAAM source from GitHub automatically
2. Prompts for Hugging Face token (press Enter to skip SAM3)
3. Installs local SAM3 module if token provided
4. Caches token at `~/.taam/config.json` for future runs
5. Launches GUI

**Subsequent runs:** Just type `taam` - no token prompt, no download.

---

## 🔧 Manual Install from Source (Developers)

### Option 2: Local Source with Batch Scripts
```cmd
# 1. Clone repository
git clone https://github.com/yousaf2018/TAAM.git
cd TAAM

# 2. Run automated installer (checks env, installs deps, configures HF)
INSTALLER.bat

# 3. Launch app
RUNNER.bat
```

### Option 3: Step-by-Step Manual
```cmd
# 1. Clone and enter
git clone https://github.com/yousaf2018/TAAM.git
cd TAAM\source_code

# 2. Create venv
python -m venv taam_env
taam_env\Scripts\activate

# 3. Install PyTorch CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install requirements
pip install -r requirements-win.txt

# 5. Install local SAM3 (requires HF token)
huggingface-cli login
pip install -e ..\sam3

# 6. Run
python main.py
```

---

## SAM3 Model Setup (Hugging Face Token)

SAM3 (`facebook/sam3`) is a **gated model** requiring authentication.

### With PyPI Package (Automatic)
- First `taam` run prompts for token in terminal
- Token cached at `~/.taam/config.json`
- Subsequent runs auto-login, no prompt

### With Manual Install
```cmd
# Option 1: Interactive login
huggingface-cli login

# Option 2: Inline (non-interactive)
python -c "from huggingface_hub import login; login(token='YOUR_TOKEN')"

# Option 3: Environment variable
set HF_TOKEN=your_token_here
```

### Skip SAM3 (YOLO-Only Mode)
Press `Enter` at token prompt. You get:
- ✅ YOLO detection/tracking
- ✅ Manual annotation
- ✅ Training pipeline
- ❌ SAM3 automatic tracking

---

## Verification

```cmd
# Verify core packages
python -c "
import torch, cv2, PyQt6, ultralytics, decord, openpyxl
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('CUDA Available:', torch.cuda.is_available())
print('OpenCV:', cv2.__version__)
print('PyQt6:', PyQt6.__version__)
print('Ultralytics:', ultralytics.__version__)
print('All packages OK')
"
```

---

## Directory Structure

### PyPI Package (First Run)
```
C:\Users\<user>\
├── .taam\config.json          # Cached HF token, SAM3 status
└── TAAM\                      # Auto-downloaded source
    ├── source_code\main.py    # Entry point
    ├── source_code\gui\       # PyQt6 GUI
    ├── source_code\backend\   # SAM3/YOLO engine
    └── weights\yolo26n.pt     # Default weights
```

### Manual Install
```
TAAM/
├── source_code/
│   ├── main.py
│   ├── requirements.txt
│   ├── requirements-win.txt
│   ├── gui/, backend/, workers/, ui/, utils/
├── sam3/                      # Local SAM3 package
├── weights/yolo26n.pt
└── TAAM_Workspace/            # Created on first run
    ├── Experiments/           # Tracking outputs
    ├── Datasets/              # YOLO datasets
    ├── Models/                # Trained models
    └── Advanced_Results/      # Arena analysis
```

---

## Troubleshooting

### PyQt6 DLL Errors (Windows)
```cmd
# Run from clean cmd (not Anaconda prompt)
# The app auto-cleans PATH - if issues persist:
set PATH=C:\Windows\system32;C:\Windows;%VENV%\Scripts
taam
```

### CUDA Out of Memory
- Reduce `sam_batch` / `yolo_batch` in Train tab (default: 16)
- Use `imgsz=640` or lower

### SAM3 Download Fails
```cmd
# Check HF token
huggingface-cli whoami

# Test manual download
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/sam3', 'sam3.pt')"
```

### Triton Windows Install Fails
```cmd
# Install Visual Studio Build Tools 2022 (C++ workload)
# Or use pre-built wheel:
pip install triton-windows --index-url https://download.pytorch.org/whl/cu121
```

### Missing `decord` / `openpyxl` Errors
```cmd
# Included in taam-tracker 3.3.1+
pip install decord openpyxl
```

---

## Updating

### PyPI Package
```cmd
pip install --upgrade taam-tracker
taam
```

### Manual Source
```cmd
cd TAAM
git pull
taam_env\Scripts\activate
pip install -r source_code\requirements-win.txt
pip install -e ..\sam3
```

---

## Quick Reference

| Setting | Location | Default |
|---------|----------|---------|
| Workspace | GUI Sidebar | `./TAAM_Workspace` |
| YOLO Weights | Train Tab | `yolo26n.pt` |
| SAM3 Batch | Train Tab | 16 |
| Chunk Duration | Train Tab | 5 sec |
| Max Frames | Train Tab | 500 |
| Device | Auto | CUDA if available |
| Config File | `~/.taam/config.json` | Auto-created |

---

*TAAM v3.3.1+ - Animal Behavior Quantifier*
*PyPI: `pip install taam-tracker`*
*GitHub: https://github.com/yousaf2018/TAAM*