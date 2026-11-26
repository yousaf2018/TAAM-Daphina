# TAAM Installation Guide

**TAAM: Track Any Aquatic Model** - Automated tracking & behavioral analysis of aquatic animals

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyPI](https://img.shields.io/pypi/v/taam-tracker.svg)](https://pypi.org/project/taam-tracker/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🚀 Quick Start (Recommended)

```bash
# 1. Create virtual environment
python -m venv taam_env
source taam_env/bin/activate  # Linux/macOS
taam_env\Scripts\activate     # Windows

# 2. Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install TAAM
pip install taam-tracker

# 4. Run
taam
```

**First launch:** Prompts for Hugging Face token (press Enter to skip SAM3). Token is cached at `~/.taam/config.json` for subsequent runs.

---

## 📦 Installation Options

| Method | Best For | Clone Required |
|--------|----------|----------------|
| **PyPI Package** (`pip install taam-tracker`) | Most users, zero-config | ❌ No |
| **Automated Scripts** (`INSTALLER.bat`/`RUNNER.bat`) | Windows local development | ✅ Yes |
| **Manual Source** | Developers, customization | ✅ Yes |

---

## 🖥️ Platform-Specific Instructions

### Windows (PyPI Package)
```cmd
# Prerequisites: Python 3.9+, NVIDIA Driver 535+
python -m venv taam_env
taam_env\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install taam-tracker
taam
```

### Windows (Automated Batch Scripts)
```cmd
git clone https://github.com/yousaf2018/TAAM.git
cd TAAM
INSTALLER.bat    # Installs everything, configures HF token
RUNNER.bat       # Launches app with PATH cleanup
```

### Windows (Manual Source)
```cmd
git clone https://github.com/yousaf2018/TAAM.git
cd TAAM\source_code
python -m venv taam_env
taam_env\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-win.txt
huggingface-cli login
pip install -e ..\sam3
python main.py
```

### Linux / macOS
```bash
git clone https://github.com/yousaf2018/TAAM.git
cd TAAM/source_code
python3 -m venv taam_env
source taam_env/bin/activate
pip install torch torchvision
pip install -r requirements.txt
huggingface-cli login
pip install -e ../sam3
python main.py
```

---

## 🔐 Hugging Face Token Setup

SAM3 (`facebook/sam3`) is a **gated model** requiring authentication.

### Automatic (PyPI Package)
- First `taam` run → prompts for token in terminal
- Saved to `~/.taam/config.json`
- Future runs: auto-login, no prompt

### Manual Methods
```bash
# Interactive
huggingface-cli login

# Non-interactive (CI/CD friendly)
python -c "from huggingface_hub import login; login(token='YOUR_TOKEN')"

# Environment variable
export HF_TOKEN=your_token_here  # Linux/macOS
set HF_TOKEN=your_token_here     # Windows CMD
$env:HF_TOKEN="your_token_here"  # PowerShell
```

### Skip SAM3 (YOLO-Only)
Press `Enter` at token prompt. You retain:
- ✅ YOLO detection/tracking
- ✅ Manual annotation
- ✅ Training pipeline
- ❌ SAM3 automatic tracking

---

## ✅ Verification

```bash
python -c "
import torch, cv2, PyQt6, ultralytics, decord, openpyxl
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('CUDA Available:', torch.cuda.is_available())
print('OpenCV:', cv2.__version__)
print('PyQt6:', PyQt6.__version__)
print('Ultralytics:', ultralytics.__version__)
print('All packages OK ✓')
"
```

---

## 📁 Directory Structure

### PyPI Package (Auto-managed)
```
~/.taam/config.json          # Cached HF token, SAM3 status
~/TAAM/                      # Auto-downloaded on first run
  ├── source_code/main.py
  ├── source_code/gui/
  ├── source_code/backend/
  └── weights/yolo26n.pt
```

### Manual Install
```
TAAM/
├── source_code/             # Main application
│   ├── main.py
│   ├── requirements*.txt
│   ├── gui/, backend/, workers/
├── sam3/                    # Local SAM3 package
├── weights/yolo26n.pt
└── TAAM_Workspace/          # Created on first run
    ├── Experiments/         # Tracking CSVs, videos
    ├── Datasets/            # YOLO train/val/test
    ├── Models/              # Trained .pt weights
    └── Advanced_Results/    # Arena analysis
```

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| **PyQt6 DLL Error** | Run from clean terminal (not Anaconda). App auto-cleans PATH. |
| **CUDA OOM** | Reduce `sam_batch`/`yolo_batch` (default 16), use `imgsz=640` |
| **SAM3 Download Fails** | Verify `huggingface-cli whoami`, check token permissions |
| **Missing `decord`/`openpyxl`** | `pip install decord openpyxl` (included in v3.3.1+) |
| **Triton Install Fails** | Install VS Build Tools 2022 (C++) or `pip install triton-windows` |

---

## 🔄 Updating

```bash
# PyPI Package
pip install --upgrade taam-tracker

# Manual Source
cd TAAM && git pull
pip install -r source_code/requirements-win.txt
pip install -e ../sam3
```

---

## 📋 Requirements

### System
- **OS**: Windows 10/11, Linux, macOS
- **Python**: 3.9+
- **GPU**: NVIDIA (CUDA 11.8/12.1) for acceleration
- **RAM**: 16GB+ system, 8GB+ VRAM

### Python Dependencies (auto-installed)
```
PyQt6, PyQt6-Qt6, PyQt6-sip
ultralytics, pandas, numpy, scipy
opencv-python, einops, pycocotools
decord, openpyxl, huggingface_hub
triton-windows (Windows) / triton (Linux/macOS)
torch, torchvision (matching CUDA)
```

---

## 📖 Usage Overview

1. **Split Videos** (Tab 1) - Chunk large recordings
2. **Annotate** (Tab 2) - Draw boxes on 3-5 frames per class
3. **Train** (Tab 3) - SAM3 → YOLO pipeline (or YOLO-only)
4. **Arena Design** (Tab 4) - Define tank/well boundaries
5. **Analyze** (Sidebar) - Behavioral endpoints from CSVs

---

## 📄 License

MIT License - see [LICENSE](LICENSE)

---

## 👨‍🔬 Author

**Mahmood Yousaf**  
PhD Researcher, Biomedical Engineering  
Chung Yuan Christian University, Taiwan  
GitHub: [@yousaf2018](https://github.com/yousaf2018)

---

## 🔗 Links

- **PyPI**: `pip install taam-tracker`
- **GitHub**: https://github.com/yousaf2018/TAAM
- **Issues**: https://github.com/yousaf2018/TAAM/issues