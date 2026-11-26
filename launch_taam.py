#!/usr/bin/env python3
"""
TAAM Windows Launcher - Python version (replaces batch file)
Handles venv, dependencies, PyQt6 DLL conflicts, SAM3 install
"""
import os
import sys
import subprocess
import shutil
import venv
from pathlib import Path

# Config
REPO_DIR = Path(__file__).parent.resolve()
SOURCE_DIR = REPO_DIR / "source_code"
VENV_DIR = REPO_DIR / "venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
REQUIREMENTS_FILE = SOURCE_DIR / "requirements-win.txt"
SAM3_PATH = SOURCE_DIR / "sam3"
CUDA_VERSION = "cu121"
TORCH_INDEX = f"https://download.pytorch.org/whl/{CUDA_VERSION}"

# Known Python 3.9+ locations
CANDIDATE_PYTHONS = [
    Path(r"C:\Users\Windows\miniconda3\python.exe"),
    Path(r"C:\Program Files\Python39\python.exe"),
    Path(r"C:\Program Files\Python310\python.exe"),
    Path(r"C:\Program Files\Python311\python.exe"),
    Path(r"C:\Program Files\Python312\python.exe"),
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python39" / "python.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python310" / "python.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python312" / "python.exe",
]

def clean_path():
    """Remove conda/qt/OBS paths that cause PyQt6 DLL conflicts"""
    venv_scripts = str(VENV_DIR / "Scripts")
    system32 = str(Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32")
    windows = os.environ.get("SystemRoot", "C:\\Windows")
    keep = [venv_scripts, system32, windows]
    bad_keywords = ["anaconda", "miniconda", "obs-studio", "qt"]
    for p in os.environ.get("PATH", "").split(";"):
        if p and not any(kw in p.lower() for kw in bad_keywords):
            keep.append(p)
    os.environ["PATH"] = ";".join(keep)

def run_pip(args):
    """Run pip via python -m pip (more reliable)"""
    clean_path()
    e = os.environ.copy()
    cmd = [str(VENV_PYTHON), "-m", "pip"] + args
    print(f"[RUN] {' '.join(str(x) for x in cmd)}")
    return subprocess.run(cmd, env=e).returncode

def run_python(args):
    """Run python with clean PATH"""
    clean_path()
    e = os.environ.copy()
    cmd = [str(VENV_PYTHON)] + args
    print(f"[RUN] {' '.join(str(x) for x in cmd)}")
    return subprocess.run(cmd, env=e).returncode

def find_system_python():
    """Find Python 3.9+ on system"""
    for p in CANDIDATE_PYTHONS:
        if p.exists():
            try:
                result = subprocess.run([str(p), "-c", "import sys; v=sys.version_info; exit(0 if v[:2] >= (3,9) else 1)"], 
                                      capture_output=True, timeout=10)
                if result.returncode == 0:
                    return p
            except:
                pass
    # Fallback to PATH
    try:
        result = subprocess.run(["python", "-c", "import sys; v=sys.version_info; exit(0 if v[:2] >= (3,9) else 1)"], 
                              capture_output=True, timeout=10)
        if result.returncode == 0:
            return Path("python")
    except:
        pass
    return None

def create_venv(python_exe):
    print(f"[INFO] Creating venv at {VENV_DIR}")
    if VENV_DIR.exists():
        shutil.rmtree(VENV_DIR)
    result = subprocess.run([str(python_exe), "-m", "venv", str(VENV_DIR)], capture_output=True)
    if result.returncode != 0:
        print(f"[ERROR] Failed to create venv: {result.stderr.decode()}")
        return False
    return True

def upgrade_pip():
    return run_pip(["install", "--upgrade", "pip", "setuptools", "wheel", "--quiet"]) == 0

def install_torch(has_cuda):
    run_pip(["uninstall", "-y", "torch", "torchvision", "torchaudio"])
    if has_cuda:
        print("[INFO] Installing CUDA PyTorch (cu121)...")
        return run_pip(["install", "torch", "torchvision", "--index-url", TORCH_INDEX]) == 0
    else:
        print("[WARN] Installing CPU-only PyTorch")
        return run_pip(["install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"]) == 0

def install_requirements():
    if not REQUIREMENTS_FILE.exists():
        print(f"[ERROR] Missing {REQUIREMENTS_FILE}")
        return False
    if run_pip(["install", "-r", str(REQUIREMENTS_FILE)]) == 0:
        return True
    print("[WARN] Some failed, trying individually...")
    pkgs = ["numpy", "pandas", "opencv-python", "matplotlib", "PyQt6", "ultralytics", 
            "scikit-learn", "tqdm", "pyyaml", "einops", "decord", "openpyxl", 
            "triton-windows", "pycocotools", "huggingface_hub"]
    for p in pkgs:
        run_pip(["install", p, "--no-cache-dir"])
        run_pip(["install", p, "--no-deps", "--no-cache-dir"])
    return True

def check_hf_token():
    try:
        import huggingface_hub
        return huggingface_hub.get_token() is not None
    except:
        return False

def install_sam3():
    if not SAM3_PATH.exists():
        print(f"[WARN] SAM3 not found at {SAM3_PATH}")
        print("[INFO] Run: git submodule update --init --recursive")
        print("[INFO] Continuing in YOLO-only mode")
        return True
    if not check_hf_token():
        print("[WARN] No HF token - skipping SAM3 (YOLO-only mode)")
        print("[INFO] To enable: run 'huggingface-cli login' then select option 5")
        return True
    print("[INFO] HF token found, installing SAM3...")
    if run_pip(["install", "-e", str(SAM3_PATH)]) == 0:
        return True
    print("[WARN] SAM3 install failed, trying fallback index...")
    return run_pip(["install", "-e", str(SAM3_PATH), "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]) == 0

def verify_app():
    os.chdir(SOURCE_DIR)
    code = """
import sys
sys.path.insert(0, '.')
try:
    from backend.engine import TAAMEngine
    import gui.main_window
    print('All imports OK')
except Exception as e:
    print('Import failed:', e)
    sys.exit(1)
"""
    return run_python(["-c", code]) == 0

def run_app():
    os.chdir(SOURCE_DIR)
    clean_path()
    print("[INFO] Starting TAAM... (close window to exit)")
    return run_python(["main.py"]) == 0

def check_nvidia():
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True)
        if result.returncode == 0:
            print("[SUCCESS] NVIDIA GPU detected")
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
            return True
    except:
        pass
    print("[WARN] No NVIDIA GPU - will use CPU")
    return False

def check_vcredist():
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64") as key:
            winreg.QueryValueEx(key, "Installed")
        print("[SUCCESS] VC++ Redist found")
    except:
        print("[WARN] VC++ Redist may be missing - download: https://aka.ms/vs/17/release/vc_redist.x64.exe")

def full_install():
    print("=" * 60)
    print("  TAAM Full Installation")
    print("=" * 60)
    
    python_exe = find_system_python()
    if not python_exe:
        print("[ERROR] Python 3.9+ not found. Install from python.org")
        return False
    print(f"[SUCCESS] Using Python: {python_exe}")
    
    has_cuda = check_nvidia()
    check_vcredist()
    
    if not create_venv(python_exe):
        return False
    if not upgrade_pip():
        print("[WARN] pip upgrade failed, continuing...")
    if not install_torch(has_cuda):
        return False
    if not install_requirements():
        return False
    install_sam3()  # Non-blocking
    if not verify_app():
        print("[WARN] App verification failed - may need SAM3")
    print("\n[SUCCESS] Installation complete!")
    return True

def quick_launch():
    if not VENV_PYTHON.exists():
        print("[ERROR] Venv not found. Run full install first.")
        return False
    if not verify_app():
        print("[WARN] Verification failed")
    return run_app()

def main():
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "install":
            full_install()
        elif cmd == "launch":
            quick_launch()
        elif cmd == "sam3":
            if VENV_PYTHON.exists():
                install_sam3()
            else:
                print("[ERROR] Venv not found")
        elif cmd == "torch":
            if VENV_PYTHON.exists():
                install_torch(check_nvidia())
            else:
                print("[ERROR] Venv not found")
        elif cmd == "reqs":
            if VENV_PYTHON.exists():
                install_requirements()
            else:
                print("[ERROR] Venv not found")
        elif cmd == "verify":
            if VENV_PYTHON.exists():
                verify_app()
            else:
                print("[ERROR] Venv not found")
        elif cmd == "run":
            if VENV_PYTHON.exists():
                run_app()
            else:
                print("[ERROR] Venv not found")
        else:
            print(f"Unknown command: {cmd}")
        return
    
    # Interactive menu
    while True:
        print("\n" + "=" * 60)
        print("  TAAM (Animal Behavior Quantifier) - Windows Launcher")
        print("=" * 60)
        print("1. Full Install / Update Everything")
        print("2. Quick Launch (venv must exist)")
        print("3. Reinstall PyTorch Only")
        print("4. Reinstall Requirements Only")
        print("5. Install / Reinstall SAM3 Only")
        print("6. Run Application")
        print("7. Verify Installation")
        print("8. Exit")
        try:
            choice = input("\nSelect [1-8]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if choice == "1":
            full_install()
        elif choice == "2":
            quick_launch()
        elif choice == "3":
            if VENV_PYTHON.exists():
                install_torch(check_nvidia())
            else:
                print("[ERROR] Venv not found")
        elif choice == "4":
            if VENV_PYTHON.exists():
                install_requirements()
            else:
                print("[ERROR] Venv not found")
        elif choice == "5":
            if VENV_PYTHON.exists():
                install_sam3()
            else:
                print("[ERROR] Venv not found")
        elif choice == "6":
            if VENV_PYTHON.exists():
                run_app()
            else:
                print("[ERROR] Venv not found")
        elif choice == "7":
            if VENV_PYTHON.exists():
                verify_app()
            else:
                print("[ERROR] Venv not found")
        elif choice == "8":
            print("Goodbye!")
            break
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()