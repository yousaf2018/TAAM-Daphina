@echo off
setlocal enabledelayedexpansion

:: ============================================================================
:: ENTRY POINT
:: ============================================================================
goto :menu

:: ============================================================================
:: CONFIGURATION
:: ============================================================================
set "REPO_DIR=%~dp0"
set "SOURCE_DIR=%REPO_DIR%source_code"
set "VENV_DIR=%REPO_DIR%venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "CUDA_VERSION=cu121"
set "TORCH_INDEX=https://download.pytorch.org/whl/%CUDA_VERSION%"
set "REQUIREMENTS_FILE=%SOURCE_DIR%\requirements-win.txt"
set "SAM3_PATH=%SOURCE_DIR%\sam3"

:: ============================================================================
:: HELPERS
:: ============================================================================
:log_info
echo [INFO] %*
goto :eof

:log_warn
echo [WARN] %*
goto :eof

:log_error
echo [ERROR] %*
goto :eof

:log_step
echo.
echo ============================================================
echo   %*
echo ============================================================
goto :eof

:log_success
echo [SUCCESS] %*
goto :eof

:pause_return
echo.
pause
goto :eof

:clean_path
set "CLEAN_PATH=%VENV_DIR%\Scripts;%SystemRoot%\System32;%SystemRoot%"
for %%p in ("%PATH:;=";"%") do (
    set "p=%%~p"
    echo !p! | findstr /i "anaconda miniconda qt obs-studio" >nul
    if errorlevel 1 if not "!p!"=="" set "CLEAN_PATH=!CLEAN_PATH!;!p!"
)
set "PATH=!CLEAN_PATH!"
goto :eof

:run_pip
call :clean_path
"%VENV_PYTHON%" -m pip %*
exit /b %errorlevel%

:run_python
call :clean_path
"%VENV_PYTHON%" %*
exit /b %errorlevel%

:ensure_venv
if not exist "%VENV_PYTHON%" (
    call :log_error "Virtual environment not found at %VENV_DIR%"
    call :log_info "Run 'Full Install (1)' first"
    exit /b 1
)
exit /b 0

:: ============================================================================
:: PREREQUISITE CHECKS
:: ============================================================================
:check_system_python
call :log_step "Finding System Python 3.9+"
set "SYS_PYTHON="
for %%p in (
    C:\Users\Windows\miniconda3\python.exe
    C:\Program Files\Python39\python.exe
    C:\Program Files\Python310\python.exe
    C:\Program Files\Python311\python.exe
    C:\Program Files\Python312\python.exe
    C:\Users\Windows\AppData\Local\Programs\Python\Python39\python.exe
    C:\Users\Windows\AppData\Local\Programs\Python\Python310\python.exe
    C:\Users\Windows\AppData\Local\Programs\Python\Python311\python.exe
    C:\Users\Windows\AppData\Local\Programs\Python\Python312\python.exe
) do (
    if exist "%%p" (
        "%%p" -c "import sys; v=sys.version_info; exit(0 if v[:2] >= (3,9) else 1)" >nul 2>&1
        if not errorlevel 1 if not defined SYS_PYTHON set "SYS_PYTHON=%%p"
    )
)
if not defined SYS_PYTHON (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; v=sys.version_info; exit(0 if v[:2] >= (3,9) else 1)" >nul 2>&1
        if not errorlevel 1 set "SYS_PYTHON=python"
    )
)
if not defined SYS_PYTHON (
    call :log_error "Python 3.9+ not found"
    echo Install from https://python.org (check 'Add to PATH')
    exit /b 1
)
call :log_success "Found: %SYS_PYTHON%"
set "PYTHON_EXE=%SYS_PYTHON%"
exit /b 0

:check_nvidia
call :log_step "Checking NVIDIA GPU"
nvidia-smi >nul 2>&1
if errorlevel 1 (
    call :log_warn "No NVIDIA GPU - will use CPU"
    set "HAS_CUDA=0"
    exit /b 0
)
call :log_success "NVIDIA GPU detected"
set "HAS_CUDA=1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exit /b 0

:check_vcredist
call :log_step "Checking VC++ Redistributable"
reg query "HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" /v Installed >nul 2>&1
if errorlevel 1 (
    call :log_warn "VC++ Redist may be missing - download: https://aka.ms/vs/17/release/vc_redist.x64.exe"
) else (
    call :log_success "VC++ Redist found"
)
exit /b 0

:: ============================================================================
:: INSTALL STEPS
:: ============================================================================
:create_venv
call :log_step "Creating Virtual Environment"
if exist "%VENV_DIR%" (
    call :log_info "Venv exists, removing..."
    rmdir /s /q "%VENV_DIR%" 2>nul
)
"%PYTHON_EXE%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    call :log_error "Failed to create venv"
    exit /b 1
)
call :log_success "Venv created"
exit /b 0

:upgrade_pip
call :log_step "Upgrading pip, setuptools, wheel"
call :run_pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 call :log_warn "pip upgrade had issues (continuing)"
exit /b 0

:install_torch
call :log_step "Installing PyTorch"
call :run_pip uninstall -y torch torchvision torchaudio
if "%HAS_CUDA%"=="1" (
    call :log_info "Installing CUDA PyTorch (cu121)..."
    call :run_pip install torch torchvision --index-url "%TORCH_INDEX%"
) else (
    call :log_warn "Installing CPU-only PyTorch"
    call :run_pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)
if errorlevel 1 (
    call :log_error "PyTorch install failed"
    exit /b 1
)
call :run_python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('Available:', torch.cuda.is_available())"
if errorlevel 1 (
    call :log_error "PyTorch verification failed"
    exit /b 1
)
call :log_success "PyTorch OK"
exit /b 0

:install_reqs
call :log_step "Installing Requirements"
if not exist "%REQUIREMENTS_FILE%" (
    call :log_error "Missing: %REQUIREMENTS_FILE%"
    exit /b 1
)
call :run_pip install -r "%REQUIREMENTS_FILE%"
if errorlevel 1 (
    call :log_warn "Some failed, trying individually..."
    for %%p in (numpy pandas opencv-python matplotlib PyQt6 ultralytics scikit-learn tqdm pyyaml einops decord openpyxl triton-windows pycocotools huggingface_hub) do (
        call :run_pip install "%%p" --no-cache-dir
        if errorlevel 1 call :run_pip install "%%p" --no-deps --no-cache-dir
    )
)
call :run_python -c "import cv2, PyQt6, ultralytics, numpy, pandas, matplotlib, sklearn, tqdm, yaml, openpyxl, einops, decord, huggingface_hub; print('All core packages OK')"
if errorlevel 1 call :log_warn "Some packages may have issues"
exit /b 0

:install_sam3
call :log_step "Installing SAM3 (Optional)"
if not exist "%SAM3_PATH%" (
    call :log_warn "SAM3 not found at %SAM3_PATH%"
    call :log_info "Run: git submodule update --init --recursive"
    call :log_info "Continuing in YOLO-only mode"
    exit /b 0
)

call :run_python -c "import huggingface_hub; import sys; sys.exit(0 if huggingface_hub.get_token() else 1)" >nul 2>&1
if errorlevel 1 (
    call :log_warn "No HF token - skipping SAM3 (YOLO-only mode)"
    call :log_info "To enable: run 'huggingface-cli login' then select option 5"
    exit /b 0
)

call :log_info "HF token found, installing SAM3..."
call :run_pip install -e "%SAM3_PATH%"
if errorlevel 1 (
    call :log_warn "SAM3 install failed, trying fallback index..."
    call :run_pip install -e "%SAM3_PATH%" -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        call :log_warn "SAM3 failed - continuing YOLO-only"
        exit /b 0
    )
)
call :log_success "SAM3 installed"
exit /b 0

:verify_app
call :log_step "Verifying Application"
cd /d "%SOURCE_DIR%"
call :run_python -c "
import sys
sys.path.insert(0, '.')
try:
    from backend.engine import TAAMEngine
    import gui.main_window
    print('All imports OK')
except Exception as e:
    print('Import failed:', e)
    sys.exit(1)
"
if errorlevel 1 (
    call :log_warn "App verification failed - may need SAM3"
    exit /b 1
)
call :log_success "Application verified"
exit /b 0

:run_app
call :log_step "Launching TAAM"
cd /d "%SOURCE_DIR%"
call :run_python main.py
call :log_info "App exited"
call :pause_return
exit /b 0

:: ============================================================================
:: MENU ACTIONS
:: ============================================================================
:do_full_install
call :check_system_python || goto :menu
call :check_nvidia
call :check_vcredist
call :create_venv || goto :menu
call :upgrade_pip
call :install_torch || goto :menu
call :install_reqs
call :install_sam3
call :verify_app
call :log_success "Full install complete!"
call :pause_return
goto :menu

:do_quick_launch
call :ensure_venv || goto :menu
call :verify_app || goto :menu
call :run_app
goto :menu

:do_reinstall_torch
call :ensure_venv || goto :menu
call :install_torch || goto :menu
call :pause_return
goto :menu

:do_reinstall_reqs
call :ensure_venv || goto :menu
call :install_reqs
call :pause_return
goto :menu

:do_reinstall_sam3
call :ensure_venv || goto :menu
call :install_sam3
call :pause_return
goto :menu

:do_verify
call :ensure_venv || goto :menu
call :verify_app
call :pause_return
goto :menu

:do_open_guide
if exist "%REPO_DIR%INSTALLATION_GUIDE.md" (
    start "" "%REPO_DIR%INSTALLATION_GUIDE.md"
    call :log_info "Opened guide"
) else (
    call :log_error "Guide not found"
)
call :pause_return
goto :menu

:: ============================================================================
:: MAIN MENU
:: ============================================================================
:menu
cls
echo ============================================================
echo   TAAM (Animal Behavior Quantifier) - Windows Launcher
echo ============================================================
echo.
echo 1. Full Install / Update Everything
echo 2. Quick Launch (venv must exist)
echo 3. Reinstall PyTorch Only
echo 4. Reinstall Requirements Only
echo 5. Install / Reinstall SAM3 Only
echo 6. Run Application
echo 7. Verify Installation
echo 8. Open Installation Guide
echo 9. Exit
echo.
set /p "CHOICE=Select [1-9]: "

if "%CHOICE%"=="1" goto do_full_install
if "%CHOICE%"=="2" goto do_quick_launch
if "%CHOICE%"=="3" goto do_reinstall_torch
if "%CHOICE%"=="4" goto do_reinstall_reqs
if "%CHOICE%"=="5" goto do_reinstall_sam3
if "%CHOICE%"=="6" call :ensure_venv && call :run_app
if "%CHOICE%"=="7" goto do_verify
if "%CHOICE%"=="8" goto do_open_guide
if "%CHOICE%"=="9" exit /b 0
goto :menu