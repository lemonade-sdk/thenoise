@echo off
rem ===========================================================================
rem thenoise.bat - Portable launcher for the Windows CUDA thenoise bundle.
rem Runs the bundled standalone CPython against the bundled CUDA PyTorch with no
rem system dependency. Sets PATH to the CUDA runtime DLLs torch vendors in
rem torch\lib (Windows resolves DLLs through PATH, not LD_LIBRARY_PATH). The host
rem needs an NVIDIA driver and nothing else.
rem
rem Unlike the ROCm launcher this one leaves torch.compile ON: the
rem triton-windows wheel carries its own C compiler (TinyCC) and its own CUDA
rem toolchain (ptxas), so compiling a kernel asks this machine for nothing. Set
rem TORCHDYNAMO_DISABLE=1 to run eager anyway.
rem
rem This file is copied to the bundle root as thenoise.bat by
rem build-scripts/build_portable_cuda.ps1.
rem ===========================================================================
setlocal
set "ROOT=%~dp0"
set "SP=%ROOT%Lib\site-packages"
set "PATH=%SP%\torch\lib;%SP%;%ROOT%;%PATH%"
"%ROOT%python.exe" -s -m thenoise %*
exit /b %errorlevel%
