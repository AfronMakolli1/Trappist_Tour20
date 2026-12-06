@echo off
rem Double-click to search for a better submission without heating the CPU much.
rem Options, e.g. from a terminal:  run.bat --minutes 120 --threads 2 --rest 1
cd /d "%~dp0"
set "MM=%LOCALAPPDATA%\micromamba\micromamba.exe"
set "MAMBA_ROOT_PREFIX=%LOCALAPPDATA%\micromamba\root"
if not exist env\python.exe (
  echo First run: installing Python 3.11 + pykep 2.6.4 into env\, about 1 GB, a few minutes...
  if not exist "%MM%" curl -L --create-dirs -o "%MM%" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe
  "%MM%" create -y -p env -c conda-forge python=3.11 pykep=2.6.4 pygmo numpy scipy numba matplotlib
)
env\python.exe campaign.py %*
pause
