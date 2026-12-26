@echo off
setlocal
pushd "%~dp0"
python forge3d.py studio
if errorlevel 1 pause
popd
