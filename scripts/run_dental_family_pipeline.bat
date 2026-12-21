@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=ml\src"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PY=ml\.venv\Scripts\python.exe"
set "MATCH=data\audits\dental_photo_families_v1"
set "SCREEN=data\audits\dental_qwen_families_v1"

echo === Photo-family matching ===
"%PY%" scripts\match_dental_photo_families.py --output "%MATCH%" --workers 6 --resume
if errorlevel 1 goto failed

echo.
echo === Qwen media screening, six workers ===
call scripts\start_dental_qwen_server.bat
if errorlevel 1 goto failed
"%PY%" scripts\screen_dental_photo_families.py --families "%MATCH%\families.jsonl" --output "%SCREEN%" --workers 6 --endpoint http://127.0.0.1:11436 --resume
if errorlevel 1 goto failed

echo.
echo Both stages completed.
echo Matcher: %MATCH%\summary.json
echo Qwen: %SCREEN%\summary.json
exit /b 0

:failed
echo.
echo Pipeline stopped with an error. Check the message above.
echo Run this file again to resume from the saved checkpoints.
exit /b 1
