@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=ml\src"
call scripts\start_dental_qwen_server.bat
if errorlevel 1 goto failed
ml\.venv\Scripts\python.exe scripts\screen_dental_binary.py --output data\audits\dental_qwen_binary_v18 --workers 6 --exclude-source hibogi --resume
if errorlevel 1 goto failed
echo Binary screen complete. See data\audits\dental_qwen_binary_v18\summary.json
exit /b 0
:failed
echo Screen stopped. Run this file again to resume.
exit /b 1
