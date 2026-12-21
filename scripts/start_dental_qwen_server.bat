@echo off
setlocal
cd /d "%~dp0.."
curl.exe --noproxy "*" --max-time 2 -fsS http://127.0.0.1:11436/api/tags >nul 2>&1
if not errorlevel 1 exit /b 0
where ollama.exe >nul 2>&1
if errorlevel 1 exit /b 1

set "OLLAMA_HOST=127.0.0.1:11436"
set "OLLAMA_NUM_PARALLEL=6"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_NO_CLOUD=1"
if not exist data\audits\dental_qwen_server_v1 mkdir data\audits\dental_qwen_server_v1
start "" /b ollama.exe serve >> data\audits\dental_qwen_server_v1\server.log 2>&1
for /l %%i in (1,1,30) do (
  curl.exe --noproxy "*" --max-time 2 -fsS http://127.0.0.1:11436/api/tags >nul 2>&1
  if not errorlevel 1 exit /b 0
  timeout /t 2 /nobreak >nul
)
exit /b 1
