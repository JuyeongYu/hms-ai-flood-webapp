@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONHOME=
set PYTHONPATH=
set PY=
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%USERPROFILE%\anaconda3\envs\hms\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\hms\python.exe"
if "%PY%"=="" (echo [오류] 먼저 1_설치.bat 을 실행하세요. & pause & exit /b)
if exist "%~dp0cloudflared.exe" (
  echo 외부 접속 주소 창을 엽니다. 그 창에 https://....trycloudflare.com 주소가 표시됩니다.
  start "외부 접속 주소" cmd /k ""%~dp0cloudflared.exe" tunnel --url http://localhost:8501"
)
echo 웹앱을 시작합니다. 이 창을 닫으면 웹앱이 꺼집니다.
start "" cmd /c "timeout /t 6 >NUL & start http://localhost:8501"
"%PY%" -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
pause
