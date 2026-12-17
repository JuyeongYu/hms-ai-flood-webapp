@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONHOME=
set PYTHONPATH=
set PY=
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%USERPROFILE%\anaconda3\envs\hms\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\hms\python.exe"
if not "%PY%"=="" goto install
echo [1/3] 파이썬 환경 만들기 (Python 3.11)
if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" (
  call "%USERPROFILE%\anaconda3\condabin\conda.bat" create -y -n hms python=3.11
  set "PY=%USERPROFILE%\anaconda3\envs\hms\python.exe"
) else (
  py -3.11 -m venv "%~dp0.venv" || (echo [오류] Python 3.11 또는 Anaconda를 먼저 설치하세요. & pause & exit /b)
  set "PY=%~dp0.venv\Scripts\python.exe"
)
:install
echo [2/3] 패키지 설치
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
echo [3/3] PyTorch(LSTM, CPU용) 설치 - 몇 분 걸립니다
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
echo.
echo 설치가 끝났습니다. 2_실행.bat 으로 웹앱을 여세요.
pause
