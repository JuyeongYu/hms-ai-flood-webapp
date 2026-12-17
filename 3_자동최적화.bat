@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONHOME=
set PYTHONPATH=
set PY=
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%USERPROFILE%\anaconda3\envs\hms\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\hms\python.exe"
if "%PY%"=="" (echo [오류] 먼저 1_설치.bat 을 실행하세요. & pause & exit /b)
echo ================================================================
echo  자동 최적화: 3 HMS 보정 - 4 시나리오 - 5,6 학습 - 7 예측 - 8 보고서
echo  기존 결과는 results\보관_자동최적화전_시각 폴더로 옮겨 둡니다.
echo  1~3시간 걸릴 수 있습니다. 이 창을 닫으면 중단됩니다.
echo  진행 기록: results\auto_log.txt
echo  중간에 멈췄으면 다시 실행할 때 단계 이름을 붙입니다. 예: 3_자동최적화.bat select
echo ================================================================
if "%~1"=="" (set "STAGE=archive") else (set "STAGE=%~1")
"%PY%" -m core.auto %STAGE%
if errorlevel 1 (
  echo.
  echo [중단] 오류로 멈췄습니다. 위 메시지와 results\auto_log.txt 를 확인하세요.
) else (
  echo.
  echo 끝났습니다. 웹앱 창을 닫고 2_실행.bat 으로 다시 열어 3~8번 화면에서 결과를 보세요.
)
pause
