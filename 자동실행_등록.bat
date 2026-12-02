@echo off
chcp 65001 >nul
set "TARGET_DIR=%~dp0"
if "%TARGET_DIR:~-1%"=="\" set "TARGET_DIR=%TARGET_DIR:~0,-1%"
set "STARTUP_VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\SEPA_Dashboard_Background.vbs"

(
  echo Set shell = CreateObject("WScript.Shell"^)
  echo shell.CurrentDirectory = "%TARGET_DIR%"
  echo shell.Run "pythonw start_dashboard.py --bg", 0, False
) > "%STARTUP_VBS%"

wscript "%STARTUP_VBS%"
echo.
echo [완료] Windows 시작프로그램에 등록되었고, 백그라운드 서버가 지금 바로 시작되었습니다!
echo 이제 검은 창 없이 브라우저에서 http://127.0.0.1:8765/investment_dashboard_v2.html 을 열어 쓰시면 됩니다.
echo.
pause
