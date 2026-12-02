@echo off
chcp 65001 >nul
set "STARTUP_VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\SEPA_Dashboard_Background.vbs"
if exist "%STARTUP_VBS%" (
  del /f /q "%STARTUP_VBS%"
  echo [완료] 시작프로그램 자동 실행이 해제되었습니다.
) else (
  echo 등록된 자동 실행 파일이 없습니다.
)
echo.
pause
