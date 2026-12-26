@echo off
REM Run this file as Administrator to allow inbound TCP 8765.
netsh advfirewall firewall delete rule name="CigButt API 8765" >nul 2>&1
netsh advfirewall firewall add rule name="CigButt API 8765" dir=in action=allow protocol=TCP localport=8765 profile=any
if errorlevel 1 (
  echo [FAILED] Right-click this file and choose "Run as administrator".
) else (
  echo [OK] Inbound TCP 8765 allowed.
  echo Check the server startup banner for the exact LAN HTTPS URL.
)
pause
