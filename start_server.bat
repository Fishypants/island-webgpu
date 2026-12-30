@echo off
rem ---------------------------------------------------------------------------
rem Starts a local web server for the Island project and opens it in the browser.
rem The project uses JavaScript modules and loads shader files, which browsers
rem block when a page is opened straight from disk, so it has to be served.
rem
rem Uses serve.ps1 (PowerShell, built into Windows), so nothing needs installing.
rem Double-click to start. Close this window (or press Ctrl+C) to stop the server.
rem Only this computer can reach the server.
rem ---------------------------------------------------------------------------

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" -Port 8000

rem only reached if the server stopped or failed to start; keep the message visible
pause
