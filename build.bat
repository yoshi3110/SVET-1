@echo off
rem Builds SVET-1.exe for Windows in this folder (requires Go 1.22+).
set CGO_ENABLED=0
go build -trimpath -ldflags "-s -w" -o SVET-1.exe .
if errorlevel 1 exit /b 1
echo Built SVET-1.exe
