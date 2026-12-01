@echo off
rem jalankan.bat - satu klik: kompilasi KinectBridge (sekali saja), jalankan, lalu program Python.
rem Pemakaian:  jalankan.bat            (dry-run, hanya cetak F/S)
rem             jalankan.bat --port COM5 (kirim F/S ke robot)
setlocal
cd /d "%~dp0"

set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
set "KDLL=%KINECTSDK10_DIR%Assemblies\Microsoft.Kinect.dll"

if not exist "%KDLL%" (
  echo [GAGAL] Kinect SDK 1.8 belum terpasang atau variabel KINECTSDK10_DIR tidak ada.
  echo         Pasang Kinect for Windows SDK v1.8, lalu restart komputer.
  pause
  exit /b 1
)

if not exist KinectBridge.exe (
  echo Mengompilasi KinectBridge.exe ...
  "%CSC%" /nologo /platform:x64 /out:KinectBridge.exe /r:"%KDLL%" KinectBridge.cs
  if errorlevel 1 (
    echo [GAGAL] Kompilasi error. Kirim pesan di atas.
    pause
    exit /b 1
  )
)

echo Menjalankan KinectBridge ...
start "KinectBridge (tutup jendela ini untuk berhenti)" KinectBridge.exe
timeout /t 4 /nobreak >nul

python kinect_follow.py %*
echo.
echo Program selesai. Tutup jendela KinectBridge jika masih terbuka.
pause
