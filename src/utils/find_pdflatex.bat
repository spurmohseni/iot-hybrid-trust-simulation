@echo off
REM Helper script to find pdflatex installation
echo Searching for pdflatex...
echo.

REM Check if in PATH
where pdflatex >nul 2>nul
if %errorlevel% equ 0 (
    echo [FOUND] pdflatex is in your PATH
    where pdflatex
    echo.
    echo You can use it directly: pdflatex
    exit /b 0
)

echo pdflatex not found in PATH. Searching common installation locations...
echo.

set FOUND=0

REM Check MiKTeX locations
if exist "%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe" (
    echo [FOUND] %LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe
    set FOUND=1
    set "MIKTEX_BIN=%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64"
)

if exist "C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe" (
    echo [FOUND] C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe
    set FOUND=1
    set "MIKTEX_BIN=C:\Program Files\MiKTeX\miktex\bin\x64"
)

if exist "C:\Program Files (x86)\MiKTeX\miktex\bin\pdflatex.exe" (
    echo [FOUND] C:\Program Files (x86)\MiKTeX\miktex\bin\pdflatex.exe
    set FOUND=1
    set "MIKTEX_BIN=C:\Program Files (x86)\MiKTeX\miktex\bin"
)

REM Check TeX Live locations
for /d %%v in ("C:\texlive\*") do (
    if exist "%%v\bin\win32\pdflatex.exe" (
        echo [FOUND] %%v\bin\win32\pdflatex.exe
        set FOUND=1
        set "TEXLIVE_BIN=%%v\bin\win32"
    )
    if exist "%%v\bin\win64\pdflatex.exe" (
        echo [FOUND] %%v\bin\win64\pdflatex.exe
        set FOUND=1
        set "TEXLIVE_BIN=%%v\bin\win64"
    )
)

if %FOUND% equ 0 (
    echo [NOT FOUND] pdflatex not found in common locations
    echo.
    echo Please install a LaTeX distribution:
    echo   MiKTeX: https://miktex.org/download
    echo   TeX Live: https://www.tug.org/texlive/
    echo.
    echo After installation, add the bin directory to your PATH, or
    echo the compile_latex.bat script will try to find it automatically.
    exit /b 1
)

echo.
echo To add pdflatex to your PATH permanently:
echo.
if defined MIKTEX_BIN (
    echo 1. Open System Properties (Win + Pause, or right-click This PC ^> Properties)
    echo 2. Click "Advanced system settings"
    echo 3. Click "Environment Variables"
    echo 4. Under "System variables", find "Path" and click "Edit"
    echo 5. Click "New" and add: %MIKTEX_BIN%
    echo 6. Click OK on all dialogs
    echo.
    echo Or temporarily for this session:
    echo   set PATH=%%PATH%%;%MIKTEX_BIN%
)

if defined TEXLIVE_BIN (
    echo 1. Open System Properties (Win + Pause, or right-click This PC ^> Properties)
    echo 2. Click "Advanced system settings"
    echo 3. Click "Environment Variables"
    echo 4. Under "System variables", find "Path" and click "Edit"
    echo 5. Click "New" and add: %TEXLIVE_BIN%
    echo 6. Click OK on all dialogs
    echo.
    echo Or temporarily for this session:
    echo   set PATH=%%PATH%%;%TEXLIVE_BIN%
)

echo.
echo The compile_latex.bat script will automatically use the found location.
echo.

exit /b 0

