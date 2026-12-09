@echo off
REM Genera el programa "Analizar VUS" para Windows. Ejecutar en una computadora con Windows 10/11 de 64 bits
REM que tenga Python 3.11 (https://www.python.org/downloads/, marcar "Add python.exe to PATH") e internet.
REM Resultado: dist\AnalizarVUS\AnalizarVUS.exe (carpeta portable) y, si Inno Setup 6 esta instalado,
REM instalador\AnalizarVUS_instalador.exe
cd /d "%~dp0"
if not exist modelos ( echo Falta la carpeta "modelos" con los archivos *_det.pt, *_sub.pt, *_call.pt & pause & exit /b 1 )
py -3.11 -m venv venv_build || python -m venv venv_build
call venv_build\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy pandas soundfile pyinstaller
pyinstaller usv_gui.spec --noconfirm --clean
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" setup.iss
echo.
echo Listo. Programa en dist\AnalizarVUS\AnalizarVUS.exe
pause
