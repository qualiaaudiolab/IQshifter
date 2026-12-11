@echo off
REM ---------------------------------------------------------------
REM  IQ Shifter -- build IQShifter.exe locally (optional).
REM  Normal users don't need this: download the exe from the
REM  GitHub Releases page instead.
REM  Requires Python 3.10+ on PATH.
REM ---------------------------------------------------------------

python -m pip install --upgrade pip
python -m pip install -r requirements-build.txt

pyinstaller --noconfirm --onefile --windowed ^
    --name "IQShifter" ^
    --icon assets\iqshifter.ico ^
    --add-data "assets\iqshifter.ico;assets" ^
    --collect-all scipy ^
    iq_shifter_gui.py

echo.
echo Done. The executable is in the "dist" folder as IQShifter.exe
pause
