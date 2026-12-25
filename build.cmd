@echo off
cd /d "%~dp0"
python -m PyInstaller --noconfirm --windowed --onedir --name DigitInk --icon app.ico --add-data "app.ico;." --add-data "digit.onnx;." main.py
