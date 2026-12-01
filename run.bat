@echo off
cd /d "%~dp0"
python generate_dataset.py --count 200 --size 256 || exit /b 1
nvcc -O2 -std=c++17 main.cu -o batch_image.exe || exit /b 1
if not exist results mkdir results
batch_image.exe --input input --output output --limit 200 > results\execution_log.txt || exit /b 1
type results\execution_log.txt
python verify_results.py
