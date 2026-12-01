# GPU-Accelerated Batch Image Processing

A CUDA C++17 project that processes 200 distinct synthetic RGB images in one execution. Three custom GPU kernels perform integer luminance conversion, a 3×3 Gaussian filter and Sobel edge detection (L1 gradient magnitude). No external image library or download is needed. The deterministic dataset contains gradients, shapes, stripes and noise; it is synthetic, not a natural-image benchmark.

## Requirements
- NVIDIA CUDA-capable GPU, compatible driver and CUDA Toolkit (`nvcc`).
- Python 3 and a CUDA-compatible C++ compiler. Linux: GNU Make. Windows: supported Visual Studio C++ Build Tools and an x64 Developer Command Prompt (open VS Code from that prompt with `code .`).
- Check `nvidia-smi` and `nvcc --version` before running. VS Code itself does not provide CUDA or a GPU.

## Run
Linux / Coursera GPU lab: `bash run.sh`.
Windows (developer command prompt): `run.bat` (in PowerShell: `.\run.bat`).
The scripts generate 200 images of 256×256 pixels, compile, process the entire batch, log real timings and validate the evidence. No GPU results are bundled in the starter ZIP.

Manual Linux commands:
```sh
python3 generate_dataset.py --count 200 --size 256
make
mkdir -p results
./batch_image --input input --output output --limit 200 | tee results/execution_log.txt
python3 verify_results.py
```
CLI: `--input DIR`, `--output DIR`, optional `--limit N`, `--help`. Input files must be binary P6 PPM with a simple three-line header (as produced by the generator); outputs are binary P5 PGM. Use a fresh input directory for different dataset settings.

## Algorithm and validation
A CPU reference uses identical integer arithmetic and replicated boundary pixels. GPU results are checked byte-for-byte at all three stages for every image. Grayscale uses weights 77, 150, 29 divided by 256; Gaussian uses the separable [1,2,1] weights normalized by 16; Sobel uses horizontal and vertical 3×3 gradients with saturated absolute-sum magnitude. The Gaussian and Sobel kernels use 16×16 blocks and guard edge threads. Each image is processed sequentially on the host; pixels within each stage execute in parallel on the GPU. This is not concurrent multi-image processing.

## Evidence and performance
`results/execution_log.txt` reports GPU name, each processed image, pixel count and total times. `results/performance.csv` records per-image CPU time, GPU kernel-only CUDA-event time, GPU pipeline wall time (allocation, transfers, kernels, synchronization and cleanup), and verification. Disk I/O is excluded from the timing. `results/preview.png` displays original, grayscale, blur and edge images in that order. For a fair comparison use CPU time versus GPU pipeline time, not kernel-only time; speedup is not guaranteed for small images because transfers and launches have overhead. The scripts generate 600 PGM outputs locally. Input and output folders are ignored by Git to keep the repository small; the reproducible generator and actual results folder should be committed. Optionally copy selected original/output files into results for reviewers.

## Peer submission
After successful execution, commit source, README, Makefile, run scripts and actual `results/` evidence to a public repository. Submit its URL and attach the real execution log and preview. Write a short description including observed timings, challenges (boundary handling and transfer overhead) and lessons learned. Never report unmeasured speedups.
