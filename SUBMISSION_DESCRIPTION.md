# Draft project description (complete after execution)

This project implements batch image processing using three custom CUDA kernels: RGB-to-grayscale conversion, Gaussian smoothing and Sobel edge detection. A deterministic synthetic image generator provides 200 distinct RGB images. The program accepts command-line input/output directories and processes the entire dataset in one invocation. CPU reference computations check every GPU output pixel, while CUDA events and host timers distinguish kernel execution from the full GPU processing pipeline.

After running, add your actual GPU model, processed image count, CPU and GPU pipeline totals, and whether all images passed verification. Discuss the effect of memory transfers and kernel-launch overhead on the observed performance. The main implementation challenges are handling image boundaries safely and ensuring equivalent CPU and GPU arithmetic. Attach the generated log and preview as proof.
