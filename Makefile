NVCC ?= nvcc
.PHONY: all clean
all: batch_image
batch_image: main.cu
	$(NVCC) -O2 -std=c++17 main.cu -o batch_image
clean:
	rm -f batch_image
