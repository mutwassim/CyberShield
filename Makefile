# make        build everything (CUDA is included when nvcc is installed)
# make test   run the unit tests
# make clean  delete the build folder

CFLAGS = -O3 -march=native -fopenmp -Wall -Isrc
COMMON = build/flow.o build/knn_cpu.o

# Look for the CUDA compiler.
NVCC := $(shell command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | tail -1)
ifneq ($(NVCC),)
    CUDA_LIB = $(dir $(NVCC))../targets/x86_64-linux/lib
    COMMON  += build/knn_gpu.o
    CFLAGS  += -DUSE_GPU
    GPU_LIBS = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lstdc++
endif
LIBS = $(GPU_LIBS) -lm

all: build/cybershield build/benchmark build/test

build/cybershield: src/main.c $(COMMON)
	mpicc $(CFLAGS) $^ -o $@ $(LIBS)

build/benchmark: src/benchmark.c $(COMMON)
	gcc $(CFLAGS) $^ -o $@ $(LIBS)

build/test: tests/test.c $(COMMON)
	gcc $(CFLAGS) $^ -o $@ $(LIBS)

build/%.o: src/%.c src/flow.h | build
	gcc $(CFLAGS) -c $< -o $@

# -arch=native builds the kernel for the GPU in this computer
build/knn_gpu.o: src/knn_gpu.cu src/flow.h | build
	$(NVCC) -O3 -arch=native -Isrc -c $< -o $@

build:
	mkdir -p build

test: build/test
	build/test

clean:
	rm -rf build

.PHONY: all test clean
