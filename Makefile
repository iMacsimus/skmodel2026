NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicxx
NVCCFLAGS ?= -O3 -std=c++11

main-cuda: main-cuda.cu cuda-kernels.cu cuda-kernels.cuh common.h
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $(filter %.cu,$^)
