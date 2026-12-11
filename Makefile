NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11

main-cuda: main-cuda.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $<
