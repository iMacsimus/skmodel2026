NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicxx
NVCCFLAGS ?= -O3 -std=c++11

main-cuda: main-cuda.cu common.h
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $<

cuda-peer-test: cuda-peer-test.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $<

cuda-mpi-test: cuda-mpi-test.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $<
