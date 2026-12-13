#include <cuda_runtime.h>

#include "common.h"
#include "cuda-kernels.cuh"

__global__ void next_layer(Grid grid, int iter, int first_plane, int plane_step, bool local_periodic_z,
                           double* next, const double* current, const double* previous,
                           const double* x, const double* y, const double* z, double time_comp) {
  const unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= (unsigned int)grid.plane_size) {
    return;
  }
  const int i = cell % grid.sizes[0];
  const int j = cell / grid.sizes[0];
  const int k = first_plane + blockIdx.y * plane_step;
  const size_t center = (size_t)k * grid.plane_size + cell;
  if (i == 0 || i == grid.sizes[0] - 1) {
    next[center] = 0.0;
    return;
  }

  if (iter == 0) {
    next[center] = x[i] * (z[k - 1] * y[j] * time_comp);
    return;
  }

  const size_t y_prev = j == 0 ? center + (size_t)(grid.sizes[1] - 1) * grid.sizes[0] : center - grid.sizes[0];
  const size_t y_next = j == grid.sizes[1] - 1 ? center - (size_t)(grid.sizes[1] - 1) * grid.sizes[0] : center + grid.sizes[0];
  const size_t z_prev = local_periodic_z && k == 1
      ? (size_t)grid.sizes[2] * grid.plane_size + cell : center - grid.plane_size;
  const size_t z_next = local_periodic_z && k == grid.sizes[2]
      ? grid.plane_size + cell : center + grid.plane_size;
  const double u = current[center];
  const double lap = laplacian(u, current[center - 1], current[center + 1],
                              current[y_prev], current[y_next],
                              current[z_prev], current[z_next],
                              grid.h);
  const double old = iter == 1 ? 0.0 : previous[center];
  next[center] = next_value(iter, u, old, lap);
}

__device__ double block_max(double value, double* scratch) {
  const unsigned int lane = threadIdx.x;
  scratch[lane] = value;
  for (unsigned int stride = BLOCK_THREADS / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (lane < stride) {
      scratch[lane] = fmax(scratch[lane], scratch[lane + stride]);
    }
  }
  return lane == 0 ? scratch[0] : 0.0;
}

__global__ void error_per_block(Grid grid, size_t owned, const double* layer,
                               const double* x, const double* y, const double* z,
                               double time_comp, double* output) {
  const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  double error = 0;
  if (index < owned) {
    const int cell = index % grid.plane_size;
    const int i = cell % grid.sizes[0];
    const int j = cell / grid.sizes[0];
    const int k = index / grid.plane_size;
    const double analytical = x[i] * (z[k] * y[j] * time_comp);
    error = fabs(layer[grid.plane_size + index] - analytical);
  }
  __shared__ double scratch[BLOCK_THREADS];
  const double maximum = block_max(error, scratch);
  if (threadIdx.x == 0) {
    output[blockIdx.x] = fmax(output[blockIdx.x], maximum);
  }
}

__global__ void reduce_max(const double* input, size_t count, double* output) {
  const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ double scratch[BLOCK_THREADS];
  const double maximum = block_max(index < count ? input[index] : 0.0, scratch);
  if (threadIdx.x == 0) {
    output[blockIdx.x] = maximum;
  }
}
