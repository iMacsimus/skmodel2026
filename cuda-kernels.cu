#include <cuda_runtime.h>

#include "common.h"
#include "cuda-kernels.cuh"

__global__ void next_layer(Grid grid, int iter, int first_plane, int plane_step, bool local_periodic_z,
                           double* next, const double* current, const double* previous,
                           const double* x, const double* y, const double* z, double time_comp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= grid.sizes[0] || j >= grid.sizes[1]) {
    return;
  }
  const int plane = blockIdx.z * blockDim.z + threadIdx.z;
  const int k = first_plane + plane * plane_step;
  const int cell = j * grid.sizes[0] + i;
  const size_t center = static_cast<size_t>(k) * grid.plane_size + cell;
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

__global__ void accumulate_error(Grid grid, size_t owned, const double* layer,
                               const double* x, const double* y, const double* z,
                               double time_comp, double* output) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t base = tid * REDUCE_PER_THREAD;
  if (base >= owned) {
    return;
  }
  double maximum = 0.0;
  #pragma unroll
  for (int offset = 0; offset < REDUCE_PER_THREAD; ++offset) {
    const size_t index = base + offset;
    if (index < owned) {
      const int cell = index % grid.plane_size;
      const int i = cell % grid.sizes[0];
      const int j = cell / grid.sizes[0];
      const int k = index / grid.plane_size;
      const double analytical = x[i] * (z[k] * y[j] * time_comp);
      maximum = fmax(maximum, fabs(layer[grid.plane_size + index] - analytical));
    }
  }
  output[tid] = fmax(output[tid], maximum);
}

__global__ void reduce_max(const double* input, size_t count, double* output) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t base = tid * REDUCE_PER_THREAD;
  if (base >= count) {
    return;
  }
  double maximum = 0.0;
  #pragma unroll
  for (int offset = 0; offset < REDUCE_PER_THREAD; ++offset) {
    const size_t index = base + offset;
    if (index < count) {
      maximum = fmax(maximum, input[index]);
    }
  }
  output[tid] = maximum;
}
