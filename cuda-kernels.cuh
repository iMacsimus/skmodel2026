#ifndef SKMODEL_CUDA_KERNELS_CUH
#define SKMODEL_CUDA_KERNELS_CUH

#include <cstddef>

constexpr int BLOCK_THREADS = 256;
constexpr int REDUCE_PER_THREAD = 16;

struct Grid {
  int sizes[3];
  int offsets[3];
  int plane_size;
  double h;
};

extern __global__ void next_layer(Grid grid, int iter, int first_plane, int plane_step, bool local_periodic_z,
                                 double* next, const double* current, const double* previous,
                                 const double* x, const double* y, const double* z, double time_comp);

extern __global__ void accumulate_error(Grid grid, size_t owned, const double* layer,
                               const double* x, const double* y, const double* z,
                               double time_comp, double* output);

extern __global__ void reduce_max(const double* input, size_t count, double* output);

#endif
