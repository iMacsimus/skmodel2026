#include <iostream>
#include <type_traits>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <omp.h>

#include "seq.h"

#ifdef vectorized
#include <vectorized_ispc.h>
#endif

#include "define.h"

extern "C" {
int NItems = 256;
}

Real* layers[3] = {nullptr, nullptr, nullptr};

std::vector<Real> u_comp_x, u_comp_y, u_comp_z;
Real u_comp_t;

void compute_block_internal(int j, int k, int ibase, int iter,
                            Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_internal(layers, u_comp_x.data(),
                                          j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_internal(layers, u_comp_x.data(),
                              j, k, ibase, iter, yzt_coeff);
#endif
}

void compute_block_bound(int j, int k, int ibase, int iter,
                         Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_bound(layers, u_comp_x.data(),
                                       j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_bound(layers, u_comp_x.data(),
                           j, k, ibase, iter, yzt_coeff);
#endif
}

Real compute_block_error(int j, int k, int ibase, Real yzt_coeff) {
#ifdef vectorized
  return ispc::compute_error_block_vectorized(layers, u_comp_x.data(),
                                              j, k, ibase, yzt_coeff);
#else
  return seq::compute_error_block(layers, u_comp_x.data(),
                                  j, k, ibase, yzt_coeff);
#endif
}

Real *align_ptr(Real *ptr_real, size_t align) {
  uint8_t *ptr = (uint8_t*)ptr_real;
  uint64_t mod = (uint64_t)ptr % align;
  if (mod != 0) ptr += align - mod;
  return (Real*)ptr;
}

void init_layers(Real *buf1, Real* buf2, Real *buf3) {
  size_t align = 128;
  layers[0] = buf1;
  layers[1] = buf2;
  layers[2] = buf3;
#ifdef vectorized
  for (int i = 0; i < 3; ++i) {
    layers[i] = align_ptr(layers[i], align);
  }
#endif
}


void precompute_u_components(int iter, int threads_count) {
  u_comp_t = seq::u_analytical_t_comp(iter * TAU);
#pragma omp parallel for schedule(static) num_threads(threads_count)
  for (int i = 0; i < NItems; ++i) {
    u_comp_x[i] = seq::u_analytical_x_comp(i * h);
    u_comp_y[i] = seq::u_analytical_y_comp(i * h);
    u_comp_z[i] = seq::u_analytical_z_comp(i * h);
  }
}

Real compute_iter(int iter, int threads_count, bool compute_error) {
  if (compute_error || iter <= 1) {
    precompute_u_components(iter, threads_count);
  }

  Real maxError = (Real)(0.0);
#pragma omp parallel for schedule(static) reduction(max : maxError) num_threads(threads_count)
  for (int k = 0; k <= N; ++k) {
    Real uz = u_comp_z[k];
    for (int j = 0; j <= N; ++j) {
      Real uy = u_comp_y[j];
      Real yzt_coeff = uz * uy * u_comp_t;
      for (int ibase = 0; ibase <= N; ibase += BLOCK_SIZE) {
        if (std::min({ibase, j, k}) == 0 ||
            std::max({ibase + BLOCK_SIZE - 1, j, k}) == N) {
          compute_block_bound(j, k, ibase, iter, yzt_coeff);
        } else {
          compute_block_internal(j, k, ibase, iter, yzt_coeff);
        }
        if (compute_error) {
          Real blockError = compute_block_error(j, k, ibase, yzt_coeff);
          if (blockError > maxError) {
            maxError = blockError;
          }
        }
      }
    }
  }

  return maxError;
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::cerr << "Usage: " << argv[0]
              << " <N> <compute_error> <threads>" << std::endl;
    return 1;
  }

  NItems = std::atoi(argv[1]);
  bool compute_error = std::atoi(argv[2]) != 0;
  int threads_count = std::atoi(argv[3]);

  if (NItems < BLOCK_SIZE || NItems % BLOCK_SIZE != 0) {
    std::cerr << "NItems must be a positive multiple of BLOCK_SIZE ("
              << BLOCK_SIZE << ")" << std::endl;
    return 1;
  }

  size_t bufSz = (size_t)NItems * NItems * NItems;
  std::vector<Real> grid(bufSz*3 + 16);
  u_comp_x.resize(NItems);
  u_comp_y.resize(NItems);
  u_comp_z.resize(NItems);
  init_layers(grid.data(), grid.data()+bufSz, grid.data()+2*bufSz);

  Real maxError = (Real)(0.0);
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter <= K; ++iter) {
    maxError = std::max(maxError, compute_iter(iter, threads_count, compute_error));

    Real *recycled = layers[2];
    layers[2] = layers[1];
    layers[1] = layers[0];
    layers[0] = recycled;
  }
  auto end = std::chrono::high_resolution_clock::now();
  double duration = std::chrono::duration<double>(end - start).count();
  std::cout << "Nitems: " << NItems << std::endl;
  std::cout << "Check error: " << (compute_error ? "True" : "False")
            << std::endl;
  std::cout << "Threads: " << threads_count << std::endl;
  std::cout << "Precision: " << (std::is_same<Real, double>::value ? "Double" : "Single") << std::endl;
  #ifdef vectorized
  std::cout << "Vectorized: True" << std::endl;
  #else
  std::cout << "Vectorized: False" << std::endl;
  #endif
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
  std::cout.unsetf(std::ios_base::floatfield);
  std::cout << "Total time: " << duration << "s" << std::endl;
}
