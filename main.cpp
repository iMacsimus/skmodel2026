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
Real* layers[3] = {nullptr, nullptr, nullptr};
Real* u_x_comp = nullptr;
Real* u_y_comp = nullptr;
Real* u_z_comp = nullptr;
}

std::vector<Real> u_comp_x, u_comp_y, u_comp_z;
Real u_comp_t;

void compute_block_internal(int j, int k, int ibase, int iter,
                            Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_internal(j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_internal(j, k, ibase, iter, yzt_coeff);
#endif
}

void compute_block_bound(int j, int k, int ibase, int iter,
                         Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_bound(j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_bound(j, k, ibase, iter, yzt_coeff);
#endif
}

Real compute_block_error(int j, int k, int ibase, Real yzt_coeff) {
#ifdef vectorized
  return ispc::compute_error_block_vectorized(j, k, ibase, yzt_coeff);
#else
  return seq::compute_error_block(j, k, ibase, yzt_coeff);
#endif
}

Real *align_ptr(Real *ptr_real, size_t align) {
  uint8_t *ptr = (uint8_t*)ptr_real;
  uint64_t mod = (uint64_t)ptr % align;
  if (mod != 0) ptr += align - mod;
  return (Real*)ptr;
}

void init_layers(Real *buf1, Real* buf2, Real *buf3) {
  layers[0] = align_ptr(buf1, ALIGN_BYTES);
  layers[1] = align_ptr(buf2, ALIGN_BYTES);
  layers[2] = align_ptr(buf3, ALIGN_BYTES);
}


void precompute_u_components(int iter, int threads_count) {
  u_comp_t = seq::u_analytical_t_comp(iter * TAU);
#pragma omp parallel for schedule(static) num_threads(threads_count)
  for (int i = 0; i < NItems; ++i) {
    u_x_comp[i] = seq::u_analytical_x_comp(i * h);
    u_y_comp[i] = seq::u_analytical_y_comp(i * h);
    u_z_comp[i] = seq::u_analytical_z_comp(i * h);
  }
}

Real compute_iter(int iter, int threads_count, bool compute_error) {
  if (compute_error || iter <= 1) {
    precompute_u_components(iter, threads_count);
  }

  Real maxError = (Real)(0.0);
#pragma omp parallel for schedule(static) reduction(max : maxError) num_threads(threads_count)
  for (int k = 0; k <= N; ++k) {
    Real uz = u_z_comp[k];
    for (int j = 0; j <= N; ++j) {
      Real uy = u_y_comp[j];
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

  const size_t pad = ALIGN_BYTES / sizeof(Real);
  size_t bufSz = (size_t)NItems * NItems * NItems;
  std::vector<Real> grid(bufSz*3 + pad);
  u_comp_x.resize(NItems + pad);
  u_comp_y.resize(NItems + pad);
  u_comp_z.resize(NItems + pad);
  u_x_comp = align_ptr(u_comp_x.data(), ALIGN_BYTES);
  u_y_comp = align_ptr(u_comp_y.data(), ALIGN_BYTES);
  u_z_comp = align_ptr(u_comp_z.data(), ALIGN_BYTES);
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
