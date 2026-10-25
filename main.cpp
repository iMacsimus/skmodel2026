#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include "seq.h"

#ifdef vectorized
#include <vectorized_ispc.h>
#endif

#include "define.h"

Real* layers[3] = {nullptr, nullptr, nullptr};

void compute_block_internal(int j, int k, int ibase, int iter,
                            Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_internal(layers, j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_internal(layers, j, k, ibase, iter, yzt_coeff);
#endif
}

void compute_block_bound(int j, int k, int ibase, int iter,
                         Real yzt_coeff) {
#ifdef vectorized
  ispc::compute_block_vectorized_bound(layers, j, k, ibase, iter, yzt_coeff);
#else
  seq::compute_block_bound(layers, j, k, ibase, iter, yzt_coeff);
#endif
}

Real compute_block_error(int j, int k, int ibase, int iter, Real yzt_coeff) {
#ifdef vectorized
  return ispc::compute_error_block_vectorized(layers, j, k, ibase, iter,
                                              yzt_coeff);
#else
  return seq::compute_error_block(layers, j, k, ibase, iter, yzt_coeff);
#endif
}

#define PRINT_ERROR

void init_layers(Real *buf1, Real* buf2, Real *buf3) {
  size_t align = 128;
  layers[0] = buf1;
  layers[1] = buf2;
  layers[2] = buf3;
#ifdef vectorized
  for (int i = 0; i < 3; ++i) {
    uint8_t *ptr = (uint8_t*)layers[i];
    uint64_t mod = (uint64_t)ptr % align;
    if (mod != 0) ptr += align - mod;
    layers[i] = (Real*)ptr;
  }
#endif
}

int main() {
  uint32_t bufSz = NItems * NItems * NItems;
  std::vector<Real> buf1(bufSz*3 + 16);
  init_layers(buf1.data(), buf1.data()+bufSz, buf1.data()+2*bufSz);

  Real maxError = (Real)(0.0);
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter <= K; ++iter) {
    for (int k = 0; k <= N; ++k)
    for (int j = 0; j <= N; ++j)
    {
      Real yzt_coeff = seq::u_yzt_coeff(j, k, iter);
      for (int ibase = 0; ibase <= N; ibase += BLOCK_SIZE)
      {
        if (std::min({ibase, j, k}) == 0 ||
            std::max({ibase + BLOCK_SIZE - 1, j, k}) == N) {
          compute_block_bound(j, k, ibase, iter, yzt_coeff);
        } else {
          compute_block_internal(j, k, ibase, iter, yzt_coeff);
        }
#ifdef PRINT_ERROR
        maxError = std::max(maxError,
                            compute_block_error(j, k, ibase, iter, yzt_coeff));
#endif
      }
    }
  }
  auto end = std::chrono::high_resolution_clock::now();
  double duration = std::chrono::duration<double>(end - start).count();
  std::cout << "Nitems: " << NItems << std::endl;
  std::cout << "Precision: " << (std::is_same_v<Real, double> ? "Double" : "Single") << std::endl;
  #ifdef vectorized
  std::cout << "Vectorized: True" << std::endl;
  #else
  std::cout << "Vectorized: False" << std::endl;
  #endif
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
  std::cout << "Total time: " << std::defaultfloat << duration << "s" << std::endl;
}
