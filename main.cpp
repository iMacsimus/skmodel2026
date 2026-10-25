#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>

#include "seq.h"

#ifdef vectorized
#include <vectorized_ispc.h>
#endif

#include "define.h"

alignas(128) float grid[3][nElems][nElems][nElems];
float* layers[] = { (float*)grid[0], (float*)grid[1], (float*)grid[2] };
using layer_t = float[nElems][nElems][nElems];

void compute_block_internal(int j, int k, int ibase, int iter) {
#ifdef vectorized
  ispc::compute_block_vectorized_internal(layers, j, k, ibase, iter);
#else
  seq::compute_block_internal(layers, j, k, ibase, iter);
#endif
}

void compute_block_bound(int j, int k, int ibase, int iter) {
#ifdef vectorized
  ispc::compute_block_vectorized_bound(layers, j, k, ibase, iter);
#else
  seq::compute_block_bound(layers, j, k, ibase, iter);
#endif
}

float compute_error(int iter) {
  float t = TAU * iter;
  layer_t &u_next = grid[iter % 3];
  float mxError = 0.0f;
  for (int flat = 0; flat < nElems*nElems*nElems; ++flat) {
    int k = flat / (nElems * nElems);
    int j = (flat % (nElems * nElems)) / nElems;
    int i = flat % nElems;

    float curError = std::abs(u_next[k][j][i] -
                              seq::u_analytical(i*h, j*h, k*h, t));
    if (curError > mxError) {
      mxError = curError;
    }
  }

  return mxError;
}

#define PRINT_ERROR

int main() {
  float maxError = 0.0f;
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter <= K; ++iter) {
    for (int k = 0; k <= N; ++k) 
    for (int j = 0; j <= N; ++j) 
    for (int ibase = 0; ibase <= N; ibase += BLOCK_SIZE)
    {
      if (std::min({ibase, j, k}) == 0 ||
          std::max({ibase + BLOCK_SIZE - 1, j, k}) == N) {
        compute_block_bound(j, k, ibase, iter);
      } else {
        compute_block_internal(j, k, ibase, iter);
      }
    }
#ifdef PRINT_ERROR
    maxError = std::max(maxError, compute_error(iter));
#endif
  }
  auto end = std::chrono::high_resolution_clock::now();
  double duration = (end-start).count() / (1e9);
#ifdef PRINT_ERROR
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
#endif
  std::cout << "Total time: " << std::defaultfloat << duration << "s" << std::endl;
}
