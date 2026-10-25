#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>

#include "seq.h"

#ifdef vectorized
#include <vectorized_ispc.h>
#endif

#include "define.h"

alignas(128) Real grid[3][nElems][nElems][nElems];
Real* layers[] = { (Real*)grid[0], (Real*)grid[1], (Real*)grid[2] };
using layer_t = Real[nElems][nElems][nElems];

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

Real compute_error(int iter) {
  Real t = TAU * iter;
  layer_t &u_next = grid[iter % 3];
  Real mxError = (Real)(0.0);
  for (int flat = 0; flat < nElems*nElems*nElems; ++flat) {
    int k = flat / (nElems * nElems);
    int j = (flat % (nElems * nElems)) / nElems;
    int i = flat % nElems;

    Real curError = std::abs(u_next[k][j][i] -
                             seq::u_analytical(i*h, j*h, k*h, t));
    if (curError > mxError) {
      mxError = curError;
    }
  }

  return mxError;
}

#define PRINT_ERROR

int main() {
  Real maxError = (Real)(0.0);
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
  double duration = std::chrono::duration<double>(end - start).count();
#ifdef PRINT_ERROR
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
#endif
  std::cout << "Total time: " << std::defaultfloat << duration << "s" << std::endl;
}
