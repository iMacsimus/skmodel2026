#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <vector>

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

struct Stats {
  float maxError;
  float meanError;
  int iworst, jworst, kworst;
};

Stats compute_error(int iter) {
  float t = TAU * iter;
  layer_t &u_next = grid[iter % 3];
  float mxError = 0.0f;
  float errSum = 0.0f;
  int iworst = 0, jworst = 0, kworst = 0;
  for (int flat = 0; flat < nElems*nElems*nElems; ++flat) {
    int k = flat / (nElems * nElems);
    int j = (flat % (nElems * nElems)) / nElems;
    int i = flat % nElems;

    float curError = std::abs(u_next[k][j][i] -
                              seq::u_analytical(i*h, j*h, k*h, t));
    if (curError > mxError) {
      iworst = i;
      jworst = j;
      kworst = k;
      mxError = curError;
    }
    errSum += curError;
  }

  return {mxError, errSum / (nElems*nElems*nElems), iworst, jworst, kworst};
}

int main() {
  std::vector<Stats> layerErrors;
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
    layerErrors.push_back(compute_error(iter));
#endif
  }
  auto end = std::chrono::high_resolution_clock::now();
  float duration = (end-start).count() / (1e9);
#ifdef PRINT_ERROR
  for (int iter = 0; iter <= K; ++iter) {
    auto &error = layerErrors[iter];
    printf("Iter #%d: mxError %f at (%d, %d, %d), meanError %f\n", iter,
           error.maxError, error.iworst, error.jworst, error.kworst,
           error.meanError);
  }
#endif
  std::cout << "Total time: " << duration << "s" << std::endl;
}
