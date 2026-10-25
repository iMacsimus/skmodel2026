#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <vector>

#ifdef vectorized
#include <vectorized_ispc.h>
#else
#include "seq.h"
#endif

#include "define.h"

constexpr float pi = 3.14159265358979323846f;

constexpr size_t nElems = N+1;

constexpr float Ly = LX;
constexpr float Lz = LX;

constexpr float hx = LX / N;
constexpr float hy = Ly / N;
constexpr float hz = Lz / N;
constexpr float h = hx;

constexpr float tau2 = TAU * TAU;
constexpr float T = TAU * K;

alignas(16*4) float grid[3][nElems][nElems][nElems];
float* layers[] = { (float*)grid[0], (float*)grid[1], (float*)grid[2] };
using layer_t = float[nElems][nElems][nElems];

void compute_block_internal(int j, int k, int ibase, int iter) {
#ifdef vectorized
  ispc::compute_vectorized16_internal(layers, j, k, ibase, iter);
#else
  compute16_internal(layers, j, k, ibase, iter);
#endif
}

void compute_block_bound(int j, int k, int ibase, int iter) {
#ifdef vectorized
  ispc::compute_vectorized16_bound(layers, j, k, ibase, iter);
#else
  compute16_bound(layers, j, k, ibase, iter);
#endif
}

float a_t(float t) {
  return pi * std::sqrt(9 / (LX * LX) + 4 / (Ly * Ly) + 4 / (Lz * Lz));
}

float u_analytical(float x, float y, float z, float t) {
  return std::sin(3 * pi / LX * x) * std::sin(2 * pi / Ly * y) *
         std::sin(2 * pi / Lz * z) * cos(a_t(t) * t + 4 * pi);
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

    float curError = std::abs(u_next[k][j][i] - u_analytical(i*hx, j*hy, k*hz, t));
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
    for (int ibase = 0; ibase <= N; ibase+=16)
    {
      if (std::min({ibase, j, k}) == 0 || std::max({ibase+15, j, k}) == N) {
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
