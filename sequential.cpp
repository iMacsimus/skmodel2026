#include <iostream>
#include <numbers>
#include <cstdio>
#include <chrono>
#include <vector>
#include <vectorized_ispc.h>

constexpr float pi = 3.14159265358979323846f;

constexpr size_t N = 255;
constexpr size_t nElems = N+1;
constexpr size_t K = 20;

constexpr float Lx = 1.0f;
constexpr float Ly = Lx;
constexpr float Lz = Lx;

constexpr float hx = Lx / N;
constexpr float hy = Ly / N;
constexpr float hz = Lz / N;
constexpr float h = hx;

const float tau = 0.9f * std::min({ hx, hy, hz}) / std::sqrt(3);
const float tau2 = tau * tau;
const float T = tau * K;

alignas(16*4) float grid[3][nElems][nElems][nElems];
float* layers[] = { (float*)grid[0], (float*)grid[1], (float*)grid[2] };
using layer_t = float[nElems][nElems][nElems];

float a_t(float t) {
  return pi * std::sqrt(9 / (Lx * Lx) + 4 / (Ly * Ly) + 4 / (Lz * Lz));
}

float u_analytical(float x, float y, float z, float t) {
  return std::sin(3 * pi / Lx * x) * std::sin(2 * pi / Ly * y) *
         std::sin(2 * pi / Lz * z) * cos(a_t(t) * t + 4 * pi);
}

float phi(float x, float y, float z) {
  return u_analytical(x, y, z, 0.0f);
}

float delta_u(const layer_t &u, int i, int j, int k) {
  return (u[k][j][i - 1] - 2 * u[k][j][i] + u[k][j][i + 1]) / (hx * hx) +
         (u[k][j - 1][i] - 2 * u[k][j][i] + u[k][j + 1][i]) / (hy * hy) +
         (u[k - 1][j][i] - 2 * u[k][j][i] + u[k + 1][j][i]) / (hz * hz);
}

float delta_u_closed(const layer_t &u, int i, int j, int k) {
  int iprev = (i - 1 + nElems) % nElems;
  int jprev = (j - 1 + nElems) % nElems;
  int kprev = (k - 1 + nElems) % nElems;
  int inext = (i + 1) % nElems;
  int jnext = (j + 1) % nElems;
  int knext = (k + 1) % nElems;

  return (u[k][j][iprev] - 2 * u[k][j][i] + u[k][j][inext]) / (hx * hx) +
         (u[k][jprev][i] - 2 * u[k][j][i] + u[k][jnext][i]) / (hy * hy) +
         (u[kprev][j][i] - 2 * u[k][j][i] + u[knext][j][i]) / (hz * hz);
}

void step_internal(int i, int j, int k, int iter) {
  layer_t &u_next = grid[iter % 3];
  layer_t &u_n = grid[(iter - 1 + 3) % 3];
  layer_t &u_n_1 = grid[(iter - 2 + 3) % 3];

  float x = i * hx;
  float y = j * hy;
  float z = k * hz;

  if (iter == 0) {
    u_next[k][j][i] = phi(x, y, z);
  } else if (iter == 1) {
    u_next[k][j][i] = u_n[k][j][i] + tau2 / 2 * delta_u(u_n, i, j, k);
  } else {
    u_next[k][j][i] = 2 * u_n[k][j][i] - u_n_1[k][j][i] + tau2 * delta_u(u_n, i, j, k);
  }
}

void step_bound(int i, int j, int k, int iter) {
  layer_t &u_next = grid[iter % 3];
  layer_t &u_n = grid[(iter - 1 + 3) % 3];
  layer_t &u_n_1 = grid[(iter - 2 + 3) % 3];

  if (iter == 0) {
    u_next[k][j][i] = phi(i*hx, j*hy, k*hz);
  } else if (i == 0 || i == N) {
    u_next[k][j][i] = 0;
  } else if (iter == 1) {
    u_next[k][j][i] = u_n[k][j][i] + tau2 / 2 * delta_u_closed(u_n, i, j, k);
  } else {
    u_next[k][j][i] = 2 * u_n[k][j][i] - u_n_1[k][j][i] + tau2 * delta_u_closed(u_n, i, j, k);
  }
}

void compute_layer(int iter) {
  for (int flat = 0; flat < nElems*nElems*nElems; ++flat) {
    int k = flat / (nElems * nElems);
    int j = (flat % (nElems * nElems)) / nElems;
    int i = flat % nElems;

    if (std::min({i, j, k}) == 0 || std::max({i, j, k}) == N) {
      step_bound(i, j, k, iter);
    } else {
      step_internal(i, j, k, iter);
    }
  }
}

struct Stats {
  float maxError;
  float meanError;
  int iworst, jworst, kworst;
};

Stats compute_error(int iter) {
  float t = tau * iter;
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
  #pragma omp parallel for schedule(static)
  for (int iter = 0; iter <= K; ++iter) {
    for (int k = 0; k <= N; ++k) 
    for (int j = 0; j <= N; ++j) 
    for (int ibase = 0; ibase <= N; ibase+=16)
    {
      if (std::min({ibase, j, k}) == 0 || std::max({ibase+15, j, k}) == N) {
        ispc::compute_vectorized16_bound(layers, j, k, ibase, iter);
      } else {
        ispc::compute_vectorized16_internal(layers, j, k, ibase, iter);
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