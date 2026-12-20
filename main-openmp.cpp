#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <vector>

#include "common.h"

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

int NItems = 256;
double* layers[3] = {nullptr, nullptr, nullptr};
double L = 1.0;
double h = 0.0;

std::vector<double> u_x_comp, u_y_comp, u_z_comp;
double u_comp_t;

size_t map_idx(int k, int j, int i) {
  return (static_cast<size_t>(k) * (NItems - 1) + j) * NItems + i;
}

double compute_error_element(int j, int k, int i, double yzt_coeff) {
  const double *u_new = layers[0];
  double analytical = u_x_comp[i] * yzt_coeff;
  return std::abs(u_new[map_idx(k, j, i)] - analytical);
}

double laplacian_closed(const double *u_cur,
                                   int j, int k,
                                   int i) {
  const int last = NItems - 2;
  int j_prev = (j == 0) ? last : j - 1;
  int j_next = (j == last) ? 0 : j + 1;
  int k_prev = (k == 0) ? last : k - 1;
  int k_next = (k == last) ? 0 : k + 1;

  int i_prev = i - 1;
  int i_next = i + 1;

  double u_x_prev = u_cur[map_idx(k, j, i_prev)];
  double u_center = u_cur[map_idx(k, j, i)];
  double u_x_next = u_cur[map_idx(k, j, i_next)];
  double u_y_prev = u_cur[map_idx(k, j_prev, i)];
  double u_y_next = u_cur[map_idx(k, j_next, i)];
  double u_z_prev = u_cur[map_idx(k_prev, j, i)];
  double u_z_next = u_cur[map_idx(k_next, j, i)];

  return laplacian(u_center, u_x_prev, u_x_next, u_y_prev, u_y_next,
                   u_z_prev, u_z_next, h);
}

void compute_element(int j, int k, int i, int iter, double yzt_coeff) {
  size_t center = map_idx(k, j, i);

  double *u_new = layers[0];
  double *u_cur = layers[1];
  double *u_old = layers[2];

  if (iter == 0) {
    u_new[center] = u_x_comp[i] * yzt_coeff;
  } else if (i == 0 || i == NItems - 1) {
    u_new[center] = 0.0;
  } else {
    double laplacian_value = laplacian_closed(u_cur, j, k, i);
    double u_center = u_cur[center];
    u_new[center] = next_value(iter, u_center, u_old[center], laplacian_value);
  }
}

void precompute_u_components(int iter, int threads_count) {
  u_comp_t = u_analytical_t_comp(iter * tau);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_count)
#endif
  for (int i = 0; i < NItems; ++i) {
    u_x_comp[i] = u_analytical_x_comp(i * h);
    if (i < NItems - 1) {
      u_y_comp[i] = u_analytical_y_comp(i * h);
      u_z_comp[i] = u_analytical_z_comp(i * h);
    }
  }
}

enum Phase {
  ComponentPrecompute,
  InitialLayerComputation,
  LayerComputation,
  PhaseCount
};

const char* const phase_names[PhaseCount] = {"Component precompute",
                                           "Initial layer computation",
                                           "Layer computation"};

double compute_iter(int iter, int threads_count, bool compute_error,
                    double (&times)[PhaseCount]) {
  if (compute_error || iter <= 1) {
    const auto start = Clock::now();
    precompute_u_components(iter, threads_count);
    times[ComponentPrecompute] += Seconds(Clock::now() - start).count();
  }

  const auto layer_start = Clock::now();
  double maxError = 0.0;
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) reduction(max : maxError) num_threads(threads_count)
#endif
  for (int k = 0; k < NItems - 1; ++k) {
    double uz = u_z_comp[k];
    for (int j = 0; j < NItems - 1; ++j) {
      double uy = u_y_comp[j];
      double yzt_coeff = uz * uy * u_comp_t;
      for (int i = 0; i < NItems; ++i) {
        compute_element(j, k, i, iter, yzt_coeff);
        if (compute_error) {
          maxError =
              std::max(maxError, compute_error_element(j, k, i, yzt_coeff));
        }
      }
    }
  }

  const Phase phase = iter == 0 ? InitialLayerComputation : LayerComputation;
  times[phase] += Seconds(Clock::now() - layer_start).count();
  return maxError;
}

int main(int argc, char *argv[]) {
  const auto program_start = Clock::now();
  if (argc != 5) {
    std::cerr << "Usage: " << argv[0]
              << " <N> <L> <compute_error> <threads>" << std::endl;
    return 1;
  }

  NItems = std::atoi(argv[1]);
  L = std::atof(argv[2]);
  bool compute_error = std::atoi(argv[3]) != 0;
  int threads_count = std::atoi(argv[4]);

#ifndef USE_OPENMP
  if (threads_count != 1) {
    std::cerr << "Sequential mode requires <threads> = 1" << std::endl;
    return 1;
  }
#endif

  if (NItems < 2) {
    std::cerr << "NItems must be at least 2" << std::endl;
    return 1;
  }

  if (L <= 0.0) {
    std::cerr << "L must be positive" << std::endl;
    return 1;
  }

  h = L / (NItems - 1);

  double maxError = 0.0;
  double times[PhaseCount] = {};
  Clock::time_point compute_start, compute_end;
  {
    const size_t buffer_size = static_cast<size_t>(NItems) * (NItems - 1) * (NItems - 1);
    std::vector<double> buffers[3];
    for (int layer = 0; layer < 3; ++layer) {
      buffers[layer].resize(buffer_size);
      layers[layer] = buffers[layer].data();
    }
    u_x_comp.resize(NItems);
    u_y_comp.resize(NItems - 1);
    u_z_comp.resize(NItems - 1);

    compute_start = Clock::now();
    for (int iter = 0; iter <= K; ++iter) {
      maxError = std::max(maxError, compute_iter(iter, threads_count, compute_error, times));

      double* recycled = layers[2];
      layers[2] = layers[1];
      layers[1] = layers[0];
      layers[0] = recycled;
    }
    compute_end = Clock::now();
  }
  u_x_comp.clear();
  u_x_comp.shrink_to_fit();
  u_y_comp.clear();
  u_y_comp.shrink_to_fit();
  u_z_comp.clear();
  u_z_comp.shrink_to_fit();
  const auto program_end = Clock::now();

  std::cout << "Nitems: " << NItems << std::endl;
  std::cout << "L: " << L << std::endl;
  std::cout << "Check error: " << (compute_error ? "True" : "False")
            << std::endl;
  std::cout << "Threads: " << threads_count << std::endl;
  std::cout << "Precision: Double" << std::endl;
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
  std::cout.unsetf(std::ios_base::floatfield);
  std::cout << "Total time: " << Seconds(compute_end - compute_start).count() << "s\n"
            << "Initialization time: " << Seconds(compute_start - program_start).count() << "s\n"
            << "Finalization time: " << Seconds(program_end - compute_end).count() << "s\n"
            << "Total program time: " << Seconds(program_end - program_start).count() << "s\n"
            << "CPU STAGES TIMES:\n";
  for (int phase = 0; phase < PhaseCount; ++phase) {
    std::cout << "* " << phase_names[phase] << ": " << times[phase] * 1000.0 << " ms\n";
  }
}
