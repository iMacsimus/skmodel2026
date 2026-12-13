#ifndef SKMODEL_COMMON_H
#define SKMODEL_COMMON_H

#include <cmath>

constexpr int K = 20;
constexpr double tau = 0.0005;
constexpr double pi = 3.14159265358979323846;
constexpr double tau2 = tau * tau;

extern double L;

inline double a_t() {
  return pi * std::sqrt(9 / (L * L) + 4 / (L * L) + 4 / (L * L));
}

inline double u_analytical_x_comp(double x) {
  return std::sin(3 * pi / L * x);
}

inline double u_analytical_y_comp(double y) {
  return std::sin(2 * pi / L * y);
}

inline double u_analytical_z_comp(double z) {
  return std::sin(2 * pi / L * z);
}

inline double u_analytical_t_comp(double t) {
  return std::cos(a_t() * t + 4 * pi);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline double laplacian(double center, double x_prev, double x_next,
                        double y_prev, double y_next, double z_prev, double z_next,
                        double h) {
  const double twice_center = 2.0 * center;
  const double h2 = h * h;
  return (x_prev - twice_center + x_next) / h2
       + (y_prev - twice_center + y_next) / h2
       + (z_prev - twice_center + z_next) / h2;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline double next_value(int iter, double current, double previous, double lap) {
  if (iter == 1) {
    return current + tau2 / 2.0 * lap;
  }
  return 2.0 * current - previous + tau2 * lap;
}

#endif
