#include <cmath>
#include <algorithm>

#include "seq.h"
#include "define.h"

namespace seq {

static inline int idx_map(int k, int j) {
  return k * NItems * NItems + j * NItems;
}

static const Real a_t =
    pi * std::sqrt(9 / (L * L) + 4 / (L * L) + 4 / (L * L));

Real u_analytical(Real x, Real y, Real z, Real t) {
  return std::sin(3 * pi / L * x) * std::sin(2 * pi / L * y) *
         std::sin(2 * pi / L * z) * std::cos(a_t * t + 4 * pi);
}

Real u_analytical_x_comp(Real x) {
  return std::sin(3 * pi / L * x);
}

Real u_analytical_y_comp(Real y) {
  return std::sin(2 * pi / L * y);
}

Real u_analytical_z_comp(Real z) {
  return std::sin(2 * pi / L * z);
}

Real u_analytical_t_comp(Real t) {
  return std::cos(a_t * t + 4 * pi);
}

Real phi(Real x, Real y, Real z) {
  return u_analytical(x, y, z, (Real)(0.0));
}

Real u_yzt_coeff(int j, int k, int iter) {
  const Real t = TAU * iter;
  return std::sin(2 * pi / L * (j * h)) *
         std::sin(2 * pi / L * (k * h)) *
         std::cos(a_t * t + 4 * pi);
}

Real compute_error_block(Real* grid[3], const Real* u_x_comp,
                         int j, int k, int ibase, Real yzt_coeff) {
  const Real *u_new = grid[0];
  const int center = idx_map(k, j);

  Real max_error = (Real)(0.0);
  for (int i = ibase; i < ibase + BLOCK_SIZE; ++i) {
    Real analytical = u_x_comp[i] * yzt_coeff;
    Real cur_error = std::abs(u_new[center + i] - analytical);
    if (cur_error > max_error) {
      max_error = cur_error;
    }
  }

  return max_error;
}

static inline Real laplacian(Real u_x_prev, Real u_center,
                             Real u_x_next, Real u_y_prev,
                             Real u_y_next, Real u_z_prev,
                             Real u_z_next) {
  return (u_x_prev - (Real)(2.0) * u_center + u_x_next) / (h * h)
       + (u_y_prev - (Real)(2.0) * u_center + u_y_next) / (h * h)
       + (u_z_prev - (Real)(2.0) * u_center + u_z_next) / (h * h);
}

static inline Real laplacian_bound(const Real *u_cur,
                                   int j, int k,
                                   int i) {
  j = (j == N) ? 0 : j;
  k = (k == N) ? 0 : k;

  int j_prev = (j == 0) ? N-1 : j - 1;
  int j_next = j + 1;
  int k_prev = (k == 0) ? N-1 : k - 1;
  int k_next = k + 1;

  int i_prev = i - 1;
  int i_next = i + 1;

  Real u_x_prev = u_cur[idx_map(k, j) + i_prev];
  Real u_center = u_cur[idx_map(k, j) + i];
  Real u_x_next = u_cur[idx_map(k, j) + i_next];
  Real u_y_prev = u_cur[idx_map(k, j_prev) + i];
  Real u_y_next = u_cur[idx_map(k, j_next) + i];
  Real u_z_prev = u_cur[idx_map(k_prev, j) + i];
  Real u_z_next = u_cur[idx_map(k_next, j) + i];

  return (u_x_prev - (Real)(2.0) * u_center + u_x_next) / (h * h)
       + (u_y_prev - (Real)(2.0) * u_center + u_y_next) / (h * h)
       + (u_z_prev - (Real)(2.0) * u_center + u_z_next) / (h * h);
}

static inline void update_u(Real *u_new,
                            const Real *u_old,
                            const Real *u_x_comp,
                            int iter,
                            int center,
                            int i,
                            Real u_center,
                            Real laplacian_value,
                            Real yzt_coeff) {
  if (iter == 0) {
    u_new[center + i] = u_x_comp[i] * yzt_coeff;
  } else if (iter == 1) {
    u_new[center + i] = u_center + tau2 / (Real)(2) * laplacian_value;
  } else {
    Real u_old_at_center = u_old[center + i];
    u_new[center + i] = (Real)(2.0) * u_center - u_old_at_center
                      + tau2 * laplacian_value;
  }
}

static inline void compute_element_internal(Real* grid[3], const Real* u_x_comp,
                                            int j, int k,
                                            int i, int iter, Real yzt_coeff) {
  int center     = idx_map(k, j);
  int row_prev   = idx_map(k, j - 1);
  int row_next   = idx_map(k, j + 1);
  int plane_prev = idx_map(k - 1, j);
  int plane_next = idx_map(k + 1, j);

  Real *u_new = grid[0];
  Real *u_cur = grid[1];
  Real *u_old = grid[2];

  Real u_x_prev = u_cur[center + i - 1];
  Real u_center = u_cur[center + i];
  Real u_x_next = u_cur[center + i + 1];
  Real u_y_prev = u_cur[row_prev + i];
  Real u_y_next = u_cur[row_next + i];
  Real u_z_prev = u_cur[plane_prev + i];
  Real u_z_next = u_cur[plane_next + i];

  Real laplacian_value =
      laplacian(u_x_prev, u_center, u_x_next,
                u_y_prev, u_y_next, u_z_prev, u_z_next);

  update_u(u_new, u_old, u_x_comp, iter, center, i,
           u_center, laplacian_value, yzt_coeff);
}

static inline void compute_element_bound(Real* grid[3], const Real* u_x_comp,
                                         int j, int k,
                                         int i, int iter, Real yzt_coeff) {
  int center = idx_map(k, j);

  Real *u_new = grid[0];
  Real *u_cur = grid[1];
  Real *u_old = grid[2];

  if (iter == 0) {
    u_new[center + i] = u_x_comp[i] * yzt_coeff;
  } else if (i == 0 || i == N) {
    u_new[center + i] = (Real)(0.0);
  } else {
    Real laplacian_value = laplacian_bound(u_cur, j, k, i);
    Real u_center = u_cur[center + i];
    update_u(u_new, u_old, u_x_comp, iter, center, i,
             u_center, laplacian_value, yzt_coeff);
  }
}

void compute_block_internal(Real* grid[3], const Real* u_x_comp,
                            int j, int k,
                            int ibase, int iter, Real yzt_coeff) {
  for (int i = ibase; i < ibase + BLOCK_SIZE; ++i) {
    compute_element_internal(grid, u_x_comp, j, k, i, iter, yzt_coeff);
  }
}

void compute_block_bound(Real* grid[3], const Real* u_x_comp,
                         int j, int k,
                         int ibase, int iter, Real yzt_coeff) {
  for (int i = ibase; i < ibase + BLOCK_SIZE; ++i) {
    compute_element_bound(grid, u_x_comp, j, k, i, iter, yzt_coeff);
  }
}

}  // namespace seq
