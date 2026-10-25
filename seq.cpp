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

Real phi(Real x, Real y, Real z) {
  return u_analytical(x, y, z, (Real)(0.0));
}

Real u_yzt_coeff(int j, int k, int iter) {
  const Real t = TAU * iter;
  return std::sin(2 * pi / L * (j * h)) *
         std::sin(2 * pi / L * (k * h)) *
         std::cos(a_t * t + 4 * pi);
}

static inline Real u_analytical(Real x, Real yzt_coeff) {
  return std::sin(3 * pi / L * x) * yzt_coeff;
}

Real compute_error_block(Real* grid[3], int j, int k,
                         int ibase, int iter, Real yzt_coeff) {
  const Real *u_new = grid[iter % 3];
  const int center = idx_map(k, j);
  const int iend = std::min(ibase + BLOCK_SIZE, NItems);

  Real max_error = (Real)(0.0);
  for (int i = ibase; i < iend; ++i) {
    Real cur_error = std::abs(u_new[center + i] -
                              u_analytical(i * h, yzt_coeff));
    if (cur_error > max_error) {
      max_error = cur_error;
    }
  }

  return max_error;
}

static inline void map_slots(int iter,
                             int &slot_new,
                             int &slot_cur,
                             int &slot_old) {
  slot_new = iter % 3;
  slot_cur = (iter + 2) % 3;
  slot_old = (iter + 1) % 3;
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
                            int iter,
                            int center,
                            int i,
                            Real u_center,
                            Real laplacian_value,
                            Real yzt_coeff) {
  if (iter == 0) {
    u_new[center + i] = u_analytical(i * h, yzt_coeff);
  } else if (iter == 1) {
    u_new[center + i] = u_center + tau2 / (Real)(2) * laplacian_value;
  } else {
    Real u_old_at_center = u_old[center + i];
    u_new[center + i] = (Real)(2.0) * u_center - u_old_at_center
                      + tau2 * laplacian_value;
  }
}

static inline void compute_element_internal(Real* grid[3], int j, int k,
                                            int i, int iter, Real yzt_coeff) {
  int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  int center     = idx_map(k, j);
  int row_prev   = idx_map(k, j - 1);
  int row_next   = idx_map(k, j + 1);
  int plane_prev = idx_map(k - 1, j);
  int plane_next = idx_map(k + 1, j);

  Real *u_new = grid[slot_new];
  Real *u_cur = grid[slot_cur];
  Real *u_old = grid[slot_old];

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

  update_u(u_new, u_old, iter, center, i,
           u_center, laplacian_value, yzt_coeff);
}

static inline void compute_element_bound(Real* grid[3], int j, int k,
                                         int i, int iter, Real yzt_coeff) {
  int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  int center = idx_map(k, j);

  Real *u_new = grid[slot_new];
  Real *u_cur = grid[slot_cur];
  Real *u_old = grid[slot_old];

  if (iter == 0) {
    u_new[center + i] = u_analytical(i * h, yzt_coeff);
  } else if (i == 0 || i == N) {
    u_new[center + i] = (Real)(0.0);
  } else {
    Real laplacian_value = laplacian_bound(u_cur, j, k, i);
    Real u_center = u_cur[center + i];
    update_u(u_new, u_old, iter, center, i,
             u_center, laplacian_value, yzt_coeff);
  }
}

void compute_block_internal(Real* grid[3], int j, int k,
                            int ibase, int iter, Real yzt_coeff) {
  for (int i = ibase; i < ibase + BLOCK_SIZE; ++i) {
    compute_element_internal(grid, j, k, i, iter, yzt_coeff);
  }
}

void compute_block_bound(Real* grid[3], int j, int k,
                         int ibase, int iter, Real yzt_coeff) {
  for (int i = ibase; i < ibase + BLOCK_SIZE; ++i) {
    compute_element_bound(grid, j, k, i, iter, yzt_coeff);
  }
}

}  // namespace seq
