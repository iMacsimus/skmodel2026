#include "define.h"

inline uniform int idx_map(uniform int k, uniform int j) {
  return k * nElems * nElems + j * nElems;
}

Real a_t(Real t) {
  return pi * sqrt(9 / (L * L) + 4 / (L * L) + 4 / (L * L));
}

Real u_analytical(Real x, Real y, Real z, Real t) {
  return sin(3 * pi / L * x) * sin(2 * pi / L * y) *
         sin(2 * pi / L * z) * cos(a_t(t) * t + 4 * pi);
}

Real phi(Real x, Real y, Real z) {
  return u_analytical(x, y, z, (Real)(0.0));
}

inline void map_slots(uniform int iter,
                               uniform int &slot_new,
                               uniform int &slot_cur,
                               uniform int &slot_old) {
  slot_new = iter % 3;
  slot_cur = (iter + 2) % 3;
  slot_old = (iter + 1) % 3;
}

inline varying Real laplacian(varying Real u_x_prev, varying Real u_center,
                              varying Real u_x_next, varying Real u_y_prev,
                              varying Real u_y_next, varying Real u_z_prev,
                              varying Real u_z_next) {
  return (u_x_prev - (Real)(2.0) * u_center + u_x_next) / (h * h)
       + (u_y_prev - (Real)(2.0) * u_center + u_y_next) / (h * h)
       + (u_z_prev - (Real)(2.0) * u_center + u_z_next) / (h * h);
}

inline varying Real laplacian_bound(const uniform Real *uniform u_cur,
                                    uniform int j, uniform int k,
                                    varying int i) {
  uniform int j_prev = (j == 0) ? N : j - 1;
  uniform int j_next = (j == N) ? 0 : j + 1;
  uniform int k_prev = (k == 0) ? N : k - 1;
  uniform int k_next = (k == N) ? 0 : k + 1;

  varying int i_prev = (i == 0) ? N : i - 1;
  varying int i_next = (i == N) ? 0 : i + 1;

  varying Real u_x_prev = u_cur[idx_map(k, j) + i_prev];
  varying Real u_center = u_cur[idx_map(k, j) + i];
  varying Real u_x_next = u_cur[idx_map(k, j) + i_next];
  varying Real u_y_prev = u_cur[idx_map(k, j_prev) + i];
  varying Real u_y_next = u_cur[idx_map(k, j_next) + i];
  varying Real u_z_prev = u_cur[idx_map(k_prev, j) + i];
  varying Real u_z_next = u_cur[idx_map(k_next, j) + i];

  return (u_x_prev - (Real)(2.0) * u_center + u_x_next) / (h * h)
       + (u_y_prev - (Real)(2.0) * u_center + u_y_next) / (h * h)
       + (u_z_prev - (Real)(2.0) * u_center + u_z_next) / (h * h);
}

inline void update_u(uniform Real *uniform u_new,
                     uniform Real *uniform u_old,
                     uniform int iter,
                     uniform int center,
                     uniform int j, uniform int k,
                     varying int i,
                     varying Real u_center,
                     varying Real laplacian_value) {
  if (iter == 0) {
    u_new[center + i] = phi(i * h, j * h, k * h);
  } else if (iter == 1) {
    u_new[center + i] = u_center + tau2 / (Real)(2) * laplacian_value;
  } else {
    varying Real u_old_at_center = u_old[center + i];
    u_new[center + i] = (Real)(2.0) * u_center - u_old_at_center
                      + tau2 * laplacian_value;
  }
}

export void compute_block_vectorized_internal(uniform Real *uniform grid[3],
                                              uniform int j, uniform int k,
                                              uniform int ibase, uniform int iter) {
  uniform int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  uniform int center     = idx_map(k, j);
  uniform int row_prev   = idx_map(k, j - 1);
  uniform int row_next   = idx_map(k, j + 1);
  uniform int plane_prev = idx_map(k - 1, j);
  uniform int plane_next = idx_map(k + 1, j);

  uniform Real *uniform u_new = grid[slot_new];
  uniform Real *uniform u_cur = grid[slot_cur];
  uniform Real *uniform u_old = grid[slot_old];

  foreach (i = ibase ... ibase + BLOCK_SIZE) {
    varying Real u_x_prev = u_cur[center + i - 1];
    varying Real u_center = u_cur[center + i];
    varying Real u_x_next = u_cur[center + i + 1];
    varying Real u_y_prev = u_cur[row_prev + i];
    varying Real u_y_next = u_cur[row_next + i];
    varying Real u_z_prev = u_cur[plane_prev + i];
    varying Real u_z_next = u_cur[plane_next + i];

    varying Real laplacian_value =
        laplacian(u_x_prev, u_center, u_x_next,
                  u_y_prev, u_y_next, u_z_prev, u_z_next);

    update_u(u_new, u_old, iter, center, j, k, i,
             u_center, laplacian_value);
  }
}

export void compute_block_vectorized_bound(uniform Real *uniform grid[3],
                                           uniform int j, uniform int k,
                                           uniform int ibase, uniform int iter) {
  uniform int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  uniform int center = idx_map(k, j);

  uniform Real *uniform u_new = grid[slot_new];
  uniform Real *uniform u_cur = grid[slot_cur];
  uniform Real *uniform u_old = grid[slot_old];

  foreach (i = ibase ... ibase + BLOCK_SIZE) {
    if (iter == 0) {
      u_new[center + i] = phi(i * h, j * h, k * h);
    } else if (i == 0 || i == N) {
      u_new[center + i] = (Real)(0.0);
    } else {
      varying Real laplacian_value = laplacian_bound(u_cur, j, k, i);
      varying Real u_center = u_cur[center + i];
      update_u(u_new, u_old, iter, center, j, k, i,
               u_center, laplacian_value);
    }
  }
}