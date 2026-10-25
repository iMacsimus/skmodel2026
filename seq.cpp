#include "seq.h"

#include <cmath>
#include <algorithm>

#include "define.h"

constexpr float seq_pi = 3.14159265358979323846f;

constexpr int seq_nElems = N + 1;

constexpr float seq_Ly = LX;
constexpr float seq_Lz = LX;

constexpr float seq_hx = LX / N;
constexpr float seq_hy = seq_Ly / N;
constexpr float seq_hz = seq_Lz / N;

constexpr float seq_tau2 = TAU * TAU;
constexpr float seq_T    = TAU * K;

static inline int idx_map(int k, int j) {
  return k * seq_nElems * seq_nElems + j * seq_nElems;
}

static float a_t(float t) {
  return seq_pi * std::sqrt(9 / (LX * LX) + 4 / (seq_Ly * seq_Ly) + 4 / (seq_Lz * seq_Lz));
}

static float u_analytical(float x, float y, float z, float t) {
  return std::sin(3 * seq_pi / LX * x) * std::sin(2 * seq_pi / seq_Ly * y) *
         std::sin(2 * seq_pi / seq_Lz * z) * std::cos(a_t(t) * t + 4 * seq_pi);
}

static float phi(float x, float y, float z) {
  return u_analytical(x, y, z, 0.0f);
}

static inline void map_slots(int iter,
                             int &slot_new,
                             int &slot_cur,
                             int &slot_old) {
  slot_new = iter % 3;
  slot_cur = (iter + 2) % 3;
  slot_old = (iter + 1) % 3;
}

static inline float laplacian(float u_x_prev, float u_center,
                              float u_x_next, float u_y_prev,
                              float u_y_next, float u_z_prev,
                              float u_z_next) {
  return (u_x_prev - 2.0f * u_center + u_x_next) / (seq_hx * seq_hx)
       + (u_y_prev - 2.0f * u_center + u_y_next) / (seq_hy * seq_hy)
       + (u_z_prev - 2.0f * u_center + u_z_next) / (seq_hz * seq_hz);
}

static inline float laplacian_bound(const float *u_cur,
                                    int center,
                                    int j, int k,
                                    int i) {
  int j_prev = (j == 0) ? N : j - 1;
  int j_next = (j == N) ? 0 : j + 1;
  int k_prev = (k == 0) ? N : k - 1;
  int k_next = (k == N) ? 0 : k + 1;

  int i_prev = (i == 0) ? N : i - 1;
  int i_next = (i == N) ? 0 : i + 1;

  float u_x_prev = u_cur[center + i_prev];
  float u_center = u_cur[center + i];
  float u_x_next = u_cur[center + i_next];
  float u_y_prev = u_cur[idx_map(k, j_prev) + i];
  float u_y_next = u_cur[idx_map(k, j_next) + i];
  float u_z_prev = u_cur[idx_map(k_prev, j) + i];
  float u_z_next = u_cur[idx_map(k_next, j) + i];

  return (u_x_prev - 2.0f * u_center + u_x_next) / (seq_hx * seq_hx)
       + (u_y_prev - 2.0f * u_center + u_y_next) / (seq_hy * seq_hy)
       + (u_z_prev - 2.0f * u_center + u_z_next) / (seq_hz * seq_hz);
}

static inline void update_u(float *u_new,
                            const float *u_old,
                            int iter,
                            int center,
                            int j, int k,
                            int i,
                            float u_center,
                            float laplacian_value) {
  if (iter == 0) {
    u_new[center + i] = phi(i * seq_hx, j * seq_hy, k * seq_hz);
  } else if (iter == 1) {
    u_new[center + i] = u_center + seq_tau2 / 2 * laplacian_value;
  } else {
    float u_old_at_center = u_old[center + i];
    u_new[center + i] = 2.0f * u_center - u_old_at_center
                      + seq_tau2 * laplacian_value;
  }
}

void compute16_internal(float* grid[3], int j, int k,
                        int ibase, int iter) {
  int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  int center     = idx_map(k, j);
  int row_prev   = idx_map(k, j - 1);
  int row_next   = idx_map(k, j + 1);
  int plane_prev = idx_map(k - 1, j);
  int plane_next = idx_map(k + 1, j);

  float *u_new = grid[slot_new];
  float *u_cur = grid[slot_cur];
  float *u_old = grid[slot_old];

  for (int i = ibase; i < ibase + 16; ++i) {
    float u_x_prev = u_cur[center + i - 1];
    float u_center = u_cur[center + i];
    float u_x_next = u_cur[center + i + 1];
    float u_y_prev = u_cur[row_prev + i];
    float u_y_next = u_cur[row_next + i];
    float u_z_prev = u_cur[plane_prev + i];
    float u_z_next = u_cur[plane_next + i];

    float laplacian_value =
        laplacian(u_x_prev, u_center, u_x_next,
                  u_y_prev, u_y_next, u_z_prev, u_z_next);

    update_u(u_new, u_old, iter, center, j, k, i,
             u_center, laplacian_value);
  }
}

void compute16_bound(float* grid[3], int j, int k,
                     int ibase, int iter) {
  int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  int center = idx_map(k, j);

  float *u_new = grid[slot_new];
  float *u_cur = grid[slot_cur];
  float *u_old = grid[slot_old];

  for (int i = ibase; i < ibase + 16; ++i) {
    if (iter == 0) {
      u_new[center + i] = phi(i * seq_hx, j * seq_hy, k * seq_hz);
    } else if (i == 0 || i == N) {
      u_new[center + i] = 0.0f;
    } else {
      float laplacian_value = laplacian_bound(u_cur, center, j, k, i);
      float u_center = u_cur[center + i];
      update_u(u_new, u_old, iter, center, j, k, i,
               u_center, laplacian_value);
    }
  }
}
