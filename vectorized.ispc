const uniform float pi = 3.14159265358979323846f;

const uniform int N = 255;
const uniform int nElems = N + 1;
const uniform int K = 20;

const uniform float Lx = 1.0f;
const uniform float Ly = Lx;
const uniform float Lz = Lx;

const uniform float hx = Lx / N;
const uniform float hy = Ly / N;
const uniform float hz = Lz / N;
const uniform float h = hx;

const uniform float tau  = 0.9f * h / 1.73205080757f;
const uniform float tau2 = tau * tau;
const uniform float T    = tau * K;

inline uniform int idx_map(uniform int k, uniform int j) {
  return k * nElems * nElems + j * nElems;
}

float a_t(float t) {
  return pi * sqrt(9 / (Lx * Lx) + 4 / (Ly * Ly) + 4 / (Lz * Lz));
}

float u_analytical(float x, float y, float z, float t) {
  return sin(3 * pi / Lx * x) * sin(2 * pi / Ly * y) *
         sin(2 * pi / Lz * z) * cos(a_t(t) * t + 4 * pi);
}

float phi(float x, float y, float z) {
  return u_analytical(x, y, z, 0.0f);
}

inline void map_slots(uniform int iter,
                               uniform int &slot_new,
                               uniform int &slot_cur,
                               uniform int &slot_old) {
  slot_new = iter % 3;
  slot_cur = (iter + 2) % 3;
  slot_old = (iter + 1) % 3;
}

inline varying float laplacian(varying float u_x_prev, varying float u_center,
                               varying float u_x_next, varying float u_y_prev,
                               varying float u_y_next, varying float u_z_prev,
                               varying float u_z_next) {
  return (u_x_prev - 2.0f * u_center + u_x_next) / (hx * hx)
       + (u_y_prev - 2.0f * u_center + u_y_next) / (hy * hy)
       + (u_z_prev - 2.0f * u_center + u_z_next) / (hz * hz);
}

inline varying float laplacian_bound(const uniform float *uniform u_cur,
                                     uniform int center,
                                     uniform int j, uniform int k,
                                     varying int i) {
  uniform int j_prev = (j == 0) ? N : j - 1;
  uniform int j_next = (j == N) ? 0 : j + 1;
  uniform int k_prev = (k == 0) ? N : k - 1;
  uniform int k_next = (k == N) ? 0 : k + 1;

  varying int i_prev = (i == 0) ? N : i - 1;
  varying int i_next = (i == N) ? 0 : i + 1;

  varying float u_x_prev = u_cur[center + i_prev];
  varying float u_center = u_cur[center + i];
  varying float u_x_next = u_cur[center + i_next];
  varying float u_y_prev = u_cur[idx_map(k, j_prev) + i];
  varying float u_y_next = u_cur[idx_map(k, j_next) + i];
  varying float u_z_prev = u_cur[idx_map(k_prev, j) + i];
  varying float u_z_next = u_cur[idx_map(k_next, j) + i];

  return (u_x_prev - 2.0f * u_center + u_x_next) / (hx * hx)
       + (u_y_prev - 2.0f * u_center + u_y_next) / (hy * hy)
       + (u_z_prev - 2.0f * u_center + u_z_next) / (hz * hz);
}

inline void update_u(uniform float *uniform u_new,
                     uniform float *uniform u_old,
                     uniform int iter,
                     uniform int center,
                     uniform int j, uniform int k,
                     varying int i,
                     varying float u_center,
                     varying float laplacian_value) {
  if (iter == 0) {
    u_new[center + i] = phi(i * hx, j * hy, k * hz);
  } else if (iter == 1) {
    u_new[center + i] = u_center + tau2 / 2 * laplacian_value;
  } else {
    varying float u_old_at_center = u_old[center + i];
    u_new[center + i] = 2.0f * u_center - u_old_at_center
                      + tau2 * laplacian_value;
  }
}

export void compute_vectorized16_internal(uniform float *uniform grid[3],
                                          uniform int j, uniform int k,
                                          uniform int ibase, uniform int iter) {
  uniform int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  uniform int center     = idx_map(k, j);
  uniform int row_prev   = idx_map(k, j - 1);
  uniform int row_next   = idx_map(k, j + 1);
  uniform int plane_prev = idx_map(k - 1, j);
  uniform int plane_next = idx_map(k + 1, j);

  uniform float *uniform u_new = grid[slot_new];
  uniform float *uniform u_cur = grid[slot_cur];
  uniform float *uniform u_old = grid[slot_old];

  foreach (i = ibase ... ibase + 16) {
    varying float u_x_prev = u_cur[center + i - 1];
    varying float u_center = u_cur[center + i];
    varying float u_x_next = u_cur[center + i + 1];
    varying float u_y_prev = u_cur[row_prev + i];
    varying float u_y_next = u_cur[row_next + i];
    varying float u_z_prev = u_cur[plane_prev + i];
    varying float u_z_next = u_cur[plane_next + i];

    varying float laplacian_value =
        laplacian(u_x_prev, u_center, u_x_next,
                  u_y_prev, u_y_next, u_z_prev, u_z_next);

    update_u(u_new, u_old, iter, center, j, k, i,
             u_center, laplacian_value);
  }
}

export void compute_vectorized16_bound(uniform float *uniform grid[3],
                                       uniform int j, uniform int k,
                                       uniform int ibase, uniform int iter) {
  uniform int slot_new, slot_cur, slot_old;
  map_slots(iter, slot_new, slot_cur, slot_old);

  uniform int center = idx_map(k, j);

  uniform float *uniform u_new = grid[slot_new];
  uniform float *uniform u_cur = grid[slot_cur];
  uniform float *uniform u_old = grid[slot_old];

  foreach (i = ibase ... ibase + 16) {
    if (iter == 0) {
      u_new[center + i] = phi(i * hx, j * hy, k * hz);
    } else if (i == 0 || i == N) {
      u_new[center + i] = 0.0f;
    } else {
      varying float laplacian_value = laplacian_bound(u_cur, center, j, k, i);
      varying float u_center = u_cur[center + i];
      update_u(u_new, u_old, iter, center, j, k, i,
               u_center, laplacian_value);
    }
  }
}