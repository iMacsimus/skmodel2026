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

export void compute_vectorized16_internal(uniform float *uniform grid[3],
                                    uniform int j, uniform int k,
                                    uniform int ibase, uniform int iter) {
  uniform int idx_next = iter % 3;
  uniform int idx_n    = (iter + 2) % 3;
  uniform int idx_n_1  = (iter + 1) % 3;
  uniform int c        = idx_map(k, j);
  uniform int jm       = idx_map(k, j - 1);
  uniform int jp       = idx_map(k, j + 1);
  uniform int km       = idx_map(k - 1, j);
  uniform int kp       = idx_map(k + 1, j);

  uniform float *uniform u_next = grid[idx_next];
  uniform float *uniform u_n    = grid[idx_n];
  uniform float *uniform u_n_1  = grid[idx_n_1];

  foreach (i = ibase ... ibase + 16) {
    varying float u_cm = u_n[c + i - 1];
    varying float u_c0 = u_n[c + i];
    varying float u_cp = u_n[c + i + 1];
    varying float u_jm = u_n[jm + i];
    varying float u_jp = u_n[jp + i];
    varying float u_km = u_n[km + i];
    varying float u_kp = u_n[kp + i];

    varying float lap = (u_cm - 2.0f * u_c0 + u_cp) / (hx * hx)
                      + (u_jm - 2.0f * u_c0 + u_jp) / (hy * hy)
                      + (u_km - 2.0f * u_c0 + u_kp) / (hz * hz);

    if (iter == 0) {
      u_next[c + i] = phi(i * hx, j * hy, k * hz);
    } else if (iter == 1) {
      u_next[c + i] = u_c0 + tau2 / 2 * lap;
    } else {
      varying float u_n1 = u_n_1[c + i];
      u_next[c + i] = 2.0f * u_c0 - u_n1 + tau2 * lap;
    }
  }
}

export void compute_vectorized16_bound(uniform float *uniform grid[3],
                                    uniform int j, uniform int k,
                                    uniform int ibase, uniform int iter) {
  uniform int idx_next = iter % 3;
  uniform int idx_n    = (iter + 2) % 3;
  uniform int idx_n_1  = (iter + 1) % 3;
  uniform int c        = idx_map(k, j);
  uniform int jm       = idx_map(k, j - 1);
  uniform int jp       = idx_map(k, j + 1);
  uniform int km       = idx_map(k - 1, j);
  uniform int kp       = idx_map(k + 1, j);

  uniform float *uniform u_next = grid[idx_next];
  uniform float *uniform u_n    = grid[idx_n];
  uniform float *uniform u_n_1  = grid[idx_n_1];

  foreach (i = ibase ... ibase + 16) {
    if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N) {
      if (iter == 0) {
        u_next[c + i] = phi(i * hx, j * hy, k * hz);
      } else if (i == 0 || i == N) {
        u_next[c + i] = 0.0f;
      } else {
        uniform int jprev = (j == 0) ? N : j - 1;
        uniform int jnext = (j == N) ? 0 : j + 1;
        uniform int kprev = (k == 0) ? N : k - 1;
        uniform int knext = (k == N) ? 0 : k + 1;

        varying int iprev = (i == 0) ? N : i - 1;
        varying int inext = (i == N) ? 0 : i + 1;

        varying float u_cm = u_n[c + iprev];
        varying float u_c0 = u_n[c + i];
        varying float u_cp = u_n[c + inext];
        varying float u_jm = u_n[idx_map(k, jprev) + i];
        varying float u_jp = u_n[idx_map(k, jnext) + i];
        varying float u_km = u_n[idx_map(kprev, j) + i];
        varying float u_kp = u_n[idx_map(knext, j) + i];

        varying float lap = (u_cm - 2.0f * u_c0 + u_cp) / (hx * hx)
                          + (u_jm - 2.0f * u_c0 + u_jp) / (hy * hy)
                          + (u_km - 2.0f * u_c0 + u_kp) / (hz * hz);

        if (iter == 1) {
          u_next[c + i] = u_c0 + tau2 / 2 * lap;
        } else {
          varying float u_n1 = u_n_1[c + i];
          u_next[c + i] = 2.0f * u_c0 - u_n1 + tau2 * lap;
        }
      }
    } else {
      varying float u_cm = u_n[c + i - 1];
      varying float u_c0 = u_n[c + i];
      varying float u_cp = u_n[c + i + 1];
      varying float u_jm = u_n[jm + i];
      varying float u_jp = u_n[jp + i];
      varying float u_km = u_n[km + i];
      varying float u_kp = u_n[kp + i];

      varying float lap = (u_cm - 2.0f * u_c0 + u_cp) / (hx * hx)
                        + (u_jm - 2.0f * u_c0 + u_jp) / (hy * hy)
                        + (u_km - 2.0f * u_c0 + u_kp) / (hz * hz);

      if (iter == 0) {
        u_next[c + i] = phi(i * hx, j * hy, k * hz);
      } else if (iter == 1) {
        u_next[c + i] = u_c0 + tau2 / 2 * lap;
      } else {
        varying float u_n1 = u_n_1[c + i];
        u_next[c + i] = 2.0f * u_c0 - u_n1 + tau2 * lap;
      }
    }
  }
}