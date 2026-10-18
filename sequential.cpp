#include <iostream>
#include <numbers>

constexpr float pi = 3.14159265358979323846f;

constexpr size_t N = 128;

constexpr float Lx = 1.0f;
constexpr float Ly = Lx;
constexpr float Lz = Lx;

constexpr float hx = Lx / N;
constexpr float hy = Ly / N;
constexpr float hz = Lz / N;

float grid[N][N][N];

float a_t(float t) {
  return pi * std::sqrt(9 / (Lx * Lx) + 4 / (Ly * Ly) + 4 / (Lz * Lz));
}

float u_analytical(float x, float y, float z, float t) {
  return std::sin(3 * pi / Lx * x) * std::sin(2 * pi / Ly * y) *
         std::sin(2 * pi / Lz * z) * cos(a_t(t) * t + 4 * pi);
}

int main() {
  std::cout << "Hello, world!" << std::endl;
}