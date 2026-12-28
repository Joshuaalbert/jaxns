// Canonical ADM equations in light-seconds, independently checked against
// reference.py (JAX autodifferentiation of the Hamiltonian).
#include <algorithm>
#include <cmath>
#include <cstring>

struct V {
  double x, y, z;
};
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator*(V a, double b) { return {a.x * b, a.y * b, a.z * b}; }
inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(V x) { return std::sqrt(dot(x, x)); }

inline V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V unit(V a) { return a * (1. / norm(a)); }
// Positions, canonical momenta, spins, transported beam meridian and clock offset.
struct Y {
  V x[3], p[3], s[3], e;
  double d;
};
struct Solver {
  double m[3];
  const double *w;
  Y rhs(const Y &a) const {
    Y f{};
    V u[3], om[3]{};
    double U[3]{}, v2[3];
    for (int i = 0; i < 3; i++) {
      u[i] = a.p[i] * (1 / m[i]);
      v2[i] = dot(u[i], u[i]);
      f.x[i] = u[i] * (1 - .5 * v2[i]);
      for (int j = 0; j < 3; j++)
        if (i != j)
          U[i] += m[j] / norm(a.x[i] - a.x[j]);
    }
    // Pair forces include both external potentials from the 1PN three-body term.
    for (int i = 0; i < 2; i++)
      for (int j = i + 1; j < 3; j++) {
        V r = a.x[i] - a.x[j];
        double q = 1 / norm(r), mi = m[i], mj = m[j];
        V n = r * q;
        double A = dot(u[i], n), B = dot(u[j], n);
        double b =
            -1 + .5 * (-3 * (v2[i] + v2[j]) + 7 * dot(u[i], u[j]) + 3 * A * B) + U[i] + U[j];
        V force = (n * b - (u[i] * B + u[j] * A) * .5) * (mi * mj * q * q);
        // Leading spin-orbit coupling. The same term sets the precession rates.
        V si = a.s[i] * mj, sj = a.s[j] * mi;
        V ui = u[i] * 1.5 - u[j] * 2, uj = u[i] * 2 - u[j] * 1.5;
        V hso = cross(ui, si) + cross(uj, sj);
        force = force + (n * (3 * dot(n, hso)) - hso) * (q * q * q);
        f.p[i] = f.p[i] + force;
        f.p[j] = f.p[j] - force;
        f.x[i] = f.x[i] + (u[j] * 7 + n * B - u[i] * 6) * (.5 * mj * q) +
                 cross(si * 1.5 + sj * 2, n) * (q * q / mi);
        f.x[j] = f.x[j] + (u[i] * 7 + n * A - u[j] * 6) * (.5 * mi * q) -
                 cross(si * 2 + sj * 1.5, n) * (q * q / mj);
        om[i] = om[i] + cross(n, ui) * (mj * q * q);
        om[j] = om[j] + cross(n, uj) * (mi * q * q);
      }
    for (int i = 0; i < 3; i++)
      f.s[i] = cross(om[i], a.s[i]);
    f.e = cross(om[0], a.e);
    f.d = -.5 * dot(f.x[0], f.x[0]) - U[0];
    return f;
  }
  Y step(const Y &y, double dt) const {
    // Buffer derivatives in scalar arrays for DOP853. Copy the object
    // representation explicitly to avoid aliasing arrays of structs as doubles.
    double k[12][31], initial[31], value[31];
    Y end;
    std::memcpy(initial, &y, sizeof y);
    for (int i = 0; i <= 12; i++) {
      double sum[31] = {};
      for (int j = 0; j < i; j++) {
        double b = w[12 * i + j];
        if (b == 0.)
          continue;
        const auto *f = k[j];
        for (int z = 0; z < 31; z++)
          sum[z] += b * f[z];
      }
      for (int z = 0; z < 31; z++)
        value[z] = initial[z] + dt * sum[z];
      std::memcpy(&end, value, sizeof end);
      if (i < 12) {
        const Y derivative = rhs(end);
        std::memcpy(k[i], &derivative, sizeof derivative);
      }
    }
    return end;
  }
  void measure(const Y &a, double *out) const {
    V v = rhs(a).x[0], s = unit(a.s[0]), n = {0, 0, 1};
    double g = 1. / sqrt(1 - dot(v, v));
    // Aberrated sightline and companion Shapiro delays toward +z.
    V k = unit(n + v * (g * g * v.z / (1 + g) - g));
    double d = 0;
    for (int i = 1; i < 3; i++) {
      V r = a.x[0] - a.x[i];
      d -= 2 * m[i] * log(norm(r) + r.z);
    }
    out[0] = a.d;
    out[1] = -a.x[0].z + d;
    out[2] = atan2(dot(k, cross(s, a.e)), dot(k, a.e)) / (2 * std::acos(-1.0));
    out[3] = std::acos(std::clamp(dot(k, s), -1., 1.));
    out[4] = v.z;
    for (int i = 0; i < 3; i++) {
      V x = a.x[i], q = unit(a.s[i]);
      int j = 5 + 3 * i;
      out[j] = x.x;
      out[j + 1] = x.y;
      out[j + 2] = x.z;
      out[j + 9] = q.x;
      out[j + 10] = q.y;
      out[j + 11] = q.z;
    }
    out[23] = v.x;
    out[24] = v.y;
    out[25] = a.e.x;
    out[26] = a.e.y;
    out[27] = a.e.z;
  }
};
static_assert(sizeof(Y) == 31 * sizeof(double));
extern "C" void solve(const double *m, const double *a, const double *w, const double *times,
                      int N, double h, double *out, double *dy) {
  Solver s = {{m[0], m[1], m[2]}, w};
  Y start;
  std::memcpy(&start, a, sizeof start);
  const Y derivative = s.rhs(start);
  std::memcpy(dy, &derivative, sizeof derivative);
  // Both legs start at the same epoch, independent of the visit order.
  for (int side : {-1, 1}) {
    Y y = start;
    double t = 0;
    for (int i = 0; i < N; i++) {
      int j = side < 0 ? N - 1 - i : i;
      if ((times[j] < 0) != (side < 0))
        continue;
      double d = times[j] - t;
      int steps = std::max(1, int(ceil(std::abs(d) / h)));
      for (int l = 0; l < steps; l++)
        y = s.step(y, d / steps);
      s.measure(y, out + 28 * j);
      t = times[j];
    }
  }
}
