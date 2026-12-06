"""Create 'statpipe': a small statistical C++ program with independent heavy stages
(OLS fit, bootstrap standard errors, Gibbs sampler, repeated k-fold cross-validation).
Stateless modules, deterministic output, so a parallel run must print exactly the same report.

usage: python examples/make_stat_project.py <dest> [scale]
"""
import os
import sys

F = {}
F["CMakeLists.txt"] = """cmake_minimum_required(VERSION 3.16)
project(statpipe CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
file(GLOB SRCS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_executable(app ${SRCS})
target_include_directories(app PRIVATE ${CMAKE_SOURCE_DIR}/src)
"""
# ---------------- core ----------------
F["src/rng.h"] = """#pragma once
#include <cstdint>
#include <random>
struct Rng {
  std::mt19937_64 g;
  std::normal_distribution<double> nd{0.0, 1.0};
  explicit Rng(uint64_t seed);
  double normal();
  uint64_t index(uint64_t n);
};
"""
F["src/rng.cpp"] = """#include "rng.h"
Rng::Rng(uint64_t seed) : g(seed) {}
double Rng::normal() { return nd(g); }
uint64_t Rng::index(uint64_t n) { return g() % n; }
"""
F["src/data.h"] = """#pragma once
#include <cstdint>
#include <vector>
struct Dataset {
  int n = 0, p = 0;
  std::vector<double> X;   // row-major n x p
  std::vector<double> y;
};
Dataset make_data(int n, int p, uint64_t seed);
"""
F["src/data.cpp"] = """#include "data.h"
#include "rng.h"
Dataset make_data(int n, int p, uint64_t seed) {
  Rng r(seed);
  Dataset d; d.n = n; d.p = p;
  d.X.resize((size_t)n * p); d.y.resize(n);
  std::vector<double> beta(p);
  for (int j = 0; j < p; ++j) beta[j] = ((j % 5) - 2) * 0.5;
  for (int i = 0; i < n; ++i) {
    double m = 0;
    for (int j = 0; j < p; ++j) { double v = r.normal(); d.X[(size_t)i * p + j] = v; m += v * beta[j]; }
    d.y[i] = m + r.normal();
  }
  return d;
}
"""
F["src/linalg.h"] = """#pragma once
#include <vector>
// solve A x = b for symmetric positive definite A (p x p, row-major), Cholesky
std::vector<double> solve_spd(std::vector<double> A, std::vector<double> b, int p);
"""
F["src/linalg.cpp"] = """#include "linalg.h"
#include <cmath>
std::vector<double> solve_spd(std::vector<double> A, std::vector<double> b, int p) {
  for (int j = 0; j < p; ++j) {
    double s = A[j * p + j];
    for (int k = 0; k < j; ++k) s -= A[j * p + k] * A[j * p + k];
    A[j * p + j] = std::sqrt(s);
    for (int i = j + 1; i < p; ++i) {
      double t = A[i * p + j];
      for (int k = 0; k < j; ++k) t -= A[i * p + k] * A[j * p + k];
      A[i * p + j] = t / A[j * p + j];
    }
  }
  for (int i = 0; i < p; ++i) { double t = b[i]; for (int k = 0; k < i; ++k) t -= A[i * p + k] * b[k]; b[i] = t / A[i * p + i]; }
  for (int i = p - 1; i >= 0; --i) { double t = b[i]; for (int k = i + 1; k < p; ++k) t -= A[k * p + i] * b[k]; b[i] = t / A[i * p + i]; }
  return b;
}
"""
F["src/ols.h"] = """#pragma once
#include <vector>
#include "data.h"
std::vector<double> fit_ols(const Dataset& d);
"""
F["src/ols.cpp"] = """#include "ols.h"
#include "linalg.h"
std::vector<double> fit_ols(const Dataset& d) {
  int p = d.p;
  std::vector<double> A((size_t)p * p, 0.0), b(p, 0.0);
  for (int i = 0; i < d.n; ++i) {
    const double* x = &d.X[(size_t)i * p];
    for (int j = 0; j < p; ++j) { b[j] += x[j] * d.y[i]; for (int k = 0; k <= j; ++k) A[j * p + k] += x[j] * x[k]; }
  }
  for (int j = 0; j < p; ++j) for (int k = j + 1; k < p; ++k) A[j * p + k] = A[k * p + j];
  return solve_spd(A, b, p);
}
"""
# ---------------- bootstrap branch ----------------
F["src/resample.h"] = """#pragma once
#include <cstdint>
#include "data.h"
Dataset resample(const Dataset& d, uint64_t seed);
"""
F["src/resample.cpp"] = """#include "resample.h"
#include "rng.h"
Dataset resample(const Dataset& d, uint64_t seed) {
  Rng r(seed);
  Dataset o; o.n = d.n; o.p = d.p; o.X.resize(d.X.size()); o.y.resize(d.n);
  for (int i = 0; i < d.n; ++i) {
    int s = (int)r.index(d.n);
    for (int j = 0; j < d.p; ++j) o.X[(size_t)i * d.p + j] = d.X[(size_t)s * d.p + j];
    o.y[i] = d.y[s];
  }
  return o;
}
"""
F["src/estimators.h"] = """#pragma once
#include <cstdint>
#include <vector>
#include "data.h"
std::vector<double> boot_coefs(const Dataset& d, uint64_t seed);
"""
F["src/estimators.cpp"] = """#include "estimators.h"
#include "ols.h"
#include "resample.h"
std::vector<double> boot_coefs(const Dataset& d, uint64_t seed) { return fit_ols(resample(d, seed)); }
"""
F["src/ci.h"] = """#pragma once
#include <vector>
std::vector<double> std_errors(const std::vector<std::vector<double>>& reps);
"""
F["src/ci.cpp"] = """#include "ci.h"
#include <cmath>
std::vector<double> std_errors(const std::vector<std::vector<double>>& reps) {
  size_t B = reps.size(), p = reps[0].size();
  std::vector<double> m(p, 0.0), s(p, 0.0);
  for (auto& r : reps) for (size_t j = 0; j < p; ++j) m[j] += r[j] / B;
  for (auto& r : reps) for (size_t j = 0; j < p; ++j) s[j] += (r[j] - m[j]) * (r[j] - m[j]) / (B - 1);
  for (size_t j = 0; j < p; ++j) s[j] = std::sqrt(s[j]);
  return s;
}
"""
F["src/bootrun.h"] = """#pragma once
#include <cstdint>
#include <vector>
#include "data.h"
std::vector<double> bootstrap_se(const Dataset& d, int B, uint64_t seed);
"""
F["src/bootrun.cpp"] = """#include "bootrun.h"
#include "ci.h"
#include "estimators.h"
std::vector<double> bootstrap_se(const Dataset& d, int B, uint64_t seed) {
  std::vector<std::vector<double>> reps;
  for (int b = 0; b < B; ++b) reps.push_back(boot_coefs(d, seed + b));
  return std_errors(reps);
}
"""
# ---------------- MCMC branch ----------------
F["src/priors.h"] = """#pragma once
struct Prior { double tau2; };
Prior default_prior();
"""
F["src/priors.cpp"] = """#include "priors.h"
Prior default_prior() { return Prior{100.0}; }
"""
F["src/sampler.h"] = """#pragma once
#include <vector>
#include "data.h"
#include "priors.h"
#include "rng.h"
// one Gibbs sweep over the coefficients (unit error variance); r holds the current residuals
void gibbs_sweep(const Dataset& d, const Prior& pr, const std::vector<double>& colsq,
                 std::vector<double>& b, std::vector<double>& r, Rng& rng);
"""
F["src/sampler.cpp"] = """#include "sampler.h"
#include <cmath>
void gibbs_sweep(const Dataset& d, const Prior& pr, const std::vector<double>& colsq,
                 std::vector<double>& b, std::vector<double>& r, Rng& rng) {
  int p = d.p;
  for (int j = 0; j < p; ++j) {
    double dot = 0;
    for (int i = 0; i < d.n; ++i) { double x = d.X[(size_t)i * p + j]; r[i] += x * b[j]; dot += x * r[i]; }
    double prec = colsq[j] + 1.0 / pr.tau2;
    b[j] = dot / prec + rng.normal() / std::sqrt(prec);
    for (int i = 0; i < d.n; ++i) r[i] -= d.X[(size_t)i * p + j] * b[j];
  }
}
"""
F["src/diagnostics.h"] = """#pragma once
#include <vector>
std::vector<double> posterior_mean(const std::vector<std::vector<double>>& draws, int burn);
"""
F["src/diagnostics.cpp"] = """#include "diagnostics.h"
std::vector<double> posterior_mean(const std::vector<std::vector<double>>& draws, int burn) {
  size_t p = draws[0].size(); std::vector<double> m(p, 0.0); int k = 0;
  for (size_t t = burn; t < draws.size(); ++t, ++k) for (size_t j = 0; j < p; ++j) m[j] += draws[t][j];
  for (size_t j = 0; j < p; ++j) m[j] /= k;
  return m;
}
"""
F["src/mcmcrun.h"] = """#pragma once
#include <cstdint>
#include <vector>
#include "data.h"
std::vector<double> run_gibbs(const Dataset& d, int iters, uint64_t seed);
"""
F["src/mcmcrun.cpp"] = """#include "mcmcrun.h"
#include "diagnostics.h"
#include "priors.h"
#include "sampler.h"
std::vector<double> run_gibbs(const Dataset& d, int iters, uint64_t seed) {
  Rng rng(seed); Prior pr = default_prior();
  std::vector<double> colsq(d.p, 0.0), b(d.p, 0.0), r(d.y);
  for (int i = 0; i < d.n; ++i) for (int j = 0; j < d.p; ++j) { double x = d.X[(size_t)i * d.p + j]; colsq[j] += x * x; }
  std::vector<std::vector<double>> draws;
  for (int t = 0; t < iters; ++t) { gibbs_sweep(d, pr, colsq, b, r, rng); draws.push_back(b); }
  return posterior_mean(draws, iters / 5);
}
"""
# ---------------- cross-validation branch ----------------
F["src/folds.h"] = """#pragma once
#include <cstdint>
#include <vector>
#include "data.h"
std::vector<int> assign_folds(int n, int k, uint64_t seed);
Dataset subset(const Dataset& d, const std::vector<int>& fold, int f, bool keep_fold);
"""
F["src/folds.cpp"] = """#include "folds.h"
#include "rng.h"
std::vector<int> assign_folds(int n, int k, uint64_t seed) {
  Rng r(seed); std::vector<int> f(n);
  for (int i = 0; i < n; ++i) f[i] = i % k;
  for (int i = n - 1; i > 0; --i) { int j = (int)r.index(i + 1); int t = f[i]; f[i] = f[j]; f[j] = t; }
  return f;
}
Dataset subset(const Dataset& d, const std::vector<int>& fold, int f, bool keep_fold) {
  Dataset o; o.p = d.p;
  for (int i = 0; i < d.n; ++i) if ((fold[i] == f) == keep_fold) {
    for (int j = 0; j < d.p; ++j) o.X.push_back(d.X[(size_t)i * d.p + j]);
    o.y.push_back(d.y[i]);
  }
  o.n = (int)o.y.size();
  return o;
}
"""
F["src/metrics.h"] = """#pragma once
#include <vector>
#include "data.h"
double rmse(const Dataset& test, const std::vector<double>& beta);
"""
F["src/metrics.cpp"] = """#include "metrics.h"
#include <cmath>
double rmse(const Dataset& t, const std::vector<double>& beta) {
  double s = 0;
  for (int i = 0; i < t.n; ++i) { double m = 0; for (int j = 0; j < t.p; ++j) m += t.X[(size_t)i * t.p + j] * beta[j]; s += (t.y[i] - m) * (t.y[i] - m); }
  return std::sqrt(s / t.n);
}
"""
F["src/cvrun.h"] = """#pragma once
#include <cstdint>
#include "data.h"
double kfold_cv(const Dataset& d, int k, int reps, uint64_t seed);
"""
F["src/cvrun.cpp"] = """#include "cvrun.h"
#include "folds.h"
#include "metrics.h"
#include "ols.h"
double kfold_cv(const Dataset& d, int k, int reps, uint64_t seed) {
  double tot = 0; int cnt = 0;
  for (int rep = 0; rep < reps; ++rep) {
    auto fold = assign_folds(d.n, k, seed + rep);
    for (int f = 0; f < k; ++f) {
      Dataset tr = subset(d, fold, f, false), te = subset(d, fold, f, true);
      tot += rmse(te, fit_ols(tr)); ++cnt;
    }
  }
  return tot / cnt;
}
"""
# ---------------- report + main ----------------
F["src/report.h"] = """#pragma once
#include <vector>
void print_report(const std::vector<double>& beta, const std::vector<double>& se,
                  const std::vector<double>& post, double cv_rmse);
"""
F["src/report.cpp"] = """#include "report.h"
#include <cstdio>
void print_report(const std::vector<double>& beta, const std::vector<double>& se,
                  const std::vector<double>& post, double cv_rmse) {
  for (size_t j = 0; j < beta.size() && j < 6; ++j)
    std::printf("beta[%zu] ols=%.4f se=%.4f gibbs=%.4f\\n", j, beta[j], se[j], post[j]);
  std::printf("cv_rmse=%.4f\\n", cv_rmse);
}
"""
F["src/main.cpp"] = """#include <cstdio>
#include "bootrun.h"
#include "cvrun.h"
#include "data.h"
#include "mcmcrun.h"
#include "ols.h"
#include "report.h"

int main() {
  auto ds = make_data(@N@, @P@, 1);
  auto beta = fit_ols(ds);
  auto se = bootstrap_se(ds, @B@, 11);
  auto post = run_gibbs(ds, @IT@, 22);
  auto cv = kfold_cv(ds, 10, @R@, 33);
  print_report(beta, se, post, cv);
  return 0;
}
"""


def make(dest, scale=1.0):
    sub = dict(N=str(int(3000)), P="40", B=str(int(500 * scale)), IT=str(int(2500 * scale)), R=str(max(1, int(14 * scale))))
    for rel, txt in F.items():
        for k, v in sub.items():
            txt = txt.replace("@%s@" % k, v)
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(txt)
    return dest


if __name__ == "__main__":
    make(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
