#pragma once
// Convergence studies: run a method at several step sizes against a known
// answer and measure how fast the error shrinks.
//
// If a method has order p then error(h) ~ C * h^p, so on log-log axes the
// points lie on a straight line of slope p.

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace simbook {

struct ConvergenceResult {
  std::vector<double> h;      // step sizes, in the order they were run
  std::vector<double> error;  // error at each step size
  // order[i] is the order observed between runs i-1 and i; order[0] is NaN.
  std::vector<double> order;
  double fitted_order = 0.0;  // least-squares slope of log(error) against log(h)
};

// Order observed between two runs: p = log(e1 / e2) / log(h1 / h2).
inline double observed_order(double h1, double e1, double h2, double e2) {
  return std::log(e1 / e2) / std::log(h1 / h2);
}

// Least-squares slope of log(error) against log(h) over all runs.
inline double fit_order(const std::vector<double>& h, const std::vector<double>& error) {
  if (h.size() != error.size() || h.size() < 2) {
    throw std::invalid_argument("fit_order needs at least two (h, error) pairs");
  }
  const double n = static_cast<double>(h.size());
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    const double x = std::log(h[i]);
    const double y = std::log(error[i]);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

// Calls error_at(h) for each step size and collects the results.
// error_at must return a positive error against the known answer.
template <class ErrorAt>
ConvergenceResult convergence_study(const std::vector<double>& hs, ErrorAt&& error_at) {
  ConvergenceResult r;
  r.h = hs;
  for (std::size_t i = 0; i < hs.size(); ++i) {
    r.error.push_back(error_at(hs[i]));
    r.order.push_back(i == 0 ? std::nan("")
                             : observed_order(hs[i - 1], r.error[i - 1], hs[i], r.error[i]));
  }
  r.fitted_order = fit_order(r.h, r.error);
  return r;
}

// Step sizes h0, h0/2, h0/4, ... (count of them).
inline std::vector<double> halving_steps(double h0, int count) {
  std::vector<double> hs;
  for (int i = 0; i < count; ++i) hs.push_back(h0 / std::pow(2.0, i));
  return hs;
}

inline void print(const ConvergenceResult& r, const std::string& label, std::ostream& os = std::cout) {
  os << label << "\n" << std::setw(14) << "h" << std::setw(16) << "error" << std::setw(10) << "order\n";
  for (std::size_t i = 0; i < r.h.size(); ++i) {
    os << std::setw(14) << std::scientific << std::setprecision(3) << r.h[i]
       << std::setw(16) << r.error[i] << std::setw(9) << std::fixed << std::setprecision(2);
    if (i == 0) os << "-"; else os << r.order[i];
    os << "\n";
  }
  os << "  fitted order: " << std::fixed << std::setprecision(3) << r.fitted_order << "\n";
}

}  // namespace simbook
