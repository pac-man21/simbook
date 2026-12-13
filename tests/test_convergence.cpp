// Checks the convergence harness itself on a case where the order is known:
// finite-difference approximations to the derivative of sin(x) at x = 1.
//   forward difference  (f(x+h) - f(x)) / h          -> order 1
//   central difference  (f(x+h) - f(x-h)) / (2h)     -> order 2

#include <cmath>

#include "check.hpp"
#include "simbook/core/convergence.hpp"

int main() {
  using namespace simbook;
  const double x = 1.0;
  const double exact = std::cos(x);
  const auto hs = halving_steps(0.1, 6);

  const auto forward = convergence_study(hs, [&](double h) {
    return std::abs((std::sin(x + h) - std::sin(x)) / h - exact);
  });
  const auto central = convergence_study(hs, [&](double h) {
    return std::abs((std::sin(x + h) - std::sin(x - h)) / (2 * h) - exact);
  });

  print(forward, "forward difference");
  print(central, "central difference");

  CHECK_NEAR(forward.fitted_order, 1.0, 0.05);
  CHECK_NEAR(central.fitted_order, 2.0, 0.05);
  CHECK_NEAR(forward.order.back(), 1.0, 0.02);
  CHECK_NEAR(central.order.back(), 2.0, 0.02);

  // The helpers on exact power laws.
  CHECK_NEAR(observed_order(0.1, 1e-2, 0.05, 2.5e-3), 2.0, 1e-12);
  CHECK_NEAR(fit_order({0.1, 0.01, 0.001}, {1e-3, 1e-6, 1e-9}), 3.0, 1e-12);

  return simbook_test::failures();
}
