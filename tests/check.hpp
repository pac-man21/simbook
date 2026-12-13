#pragma once
// A deliberately tiny test helper: no dependency to download.
// Use CHECK / CHECK_NEAR in main(), then `return simbook_test::failures();`.

#include <cmath>
#include <iostream>

namespace simbook_test {

inline int& failure_count() {
  static int n = 0;
  return n;
}

inline int failures() {
  if (failure_count() == 0) std::cout << "all checks passed\n";
  else std::cout << failure_count() << " check(s) FAILED\n";
  return failure_count() == 0 ? 0 : 1;
}

}  // namespace simbook_test

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      ++simbook_test::failure_count();                                           \
      std::cout << __FILE__ << ":" << __LINE__ << ": FAILED " #cond "\n";        \
    }                                                                            \
  } while (0)

#define CHECK_NEAR(value, expected, tol)                                         \
  do {                                                                           \
    const double v_ = (value), e_ = (expected), t_ = (tol);                      \
    if (!(std::abs(v_ - e_) <= t_)) {                                            \
      ++simbook_test::failure_count();                                           \
      std::cout << __FILE__ << ":" << __LINE__ << ": FAILED " #value " = " << v_ \
                << ", expected " << e_ << " +/- " << t_ << "\n";                 \
    }                                                                            \
  } while (0)
