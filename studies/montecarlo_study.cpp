// Measurements behind the walk-on-spheres figure.
//
//   wos_error.csv   error against the number of walks, in a disc and in a ball
//   wos_eps.csv     jumps per walk and systematic error against the stopping
//                   distance eps
//
// Usage: montecarlo_study OUTPUT_DIR

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "simbook/core/vec2.hpp"
#include "simbook/montecarlo/walk_on_spheres.hpp"

using namespace simbook;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: montecarlo_study OUTPUT_DIR\n";
    return 2;
  }
  const std::filesystem::path out = argv[1];
  std::filesystem::create_directories(out);

  // Two problems with known answers: x^2 - y^2 in the unit disc and the
  // potential of an outside point charge in the unit ball.
  auto disc = [](Vec2 p) { return 1 - norm(p); };
  auto ball = [](Vec3 p) { return 1 - norm(p); };
  auto saddle = [](Vec2 p) { return p.x * p.x - p.y * p.y; };
  auto charge = [](Vec3 p) { return 1 / norm(p - Vec3{2, 0.3, -1}); };
  const Vec2 at2{0.3, 0.4};
  const Vec3 at3{0.2, -0.3, 0.5};

  // Root-mean-square error over 400 independent repetitions, and next to it
  // the average of the standard errors the estimator itself reported. If the
  // estimator is honest the two agree.
  {
    std::ofstream f(out / "wos_error.csv");
    f << "walks,disc_error,disc_reported,ball_error,ball_reported\n";
    const int reps = 400;
    for (long walks = 100; walks <= 409600; walks *= 4) {
      double sq2 = 0, sq3 = 0, reported2 = 0, reported3 = 0;
      for (int rep = 0; rep < reps; ++rep) {
        const auto e2 = walk_on_spheres(at2, disc, saddle, walks, 1e-6, 100 + rep);
        const auto e3 = walk_on_spheres(at3, ball, charge, walks, 1e-6, 100 + rep);
        sq2 += std::pow(e2.value - saddle(at2), 2);
        sq3 += std::pow(e3.value - charge(at3), 2);
        reported2 += e2.standard_error;
        reported3 += e3.standard_error;
      }
      f << walks << ',' << std::sqrt(sq2 / reps) << ',' << reported2 / reps << ','
        << std::sqrt(sq3 / reps) << ',' << reported3 / reps << std::endl;
      std::cout << walks << " walks done" << std::endl;
    }
  }

  // The stopping distance. For the systematic error the boundary function is
  // the distance from the centre: exactly 1 on the true boundary, so whatever
  // the estimate falls short of 1 by is the error from stopping early, with
  // no statistical noise to speak of.
  {
    std::ofstream f(out / "wos_eps.csv");
    f << "eps,disc_jumps,ball_jumps,disc_shortfall,ball_shortfall\n";
    for (double eps = 0.1; eps > 5e-8; eps /= 10) {
      const auto e2 = walk_on_spheres(at2, disc, [](Vec2 p) { return norm(p); }, 400000, eps, 1);
      const auto e3 = walk_on_spheres(at3, ball, [](Vec3 p) { return norm(p); }, 400000, eps, 1);
      f << eps << ',' << e2.mean_steps << ',' << e3.mean_steps << ',' << 1 - e2.value << ','
        << 1 - e3.value << std::endl;
    }
  }

  std::cout << "wrote " << out.string() << "/wos_*.csv\n";
  return 0;
}
