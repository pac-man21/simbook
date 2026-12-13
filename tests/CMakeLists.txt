# One executable per test file. Each prints what it measured and returns
# non-zero if any check failed.
foreach(test test_convergence test_integrators test_nbody test_fast_marching test_walk_on_spheres)
  add_executable(${test} ${test}.cpp)
  target_link_libraries(${test} PRIVATE simbook)
  add_test(NAME ${test} COMMAND ${test})
endforeach()
