# ============================================================================
#  MCKL/example/pi/CMakeLists.txt
# ----------------------------------------------------------------------------
#  Minimal pi estimator for apples-to-apples benchmarking with
#  MonteCarloSimulator using std::mt19937_64.
# ============================================================================

project(MCKLExample-pi CXX)

mckl_add_example(pi)

add_executable(random_pi_mt19937_64 src/pi_mt19937_64.cpp)
mckl_link_target(random_pi_mt19937_64)
add_dependencies(pi random_pi_mt19937_64)
