# ============================================================================
#  MCKL/example/integration/CMakeLists.txt
# ----------------------------------------------------------------------------
#  Minimal numerical integration driver (integrate x^2 on [0,1]) for
#  apples-to-apples benchmarking with MonteCarloSimulator using std::mt19937_64.
# ============================================================================

project(MCKLExample-integration CXX)

mckl_add_example(integration)

add_executable(random_integration_mt19937_64 src/integration_mt19937_64.cpp)
mckl_link_target(random_integration_mt19937_64)
add_dependencies(integration random_integration_mt19937_64)
