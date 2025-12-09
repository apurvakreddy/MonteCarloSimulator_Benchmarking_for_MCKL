# ============================================================================
#  MCKL/example/option_pricing/CMakeLists.txt
# ----------------------------------------------------------------------------
#  Minimal European call pricing driver for apples-to-apples benchmarking with
#  MonteCarloSimulator using std::mt19937_64.
# ============================================================================

project(MCKLExample-option_pricing CXX)

mckl_add_example(option_pricing)

add_executable(random_option_mt19937_64 src/option_mt19937_64.cpp)
mckl_link_target(random_option_mt19937_64)
add_dependencies(option_pricing random_option_mt19937_64)
