cmake_minimum_required(VERSION 3.16)
project(multiview_hand_intent CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# No -ffast-math: the study reproduces from these results, so floating-point order is part of the contract.
add_compile_options(-Wall -Wextra -Wpedantic -O2 -fno-fast-math)

add_library(mhi SHARED cpp/src/mhi.cpp)
target_include_directories(mhi PUBLIC cpp/include)

add_executable(mhi_tests cpp/tests/test_core.cpp)
target_link_libraries(mhi_tests mhi)

add_executable(mhi_bench cpp/bench/bench.cpp)
target_link_libraries(mhi_bench mhi)

enable_testing()
add_test(NAME core COMMAND mhi_tests)
