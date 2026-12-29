cmake_minimum_required(VERSION 3.22)
project(radpy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RADPY_IMC_WF64 "Use 64-bit floats for the work type of the transport kernel" OFF)

find_package(Kokkos REQUIRED)
find_package(Threads REQUIRED)

set(RADPY_SOURCES
  src/common/exec_space.cpp
  src/atomic/partition.cpp
  src/atomic/electron_density.cpp
  src/atomic/nlte_line_rates.cpp
  src/atomic/nlte_stage_solve.cpp
  src/atomic/nlte_spencer_fano.cpp
  src/opacity/sobolev.cpp
  src/transport/imc_api.cpp
  src/transport/imc_line_tables.cpp
  src/transport/ddmc_api.cpp
  src/state/temperature.cpp)

# Kokkos permits one runtime in a process, so all kernels are in one library.
# The ctypes interfaces load the library from the package (radpy/kokkos/lib)
add_library(radpy SHARED ${RADPY_SOURCES})
set(RADPY_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib" CACHE PATH "Output directory of libradpy.so")
set_target_properties(radpy PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${RADPY_LIB_DIR}")
target_include_directories(radpy PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/common
  ${CMAKE_CURRENT_SOURCE_DIR}/src/transport)
if(RADPY_IMC_WF64)
  target_compile_definitions(radpy PRIVATE RADPY_IMC_WF64=1)
endif()
target_link_libraries(radpy PRIVATE Kokkos::kokkos Threads::Threads)
