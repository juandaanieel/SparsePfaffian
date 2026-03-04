cmake_minimum_required(VERSION 3.16)
project(python_sparse_pfaff LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)
find_package(Trilinos REQUIRED)

set(CONDA_PREFIX $ENV{CONDA_PREFIX})
if(NOT CONDA_PREFIX)
  message(FATAL_ERROR "CONDA_PREFIX not set; required to locate GKlib/METIS/ParMETIS/SuperLU_DIST")
endif()

find_library(GKLIB_LIB GKlib PATHS "${CONDA_PREFIX}/lib" NO_DEFAULT_PATH)
find_library(METIS_LIB metis PATHS "${CONDA_PREFIX}/lib" NO_DEFAULT_PATH)
find_library(PARMETIS_LIB parmetis PATHS "${CONDA_PREFIX}/lib" NO_DEFAULT_PATH)
find_library(SUPERLU_DIST_LIB superlu_dist PATHS "${CONDA_PREFIX}/lib" NO_DEFAULT_PATH)

if(NOT GKLIB_LIB OR NOT METIS_LIB OR NOT PARMETIS_LIB OR NOT SUPERLU_DIST_LIB)
  message(FATAL_ERROR "Missing required static libs in ${CONDA_PREFIX}/lib")
endif()

pybind11_add_module(_tacho
  cpp/tacho_pfaffian.cpp
)

# Trilinos include dirs and libs
include_directories(${Trilinos_INCLUDE_DIRS})
link_directories(${Trilinos_LIBRARY_DIRS})

# Some Trilinos builds require this
add_definitions(${Trilinos_DEFINITIONS})

# Link with Trilinos libraries (Tacho + dependencies)
# This can be heavy; adjust if your Trilinos config exports finer-grained targets.
target_link_libraries(_tacho PRIVATE
  Trilinos::all_selected_libs
  ${SUPERLU_DIST_LIB}
  ${PARMETIS_LIB}
  ${METIS_LIB}
  ${GKLIB_LIB}
)

if(APPLE)
  target_link_options(_tacho PRIVATE "-Wl,-force_load,${GKLIB_LIB}")
endif()

target_include_directories(_tacho PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)

# Place module under build/src for import convenience
set_target_properties(_tacho PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/src/pysparsepfaff
)
