cmake_minimum_required(VERSION 3.12)
project(CT_Reconstruction CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -fopenmp")

# Find MPI (required for OpenMPI HDF5)
find_package(MPI REQUIRED COMPONENTS CXX)

# Manual HDF5 detection for OpenMPI version
find_path(HDF5_INCLUDE_DIR 
    NAMES H5Cpp.h
    PATHS /usr/include/hdf5/openmpi /usr/include/hdf5 /usr/local/include
    NO_DEFAULT_PATH
)

find_library(HDF5_CPP_LIBRARY 
    NAMES hdf5_cpp
    PATHS /usr/lib/x86_64-linux-gnu/hdf5/openmpi /usr/lib/x86_64-linux-gnu /usr/local/lib
    NO_DEFAULT_PATH
)

find_library(HDF5_LIBRARY 
    NAMES hdf5
    PATHS /usr/lib/x86_64-linux-gnu/hdf5/openmpi /usr/lib/x86_64-linux-gnu /usr/local/lib
    NO_DEFAULT_PATH
)

find_library(HDF5_HL_CPP_LIBRARY 
    NAMES hdf5_hl_cpp
    PATHS /usr/lib/x86_64-linux-gnu/hdf5/openmpi /usr/lib/x86_64-linux-gnu /usr/local/lib
    NO_DEFAULT_PATH
)

find_library(HDF5_HL_LIBRARY 
    NAMES hdf5_hl
    PATHS /usr/lib/x86_64-linux-gnu/hdf5/openmpi /usr/lib/x86_64-linux-gnu /usr/local/lib
    NO_DEFAULT_PATH
)

if(NOT HDF5_INCLUDE_DIR OR NOT HDF5_LIBRARY OR NOT HDF5_CPP_LIBRARY)
    message(FATAL_ERROR "HDF5 not found! Include: ${HDF5_INCLUDE_DIR}, CPP lib: ${HDF5_CPP_LIBRARY}, C lib: ${HDF5_LIBRARY}")
endif()

message(STATUS "HDF5 Include: ${HDF5_INCLUDE_DIR}")
message(STATUS "HDF5 Libraries: ${HDF5_CPP_LIBRARY} ${HDF5_LIBRARY} ${HDF5_HL_CPP_LIBRARY} ${HDF5_HL_LIBRARY}")

# Include directories
include_directories(${HDF5_INCLUDE_DIR})
include_directories(${MPI_CXX_INCLUDE_DIRS})
include_directories(${CMAKE_SOURCE_DIR}/include)

# Find FFTW3
find_library(FFTW3F_LIBRARY NAMES fftw3f PATHS /usr/lib/x86_64-linux-gnu /usr/local/lib)
find_library(FFTW3F_THREADS_LIBRARY NAMES fftw3f_threads PATHS /usr/lib/x86_64-linux-gnu /usr/local/lib)
find_path(FFTW3_INCLUDE_DIR NAMES fftw3.h PATHS /usr/include /usr/local/include)

if(FFTW3F_LIBRARY AND FFTW3_INCLUDE_DIR)
    message(STATUS "FFTW3 found: ${FFTW3F_LIBRARY}")
    include_directories(${FFTW3_INCLUDE_DIR})
else()
    message(FATAL_ERROR "FFTW3 not found!")
endif()

# Main executable
add_executable(ct_reconstruction 
    src/ct_reconstruction.cpp
)

# Link libraries
target_link_libraries(ct_reconstruction 
    ${HDF5_CPP_LIBRARY}
    ${HDF5_HL_CPP_LIBRARY}
    ${HDF5_LIBRARY}
    ${HDF5_HL_LIBRARY}
    ${FFTW3F_LIBRARY}
    ${FFTW3F_THREADS_LIBRARY}
    MPI::MPI_CXX
    m
    gomp
    pthread
)

# Optional: Add debug flags
if(CMAKE_BUILD_TYPE MATCHES Debug)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -Wall -Wextra")
endif()
