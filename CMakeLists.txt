# One shared library for Python (ctypes): the humanoid physics and the DeepMimic and AMP tasks (src/), and the mmp_ppo learner
# with its AMP discriminator, compiled from the bullet4 submodule (third_party/bullet4/extras/mmp_ppo) with CUTLASS
# (third_party/cutlass). Needs an NVIDIA GPU and the CUDA toolkit: Linux or Windows.
#
#   git submodule update --init --recursive
#   cmake -B build && cmake --build build --config Release -j
cmake_minimum_required(VERSION 3.24)
if(APPLE)
  message(FATAL_ERROR "mmp_mimickit trains on NVIDIA GPUs with CUDA (Linux, Windows); macOS has no CUDA.")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES native)  # (the GPUs of this machine; e.g. -DCMAKE_CUDA_ARCHITECTURES=89 or 120 to choose)
endif()
project(mmp_mimickit LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(CUDAToolkit REQUIRED)

set(MMP_PPO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bullet4/extras/mmp_ppo" CACHE PATH "bullet4's extras/mmp_ppo")
set(CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass" CACHE PATH "a CUTLASS 4.x checkout")
foreach(f "${MMP_PPO_DIR}/src/MMP_PPO.cu" "${CUTLASS_DIR}/include/cutlass/cutlass.h")
  if(NOT EXISTS "${f}")
    message(FATAL_ERROR "${f} not found: git submodule update --init --recursive")
  endif()
endforeach()

set(PPO "${MMP_PPO_DIR}/src/MMP_PPO.cu")
add_library(mmp_mimickit SHARED src/mimic_step.cu src/mimic_train.cu src/amp_step.cu src/amp_train.cu "${PPO}")
target_include_directories(mmp_mimickit PRIVATE src "${MMP_PPO_DIR}/include")
target_compile_options(mmp_mimickit PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcudafe --diag_suppress=177>)
# the learner: CUTLASS's BF16 GEMMs with fused epilogues, ReLU hidden layers (MimicKit's networks; the AMP gradient penalty needs ReLU)
set_source_files_properties("${PPO}" PROPERTIES COMPILE_DEFINITIONS "MMP_PPO_CUTLASS;MMP_PPO_RELU" INCLUDE_DIRECTORIES "${CUTLASS_DIR}/include"
                            COMPILE_OPTIONS "--expt-relaxed-constexpr;--diag-suppress=20012")
# the physics and tasks: fast math (as the specialized kernels were tuned and tested)
set_source_files_properties(src/mimic_step.cu src/amp_step.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
target_link_libraries(mmp_mimickit PRIVATE CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS})
set_target_properties(mmp_mimickit PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
                      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
