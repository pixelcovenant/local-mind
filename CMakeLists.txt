cmake_minimum_required(VERSION 3.28)
project(LocalMind VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LOCALMIND_SANITIZE "Build non-LibTorch targets with address and undefined-behaviour sanitizers" OFF)
set(LOCALMIND_LIBTORCH "${CMAKE_SOURCE_DIR}/.tools/libtorch" CACHE PATH "Unpacked LibTorch folder")

# Compiler warnings are errors (outline PART 6, rule 14).
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror)

# The sanitizers are not used on LibTorch targets: LibTorch's CUDA libraries
# are not built for them and abort under the address sanitizer.
function(add_sanitizers target)
  if(LOCALMIND_SANITIZE)
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()

configure_file(app/version.h.in ${CMAKE_BINARY_DIR}/generated/version.h)

find_package(Threads REQUIRED)

add_library(localmind_tools STATIC tools/latency_stats.cpp)
target_include_directories(localmind_tools PUBLIC ${CMAKE_SOURCE_DIR})
add_sanitizers(localmind_tools)

add_executable(localmind app/main.cpp)
target_include_directories(localmind PRIVATE ${CMAKE_BINARY_DIR}/generated)
add_sanitizers(localmind)

add_executable(ssd_bench tools/ssd_bench.cpp)
target_link_libraries(ssd_bench PRIVATE localmind_tools Threads::Threads)
add_sanitizers(ssd_bench)

# Readers for the progress window (plain C++, tested by unit_tests).
add_library(localmind_run_status STATIC monitor/run_status.cpp)
target_include_directories(localmind_run_status PUBLIC ${CMAKE_SOURCE_DIR})
add_sanitizers(localmind_run_status)

# The progress window: Qt 6 Widgets, already installed with KDE (owner
# approved 2026-12-12). Built only where Qt 6 is found.
find_package(Qt6 COMPONENTS Widgets QUIET)
if(Qt6Widgets_FOUND)
  add_executable(localmind_monitor monitor/monitor_main.cpp monitor/monitor_window.cpp monitor/score_graph.cpp)
  target_link_libraries(localmind_monitor PRIVATE localmind_run_status Qt6::Widgets)
endif()

# The design contest (docs/CONTEST.md): every file in contest/designs/ is one
# competing design, built into one bench. No LibTorch: designs run on the CPU.
file(GLOB CONTEST_DESIGNS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/contest/designs/*.cpp)
add_executable(contest_bench contest/bench_main.cpp ${CONTEST_DESIGNS})
target_include_directories(contest_bench PRIVATE ${CMAKE_SOURCE_DIR})
add_sanitizers(contest_bench)

enable_testing()
add_executable(unit_tests tests/unit_tests.cpp tests/latency_stats_test.cpp tests/run_status_test.cpp)
target_link_libraries(unit_tests PRIVATE localmind_tools localmind_run_status)
add_sanitizers(unit_tests)
add_test(NAME unit_tests COMMAND unit_tests)
add_test(NAME version_runs COMMAND localmind --version)
set_tests_properties(version_runs PROPERTIES PASS_REGULAR_EXPRESSION "Local Mind 0\\.1\\.0")

# --- The Paged Memory Model (needs LibTorch, approved by the owner 2026-12-12) ---
if(EXISTS "${LOCALMIND_LIBTORCH}/lib/libtorch.so")
  # LibTorch is linked directly instead of through its CMake package: the
  # package looks for a CUDA compiler, which is not installed and is not needed
  # because Local Mind has no GPU code of its own. The CUDA libraries LibTorch
  # needs are inside its lib folder.
  add_library(libtorch_imported INTERFACE)
  target_include_directories(libtorch_imported SYSTEM INTERFACE
    "${LOCALMIND_LIBTORCH}/include"
    "${LOCALMIND_LIBTORCH}/include/torch/csrc/api/include")
  target_link_directories(libtorch_imported INTERFACE "${LOCALMIND_LIBTORCH}/lib")
  # --no-as-needed keeps torch_cuda linked even though nothing names it
  # directly; without it the CUDA device is not registered.
  target_link_options(libtorch_imported INTERFACE
    "-Wl,--no-as-needed" "-Wl,-rpath,${LOCALMIND_LIBTORCH}/lib")
  target_link_libraries(libtorch_imported INTERFACE torch torch_cuda torch_cpu c10_cuda c10 Threads::Threads)

  add_library(pmm STATIC
    mind/settings.cpp
    mind/device.cpp
    mind/byte_data.cpp
    mind/pmm_model.cpp
    mind/page_store.cpp
    mind/ternary_kernel.cpp
    mind/chat_engine.cpp
    mind/cpu_math.cpp
    mind/loss_scaler.cpp
    mind/hand_set_start.cpp
    mind/sparse_adagrad.cpp
    mind/checkpoint.cpp
    mind/generation.cpp
    mind/trainer.cpp)
  target_include_directories(pmm PUBLIC ${CMAKE_SOURCE_DIR})
  target_link_libraries(pmm PUBLIC libtorch_imported uring)

  add_executable(pmm_train mind/train_main.cpp)
  target_link_libraries(pmm_train PRIVATE pmm)

  add_executable(pmm_chat mind/chat_main.cpp)
  target_link_libraries(pmm_chat PRIVATE pmm)

  add_executable(pmm_puzzles mind/puzzle_main.cpp)
  target_link_libraries(pmm_puzzles PRIVATE pmm)

  add_executable(pmm_tests tests/unit_tests.cpp tests/pmm_tests.cpp)
  target_link_libraries(pmm_tests PRIVATE pmm)
  add_test(NAME pmm_tests COMMAND pmm_tests)
else()
  message(STATUS "LibTorch not found in ${LOCALMIND_LIBTORCH}: the PMM targets are not built")
endif()
