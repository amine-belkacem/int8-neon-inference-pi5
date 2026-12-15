cmake_minimum_required(VERSION 3.20)
project(tinyq VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(TQ_WERROR "Treat compiler warnings as errors" ON)
option(TQ_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TQ_TSAN "Build with ThreadSanitizer (data races between the pool threads)" OFF)
# Expected value of tq_has_dotprod() for this build. CI sets it to 1 on the
# aarch64 job, so a toolchain that silently drops -mcpu=cortex-a76 fails a test
# instead of producing a NEON-less binary that still looks green.
set(TQ_EXPECT_DOTPROD "" CACHE STRING "Expected dotprod support (0, 1, or empty to skip the check)")
# Per-layer test vectors written by scripts/gen_vectors.py. When empty, the
# layer-by-layer test is not registered (CI always sets it).
set(TQ_VECTORS "" CACHE FILEPATH "Per-layer golden vectors (scripts/gen_vectors.py)")
set(TQ_MODEL "${CMAKE_SOURCE_DIR}/models/cnn_scratch.tq" CACHE FILEPATH "model.tq used by the tests")
# scalar: plain C kernels (the baseline, any CPU). neon: NEON + SDOT kernels for
# conv, ReLU-requant and maxpool (AArch64 with the dot product extension only).
set(TQ_KERNELS "scalar" CACHE STRING "Kernels the engine runs: scalar or neon")
set_property(CACHE TQ_KERNELS PROPERTY STRINGS scalar neon)
if(NOT TQ_KERNELS MATCHES "^(scalar|neon)$")
    message(FATAL_ERROR "TQ_KERNELS must be scalar or neon, not '${TQ_KERNELS}'")
endif()
if(TQ_KERNELS STREQUAL "neon")
    add_compile_definitions(TQ_KERNELS_NEON=1)
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(TQ_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wstrict-prototypes)
    if(TQ_WERROR)
        list(APPEND TQ_WARNINGS -Werror)
    endif()
endif()

if(TQ_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()
if(TQ_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Inference code: no allocation allowed (checked by the no_alloc test below).
add_library(tq_core OBJECT
    engine/src/crc32.c
    engine/src/build_info.c
    engine/src/model.c
    engine/src/engine.c
    engine/src/kernels_scalar.c
    engine/src/pool.c
)
if(TQ_KERNELS STREQUAL "neon")
    target_sources(tq_core PRIVATE engine/src/kernels_neon.c)
endif()
target_include_directories(tq_core PUBLIC engine/include)
target_compile_options(tq_core PRIVATE ${TQ_WARNINGS})
set_target_properties(tq_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# file_io.c and pool_create.c allocate (load time only), so they stay out of tq_core.
add_library(tq STATIC $<TARGET_OBJECTS:tq_core> engine/src/file_io.c engine/src/pool_create.c)
target_include_directories(tq PUBLIC engine/include)
target_compile_options(tq PRIVATE ${TQ_WARNINGS})
target_link_libraries(tq PUBLIC Threads::Threads)

# Shared library for the Python benchmark (ctypes), same objects.
add_library(tq_shared SHARED $<TARGET_OBJECTS:tq_core> engine/src/file_io.c engine/src/pool_create.c)
target_include_directories(tq_shared PUBLIC engine/include)
target_compile_options(tq_shared PRIVATE ${TQ_WARNINGS})
target_link_libraries(tq_shared PRIVATE Threads::Threads)
set_target_properties(tq_shared PROPERTIES OUTPUT_NAME tinyq PREFIX "lib")

# Command-line runner: model + raw tiles -> per-op CRCs and logits.
add_executable(tq_run apps/tq_run.c)
target_link_libraries(tq_run PRIVATE tq)
target_compile_options(tq_run PRIVATE ${TQ_WARNINGS})

# Latency benchmark. The compile flags are recorded in every result it writes.
string(TOUPPER "${CMAKE_BUILD_TYPE}" TQ_BUILD_TYPE_UPPER)
string(STRIP "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${TQ_BUILD_TYPE_UPPER}}" TQ_FLAGS_STRING)
add_executable(tq_bench apps/tq_bench.c)
target_link_libraries(tq_bench PRIVATE tq)
target_compile_options(tq_bench PRIVATE ${TQ_WARNINGS})
target_compile_definitions(tq_bench PRIVATE
    "TQ_BUILD_FLAGS=\"${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION} ${TQ_FLAGS_STRING}\"")

enable_testing()

function(tq_add_test name)
    add_executable(${name} tests/c/${name}.c)
    target_link_libraries(${name} PRIVATE tq)
    target_include_directories(${name} PRIVATE tests/c)
    target_compile_options(${name} PRIVATE ${TQ_WARNINGS})
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

tq_add_test(test_crc32)
tq_add_test(test_build_info)
if(NOT TQ_EXPECT_DOTPROD STREQUAL "")
    target_compile_definitions(test_build_info PRIVATE TQ_EXPECT_DOTPROD=${TQ_EXPECT_DOTPROD})
endif()
tq_add_test(test_requant)
tq_add_test(test_kernels)
if(TQ_KERNELS STREQUAL "neon")
    tq_add_test(test_kernels_neon)
    # Peak SDOT throughput of one core: the ceiling every kernel is measured against.
    add_executable(sdot_peak apps/sdot_peak.c)
    target_compile_options(sdot_peak PRIVATE ${TQ_WARNINGS})
    add_test(NAME sdot_peak_smoke COMMAND sdot_peak ${CMAKE_BINARY_DIR}/sdot_peak_smoke.json 1000)
endif()
tq_add_test(test_model ${TQ_MODEL})
if(NOT TQ_VECTORS STREQUAL "")
    tq_add_test(test_vectors ${TQ_MODEL} ${TQ_VECTORS})
    # Smoke test of the benchmark binary on the raw tiles written next to the vectors.
    add_test(NAME bench_smoke
             COMMAND tq_bench ${TQ_MODEL} ${TQ_VECTORS}.tiles.bin ${CMAKE_BINARY_DIR}/bench_smoke.json 1 3 2)
endif()

# The inference objects must not call the allocator: nm lists their undefined
# symbols and the script fails on malloc/calloc/realloc/free.
if(CMAKE_NM)
    add_test(NAME no_alloc_in_inference
             COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} "-DOBJECTS=$<JOIN:$<TARGET_OBJECTS:tq_core>,|>"
                     -P ${CMAKE_SOURCE_DIR}/tests/c/check_no_alloc.cmake)
endif()
