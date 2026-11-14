cmake_minimum_required(VERSION 3.20)
project(tinyq VERSION 0.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(TQ_WERROR "Treat compiler warnings as errors" ON)
option(TQ_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
# Expected value of tq_has_dotprod() for this build. CI sets it to 1 on the
# aarch64 job, so a toolchain that silently drops -mcpu=cortex-a76 fails a test
# instead of producing a NEON-less binary that still looks green.
set(TQ_EXPECT_DOTPROD "" CACHE STRING "Expected dotprod support (0, 1, or empty to skip the check)")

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

add_library(tq STATIC
    engine/src/crc32.c
    engine/src/build_info.c
)
target_include_directories(tq PUBLIC engine/include)
target_compile_options(tq PRIVATE ${TQ_WARNINGS})

enable_testing()

function(tq_add_test name)
    add_executable(${name} tests/c/${name}.c)
    target_link_libraries(${name} PRIVATE tq)
    target_include_directories(${name} PRIVATE tests/c)
    target_compile_options(${name} PRIVATE ${TQ_WARNINGS})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

tq_add_test(test_crc32)
tq_add_test(test_build_info)
if(NOT TQ_EXPECT_DOTPROD STREQUAL "")
    target_compile_definitions(test_build_info PRIVATE TQ_EXPECT_DOTPROD=${TQ_EXPECT_DOTPROD})
endif()
