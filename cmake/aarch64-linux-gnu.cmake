# Cross-compilation from an x86-64 Linux host to the Raspberry Pi 5 (Cortex-A76).
# Used by CI; tests then run under qemu-user, which checks correctness only.
# Timings always come from the real Pi.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)

# -mcpu=cortex-a76 enables the dotprod extension (SDOT/UDOT) the engine relies on.
set(CMAKE_C_FLAGS_INIT "-mcpu=cortex-a76")

set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

# QEMU's default "max" CPU model implements dotprod, so SDOT code runs under it.
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-aarch64;-L;/usr/aarch64-linux-gnu)
