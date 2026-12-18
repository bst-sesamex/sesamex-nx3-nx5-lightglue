cmake_minimum_required(VERSION 3.14)
project(lightglue CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── OpenCV ────────────────────────────────────────────────────────────────────
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Threads REQUIRED)

# ── Target platform ───────────────────────────────────────────────────────────
set(LIGHTGLUE_TARGET_SUFFIX "" CACHE STRING "Target suffix: a1000 or c1200")
if(LIGHTGLUE_TARGET_SUFFIX STREQUAL "a1000" OR
   LIGHTGLUE_TARGET_SUFFIX STREQUAL "c1200")
    set(LIGHTGLUE_TARGET_NAME "lightglue-${LIGHTGLUE_TARGET_SUFFIX}")
else()
    message(FATAL_ERROR
        "LIGHTGLUE_TARGET_SUFFIX is required: pass -DLIGHTGLUE_TARGET_SUFFIX=a1000|c1200 (or use build.sh a1000|c1200)")
endif()

# ── BSNN ─────────────────────────────────────────────────────────────────────
# usr/ holds the runtime headers and link library (refreshed from the BSNN
# release pack on runtime upgrades). v0.13.0 a1000/c1200 files are
# byte-identical, so one shared usr/ serves both targets. Link only resolves
# symbols (not in sysroot); no RPATH is set, the board dynamic linker loads
# the system libbsnnrt.so.0 at runtime.
set(BSNN_ROOT     "${CMAKE_SOURCE_DIR}/usr")
set(BSNN_INCLUDE  "${BSNN_ROOT}/include")
set(BSNN_LIB      "${BSNN_ROOT}/lib64/libbsnnrt.so")

add_executable(${LIGHTGLUE_TARGET_NAME}
    src/main.cpp
    src/lg_npu.cpp
    src/lg_feature.cpp
    src/lg_match.cpp
    src/lg_process.cpp
    src/lg_draw.cpp
)

target_include_directories(${LIGHTGLUE_TARGET_NAME} PRIVATE
    ${BSNN_INCLUDE}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${LIGHTGLUE_TARGET_NAME} PRIVATE
    ${BSNN_LIB}
    ${OpenCV_LIBS}
    Threads::Threads
)

# Ubuntu Jammy ARM64 SDKs store libblas.so.3 / liblapack.so.3 (indirectly
# required by OpenCV -> GDAL -> Armadillo/ARPACK/SuperLU) in subdirectories
# managed via update-alternatives. Pass -rpath-link so the cross-linker finds
# them at link time without embedding host RPATH into the target binary.
set(_SDK_SYSROOT "${CMAKE_SYSROOT}")
if(NOT _SDK_SYSROOT AND DEFINED ENV{SDKTARGETSYSROOT})
    set(_SDK_SYSROOT "$ENV{SDKTARGETSYSROOT}")
endif()
if(_SDK_SYSROOT)
    foreach(_rpath_dir
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/atlas"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/blas"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/lapack"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-pthread"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-serial"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu"
        "${_SDK_SYSROOT}/lib"
    )
        if(IS_DIRECTORY "${_rpath_dir}")
            target_link_options(${LIGHTGLUE_TARGET_NAME} PRIVATE
                "-Wl,-rpath-link,${_rpath_dir}"
            )
        endif()
    endforeach()
endif()

add_custom_command(TARGET ${LIGHTGLUE_TARGET_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_SOURCE_DIR}/../prebuild"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:${LIGHTGLUE_TARGET_NAME}>"
            "${CMAKE_SOURCE_DIR}/../prebuild/"
)
