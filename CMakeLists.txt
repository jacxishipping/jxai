cmake_minimum_required(VERSION 3.20)
project(moe_stream_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Static CRT on MSVC so the published .exe zip does not require a separate
# Visual C++ Redistributable install for most users.
if (MSVC)
    cmake_policy(SET CMP0091 NEW)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    # windows.h defines min/max macros that break std::min / std::max.
    # CRT_SECURE_NO_WARNINGS silences getenv/sscanf deprecation noise.
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()

include_directories(include)

set(ENTRY_SOURCES src/main_entry.cpp)

set(SOURCES
    src/quant.cpp
    src/gguf.cpp
    src/tokenizer.cpp
    src/tier.cpp
    src/pilot_io.cpp
    src/kv_cache.cpp
    src/transformer.cpp
    src/diffusion.cpp
    src/model_forge.cpp
    src/model_pull.cpp
    src/vulkan_backend.cpp
    src/llama_bridge.cpp
    src/server.cpp
    src/main.cpp
)

if (MSVC)
    add_library(moe_windows_entry OBJECT src/isa_guard.cpp src/windows_cpu_probe.cpp src/windows_isa_guard.cpp)
    target_include_directories(moe_windows_entry PRIVATE include)
    target_compile_options(moe_windows_entry PRIVATE $<$<NOT:$<CONFIG:Debug>>:/O2> /W3 /utf-8 /arch:SSE2 /GS- /GL-)
    add_executable(moe_engine ${SOURCES} ${ENTRY_SOURCES} $<TARGET_OBJECTS:moe_windows_entry>)
    target_compile_definitions(moe_engine PRIVATE MOE_WINDOWS_ISA_GUARD)
    target_link_options(moe_engine PRIVATE /ENTRY:moe_windows_startup)
else()
    add_executable(moe_engine ${SOURCES} ${ENTRY_SOURCES})
endif()

include(CTest)
if (BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(pilot_io_tests tests/pilot_io_tests.cpp src/pilot_io.cpp)
    target_compile_definitions(pilot_io_tests PRIVATE MOE_IO_TESTING)
    target_link_libraries(pilot_io_tests PRIVATE Threads::Threads)
    if (MSVC)
        target_compile_options(pilot_io_tests PRIVATE /W4 /EHsc /utf-8)
    else()
        target_compile_options(pilot_io_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME pilot_io_lifecycle COMMAND pilot_io_tests)
    set_tests_properties(pilot_io_lifecycle PROPERTIES TIMEOUT 60)

    add_executable(isa_guard_tests tests/isa_guard_tests.cpp src/isa_guard.cpp)
    target_include_directories(isa_guard_tests PRIVATE include)
    if (MSVC)
        target_compile_options(isa_guard_tests PRIVATE /W4 /EHsc /utf-8)
    else()
        target_compile_options(isa_guard_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME isa_guard_features COMMAND isa_guard_tests)
    set_tests_properties(isa_guard_features PROPERTIES TIMEOUT 10)

    add_executable(verification_contract_tests tests/verification_contract_tests.cpp ${ENTRY_SOURCES})
    target_include_directories(verification_contract_tests PRIVATE include)
    if (MSVC)
        target_compile_options(verification_contract_tests PRIVATE /W3 /EHsc /utf-8)
    else()
        target_compile_options(verification_contract_tests PRIVATE -Wall -Wextra)
    endif()
    if (WIN32)
        target_link_libraries(verification_contract_tests PRIVATE shell32)
    endif()
    add_test(NAME native_verification_contract
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXECUTABLE=$<TARGET_FILE:verification_contract_tests>
            -P ${CMAKE_SOURCE_DIR}/tests/verify_native_verification.cmake)
    set_tests_properties(native_verification_contract PROPERTIES TIMEOUT 25)

    add_executable(tier_routing_tests tests/tier_routing_tests.cpp src/tier.cpp)
    target_include_directories(tier_routing_tests PRIVATE include)
    target_link_libraries(tier_routing_tests PRIVATE Threads::Threads)
    if (MSVC)
        target_compile_options(tier_routing_tests PRIVATE /W4 /EHsc /utf-8)
    else()
        target_compile_options(tier_routing_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME moe_routing COMMAND tier_routing_tests)
    set_tests_properties(moe_routing PROPERTIES TIMEOUT 15)

    set(INFERENCE_TEST_SOURCES ${SOURCES})
    add_executable(inference_scheduler_tests tests/inference_scheduler_tests.cpp)
    target_link_libraries(inference_scheduler_tests PRIVATE Threads::Threads)
    if (MSVC)
        target_compile_options(inference_scheduler_tests PRIVATE /W4 /EHsc /utf-8)
    else()
        target_compile_options(inference_scheduler_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME inference_scheduler COMMAND inference_scheduler_tests)
    set_tests_properties(inference_scheduler PROPERTIES TIMEOUT 45)

    list(REMOVE_ITEM INFERENCE_TEST_SOURCES src/main.cpp)
    add_executable(inference_cancellation_tests tests/inference_cancellation_tests.cpp ${INFERENCE_TEST_SOURCES} ${ENTRY_SOURCES})
    target_compile_definitions(inference_cancellation_tests PRIVATE MOE_IO_TESTING MOE_INFERENCE_TESTING)
    target_link_libraries(inference_cancellation_tests PRIVATE Threads::Threads)
    if (MSVC)
        target_sources(inference_cancellation_tests PRIVATE $<TARGET_OBJECTS:moe_windows_entry>)
        target_compile_definitions(inference_cancellation_tests PRIVATE MOE_WINDOWS_ISA_GUARD)
        target_compile_options(inference_cancellation_tests PRIVATE $<$<NOT:$<CONFIG:Debug>>:/O2> /arch:AVX2 /W3 /EHsc /openmp /utf-8)
        target_link_options(inference_cancellation_tests PRIVATE /ENTRY:moe_windows_startup)
        target_link_libraries(inference_cancellation_tests PRIVATE ws2_32 wininet shell32)
    else()
        target_compile_options(inference_cancellation_tests PRIVATE -O3 -fopenmp -Wall -Wextra)
        if (WIN32)
            target_link_libraries(inference_cancellation_tests PRIVATE ws2_32 wininet shell32 -fopenmp)
        else()
            target_link_libraries(inference_cancellation_tests PRIVATE pthread -fopenmp)
        endif()
    endif()
    add_test(NAME inference_cancellation COMMAND inference_cancellation_tests)
    set_tests_properties(inference_cancellation PROPERTIES TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=2;MOE_API_KEY=;MOE_CORS_ORIGINS=;MODEL_MIRROR=")

    if (MSVC)
        foreach(supported IN ITEMS 0 1)
            set(startup_target isa_startup_${supported}_tests)
            add_executable(${startup_target} tests/windows_isa_startup_tests.cpp src/isa_guard.cpp src/windows_isa_guard.cpp)
            target_compile_definitions(${startup_target} PRIVATE MOE_TEST_ISA_SUPPORTED=${supported})
            target_compile_options(${startup_target} PRIVATE $<$<NOT:$<CONFIG:Debug>>:/O2> /W4 /utf-8 /arch:SSE2 /GS- /GL-)
            target_link_options(${startup_target} PRIVATE /ENTRY:moe_windows_startup)
            add_test(NAME isa_startup_${supported}
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_EXECUTABLE=$<TARGET_FILE:${startup_target}>
                    -DSUPPORTED=${supported}
                    -P ${CMAKE_SOURCE_DIR}/tests/verify_windows_isa_startup.cmake)
            set_tests_properties(isa_startup_${supported} PROPERTIES TIMEOUT 15)
        endforeach()
    endif()
endif()

if (MSVC)
    # /openmp unlocks the existing #pragma omp parallel for matmul/attention
    # loops. Without it, Windows builds were effectively single-threaded on
    # the hottest path (GPU is not used — Vulkan is detection-only).
    # Links vcomp*.dll; the packaging script copies it into the release zip
    # when the VS toolchain provides one.
    target_compile_options(moe_engine PRIVATE $<$<NOT:$<CONFIG:Debug>>:/O2> /arch:AVX2 /W3 /EHsc /openmp /utf-8)
    target_link_libraries(moe_engine PRIVATE ws2_32 wininet shell32)
else()
    # Portable baseline: NO -march/-mavx2/-mfma/-mf16c. The SIMD kernels
    # in src/quant.cpp use function-level target("avx2,fma,f16c") /
    # target("avx2,avx512f,avx512bw,avx512vl") attributes plus runtime
    # CPUID + OS-state dispatch, so one binary runs on CPUs without AVX2
    # (scalar fallback) and without AVX-512 (AVX2 kernels). Do NOT add a
    # global -march flag here: it would make the whole binary execute
    # unsupported instructions on older CPUs.
    target_compile_options(moe_engine PRIVATE -O3 -fopenmp -Wall -Wextra)
    if (WIN32)
        target_link_libraries(moe_engine PRIVATE ws2_32 wininet shell32 -fopenmp)
    else()
        target_link_libraries(moe_engine PRIVATE pthread -fopenmp)
    endif()
endif()

if (WIN32)
    find_program(DOTNET_EXECUTABLE NAMES dotnet
        HINTS "$ENV{LOCALAPPDATA}/JXAI/BuildTools/dotnet"
        REQUIRED)
    add_custom_target(jxai_studio ALL
        COMMAND "${CMAKE_COMMAND}" -E env --unset=LIB -- "${DOTNET_EXECUTABLE}" publish
            "${CMAKE_SOURCE_DIR}/desktop/windows/Jxai.Studio/Jxai.Studio.csproj"
            --configuration "$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Release>"
            --runtime win-x64 -p:Platform=x64 --self-contained true
            --output "${CMAKE_BINARY_DIR}/windows-x64/studio"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Publishing native Windows 11 WinUI 3 Studio (.NET 10 SDK required)"
        USES_TERMINAL VERBATIM)
else()
    # Full-screen Linux/macOS terminal client for moe_engine serve.
    # Pure termios + ANSI — no ncurses dependency.
    add_executable(jxai_term desktop/linux/jxai_term.cpp)
    target_include_directories(jxai_term PRIVATE desktop/linux)
    target_compile_options(jxai_term PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(jxai_term PRIVATE pthread)
endif()
