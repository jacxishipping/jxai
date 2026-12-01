execute_process(
    COMMAND "${TEST_EXECUTABLE}" forwarded-argument
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error_output
    TIMEOUT 10)

if (SUPPORTED)
    if (NOT "${result}" STREQUAL "43" OR NOT "${error_output}" STREQUAL "" OR NOT "${output}" STREQUAL "")
        message(FATAL_ERROR "Supported startup did not initialize the CRT and forward arguments: ${result}, ${error_output}, ${output}")
    endif()
else()
    if (NOT "${result}" STREQUAL "1" OR NOT error_output MATCHES "requires an x64 CPU with AVX2, FMA, F16C, and OS-enabled AVX state")
        message(FATAL_ERROR "Unsupported startup did not reject before C++ initialization: ${result}, ${error_output}")
    endif()
endif()

message(STATUS "Windows startup gate verified (supported=${SUPPORTED})")
