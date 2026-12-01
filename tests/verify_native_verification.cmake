execute_process(
    COMMAND "${TEST_EXECUTABLE}" pass
    RESULT_VARIABLE success_result
    OUTPUT_VARIABLE success_output
    ERROR_VARIABLE success_error
    TIMEOUT 10)
if (NOT "${success_result}" STREQUAL "0" OR NOT "${success_output}" STREQUAL "" OR NOT "${success_error}" STREQUAL "")
    message(FATAL_ERROR "Valid verification did not succeed cleanly: ${success_result}, ${success_output}, ${success_error}")
endif()

execute_process(
    COMMAND "${TEST_EXECUTABLE}" fail
    RESULT_VARIABLE failure_result
    OUTPUT_VARIABLE failure_output
    ERROR_VARIABLE failure_error
    TIMEOUT 10)
if (NOT "${failure_result}" STREQUAL "1" OR NOT failure_error MATCHES "Verification failed: controlled native verification failure")
    message(FATAL_ERROR "Failed verification did not produce exit 1 and a diagnostic: ${failure_result}, ${failure_output}, ${failure_error}")
endif()

message(STATUS "Native CLI verification success and failure contracts passed")
