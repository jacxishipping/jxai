#include "cli_entry.h"
#include "verification.h"

#include <cstring>

int run_cli(int argc, char** argv) {
    moe::verification_require(argc == 2, "exactly one control argument is required");
    moe::verification_require(std::strcmp(argv[1], "pass") == 0, "controlled native verification failure");
    return 0;
}
