#include <cstdio>
#include <cstring>

#include "version.h"

namespace {

void print_usage() {
  std::printf("Usage: localmind --version\n");
  std::printf("Phase 0: only the version command exists so far.\n");
}

}  // namespace

int main(int argument_count, char** arguments) {
  if (argument_count == 2 && std::strcmp(arguments[1], "--version") == 0) {
    std::printf("Local Mind %s\n", localmind::kVersion);
    return 0;
  }
  print_usage();
  return 1;
}
