#include <cstdio>
#include <exception>
#include <string>

#include "tests/check.h"

namespace localmind::testing {

namespace {

int failure_count = 0;

}  // namespace

std::vector<TestCase>& registered_tests() {
  static std::vector<TestCase> tests;
  return tests;
}

void record_failure(const char* file, int line, const std::string& message) {
  ++failure_count;
  std::fprintf(stderr, "  FAIL %s:%d %s\n", file, line, message.c_str());
}

}  // namespace localmind::testing

// With a name as the only argument, runs just the tests whose names contain it.
int main(int argument_count, char** arguments) {
  using localmind::testing::registered_tests;

  const std::string filter = argument_count > 1 ? arguments[1] : "";
  int failed_tests = 0;
  int run_tests = 0;
  for (const auto& test : registered_tests()) {
    if (test.name.find(filter) == std::string::npos) {
      continue;
    }
    ++run_tests;
    const int failures_before = localmind::testing::failure_count;
    try {
      test.body();
    } catch (const std::exception& error) {
      localmind::testing::record_failure(__FILE__, __LINE__, std::string("exception: ") + error.what());
    }
    const bool passed = localmind::testing::failure_count == failures_before;
    std::printf("%s %s\n", passed ? "pass" : "FAIL", test.name.c_str());
    if (!passed) {
      ++failed_tests;
    }
  }
  std::printf("%d tests, %d failed\n", run_tests, failed_tests);
  return failed_tests == 0 ? 0 : 1;
}
