#pragma once

// A minimal test harness, so Phase 0 needs no test library dependency.

#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace localmind::testing {

struct TestCase {
  std::string name;
  std::function<void()> body;
};

std::vector<TestCase>& registered_tests();
void record_failure(const char* file, int line, const std::string& message);

struct Registrar {
  Registrar(const char* name, std::function<void()> body) {
    registered_tests().push_back(TestCase{name, std::move(body)});
  }
};

}  // namespace localmind::testing

#define LM_TEST_CONCAT_INNER(a, b) a##b
#define LM_TEST_CONCAT(a, b) LM_TEST_CONCAT_INNER(a, b)

#define LM_TEST(test_name)                                                              \
  static void test_name();                                                              \
  static const localmind::testing::Registrar LM_TEST_CONCAT(registrar_, test_name){     \
      #test_name, test_name};                                                           \
  static void test_name()

#define LM_CHECK(condition)                                                             \
  do {                                                                                  \
    if (!(condition)) {                                                                 \
      localmind::testing::record_failure(__FILE__, __LINE__, "check failed: " #condition); \
    }                                                                                   \
  } while (false)
