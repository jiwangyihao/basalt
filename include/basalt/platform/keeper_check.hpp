#pragma once
#include <cstdint>
#include <string>
namespace basalt::platform::keeper {
// CLI-only isolated host snapshot. No model can access these mappings.
int check(const std::string& path, uint64_t off, uint64_t bytes, bool hold);
}
