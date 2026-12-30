#pragma once
#include <cstdint>
#include <string>
namespace basalt::platform::keeper {
bool enabled();
bool ready();
bool mapped(const std::string& path);
int open(const std::string& path);
bool logical(int fd);
uint64_t size(int fd);
bool read(int fd, void* dst, uint64_t len, uint64_t off);
const uint8_t* span(int fd, uint64_t off, uint64_t len, bool& device, bool expert);
}
