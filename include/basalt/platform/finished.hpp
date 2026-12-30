#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace basalt::platform::keeper {
struct Weight {
    std::string kind, name;
    int source_type, type;
    uint64_t source_offset, source_bytes;
    std::vector<uint64_t> shape;
    std::vector<int> rows;
    uint64_t bytes, pad;
    bool operator==(const Weight&) const = default;
};
bool finished_requested();
bool finished_open(std::string& error);
const uint8_t* finished_span(const Weight& expected, int device, std::string& error);
bool finished_complete(std::string& error);
int finished_check(bool hold);
}
