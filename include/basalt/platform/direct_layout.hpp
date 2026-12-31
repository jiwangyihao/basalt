#pragma once
#include <cstdint>
#include <string_view>

namespace basalt::direct_layout {
// A change to the fixed H2v2 layout requires a new identity, not a reused generation.
inline constexpr std::string_view abi = "direct1-73fbc337430e31b78f8c16ecf8495d967557bf4890f6d183c8fd735a4e18fae9";
inline constexpr std::string_view map_body = "d5f126d806c0a3d94227e3dbb481c06f80e191e3651758a449cfd1d1a5691dde";
inline constexpr std::uint64_t gpu = 76716943872ULL, cpu = 120193402368ULL, shared = 19200646767ULL;
inline constexpr unsigned gpu_count = 5363, cpu_count = 9997;
}
