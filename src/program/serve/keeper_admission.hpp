#pragma once
#include "basalt/core/kv_progress.hpp"

namespace basalt::program::serve {

// A cooperative yield is not a cancellation. Carry the last acknowledged
// lease across matched partial restores, never across a changed prefix.
inline core::KvProgress keeper_resume(int64_t from, int64_t saved) {
    return {saved >= 0 && saved <= from ? saved : from, from};
}

inline bool keeper_due(core::KvProgress progress, bool final, bool cancelled, bool yielded) {
    return (final && !cancelled && !yielded && progress.complete > progress.last) ||
           progress.due(cancelled && !yielded);
}

inline bool keeper_rewind_due(core::KvProgress progress, int64_t mounted) {
    return mounted <= progress.complete && mounted - progress.last >= core::KvProgress::cancel_step;
}

}  // namespace basalt::program::serve
