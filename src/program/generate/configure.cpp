#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include "basalt/platform/keeper_check.hpp"
#include "basalt/platform/keeper.hpp"
#include "basalt/platform/finished.hpp"
#include <charconv>
#include <string_view>
#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "--keeper-finished-check" || mode == "--keeper-finished-hold")
        return argc == 2 ? platform::keeper::finished_check(mode == "--keeper-finished-hold") : 2;
    if (mode == "--keeper-check" || mode == "--keeper-hold") {
        auto decimal = [](std::string_view text, uint64_t& out) {
            const auto end = text.data() + text.size();
            const auto res = std::from_chars(text.data(), end, out);
            return res.ec == std::errc{} && res.ptr == end;
        };
        uint64_t off, bytes;
        if (argc != 5 || argv[2][0] != 47 || !decimal(argv[3], off) || !decimal(argv[4], bytes)) return 2;
        return platform::keeper::check(argv[2], off, bytes, mode == "--keeper-hold");
    }
    const bool preflight = mode == "--keeper-preflight";
    if (preflight) {
        if (argc < 4 || std::string_view(argv[2]) != "--model") return 2;
        --argc; ++argv;
    }
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    if (preflight) return adapter ? run_session_model(common, *adapter, true) : 2;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
