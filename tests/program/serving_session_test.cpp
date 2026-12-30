#include "serving_session_fixture.hpp"

using namespace serving_session_test;
void serving_session_edges();
void serving_session_lifetime();

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--prompt-protocol") == 0) {
        Fixture fixture(false);
        check(fixture.runtime->init_protocol() == 0, "the input protocol starts without a device");
        std::string line;
        while (fixture.runtime->next_line(line)) std::printf("MAIN %s\n", line.c_str());
        return 0;
    }
    const std::vector<int32_t> prompt(97171, 7);
    if (argc == 2 && std::strcmp(argv[1], "--evidence-wait") == 0) {
        Fixture f(true);
        auto& rt = *f.runtime;
        rt.o.kv_floor = 4194304;
        const auto h = f.hold(prompt);
        auto send = [&](int b, const std::string& keys) {
            rt.in_lines.push_back("BGEN " + std::to_string(b) + " 4 evidence_id=" + keys + " #" + std::to_string(h));
            check(rt.dispatch() == Flow::next, "measured dispatch");
        };
        send(0, "leader");
        f.sessions[1]->refuse_backs = 100;
        send(1, "retry");
        send(1, "retry evidence_retry=2"); // out of order
        check(rt.cap_wait == 1, "wrong attempt refused");
        send(1, "retry evidence_retry=1");
        send(1, "retry evidence_retry=2");
        check(rt.cap_wait == 3 && !rt.bs[1].active, "three real BWAITs");
        f.finish();
        f.sessions[1]->refuse_backs = 0;
        send(1, "retry evidence_retry=3");
        check(rt.bs[1].active, "retry admitted");
        f.finish();
        check(rt.bs[1].produced == 4, "complete output");
        send(1, "retry evidence_retry=3");
        check(!rt.bs[1].active, "consumed continuation refused");
        send(1, "retry");
        check(!rt.bs[1].active, "ordinary duplicate refused");
        std::puts("BWAIT_EVIDENCE PASS"); return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--ssd-only") == 0) {
        Fixture f(false, 0);
        auto& rt = *f.runtime;
        for (auto* s : f.sessions) s->stream_capable = false;
        rt.o.kv_floor = 2097152;
        rt.o.conversation_cache_mib = 0;
        rt.o.conversation_cache_disk_queue_mib = 32;
        rt.o.conversation_cache_park_mode = SessionRuntime::ParkMode::Stream;
        std::string err;
        check(rt.disk.open(argv[2], 11473, 64ull << 20, err), "disk open");
        rt.conversations->set_spill(true);
        const auto h = f.hold(prompt);
        f.admit(0, h); f.finish();
        check(rt.expire_idle_conversations(), "idle slot evacuated");
        rt.disk.flush();
        check(!f.sessions[0]->mapped && !rt.conversations->bytes() && !rt.conversations->slot_size(), "no resident image");
        check(rt.disk.best(prompt.data(), prompt.size(), {}, 0).tokens == 97170, "checkpoint on disk");
        check(f.admit(1, h) == 97170 && f.counts.host_restores > 0, "disk restores correct checkpoint");
        f.finish();
        check(rt.expire_idle_conversations(), "repark after read");
        rt.disk.flush();
        check(!rt.conversations->bytes() && !f.sessions[1]->mapped, "no retained read image");
        std::puts("SSD_ONLY PASS"); return 0;
    }
    {
        Fixture f(false);
        f.runtime->o.kv_floor = 2097152;
        f.sessions[0]->on_read = [] { throw 11429; };
        bool caught = false;
        try { f.admit(0, f.hold(prompt)); } catch (int code) { caught = code == 11429; }
        check(caught && !f.sessions[0]->mapped && !f.runtime->batch_running(), "exception releases reservation");
    }
    for (int64_t floor : {4194304, 2097152, -1}) {
        Fixture f(true);
        auto& rt = *f.runtime;
        rt.o.kv_floor = floor;
        const auto h = f.hold(prompt);
        f.admit(0, h, false, 24);
        check(rt.bs[0].active, "leader admitted");
        if (floor < 0) {
            check(f.sessions[0]->peak < 97195, "full still backs first window");
            rt.bs[0].stop = true; f.finish(); continue;
        }
        check(f.sessions[0]->mapped >= 97196, "whole output and lookahead reserved");
        check(!rt.swap_out(0) && rt.bs[0].swap.empty(), "no active RAM preemption");
        f.sessions[1]->refuse_backs = 100;
        f.admit(1, h);
        check(rt.cap_wait == 1 && rt.bs[0].active && !rt.bs[1].active, "pressure waits without preemption");
        rt.bs[0].stop = true; f.finish();
        check(f.sessions[0]->mapped < 97195, "stop returns unused pages");
        f.sessions[1]->refuse_backs = 1;
        f.admit(1, h);
        check(rt.cap_park > 0 && rt.bs[1].active && !f.sessions[0]->mapped, "idle parked before retry");
        f.finish();
        f.sessions[2]->refuse_backs = 100;
        f.admit(2, h);
        check(rt.cap_refused == 1 && !rt.batch_running(), "idle refusal never waits");
    }
    for (const bool copying : {true, false}) {
        Fixture fixture(copying);
        const auto handle = fixture.hold(prompt);
        const std::vector<int> stages{1, 1, 3, 6, 6, 1};
        int requests = 0;
        for (const int count : stages) {
            for (int slot = 0; slot < count; ++slot) {
                const int64_t reused = fixture.admit(slot, handle, slot + 1 < count);
                check(reused == (requests++ == 0 ? 0 : 97170), "staged bursts reuse the exact prompt extent");
            }
            fixture.finish();
            check(fixture.counts.full_reads == 1, "all warm stages have zero redundant full reads");
            check(fixture.runtime->conversations->bytes() <= 16u << 20, "RAM images stay within budget");
        }
        check(fixture.counts.restored > 0, "continuations restore the saved recurrence state");
        check(copying ? fixture.counts.copies > 0 : fixture.counts.host_restores > 0,
              "the selected cell-transfer path actually ran");
    }
    for (const bool copying : {true, false}) {
        Fixture fixture(copying);
        std::vector<uint64_t> handles;
        for (int i = 0; i < 6; ++i) handles.push_back(fixture.hold(prompt));
        for (int slot = 0; slot < 6; ++slot)
            check(fixture.admit(slot, handles[(size_t) slot], slot < 5) == (slot == 0 ? 0 : 97170),
                  "a cold simultaneous wave has one full read and five exact restores");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "the cold wave reads the prompt once");
    }
    for (int mode = 0; mode < 4; ++mode) {
        Fixture fixture(mode != 0);
        for (auto* session : fixture.sessions) {
            session->eligible = mode != 1;
            if (mode == 2) session->copy_status = Status::Refused;
            if (mode == 3) session->copy_status = Status::Error;
        }
        std::vector<uint64_t> handles;
        for (int i = 0; i < 6; ++i) {
            std::vector<int32_t> ids(16384, 11);
            ids.insert(ids.end(), 512, 40 + i);
            handles.push_back(fixture.hold(ids));
        }
        for (int slot = 0; slot < 6; ++slot)
            check(fixture.admit(slot, handles[(size_t) slot], slot < 5) == (slot == 0 ? 0 : 16384),
                  "distinct tails restore their exact shared prefix through the RAM fallback");
        fixture.finish();
        check(fixture.counts.full_reads == 1 && fixture.counts.host_restores == 5,
              "ineligibility, refusal and partial-copy errors do not duplicate full reads");
    }
    {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        check(fixture.admit(0, handle) == 0, "the pool-retry leader reads once");
        fixture.sessions[1]->refuse_backs = 100;
        fixture.admit(1, handle);
        check(!fixture.runtime->bs[1].active && fixture.counts.full_reads == 1, "BWAIT consumes no prompt cells");
        fixture.finish();
        fixture.sessions[1]->refuse_backs = 0;
        check(fixture.admit(1, handle) == 97170, "BWAIT retries against the retained leader checkpoint");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        fixture.admit(1, handle);
        const size_t bytes = fixture.runtime->conversations->bytes();
        check(bytes > 0, "the first RAM fallback retains its host image");
        fixture.sessions[2]->restore_status = Status::Refused;
        fixture.admit(2, handle);
        check(fixture.runtime->conversations->bytes() == bytes, "a failed destination restore returns the borrowed image");
        fixture.sessions[2]->restore_status = Status::Ok;
        check(fixture.admit(3, handle) == 97170, "a later receiver still restores the unmodified host image");
        fixture.finish();
    }
    {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        check(!fixture.sessions[0]->can_copy_cells_from(*fixture.sessions[0], 2048), "self-copy is refused");
        Fixture unrelated(true);
        check(!unrelated.sessions[0]->can_copy_cells_from(*fixture.sessions[0], 2048), "another model instance is refused");
        check(fixture.admit(1, handle, false, 4, "alt") == 0, "adapter boundaries never share cells");
        fixture.finish();
    }
    serving_session_edges();
    serving_session_lifetime();
    std::printf("serving_session_test: %d checks passed\n", assertions);
    return 0;
}
