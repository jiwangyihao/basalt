#define KEEPER_CPU_PROBE
#include "../../src/platform/keeper.cpp"
int main() {
    basalt::platform::keeper::Pool pool;
    if (!basalt::platform::keeper::mount_pool("k1124 test", "cpu", pool, true)) return 1;
    return fwrite(pool.base, 1, pool.bytes, stdout) == pool.bytes ? 0 : 2;
}
