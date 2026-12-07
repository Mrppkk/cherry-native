// Unit test for pre-upload staging buffer pool (dm/gfx/vk_android/vka_preup_pool.h).
#include "../../gfx/vk_android/vka_preup_pool.h"
#include <stdio.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    pup_pool p;
    pup_init(&p);

    CHECK(pup_acquire(&p, 1024u << 10, 0) == -1, "empty pool misses");
    int s0 = pup_alloc_slot(&p, 0);
    CHECK(s0 == 0, "first slot 0");
    pup_bind(&p, s0, 2048u << 10);
    pup_submit(&p, s0, 5);

    // Still in flight while done_val < 5
    CHECK(pup_acquire(&p, 1024u << 10, 4) == -1, "in-flight slot not reused early");
    // Reclaimed once done_val >= 5
    int hit = pup_acquire(&p, 1024u << 10, 5);
    CHECK(hit == 0 && p.hits == 1, "reclaimed slot reused on best-fit hit");
    // Too small texture (>4x waste) does not pin 2 MiB buffer
    pup_submit(&p, hit, 6);
    CHECK(pup_acquire(&p, 256u << 10, 6) == -1, "4x waste guard prevents over-pinning");

    // Re-arm slot 0 in flight (earliest last_use) and fill remaining slots to verify all-in-flight + LRU eviction
    CHECK(pup_acquire(&p, 1024u << 10, 6) == 0, "re-arm slot 0");
    pup_submit(&p, 0, 10);
    for (int i = 1; i < PUP_SLOTS; i++) {
        int si = pup_alloc_slot(&p, 6);
        CHECK(si == i, "fill slot %d", i);
        pup_bind(&p, si, 512u << 10);
        pup_submit(&p, si, 10);
    }
    CHECK(pup_alloc_slot(&p, 9) == -1, "no slot while all in flight");
    int ev = pup_alloc_slot(&p, 10);
    CHECK(ev == 0, "oldest idle slot evicted first (%d)", ev);

    if (!g_fail) printf("t_android_preup_pool: ok\n");
    return g_fail != 0;
}
