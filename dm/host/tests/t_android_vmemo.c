// Unit test for 4-way set-associative draw-path texture view memo (dm/gfx/vk_android/vka_vmemo.h).
#include "../../gfx/vk_android/vka_vmemo.h"
#include <stdio.h>
#include <string.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    static vm_tab t;
    memset(&t, 0, sizeof t);

    // Find 4 distinct IDs that collide in the same set
    int ids[4], found = 0;
    uint32_t target = vm_set_idx(1, 1);
    for (int id = 1; id < 200000 && found < 4; id++) {
        if (vm_set_idx(id, 1) == target) ids[found++] = id;
    }
    CHECK(found == 4, "found 4 colliding ids");

    for (int i = 0; i < 4; i++) vm_store(&t, ids[i], 1, 10u + (uint32_t)i, 7u, (void *)(uintptr_t)(0x1000u + (uintptr_t)i), 0x2000ull + (uint64_t)i, 4);
    for (int i = 0; i < 4; i++) {
        vm_ent *e = vm_lookup(&t, ids[i], 1, 10u + (uint32_t)i, 7u, 4);
        CHECK(e && e->v == 0x2000ull + (uint64_t)i, "4-way retains colliding id %d", ids[i]);
        CHECK(e && e == &t.e[target][0], "MRU lookup promotes hit to way 0");
        if (e) { e->stamp_frame = 42; e->stamp_fence = 99; }
    }
    vm_ent *e3 = vm_lookup(&t, ids[3], 1, 13u, 7u, 4);
    CHECK(e3 && e3->stamp_frame == 42 && e3->stamp_fence == 99, "stamp metadata preserved across hits");
    // Stale generation invalidates cleanly
    CHECK(vm_lookup(&t, ids[0], 1, 10u, 8u, 4) == NULL, "stale gen misses");
    // Stale registration version invalidates cleanly
    CHECK(vm_lookup(&t, ids[0], 1, 11u, 7u, 4) == NULL, "stale ver misses");

    // 1-way legacy mode still works and evicts on collision
    memset(&t, 0, sizeof t);
    vm_store(&t, ids[0], 1, 10u, 7u, (void *)0x1000, 0x3000ull, 1);
    vm_store(&t, ids[1], 1, 11u, 7u, (void *)0x1001, 0x3001ull, 1);
    CHECK(vm_lookup(&t, ids[0], 1, 10u, 7u, 1) == NULL, "1-way evicts colliding entry");
    CHECK(vm_lookup(&t, ids[1], 1, 11u, 7u, 1) != NULL, "1-way keeps newest");

    if (!g_fail) printf("t_android_vmemo: ok\n");
    return g_fail != 0;
}
