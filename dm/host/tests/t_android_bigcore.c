// EVOLVED: 286 item 6 — the game thread's placement (dm/gfx/vk_android/vka_bigcore.h): two fast cores, vk-replay on one and the game on the other; one fast core, the game
// on the next cluster; one cluster or nothing known, nothing moves (DM_GAME_THREAD_BIG=0 never calls it: the 285 placement)
#include "../../gfx/vk_android/vka_bigcore.h"
#include <stdio.h>
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); bad++; } } while (0)
int main(void) {
    int bad = 0; uint32_t g; int r;
    int elite[8] = {3532800, 3532800, 3532800, 3532800, 3532800, 3532800, 4320000, 4320000};
    bc_pick(elite, 8, &g, &r); CHECK(r == 6 && g == (1u << 7), "2 fast cores: replay %d game %#x", r, g);
    int one[8] = {2000000, 2000000, 2000000, 2000000, 2800000, 2800000, 2800000, 3300000};
    bc_pick(one, 8, &g, &r); CHECK(r == 7 && g == 0x70, "1 fast core: replay %d game %#x", r, g);
    int same[8] = {2000000, 2000000, 2000000, 2000000, 2000000, 2000000, 2000000, 2000000};
    bc_pick(same, 8, &g, &r); CHECK(g == 0 && r == -1, "one cluster moved: %d %#x", r, g);
    int none[4] = {-1, -1, -1, -1}; bc_pick(none, 4, &g, &r); CHECK(g == 0, "unknown moved");
    { int st = 0, cur = bc_choose(0, 101, 500, 0, &st); CHECK(cur == 101, "first window: %d", cur);   // 287 item 5
      cur = bc_choose(cur, 202, 600, 400, &st); CHECK(cur == 101, "1.5x took it");
      cur = bc_choose(cur, 202, 900, 400, &st); CHECK(cur == 101 && st == 1, "one window over 2x took it");
      cur = bc_choose(cur, 202, 900, 400, &st); CHECK(cur == 202, "two windows over 2x did not take it (%d)", cur);
      cur = bc_choose(cur, 202, 0, 0, &st); CHECK(cur == 202, "an empty window moved it"); }
    CHECK(bc_bg_mask(elite, 8) == 0x3fu, "elite bg mask: %#x", bc_bg_mask(elite, 8));
    CHECK(bc_bg_mask(one, 8) == 0x7fu, "one-prime bg mask: %#x", bc_bg_mask(one, 8));
    CHECK(bc_bg_mask(same, 8) == 0u, "uniform bg mask: %#x", bc_bg_mask(same, 8));
    CHECK(bc_bg_mask(none, 4) == 0u, "unknown bg mask");
    CHECK(bc_has_multi_fast(elite, 8) == 1, "elite has 2 prime cores");
    CHECK(bc_has_multi_fast(one, 8) == 0, "one-prime has 1 prime core");
    CHECK(bc_has_multi_fast(none, 4) == 0, "unknown has no prime cores");
    if (bad) { fprintf(stderr, "t_android_bigcore: FAIL (%d)\n", bad); return 1; }
    printf("t_android_bigcore: ok\n"); return 0;
}
