// EVOLVED: 286 item 6 — where the game thread that submits goes (vka_perf.c vka_perf_game_thread, DM_GAME_THREAD_BIG), free of the system for the host test
// t_android_bigcore. maxf[c]: cpuinfo_max_freq of core c (-1 none). The fastest cluster (the cores at the highest max frequency) is vk-replay's (285: 4,320 MHz there,
// the game thread at 2,400). Two or more fast cores: vk-replay on the first, the game thread on the others (apart: they do not share a core); one fast core: vk-replay
// keeps it and the game thread takes the next cluster (the second-highest frequency); every core alike (or none known): nothing moves (*game 0).
// Only sched_setaffinity: no uclamp, no root
#pragma once
#include <stdint.h>
static inline void bc_pick(const int *maxf, int n, uint32_t *game, int *replay) {
    int top = -1, sec = -1; *game = 0; *replay = -1;
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] > top) top = maxf[c];
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] < top && maxf[c] > sec) sec = maxf[c];
    if (top <= 0 || sec <= 0) return;   // (one cluster, or nothing known)
    uint32_t t = 0, s = 0; for (int c = 0; c < n && c < 32; c++) { if (maxf[c] == top) t |= 1u << c; else if (maxf[c] == sec) s |= 1u << c; }
    *replay = __builtin_ctz(t);
    uint32_t rest = t & ~(1u << *replay);
    *game = rest ? rest : s;
}
// EVOLVED: 287 item 5 — which thread gets the fast cores: the one that submitted most in the window. cur: the thread pinned (0 none); top / top_n: the window's busiest;
// cur_n: the pinned one's submissions this window; *streak: windows in a row another thread submitted over twice as much. Returns the thread to pin (cur when nothing changes)
static inline int bc_choose(int cur, int top, uint64_t top_n, uint64_t cur_n, int *streak) {
    if (!top || !top_n) return cur;
    if (!cur) { *streak = 0; return top; }
    if (top != cur && top_n > 2 * cur_n) { if (++*streak >= 2) { *streak = 0; return top; } return cur; }
    *streak = 0; return cur;
}
// Background compiler affinity mask (DM_VK_COMPILER_BG_CORES): all cores strictly slower than the prime cluster so vk-psopt / vk-psoasync / vk-prewarm
// never steal prime cores from vk-replay or the main submitting game thread (returns 0 when every core has the same max freq or none is known).
static inline uint32_t bc_bg_mask(const int *maxf, int n) {
    int top = -1;
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] > top) top = maxf[c];
    if (top <= 0) return 0;
    uint32_t bg = 0;
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] > 0 && maxf[c] < top) bg |= 1u << c;
    return bg;
}
// Returns 1 when the fastest cluster has at least two distinct prime/big cores (so vk-replay and the main game thread each get a dedicated fastest core).
static inline int bc_has_multi_fast(const int *maxf, int n) {
    int top = -1, cnt = 0;
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] > top) top = maxf[c];
    if (top <= 0) return 0;
    for (int c = 0; c < n && c < 32; c++) if (maxf[c] == top) cnt++;
    return cnt >= 2;
}
