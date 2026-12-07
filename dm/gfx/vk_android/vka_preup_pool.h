// Reusable staging buffer slot tracker for background texture pre-uploads (vka_preup.inc), free of Vulkan for dm/host/tests/t_android_preup_pool.c.
// Avoids per-texture vkAllocateMemory / vkMapMemory / vkFreeMemory churn and KGSL/DMA-BUF map pressure on Android.
#ifndef VKA_PREUP_POOL_H
#define VKA_PREUP_POOL_H
#include <stdint.h>
#include <string.h>

enum { PUP_SLOTS = 16, PUP_MAX_BATCH = 16 };

typedef struct {
    uint64_t size;
    uint64_t val;      // timeline semaphore value that retires this slot (0 = idle)
    uint64_t last_use;
    int in_use;
} pup_slot;

typedef struct {
    pup_slot s[PUP_SLOTS];
    uint64_t tick;
    uint64_t hits, misses;
} pup_pool;

static inline void pup_init(pup_pool *p) { memset(p, 0, sizeof *p); }

static inline void pup_reclaim(pup_pool *p, uint64_t done_val) {
    for (int i = 0; i < PUP_SLOTS; i++) {
        if (p->s[i].in_use && p->s[i].val && p->s[i].val <= done_val) {
            p->s[i].in_use = 0;
            p->s[i].val = 0;
        }
    }
}

// Best-fit idle slot with capacity >= need (and <= 4x need to avoid pinning giant buffers for tiny textures). Returns -1 on miss.
static inline int pup_acquire(pup_pool *p, uint64_t need, uint64_t done_val) {
    pup_reclaim(p, done_val);
    int best = -1;
    uint64_t best_sz = UINT64_MAX;
    uint64_t max_ok = need <= (UINT64_MAX / 4u) ? need * 4u : UINT64_MAX;
    for (int i = 0; i < PUP_SLOTS; i++) {
        if (p->s[i].in_use || !p->s[i].size) continue;
        if (p->s[i].size >= need && p->s[i].size <= max_ok && p->s[i].size < best_sz) {
            best = i;
            best_sz = p->s[i].size;
        }
    }
    if (best >= 0) {
        p->s[best].in_use = 1;
        p->s[best].val = 0;
        p->s[best].last_use = ++p->tick;
        p->hits++;
        return best;
    }
    p->misses++;
    return -1;
}

// Finds an empty slot, or else the least-recently-used idle slot to replace. Returns -1 if all slots are in flight.
static inline int pup_alloc_slot(pup_pool *p, uint64_t done_val) {
    pup_reclaim(p, done_val);
    for (int i = 0; i < PUP_SLOTS; i++) if (!p->s[i].in_use && !p->s[i].size) return i;
    int lru = -1;
    uint64_t old = UINT64_MAX;
    for (int i = 0; i < PUP_SLOTS; i++) {
        if (!p->s[i].in_use && p->s[i].last_use < old) { old = p->s[i].last_use; lru = i; }
    }
    return lru;
}

static inline void pup_bind(pup_pool *p, int idx, uint64_t size) {
    if (idx < 0 || idx >= PUP_SLOTS) return;
    p->s[idx].size = size;
    p->s[idx].in_use = 1;
    p->s[idx].val = 0;
    p->s[idx].last_use = ++p->tick;
}

static inline void pup_submit(pup_pool *p, int idx, uint64_t val) {
    if (idx < 0 || idx >= PUP_SLOTS) return;
    p->s[idx].val = val;
}

static inline void pup_cancel(pup_pool *p, int idx) {
    if (idx < 0 || idx >= PUP_SLOTS) return;
    p->s[idx].in_use = 0;
    p->s[idx].val = 0;
}

static inline void pup_drop(pup_pool *p, int idx) {
    if (idx < 0 || idx >= PUP_SLOTS) return;
    memset(&p->s[idx], 0, sizeof p->s[idx]);
}
#endif
