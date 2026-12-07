// 4-way set-associative texture view memo for the draw hot path (vka_tex.c vka_tex_id_view_rec), free of Vulkan for dm/host/tests/t_android_vmemo.c.
// Replaces the 1-way 2048-slot direct-mapped table that suffered constant conflict misses in Switch 2 titles with >2300 live textures (e.g. Mario Kart World).
// 2048 sets x 4 ways = 8192 entries (~256 KiB, L2-friendly), configurable to 1-4 ways via DM_VK_TEX_MEMO_WAYS (default 4; 1 = legacy direct-mapped for A/B).
#ifndef VKA_VMEMO_H
#define VKA_VMEMO_H
#include <stdint.h>
#include <stddef.h>

enum { VM_SETS = 2048, VM_WAYS = 4 };

typedef struct {
    int id;
    uint8_t dim;
    uint32_t ver, gen;
    void *im;
    uint64_t v;
    uint64_t stamp_frame, stamp_fence;
} vm_ent;

typedef struct {
    vm_ent e[VM_SETS][VM_WAYS];
    uint8_t rr[VM_SETS];
} vm_tab;

static inline uint32_t vm_set_idx(int id, uint8_t dim) {
    uint32_t h = (uint32_t)id * 2654435761u ^ ((uint32_t)dim * 0x9e3779b9u);
    return (h ^ (h >> 11)) & (VM_SETS - 1u);
}

static inline int vm_ways_clamp(int w) {
    return w < 1 ? 1 : w > VM_WAYS ? VM_WAYS : w;
}

static inline vm_ent *vm_lookup(vm_tab *t, int id, uint8_t dim, uint32_t ver, uint32_t gen, int ways) {
    uint32_t s = vm_set_idx(id, dim);
    int nw = vm_ways_clamp(ways);
    vm_ent *row = t->e[s];
    for (int i = 0; i < nw; i++) {
        if (row[i].id == id && row[i].dim == dim && row[i].ver == ver && row[i].gen == gen) {
            if (i > 0) { vm_ent tmp = row[i]; row[i] = row[0]; row[0] = tmp; }
            return &row[0];
        }
    }
    return NULL;
}

static inline void vm_store(vm_tab *t, int id, uint8_t dim, uint32_t ver, uint32_t gen, void *im, uint64_t v, int ways) {
    uint32_t s = vm_set_idx(id, dim);
    int nw = vm_ways_clamp(ways);
    vm_ent *row = t->e[s];
    int slot = -1;
    for (int i = 0; i < nw; i++) {
        if (row[i].id == id && row[i].dim == dim) { slot = i; break; }
        if (slot < 0 && (row[i].gen != gen || !row[i].id)) slot = i;
    }
    if (slot < 0) {
        slot = (int)(t->rr[s] % (uint8_t)nw);
        t->rr[s] = (uint8_t)((slot + 1) % nw);
    }
    row[slot] = (vm_ent){.id = id, .dim = dim, .ver = ver, .gen = gen, .im = im, .v = v, .stamp_frame = 0, .stamp_fence = 0};
}
#endif
