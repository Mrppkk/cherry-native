// Adaptive prewarm history sidecar (<cache>.hist, NXVKPH1) for vka_pso.c, free of Vulkan so dm/host/tests/t_android_pwhist.c can check it.
// Keeps the existing NXVKPW2 prewarm list format (vka_pwlist.h) untouched while recording per-pipeline gameplay telemetry:
//   - uses: how many times/sessions the frame path actually used the pipeline;
//   - cost_us: exponential moving average of real compilation/creation cost on this driver;
//   - first_frame: earliest frame number where gameplay requested the pipeline.
// When DM_VK_PREWARM_ADAPT=1, pw_main sorts keys within each stage class (mesh, compute, graphics) by descending pwh_score(),
// so expensive pipelines needed early and frequently in real gameplay are compiled first.
#ifndef VKA_PWHIST_H
#define VKA_PWHIST_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { PWH_VER = 1, PWH_MAX = 16384 };
static const char PWH_MAGIC[8] = "NXVKPH1";

typedef struct {
    char magic[8];
    uint32_t ver, n;
} pwh_hdr;

typedef struct {
    uint64_t hash;
    uint32_t uses;
    uint32_t cost_us;
    uint32_t first_frame;
    uint32_t pad;
} pwh_ent;

_Static_assert(sizeof(pwh_hdr) == 16, "pwh_hdr ABI size");
_Static_assert(sizeof(pwh_ent) == 24, "pwh_ent ABI size");

typedef struct {
    pwh_ent *e;
    uint32_t n, cap;
} pwh_tab;

static inline void pwh_init(pwh_tab *t) { memset(t, 0, sizeof *t); }

static inline void pwh_free(pwh_tab *t) {
    free(t->e);
    memset(t, 0, sizeof *t);
}

static inline int pwh_grow(pwh_tab *t, uint32_t min_cap) {
    uint32_t nc = t->cap ? t->cap * 2u : 256u;
    while (nc < min_cap) nc *= 2u;
    pwh_ent *ne = (pwh_ent *)calloc(nc, sizeof *ne);
    if (!ne) return 0;
    for (uint32_t i = 0; i < t->cap; i++) {
        if (!t->e[i].hash) continue;
        uint32_t j = (uint32_t)(t->e[i].hash & (nc - 1u));
        while (ne[j].hash) j = (j + 1u) & (nc - 1u);
        ne[j] = t->e[i];
    }
    free(t->e);
    t->e = ne;
    t->cap = nc;
    return 1;
}

static inline const pwh_ent *pwh_find(const pwh_tab *t, uint64_t hash) {
    if (!t->cap) return NULL;
    if (!hash) hash = 1;
    uint32_t j = (uint32_t)(hash & (t->cap - 1u));
    for (; t->e[j].hash; j = (j + 1u) & (t->cap - 1u))
        if (t->e[j].hash == hash) return &t->e[j];
    return NULL;
}

// Records a gameplay observation for pipeline hash. Returns 1 when the table changed.
static inline int pwh_note(pwh_tab *t, uint64_t hash, uint32_t cost_us, uint32_t frame, int is_use) {
    if (!hash) hash = 1;
    if (!t->cap || 2u * (t->n + 1u) > t->cap) {
        if (t->n >= PWH_MAX && !pwh_find(t, hash)) return 0;
        if (2u * (t->n + 1u) > t->cap && !pwh_grow(t, 256u)) return 0;
    }
    uint32_t j = (uint32_t)(hash & (t->cap - 1u));
    for (; t->e[j].hash; j = (j + 1u) & (t->cap - 1u)) {
        if (t->e[j].hash == hash) {
            pwh_ent *en = &t->e[j];
            if (is_use && en->uses < UINT32_MAX) en->uses++;
            if (cost_us) {
                uint64_t ema = en->cost_us ? ((uint64_t)en->cost_us * 3u + cost_us) / 4u : cost_us;
                en->cost_us = ema > UINT32_MAX ? UINT32_MAX : (uint32_t)ema;
            }
            if (frame && (!en->first_frame || frame < en->first_frame)) en->first_frame = frame;
            return 1;
        }
    }
    if (t->n >= PWH_MAX) return 0;
    t->e[j] = (pwh_ent){.hash = hash, .uses = is_use ? 1u : 0u, .cost_us = cost_us, .first_frame = frame, .pad = 0};
    t->n++;
    return 1;
}

// Higher score = prewarm earlier. Prioritizes observed pipelines, then frequency, creation cost, and early appearance.
static inline uint64_t pwh_score(const pwh_ent *e) {
    if (!e || !e->hash) return 0;
    uint64_t u = e->uses > 64u ? 64u : (uint64_t)e->uses;
    uint64_t cms = e->cost_us / 1000u;
    if (cms > 5000u) cms = 5000u;
    uint64_t early = e->first_frame && e->first_frame < 3600u ? (3600u - e->first_frame) : 0u;
    return (u ? 1000000ull : 0ull) + u * 20000ull + cms * 500ull + early * 200ull;
}

static inline int pwh_load_buf(pwh_tab *t, const uint8_t *buf, size_t len) {
    if (!buf || len < sizeof(pwh_hdr)) return -1;
    pwh_hdr h;
    memcpy(&h, buf, sizeof h);
    if (memcmp(h.magic, PWH_MAGIC, 8) != 0 || h.ver != PWH_VER || h.n > PWH_MAX) return -1;
    if (sizeof(pwh_hdr) + (size_t)h.n * sizeof(pwh_ent) > len) return -1;
    int loaded = 0;
    for (uint32_t i = 0; i < h.n; i++) {
        pwh_ent en;
        memcpy(&en, buf + sizeof(pwh_hdr) + (size_t)i * sizeof(pwh_ent), sizeof en);
        if (!en.hash) continue;
        if (!t->cap || 2u * (t->n + 1u) > t->cap) {
            if (!pwh_grow(t, h.n * 2u < 256u ? 256u : h.n * 2u)) break;
        }
        uint32_t j = (uint32_t)(en.hash & (t->cap - 1u));
        while (t->e[j].hash && t->e[j].hash != en.hash) j = (j + 1u) & (t->cap - 1u);
        if (!t->e[j].hash) t->n++;
        t->e[j] = en;
        loaded++;
    }
    return loaded;
}

static inline int pwh_serialize(const pwh_tab *t, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < t->cap; i++) if (t->e[i].hash) count++;
    size_t sz = sizeof(pwh_hdr) + (size_t)count * sizeof(pwh_ent);
    uint8_t *b = (uint8_t *)malloc(sz);
    if (!b) return 0;
    pwh_hdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, PWH_MAGIC, 8);
    h.ver = PWH_VER;
    h.n = count;
    memcpy(b, &h, sizeof h);
    size_t o = sizeof h;
    for (uint32_t i = 0; i < t->cap; i++) {
        if (!t->e[i].hash) continue;
        pwh_ent en = t->e[i];
        en.pad = 0;
        memcpy(b + o, &en, sizeof en);
        o += sizeof en;
    }
    *out_buf = b;
    *out_len = sz;
    return 1;
}
#endif
