// Pipelines of the Vulkan replay. The device has no extended dynamic state 3 and no shader objects (android/spike results), so a graphics pipeline is keyed on the state those
// would have made dynamic: attachment formats and sample count, blending and write masks per attachment, logic operation, polygon mode, depth clamp, alpha to coverage, the
// topology class and the depth convention (SpecId 0 on the last pre-raster stage), with vertex input in the key only on a device without VK_EXT_vertex_input_dynamic_state.
// Everything else is dynamic (EDS1 / EDS2): viewport and scissor (one of each), cull mode, front face, topology, depth and stencil tests, depth bias, rasterizer discard,
// primitive restart, blend constants. Pipelines and set layouts live as long as the process; the VkPipelineCache goes to the app's files (DM_TEMP, the game's own temp folder)
// so the next start builds from it. Layouts follow dmsh_abi_vk.h: set 0 the per-draw records of every stage (push descriptors when they fit), set 1 the pools (vka_tex.c)
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_tf.h"
#include "vka_memu_abi.h"
#include "vka_pwlist.h"
#include "vka_psogate.h"
#include "vka_pso_saver.h"
#include "vka_cachefile.h"
#include "vka_pwpriority.h"
#include "vka_psoguard.h"
#include "vka_libsahead.h"
#include "vka_predict.h"
#include "vka_bigcore.h"
#include "vk_prewarm_seed.h"   // the profile's seed list (dm/games/<id>/vk_prewarm.bin; dm/games/game.py seed): dm_vk_prewarm_seed, dm_vk_prewarm_seed_len (0: none)
#include "../nvn/nvn_mtl.h"
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sched.h>
#include <errno.h>
#include <time.h>
#include <malloc.h>
#include <dirent.h>

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
// Pin background compiler threads (vk-psopt, vk-prewarm, vk-psoasync) off prime cores so they never preempt vk-replay or the main game thread.
static void pso_pin_bg(void) {
    if (!VKA_ENV("DM_VK_COMPILER_BG_CORES", 1)) return;
    static uint32_t bg_mask;
    static int probed;
    if (!__atomic_load_n(&probed, __ATOMIC_ACQUIRE)) {
        int maxf[32]; int n = 0;
        for (int c = 0; c < 32; c++) {
            char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE *f = fopen(p, "r"); int khz = -1;
            if (f) { if (fscanf(f, "%d", &khz) != 1) khz = -1; fclose(f); }
            if (khz <= 0) break;
            maxf[n++] = khz;
        }
        uint32_t m = bc_bg_mask(maxf, n);
        __atomic_store_n(&bg_mask, m, __ATOMIC_RELAXED);
        __atomic_store_n(&probed, 1, __ATOMIC_RELEASE);
        if (m) VLOGQ(pso, "DM_VK_COMPILER_BG_CORES=1: pinning background compilers to non-prime mask %#x", m);
    }
    uint32_t m = __atomic_load_n(&bg_mask, __ATOMIC_RELAXED);
    if (!m) return;
    cpu_set_t cs; CPU_ZERO(&cs);
    for (int c = 0; c < 32; c++) if (m & (1u << c)) CPU_SET(c, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
}
// Suspend (mtl_drain, the app going to the background): the prewarm and optimizer threads stop between pipelines until the game submits again (vka_pso_pause(0) at the next
// submission), so a backgrounded app does not keep compiling on the CPU for minutes
static _Atomic int g_pso_paused;
void vka_pso_pause(int on) { atomic_store(&g_pso_paused, on != 0); }
static void pause_point(void) { while (atomic_load_explicit(&g_pso_paused, memory_order_relaxed)) usleep(100000); }
// The keys' hash, 8 bytes a step: the draw path hashes a pipeline key (about 1 KB) per draw, and FNV a byte at a time took 1 us of it on the Adreno 840 phone's cores
static inline uint64_t fnv(const void *p, size_t n, uint64_t h) { return vka_pw_fnv(p, n, h); }
_Static_assert(VKA_PW_TOPO_MAX == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST && VKA_PW_POLY_MAX == VK_POLYGON_MODE_POINT && VKA_PW_LOGIC_MAX == VK_LOGIC_OP_SET
               && VKA_PW_BLENDF_MAX == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA && VKA_PW_BLENDOP_MAX == VK_BLEND_OP_MAX && VKA_PW_FS_VARIANT_MAX == VKA_FS_RETYPE, "vka_pwlist.h bounds");

// A small map from a byte key to a value (layouts, pipelines): open addressing on the key's hash, keys copied
typedef struct { uint64_t h; void *key; void *val; } ment;
typedef struct { ment *e; size_t cap, n, klen; } kmap;
static void *km_get(kmap *m, const void *key, uint64_t h) {
    if (!m->cap) return NULL;
    for (size_t i = h & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) { if (!m->e[i].key) return NULL; if (m->e[i].h == h && !memcmp(m->e[i].key, key, m->klen)) return m->e[i].val; }
}
static void km_put(kmap *m, const void *key, uint64_t h, void *val) {
    if (2 * (m->n + 1) > m->cap) {
        size_t nc = m->cap ? 2 * m->cap : 256; ment *n = calloc(nc, sizeof *n);
        for (size_t i = 0; i < m->cap; i++) if (m->e[i].key) { size_t j = m->e[i].h & (nc - 1); while (n[j].key) j = (j + 1) & (nc - 1); n[j] = m->e[i]; }
        free(m->e); m->e = n; m->cap = nc;
    }
    size_t j = h & (m->cap - 1); while (m->e[j].key) j = (j + 1) & (m->cap - 1);
    void *k = malloc(m->klen); memcpy(k, key, m->klen);
    m->e[j] = (ment){h, k, val}; m->n++;
}
// The value slot of key, to change an entry in place (NULL: not in the map)
static void **km_slot(kmap *m, const void *key, uint64_t h) {
    if (!m->cap) return NULL;
    for (size_t i = h & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) { if (!m->e[i].key) return NULL; if (m->e[i].h == h && !memcmp(m->e[i].key, key, m->klen)) return &m->e[i].val; }
}

// ---------- Layouts ----------
static VkShaderStageFlags stage_bit(int vks) {
    static const VkShaderStageFlags b[8] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                            VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT};
    return vks >= 0 && vks < 8 ? b[vks] : 0;
}
enum { MAXB = 6 * DMSH_VK_STAGE_BINDINGS };   // (task and mesh shaders take the tess control and vertex ranges: dmsh_abi_vk.h)
typedef struct { uint32_t n, pc; struct { uint16_t binding; uint8_t desc, pad; uint16_t count; uint16_t stages; } b[MAXB]; } lkey;   // pc: the push constant's stages (a task / mesh shader's compute form, vka_memu.c)
static kmap g_layouts = {.klen = sizeof(lkey)};
static uint64_t g_nlayouts;

// The layout of a set of shaders, remembered by the shaders themselves: building the bindings key (3 KB) and hashing it was a third of the replay's CPU time at 5,500 draws a frame
typedef struct { vka_shader *sh[VKA_NSTAGE]; uint64_t compute; } skey;
static kmap g_lshort = {.klen = sizeof(skey)};
static int layout_slow(vka_shader *const sh[VKA_NSTAGE], int compute, vka_layout *out, int keep_fail);
// keep_fail 0 (a boot prediction, vka_prediction.inc): a layout that cannot be made is not remembered, so a later draw tries it again
static int layout_get(vka_shader *const sh[VKA_NSTAGE], int compute, vka_layout *out, int keep_fail) {
    skey sk; memset(&sk, 0, sizeof sk);
    for (int st = 0; st < VKA_NSTAGE; st++) if ((st == 5) == (compute != 0)) sk.sh[st] = sh[st];
    sk.compute = compute != 0;
    uint64_t h = fnv(&sk, sizeof sk, 1469598103934665603ull);
    pthread_mutex_lock(&g_mu);
    vka_layout *L = km_get(&g_lshort, &sk, h);
    if (L) { *out = *L; pthread_mutex_unlock(&g_mu); return out->layout != VK_NULL_HANDLE; }
    pthread_mutex_unlock(&g_mu);
    memset(out, 0, sizeof *out);
    int ok = layout_slow(sh, compute, out, keep_fail);
    if (!ok && !keep_fail) return 0;
    L = malloc(sizeof *L); *L = *out;
    pthread_mutex_lock(&g_mu);
    if (!km_get(&g_lshort, &sk, h)) km_put(&g_lshort, &sk, h, L); else free(L);
    pthread_mutex_unlock(&g_mu);
    return ok;
}
int vka_layout_of(vka_shader *const sh[VKA_NSTAGE], int compute, vka_layout *out) { return layout_get(sh, compute, out, 1); }
static int layout_slow(vka_shader *const sh[VKA_NSTAGE], int compute, vka_layout *out, int keep_fail) {
    lkey k; memset(&k, 0, sizeof k);
    uint32_t ndesc = 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        const vka_shader *s = sh[st];
        if (!s || (st == 5) != (compute != 0)) continue;
        for (unsigned i = 0; i < s->e->bind_count; i++) {
            const dmsh_vk_bind *b = &s->b[i];
            if (b->set != DMSH_VK_SET_DRAW || b->kind == DMSH_VK_KIND_TEX_POOL || b->kind == DMSH_VK_KIND_SAMP_POOL) continue;
            if (k.n == MAXB) { VRED_ONCE("more than %d set-0 bindings in one pipeline", MAXB); return 0; }
            k.b[k.n].binding = b->binding; k.b[k.n].desc = b->desc; k.b[k.n].count = b->count ? b->count : 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage);
            ndesc += k.b[k.n].count; k.n++;
        }
        if (vka_tf_shader(s)) {
            uint32_t mask = vka_tf_bindings(s);
            if (k.n + __builtin_popcount(mask) > MAXB) return 0;
            for (unsigned i = 0; i < 5; i++) if (mask & (1u << i)) {
                k.b[k.n++] = (typeof(k.b[0])){.binding = TF_JOB_BINDING + i, .desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                              .count = 1, .stages = (uint16_t)stage_bit(s->e->stage)};
                ndesc++;
            }
        }
        if (s->memu && k.n + (s->memu == 3 ? 4 : 3) <= MAXB) {   // a task / mesh shader drawn through compute (vka_memu.c): the arena, and for its compute form the control words, the records and the push constant
            int cf = s->memu == 1 || s->memu == 3;   // (3: a task shader's, which also binds the occlusion test's buffer)
            if (cf) { k.b[k.n].binding = VKA_MEMU_CTL_BINDING; k.b[k.n].desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; k.b[k.n].count = 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage); ndesc++; k.n++; }
            k.b[k.n].binding = VKA_MEMU_ARENA_BINDING; k.b[k.n].desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; k.b[k.n].count = 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage); ndesc++; k.n++;
            if (cf) { k.b[k.n].binding = VKA_MEMU_REC_BINDING; k.b[k.n].desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; k.b[k.n].count = 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage); ndesc++; k.n++;
                      k.pc |= (uint32_t)stage_bit(s->e->stage); }
            if (s->memu == 3) { k.b[k.n].binding = VKA_MEMU_OCC_BINDING; k.b[k.n].desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; k.b[k.n].count = 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage); ndesc++; k.n++; }
        }
        if (s->gs_fx > 0 && k.n < MAXB) {   // the claim words of a geometry shader that writes memory (vka_spv_gs_claim)
            k.b[k.n].binding = VKA_GS_CLAIM_BINDING; k.b[k.n].desc = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; k.b[k.n].count = 1; k.b[k.n].stages = (uint16_t)stage_bit(s->e->stage); ndesc++; k.n++;
        }
    }
    // Sorted by binding, so the same set of records gives the same key whatever the order of stages
    for (uint32_t i = 1; i < k.n; i++) for (uint32_t j = i; j > 0 && k.b[j - 1].binding > k.b[j].binding; j--) { typeof(k.b[0]) t = k.b[j]; k.b[j] = k.b[j - 1]; k.b[j - 1] = t; }
    uint64_t h = fnv(&k, sizeof k, 1469598103934665603ull);
    pthread_mutex_lock(&g_mu);
    vka_layout *L = km_get(&g_layouts, &k, h);
    if (L) { *out = *L; pthread_mutex_unlock(&g_mu); return out->layout != VK_NULL_HANDLE; }
    L = calloc(1, sizeof *L);
    L->ndesc = ndesc; L->push = V.push_desc && ndesc <= V.max_push;
    VkDescriptorSetLayoutBinding *lb = calloc(k.n ? k.n : 1, sizeof *lb);
    for (uint32_t i = 0; i < k.n; i++) lb[i] = (VkDescriptorSetLayoutBinding){k.b[i].binding, (VkDescriptorType)k.b[i].desc, k.b[i].count, k.b[i].stages, NULL};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = L->push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0, .bindingCount = k.n, .pBindings = lb};
    VkResult r = vk.vkCreateDescriptorSetLayout(V.dev, &li, NULL, &L->set0);
    free(lb);
    if (!r) {
        // set 1 the pool (bindless tables), set 2 the pool reads' bitmap when they are reported (vka_tex.c "Texture pool reads")
        VkDescriptorSetLayout sets[3] = {L->set0, vka_bindless_layout(), vka_pfb_layout()};
        VkPushConstantRange pr = {(VkShaderStageFlags)k.pc, 0, VKA_MEMU_PUSH_BYTES};
        VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = !sets[1] ? 1 : sets[2] ? 3 : 2, .pSetLayouts = sets, .pushConstantRangeCount = k.pc ? 1 : 0, .pPushConstantRanges = &pr};
        r = vk.vkCreatePipelineLayout(V.dev, &pi, NULL, &L->layout);
    }
    if (r) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("pipeline layout of %u bindings (%u descriptors): %d", k.n, ndesc, r); L->layout = VK_NULL_HANDLE; }
    if (r && !keep_fail) { if (L->set0) vk.vkDestroyDescriptorSetLayout(V.dev, L->set0, NULL); free(L); pthread_mutex_unlock(&g_mu); return 0; }
    km_put(&g_layouts, &k, h, L); g_nlayouts++;
    *out = *L;
    pthread_mutex_unlock(&g_mu);
    return out->layout != VK_NULL_HANDLE;
}


// ---------- The pipeline cache ----------
// DM_VK_PCACHE (restart): unset = $DM_TEMP/vk_pipelines[-<driver>]-fp0.bin (-fp0: the cache's generation, vka_fpenv.h VKA_PCACHE_GEN); a path = that file, as named; 0 = no
// file (the run starts empty and keeps nothing: a cold run). DM_VK_GUEST_FPCR=1 keeps no file either: its pipelines are compiled with the game's FPCR, and no later run
// may read them (vka_fpenv.h). The files of the generation before (vk_pipelines[-<driver>].bin, pipelines compiled with the game's flush-to-zero FPCR before 2026-11-08)
// are removed when the default file is opened, with their stamps. Before 2026-11-03 "0"
// was taken as a file named 0 in the working folder, so a second "cold" run read the first one's pipelines back (stutter-agent cold2gpl: 10 MB read, warm)
// The file is kept for one shader library at a time: its stamp <file>.lib (vka_pckeep.h; written with each save) names the library it was saved with (vka_shader_lib_id) and
// lists the shaders whose pipelines it holds with their entry hashes. A file of another library is read when its shaders are mostly byte for byte the same in this one
// (a restamped library, a delta update): the stale shaders it holds (changed or dropped since) may be at most DM_VK_PCACHE_KEEP percent (restart; default 50; 0 = a file of
// another library is never read) of the live ones, counted over every update the file was carried across; otherwise, or with no stamp, the run starts empty and its first
// save replaces the file. Before 2026-11-08 the file kept the shaders of every library ever played, and a driver that deserializes and uploads every shader of a cache when
// it is opened (Mesa's vk_pipeline_cache_load; Turnip gives each its code and private memory) paid for all of them: Ocarina of Time's 72 MB Turnip cache held 1,791 shaders,
// two of them from libraries before the HMMA spill fix with 80 and 54 KB of private memory a fiber, and opening it committed 5.2 GB of GPU memory, after which the game
// was killed by lmkd at its first 3D frames (docs/reference/memory.md "Pipeline cache of earlier shader libraries"). From then until the stamp listed its shaders, every
// library update started empty, and the first start after one waited minutes for its pipelines (docs/reference/memory.md "A shader library update that threw the
// pipeline cache away")
static uint64_t g_pc_lib;   // the library this run's cache file is stamped with (0: none known; no stamp written)
static int g_pc_persisted;   // under g_save_mu after startup
static _Atomic size_t g_pc_size;     // what the driver reported for the cache when its file was last read or written (0: not known), as g_pc_persisted: save_now skips a cache that did not grow
static vka_pck_stamp g_pck;   // the shaders the file was read with that this library has the same, and the stale estimate (the stamp's; written again with this run's)
static uint64_t pck_hash_of(void *ctx, uint64_t key) { (void)ctx; return vka_shader_content(key); }
static VkPipelineCache g_pc; static char g_pc_path[1024], g_pw_path[1100], g_pw_shared[1100]; static _Atomic uint64_t g_made, g_save_ns, g_saved_at; static double g_create_ms;
static uint64_t g_ngfx, g_ncs, g_nfail, g_ncs_over, g_create_ns, g_frame_made;   // all pipelines made (frame path, background and prewarm); g_frame_made / g_create_ns: on the frame path only
static uint64_t g_probe_hit, g_probe_miss, g_probe_miss_ns;          // GPL: the cache-only try before a link (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
static _Atomic uint64_t g_save_ns_total, g_hy_draws, g_pw_wait_ns;
static void pw_load(void); static void pw_start(void); static int pw_save(void); static void unf_load(void); static int pw_pick_on(void);
static void *saver_main(void *a);
static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;   // one save at a time (the saver thread, a forced save)
static vka_save_queue g_save_queue = VKA_SAVE_QUEUE_INIT;
static int g_sv_up;
// The boot predictor (vka_prediction.inc, at the end of this file)
static int g_pred_on;   // DM_VK_PREDICT and its files usable (pred_conf, before the saver thread and the prewarm threads start)
static int pred_plan_once(void); static void pred_conf(int fresh); static void pred_files_load_once(void); static void pred_files_save(void); static void pred_poke(uint64_t t); static void pred_phase(void); static void pred_store_uncache(void);
static void pred_mesh_summary(void);
// The cache file's entries left where they lie (android/tools/thor-turnip/pcache-ref.patch, in the bundled oq Turnip). Asked through a private structure chained to
// the create info, that Turnip keeps each entry as a reference into the mapped file and makes the shader, and uploads it, only when a pipeline first looks it up. Eager
// loading took 685 MiB of malloc for Ocarina of Time's 593 MB file (2026-12-09), 252 MiB of it shaders no pipeline of the run used, and put every one in GPU memory.
// Its answer (honoured) means the mapping must stay for the process. It never changes under the entries: a save writes another file and renames it over this one
// (vka_cachefile.h), and this mapping keeps the old one. Any other Turnip ignores the structure and copies as before; it goes to no other driver
#define VKA_PC_REF_STYPE ((VkStructureType)0x41575043)
typedef struct { VkStructureType sType; const void *pNext; uint32_t requested, honoured; } vka_pc_ref;
static const void *g_pc_map; static size_t g_pc_map_len;
// The mapped file's pages out of memory once read (the load walks every entry, a save copies every entry still in the file): an entry a pipeline asks for later is read
// again from flash, a few KB
static void pc_map_release(void) { if (g_pc_map) madvise((void *)g_pc_map, g_pc_map_len, MADV_PAGEOUT); }
// Before a save's copy: the file read in order on the saver's thread. The copy (vkGetPipelineCacheData) holds the driver's cache lock while it reads every entry still in
// the file, in its hash order: from flash that is hundreds of MB of scattered faults with every pipeline lookup waiting on the lock; read here first, it copies from memory
static void pc_map_prefetch(void) {
    if (!g_pc_map) return;
    madvise((void *)g_pc_map, g_pc_map_len, MADV_WILLNEED);
    volatile uint8_t sink = 0; const volatile uint8_t *p = g_pc_map;
    for (size_t o = 0; o < g_pc_map_len; o += 4096) sink ^= p[o];
    (void)sink;
}
static void pc_open_once(void) {
    const char *e = getenv("DM_VK_PCACHE"), *t = getenv("DM_TEMP"), *home = getenv("HOME");
    if ((e && !strcmp(e, "0")) || vka_fp_guest()) g_pc_path[0] = 0;
    else if (e && *e) snprintf(g_pc_path, sizeof g_pc_path, "%s", e);
    else if ((t && *t) || (home && *home)) {   // a custom driver (DM_VK_DRIVER) keeps its own file, so switching drivers leaves the system driver's cache alone
        const char *dt = vka_driver_tag(), *dir = t && *t ? t : home;
        vka_pcache_name(g_pc_path, sizeof g_pc_path, dir, dt, VKA_PCACHE_GEN);
        char old[1024], olds[1100]; vka_pcache_name(old, sizeof old, dir, dt, "");   // the generation before: never read again
        snprintf(olds, sizeof olds, "%s.lib", old);
        if (!unlink(old)) VLOGQ(pso, "pipeline cache %s of the generation before " VKA_PCACHE_GEN " (compiled with the game's FPCR) removed", old);
        unlink(olds);
    }
    // The prewarm list (pw_*): the pipeline keys of earlier runs on this driver, a file per driver as the cache (vka_fpenv.h vka_pwlist_name), so a profile's seed can be
    // made from one driver's runs; the game's lists of its other drivers are taken as starters (game_list_next). DM_VK_PREWARM_FILE overrides; with DM_VK_PCACHE, <that file>.keys
    const char *pf = getenv("DM_VK_PREWARM_FILE");
    g_pw_shared[0] = 0;
    if (pf && *pf) snprintf(g_pw_path, sizeof g_pw_path, "%s", pf);
    else if (e && *e && strcmp(e, "0")) snprintf(g_pw_path, sizeof g_pw_path, "%s.keys", e);
    else if ((t && *t) || (home && *home)) {
        const char *dir = t && *t ? t : home;
        vka_pwlist_name(g_pw_path, sizeof g_pw_path, dir, vka_driver_tag());
        snprintf(g_pw_shared, sizeof g_pw_shared, "%s/" VKA_PWLIST_SHARED, dir);   // (every driver's list before 2026-11-18: pw_load takes it once)
    }
    size_t mapped = 0;
    const void *data = g_pc_path[0] ? vka_cache_map(g_pc_path, &mapped) : NULL;
    size_t n = mapped;
    if (data) {
        // The header names the device: a cache of another driver is dropped here (the driver would ignore it too)
        if (!vka_cache_header_matches(data, n, VK_PIPELINE_CACHE_HEADER_VERSION_ONE, V.props.vendorID, V.props.deviceID, V.props.pipelineCacheUUID)) { VLOGQ(pso, "pipeline cache %s has an incompatible header: started empty", g_pc_path); n = 0; }
    }
    g_pc_lib = g_pc_path[0] ? vka_shader_lib_id() : 0;
    memset(&g_pck, 0, sizeof g_pck);
    if (n && g_pc_lib) {   // the stamp: the library the file was saved with and the shaders it holds
        char sp[1100]; snprintf(sp, sizeof sp, "%s.lib", g_pc_path);
        char *sb = NULL; long sl = 0; FILE *sf = fopen(sp, "rb");
        if (sf) { fseek(sf, 0, SEEK_END); sl = ftell(sf); fseek(sf, 0, SEEK_SET); if (sl > 0 && sl < (64l << 20) && (sb = malloc((size_t)sl)) && fread(sb, 1, (size_t)sl, sf) != (size_t)sl) sl = 0; fclose(sf); }
        vka_pck_stamp old; vka_pck_parse(sb ? sb : "", sb ? (size_t)sl : 0, &old); free(sb);
        int keep = VKA_ENV("DM_VK_PCACHE_KEEP", 50); size_t live, changed; uint64_t dead; uint64_t t0 = now_ns();
        int d = vka_pck_decide(&old, g_pc_lib, keep, pck_hash_of, NULL, &g_pck, &live, &changed, &dead);
        double ms = (now_ns() - t0) / 1e6;
        switch (d) {
        case VKA_PCK_CARRIED:
            VLOGQ(pso, "pipeline cache %s (%zu bytes) is of another shader library: kept, %zu of the %zu shaders it lists are byte for byte the same in this one (%zu changed or dropped: "
                 "their pipelines are made again), %llu stale shaders in the file in all, at most %d%% of the kept ones allowed (DM_VK_PCACHE_KEEP; %.0f ms)", g_pc_path, n, live, old.n, changed,
                 (unsigned long long)dead, keep, ms); break;
        case VKA_PCK_UNVERIFIED:
            VLOGQ(pso, "pipeline cache %s (%zu bytes) is of another shader library: kept, its stamp (an older host's) names one library but lists no shaders; they are counted from this "
                 "run on", g_pc_path, n); break;
        case VKA_PCK_STALE:
            VLOGQ(pso, "pipeline cache %s (%zu bytes) is of another shader library: started empty, %zu of the %zu shaders it lists are the same in this one, %llu stale (changed or "
                 "dropped by this and earlier updates), over DM_VK_PCACHE_KEEP=%d%% of them; the next save replaces it (%.0f ms)", g_pc_path, n, live, old.n,
                 (unsigned long long)(old.dead + changed), keep, ms); n = 0; break;
        case VKA_PCK_OFF:
            VLOG("pipeline cache %s (%zu bytes) is of another shader library: started empty (DM_VK_PCACHE_KEEP=0; the next save replaces it)", g_pc_path, n); n = 0; break;
        case VKA_PCK_NO_STAMP:
            VLOGQ(pso, "pipeline cache %s (%zu bytes) is not stamped with its shader library: started empty (it may hold every library's shaders, which would all be loaded; the next "
                 "save replaces it)", g_pc_path, n); n = 0; break;
        default: break;
        }
        if (!vka_pck_reads(d)) vka_pck_free(&g_pck);
        vka_pck_free(&old);
    }
    vka_pc_ref ref = {VKA_PC_REF_STYPE, NULL, 1, 0};
    VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .pNext = n && V.driver_id == VK_DRIVER_ID_MESA_TURNIP ? &ref : NULL,
                                    .initialDataSize = n, .pInitialData = n ? data : NULL};
    VkResult r = vk.vkCreatePipelineCache(V.dev, &ci, NULL, &g_pc);
    int by_ref = data && !r && n && ref.honoured;
    if (by_ref) { g_pc_map = data; g_pc_map_len = mapped; pc_map_release(); }   // (kept for the process: the driver's entries point into it)
    else if (data) munmap((void *)data, mapped);   // (the driver holds its own copy now: the file's pages are not needed this run)
    if (data) vka_cache_drop_file(g_pc_path);
    if (r && n) { ci.initialDataSize = 0; ci.pInitialData = NULL; r = vk.vkCreatePipelineCache(V.dev, &ci, NULL, &g_pc); vka_pck_free(&g_pck); n = 0; }   // (started empty after all)
    if (r) { g_pc = VK_NULL_HANDLE; VRED("vkCreatePipelineCache %d: pipelines are built without a cache", r); }
    else VLOGQ(pso, "pipeline cache %s: %zu bytes read (its stamp lists %zu shaders, %llu stale)%s", g_pc_path[0] ? g_pc_path : e && !strcmp(e, "0") ? "(none: DM_VK_PCACHE=0)" : vka_fp_guest() ? "(none: DM_VK_GUEST_FPCR=1)" : "(not kept: no DM_TEMP or HOME)", n,
              g_pck.n, (unsigned long long)g_pck.dead, by_ref ? "; its entries stay in the mapped file until a pipeline asks for them" : n ? "; the driver copied every entry" : "");
    if (!r && n) atomic_store(&g_save_ns, now_ns());   // the loaded snapshot already covers startup; an ordinary save is due after its interval
    g_pc_persisted = !r && n && g_pc_lib;
    if (g_pc_persisted) {   // (a size query copies nothing: Mesa adds up its objects' sizes)
        uint64_t t0 = now_ns(); size_t q = 0;
        if (vk.vkGetPipelineCacheData(V.dev, g_pc, &q, NULL) == VK_SUCCESS) g_pc_size = q;
        VLOGQ(pso, "pipeline cache: the driver reports %zu bytes for what it read (%.0f ms); it is written again only once it has grown", g_pc_size, (now_ns() - t0) / 1e6);
    }
    unf_load();
    pw_load();
    pred_conf(n == 0);
    pthread_t th;
    if (!pthread_create(&th, NULL, saver_main, NULL)) { pthread_detach(th); g_sv_up = 1; }
    pw_start();
}
static void pc_open(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, pc_open_once); }   // (the prewarm threads it starts call it too: they wait for it)
// The cache and the prewarm list to their files. vkGetPipelineCacheData runs without g_mu (the cache is internally synchronized): holding it there kept the replay thread's
// pipeline lookups waiting for a 17 MB copy once a minute
static int save_now(void) {
    uint64_t t = now_ns();
    if (g_pred_on) pred_files_save();   // (the declared programs, before the recipes)
    int keys = pw_save();
    // Recipes are CPU-owned. A device loss can race a save queued by the previous frame.
    if (vka_hung()) {
        if (keys > 0) VLOG("prewarm list: %d pipeline recipes saved after device loss", keys);
        return 0;
    }
    uint64_t made = atomic_load_explicit(&g_made, memory_order_relaxed);
    size_t n = 0, written = 0;
    vka_cache_snapshot snapshot = {.fd = -1};
    int unchanged = 0;
    int published = 0;
    int same = 0;
    if (g_pc && g_pc_path[0] && made != g_saved_at) {
        // Pipelines the driver made from its cache count as made too, so a warm start that compiled nothing was due a save, and the save copied and wrote the whole
        // cache again (Kirby Air Riders: 1.3 GB twelve seconds after it was read, at the start's lowest free memory). The driver's cache only gains objects, so one
        // that reports the size it had when the file was read or last written holds what the file holds: no snapshot (vka_cache_same_size)
        size_t q0 = 0;
        same = g_pc_persisted && g_pc_size && vk.vkGetPipelineCacheData(V.dev, g_pc, &q0, NULL) == VK_SUCCESS && vka_cache_same_size(1, g_pc_size, q0);   // (asked only when it can match)
        g_pc_persisted = 0;
        // The cache grows between the size query and the copy while prewarm and optimizer threads add pipelines: the copy then answers VK_INCOMPLETE with a partial
        // blob. Retry with a quarter more room after an incomplete copy.
        VkResult gr = same ? VK_SUCCESS : VK_INCOMPLETE;
        if (!same) pc_map_prefetch();
        for (int tr = 0; tr < 3 && gr == VK_INCOMPLETE && !vka_hung(); tr++) {
            size_t q = 0;
            gr = vk.vkGetPipelineCacheData(V.dev, g_pc, &q, NULL);
            if (gr != VK_SUCCESS || vka_hung()) break;
            if (!q) { gr = VK_ERROR_UNKNOWN; break; }
            vka_cache_snapshot_close(&snapshot);
            size_t capacity = tr && q <= SIZE_MAX - q / 4 ? q + q / 4 : q;
            if (!vka_cache_snapshot_open(&snapshot, g_pc_path, capacity)) {
                static _Atomic int k;
                if (atomic_fetch_add(&k, 1) < 4) VRED("pipeline cache: could not reserve %zu bytes for a snapshot; retaining the prior cache for retry", capacity);
                gr = VK_ERROR_OUT_OF_HOST_MEMORY;
                break;
            }
            if (vka_hung()) break;
            n = capacity;
            gr = vk.vkGetPipelineCacheData(V.dev, g_pc, &n, snapshot.data);
            if (gr == VK_SUCCESS && (n > capacity || !vka_cache_header_matches(snapshot.data, n, VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
                                            V.props.vendorID, V.props.deviceID, V.props.pipelineCacheUUID))) gr = VK_ERROR_UNKNOWN;
        }
        if (gr == VK_ERROR_DEVICE_LOST) vka_device_lost("pipeline cache read");
        if (same) published = 2;   // (the file is the cache already; its stamp below is still brought up to date)
        else if (gr == VK_SUCCESS && !vka_hung()) {
            published = snapshot.fd >= 0 ? vka_cache_snapshot_publish(&snapshot, g_pc_path, n, vka_hung)
                                         : vka_cache_publish(g_pc_path, snapshot.data, n, 1, vka_hung);
        }
        vka_cache_snapshot_close(&snapshot);
        if (!same) pc_map_release();   // (the copy read the entries still in the mapped file)
        if (!published && vka_hung()) return 0;
        if (gr != VK_SUCCESS) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 4) VRED("pipeline cache not saved: vkGetPipelineCacheData %d; the next save tries again", (int)gr); }
        else {
            if (published) {
                unchanged = published == 2;
                written = unchanged ? 0 : n;
                if (!same) g_pc_size = n;
                // Its stamp after it: the shaders it was read with that this library keeps, and those this run made. Written whole or not at all (a stamp that
                // cannot be written is removed, and the next run starts empty)
                char sp[1100]; snprintf(sp, sizeof sp, "%s.lib", g_pc_path);
                size_t nr = 0, tl = 0; vka_pck_ent *run = g_pc_lib ? vka_shader_made(&nr) : NULL;
                char *txt = g_pc_lib ? vka_pck_format(g_pc_lib, g_pck.dead, g_pck.ent, g_pck.n, run, nr, &tl) : NULL; free(run);
                g_pc_persisted = txt && vka_cache_replace(sp, txt, tl);
                if (!g_pc_persisted) unlink(sp);
                if (g_pc_persisted || !g_pc_lib) g_saved_at = made;
                free(txt);
            }
            else { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 2) VRED("pipeline cache not written to %s", g_pc_path); }
        }
    }
    uint64_t dt = now_ns() - t; atomic_fetch_add(&g_save_ns_total, dt);
    if (published || keys > 0) VLOGQ(pso, "pipeline cache: %zu bytes written to %s (%llu pipelines made this run), prewarm list %d keys, %.0f ms (cache unchanged %d%s)", written, g_pc_path[0] ? g_pc_path : "(none)",
                            (unsigned long long)made, keys, dt / 1e6, unchanged, same ? ": the driver's cache has not grown, not copied" : "");
    return g_pc_persisted && keys >= 0;
}
static void *saver_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk-pcache"); vka_fp_host("vk-pcache");
    if (g_pred_on) pred_files_load_once();   // (here, unless the hold's plan came first: hold_plan)
    for (;;) {
        enum vka_save_work work = vka_save_next(&g_save_queue);
        pthread_mutex_lock(&g_save_mu);
        if (work == VKA_SAVE_ALL) save_now();
        else {
            if (g_pred_on) pred_files_save();
            int keys = pw_save();
            if (keys > 0) VLOGQ(pso, "prewarm list: %d pipeline recipes saved independently of the driver cache", keys);
        }
        pthread_mutex_unlock(&g_save_mu);
    }
    return NULL;
}
// From the replay thread at each submission, and after a pipeline that took over 1 s on the frame path (a cold first 3D frame is one submission of a minute or more of
// pipelines, and a run stopped in it saved none of them, so every run started cold again: Ocarina of Time, 2026-11-08): a save is due DM_VK_PCACHE_SAVE_S seconds (default
// 20) after the last one when pipelines were made since; it runs on the saver thread. force 1 (the end of the run, the shader library check): now, on the caller's thread.
// force 2 (a pipeline that took over 1 s): due DM_VK_PCACHE_SAVE_SLOW_S (default 3) after the last save, on the saver thread. With the 20 s rule a slow one made in the last
// 20 s of a run was lost when the process was stopped or killed, and the next run made it again on the frame path: Ocarina of Time's compute pipeline 3d0d6d61bb9076e7,
// 3.1 s in run p-sys1 five seconds after its last save, 2.3 s again in the warm run after it (2026-11-08). A cache over 32 MiB outside the boot hold follows vka_save_wait_s
// instead: not saved on a schedule in play (DM_VK_PCACHE_SAVE_BIG_S 0), only at suspend, at Stop and in the hold; the boot hold makes from the recipes what a lost save would have kept
static _Atomic int g_prep;   // (the boot hold, vka_pso_prepare_hold below)
void vka_pso_save(int force) {
    if (!g_pc) return;
    if (force == 1) vka_compute_report_log();
    uint64_t t = now_ns();
    if (g_pred_on && force != 1) pred_poke(t);
    if (force != 1) {
        uint64_t made = atomic_load_explicit(&g_made, memory_order_relaxed), saved = g_saved_at;
        if (made <= saved) return;
        static _Atomic uint64_t g_quiet_made, g_quiet_ns;   // the pipeline count the last check saw and when it last changed (vka_save_wait_s quiet_s)
        int big = g_pc_size > (32u << 20) && !atomic_load_explicit(&g_prep, memory_order_relaxed);
        if (big && atomic_exchange(&g_quiet_made, made) != made) atomic_store(&g_quiet_ns, t);   // (a new pipeline since the last look: the quiet starts again)
        int s = vka_save_wait_s(force, big, (t - atomic_load(&g_quiet_ns)) / 1e9, VKA_ENV("DM_VK_PCACHE_SAVE_S", 20), VKA_ENV("DM_VK_PCACHE_SAVE_SLOW_S", 3),
                                VKA_ENV("DM_VK_PCACHE_SAVE_BIG_S", 0), VKA_ENV("DM_VK_PCACHE_SAVE_CALM_S", 10));
        if (s < 0) return;
        uint64_t last = atomic_load(&g_save_ns);
        if (t <= last || t - last < (uint64_t)s * 1000000000ull || !atomic_compare_exchange_strong(&g_save_ns, &last, t)) return;
        if (g_sv_up) { vka_save_request(&g_save_queue, VKA_SAVE_ALL); return; }
    } else atomic_store(&g_save_ns, t);
    pthread_mutex_lock(&g_save_mu); save_now(); pthread_mutex_unlock(&g_save_mu);
}
// Import must distinguish compiled pipelines from a cache that was actually persisted.
// Include the shader library and the driver's pipeline-cache UUID in import checkpoints.
uint64_t vka_compute_cache_id(int *accepted) {
    pc_open();
    pthread_mutex_lock(&g_save_mu);
    *accepted = g_pc_persisted;
    pthread_mutex_unlock(&g_save_mu);
    // Version 2 includes the bindless pool in offline pipeline layouts. The older
    // cursor may say every shader was made with only set 0. Keep the driver blob:
    // it can still contain valid entries built by earlier game runs.
    uint32_t plan[] = {2, vka_bindless_layout() != VK_NULL_HANDLE, vka_pfb_layout() != VK_NULL_HANDLE,
                       vka_tex_pfb_flags(), vka_shader_sg_pin(DMSH_VK_STAGE_CS)};
    return fnv(plan, sizeof plan, fnv(V.props.pipelineCacheUUID, VK_UUID_SIZE, g_pc_lib));
}
int vka_pso_checkpoint(void) {
    if (!g_pc) return 0;
    pthread_mutex_lock(&g_save_mu);
    int saved = save_now();
    pthread_mutex_unlock(&g_save_mu);
    return saved;
}
void vka_gpl_line(char *out, size_t n);
void vka_pso_async_line(char *out, size_t n);
static _Atomic uint32_t g_ps_loads, g_ps_failed;   // the prediction store's loads in play (vka_prediction.inc ps_obtain): made, failed (then the normal path)
void mtl_pso_line(char *out, size_t n) {
    if (!n) return;
    int k = snprintf(out, n, "%llu graphics + %llu compute pipelines (%llu failed, %llu compute (program, layout) pairs not made for shared memory, %llu on the frame path), %llu set layouts, %.0f ms creating", (unsigned long long)g_ngfx, (unsigned long long)g_ncs,
                     (unsigned long long)g_nfail, (unsigned long long)g_ncs_over, (unsigned long long)g_frame_made, (unsigned long long)g_nlayouts, g_create_ms);
    unsigned loads = atomic_load(&g_ps_loads), failed = atomic_load(&g_ps_failed);
    if ((loads || failed) && k > 0 && (size_t)k < n)
        k += snprintf(out + k, n - k, ", %u predicted pipelines loaded from the store (%u could not be)", loads, failed);
    if (V.gpl && k > 0 && (size_t)k + 3 < n) { memcpy(out + k, "; ", 3); vka_gpl_line(out + k + 2, n - (size_t)k - 2); }
    size_t o = strlen(out); char a[400]; vka_pso_async_line(a, sizeof a);
    if (a[0] && o + 2 < n) snprintf(out + o, n - o, "; %s", a);
}

// The long-frame log's counters (hle_nvn.c): pipelines made on the frame path and the time it took, cumulative (it takes each frame's difference). Background and prewarm
// pipelines are not the frame's. Shader modules are made with the shader (vka_shader_make), not counted here
void mtl_create_stats(uint64_t *lib, uint64_t *pso) { pthread_mutex_lock(&g_mu); if (lib) *lib = 0; if (pso) *pso = g_frame_made; pthread_mutex_unlock(&g_mu); }
void mtl_create_ns(uint64_t *lib_ns, uint64_t *pso_ns) { pthread_mutex_lock(&g_mu); if (lib_ns) *lib_ns = 0; if (pso_ns) *pso_ns = g_create_ns; pthread_mutex_unlock(&g_mu); }
// "draws with a hybrid pipeline" of the [longframe] line: on Android, draws recorded with a fast-linked GPL pipeline (before its optimized one took its place); made = pipelines
// linked. (The Mac's hybrid pipelines are its pulling stand-ins; this stub returned 0 on Android until 2026-11-03, whatever GPL did)
static uint64_t g_nlinked_pub;
void mtl_hybrid_stats(uint64_t *draws, uint64_t *made, uint64_t *none) { if (draws) *draws = atomic_load(&g_hy_draws); if (made) *made = __atomic_load_n(&g_nlinked_pub, __ATOMIC_RELAXED); if (none) *none = 0; }
// Pipeline-side attribution for the [longframe] line (vka_extra.c): the saver's time, the frame path's waits for a prewarm thread making the same pipeline
void vka_pso_waits(uint64_t *save_ns, uint64_t *pw_wait_ns) { if (save_ns) *save_ns = atomic_load(&g_save_ns_total); if (pw_wait_ns) *pw_wait_ns = atomic_load(&g_pw_wait_ns); }

// ---------- Graphics pipelines ----------
// The map's value: the pipeline (VK_NULL_HANDLE = failed, its draws skipped), whether it is a fast-linked one, and whether a thread is still making it (busy: the frame path
// waits for that thread instead of making it a second time). p and linked change in place when the optimized pipeline replaces the linked one
typedef struct gval { VkPipeline p; uint8_t linked, busy, pw; pid_t tid; uint64_t pw_hash; } gval;   // pw, tid: a prewarm thread is making it (busy), that thread (busy_wait)
typedef struct { vka_shader *sh[VKA_NSTAGE]; VkPipelineLayout layout; vka_gkey k; } gkey_full;   // (sh[5], compute, stays NULL)
static kmap g_gfx = {.klen = sizeof(gkey_full)};
static pthread_cond_t g_busy_cv = PTHREAD_COND_INITIALIZER;
// The create info of a graphics pipeline, built in place (its members point at one another): the whole pipeline and each stage library take their parts from it
typedef struct {
    VkPipelineShaderStageCreateInfo ss[5]; uint32_t ns; VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg[5];
    VkBool32 gl_true; uint32_t afunc; VkSpecializationMapEntry me, ae; VkSpecializationInfo spec, aspec;
    VkVertexInputBindingDescription vb[33]; VkVertexInputAttributeDescription va[32]; VkVertexInputBindingDivisorDescription vd[33];
    VkPipelineVertexInputDivisorStateCreateInfo vds; VkPipelineVertexInputStateCreateInfo vi; VkPipelineInputAssemblyStateCreateInfo ia; VkPipelineTessellationStateCreateInfo ts;
    VkPipelineTessellationDomainOriginStateCreateInfo domain_origin;
    VkPipelineViewportStateCreateInfo vp; VkPipelineRasterizationStateCreateInfo rs; VkPipelineMultisampleStateCreateInfo ms; VkPipelineDepthStencilStateCreateInfo ds;
    VkPipelineColorBlendAttachmentState cb[8]; VkPipelineColorBlendStateCreateInfo bs; VkDynamicState dyn[24]; VkPipelineDynamicStateCreateInfo dy;
    VkFormat cf[8]; VkPipelineRenderingCreateInfo ri; VkGraphicsPipelineCreateInfo ci; int tess, mesh;   // mesh: a task / mesh pipeline (pstate_fill)
    VkDescriptorSetLayout set0;   // the layout's set 0 (the library probe's independent-sets layout)
    vka_shader *sh[VKA_NSTAGE]; int pinned;   // pinned: pstate_fill holds sh's modules until pstate_free (vka_shader_pin)
} pstate;
// A pstate from calloc: its shaders' modules are given back when no other build uses them (vka_modhold.h), then the state is freed
static void pstate_free(pstate *P) { if (P && P->pinned) vka_shader_unpin(P->sh, VKA_NSTAGE); free(P); }

// A VkFormat's class for colour outputs: 1 UINT, 2 SINT, 0 the rest (float, normalized, scaled)
static int vkf_int_class(uint32_t f) {
    static const uint16_t u[] = {13, 20, 27, 34, 41, 48, 55, 62, 68, 74, 81, 88, 95, 98, 101, 104, 107, 110, 113, 116, 119};
    for (size_t i = 0; i < sizeof u / sizeof *u; i++) { if (f == u[i]) return 1; if (f == u[i] + 1u) return 2; }
    return 0;
}
// VKA_FS_RETYPE: the pixel shader's float outputs (fout_types) that it writes (fout_mask) into UINT / SINT attachments of the key: retyped in its module (vka_shader_fout_module)
static void fout_masks(const vka_shader *fs, const vka_gkey *k, uint32_t *um, uint32_t *sm) {
    *um = *sm = 0;
    for (uint32_t i = 0; i < k->ncolor && i < 8; i++) {
        int c = vkf_int_class(k->cfmt[i]);
        if (c && (fs->e->fout_mask >> i & 1) && (fs->e->fout_types >> (2 * i) & 3) == DMSH_VK_TYPE_FLOAT) { if (c == 1) *um |= 1u << i; else *sm |= 1u << i; }
    }
}
// 0 = a stage's module is missing (logged by vka_shader_module). The stage modules are the caller's until its pstate_free, also after a 0
static int pstate_fill(pstate *P, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k) {
    memset(P, 0, sizeof *P);
    memcpy(P->sh, sh, sizeof P->sh);
    vka_shader_pin(P->sh, VKA_NSTAGE); P->pinned = 1;
    // Stages: vertex, tess control, tess evaluation, geometry, fragment; the GL depth constant on the last of the first four. A mesh pipeline (NVN2 task and mesh programs,
    // nvnCommandBufferDrawMeshTasks): task (optional), mesh, fragment, the GL depth constant on the mesh stage; it has no vertex input or input assembly state
    static const int ovtx[5] = {0, 3, 4, 2, 1}, omesh[5] = {6, 7, 1, -1, -1};
    const int mesh = sh[7] != NULL, *order = mesh ? omesh : ovtx, nord = mesh ? 3 : 5;
    int last_pre = -1;
    for (int i = 0; i < nord - 1; i++) if (sh[order[i]]) last_pre = order[i];
    P->gl_true = VK_TRUE; P->me = (VkSpecializationMapEntry){DMSH_VK_SPEC_GL_DEPTH, 0, sizeof(VkBool32)}; P->spec = (VkSpecializationInfo){1, &P->me, sizeof P->gl_true, &P->gl_true};
    P->afunc = k->alpha_func; P->ae = (VkSpecializationMapEntry){DMSH_VK_SPEC_ALPHA_FUNC, 0, sizeof(uint32_t)};   // the alpha test's function on an F_ALPHA_TEST pixel shader
    P->aspec = (VkSpecializationInfo){1, &P->ae, sizeof P->afunc, &P->afunc};
    for (int i = 0; i < nord; i++) {
        vka_shader *s = sh[order[i]]; if (!s) continue;
        int fs = order[i] == 1, gl = k->gl_depth && order[i] == last_pre && (s->e->flags & DMSH_VK_F_GL_DEPTH);
        uint32_t fu = 0, fsm = 0; if (fs && k->fs_variant == VKA_FS_RETYPE) fout_masks(s, k, &fu, &fsm);
        int capture = (order[i] == 0 || order[i] == 2) && vka_tf_shader(s);
        VkShaderModule mod = capture ? vka_tf_module(s, k) : order[i] == 0 && (k->vin_u | k->vin_s) ? vka_shader_vin_module(s, k->vin_u, k->vin_s) : order[i] == 2 && k->gs_fx ? vka_shader_gs_module(s)
                           : fs && k->fs_variant == VKA_FS_RETYPE ? (fu | fsm ? vka_shader_fout_module(s, fu, fsm) : vka_shader_module(s, DMSH_VK_MOD_BASE))
                           : vka_shader_module(s, fs ? k->fs_variant : DMSH_VK_MOD_BASE);
        if (!mod && order[i] == 2 && k->gs_fx) mod = vka_shader_module(s, DMSH_VK_MOD_BASE);   // no module with the claim (logged): the shader as it is
        if (mod && order[i] == 2 && sh[1]) {   // the pixel shader's inputs the geometry shader does not write, added (vka_shader_gs_link_module); none: the module above
            VkShaderModule lm = vka_shader_gs_link_module(s, sh[0], sh[1], k->gs_fx && mod == vka_shader_gs_module(s));
            if (lm) mod = lm;
        }
        if (!mod) return 0;
        // A task or mesh module that reads its subgroup lanes, with its specialization constants folded in instead of VkSpecializationInfo (vka_shader_spec_module)
        VkShaderModule frz = order[i] >= 6 ? vka_shader_spec_module(s, gl) : VK_NULL_HANDLE;
        if (frz) mod = frz;
        // Float textures and images bound to integer texture views (vka_draw.c tex_masks): the module above with them retyped (vka_shader_tex_module); not with the geometry claim
        int rg = vka_shader_tex_range(s);
        if (!capture && rg >= 0 && rg < 5 && (k->tex_u[rg] | k->tex_s[rg])) {
            vka_texmod_key tk = {fs ? (k->fs_variant == VKA_FS_RETYPE ? DMSH_VK_MOD_BASE : k->fs_variant) : DMSH_VK_MOD_BASE, order[i] == 0 ? k->vin_u : 0, order[i] == 0 ? k->vin_s : 0,
                                 fu, fsm, frz ? gl : -1, k->tex_u[rg], k->tex_s[rg]};
            VkShaderModule t = order[i] == 2 && k->gs_fx ? VK_NULL_HANDLE : vka_shader_tex_module(s, &tk);
            if (t) mod = t;
            else VRED_ONCE("%016llx: a stage module with its textures retyped was not made: its integer texture views are read as floats", (unsigned long long)s->key);
        }
        // A pixel module that reports its pool reads was given early depth tests where they give the late ones' result; alpha to coverage, or its alpha test on, takes the
        // twin without them (vka_shader.c "Texture pool reads")
        if (fs) mod = vka_shader_pfb_pick(mod, k->a2c, k->alpha_func);
        uint32_t n = P->ns++;
        P->ss[n] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = (VkShaderStageFlagBits)stage_bit(s->e->stage), .module = mod, .pName = "main",
                                                    .pSpecializationInfo = frz ? NULL : gl ? &P->spec : fs && P->afunc && (s->e->flags & DMSH_VK_F_ALPHA_TEST) ? &P->aspec : NULL};
        uint32_t pin = (s->e->flags & DMSH_VK_F_SUBGROUP) ? vka_shader_sg_pin(s->e->stage) : 0;   // subgroup shaders of a stage whose size the device varies: pinned to the library's (vka_shader_sg_pin)
        if (pin) { P->rsg[n] = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = pin};
                   P->ss[n].pNext = &P->rsg[n]; }
    }
    uint32_t nvb = 0, nva = 0, nvd = 0;
    if (k->vin_static) {
        for (uint32_t i = 0; i < 32; i++) if (k->va[i].used) P->va[nva++] = (VkVertexInputAttributeDescription){i, k->va[i].binding, (VkFormat)k->va[i].fmt, k->va[i].offset};
        for (uint32_t i = 0; i < 33; i++) if (k->vb[i].used) {
            P->vb[nvb++] = (VkVertexInputBindingDescription){i, k->vb[i].stride, k->vb[i].divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
            if (k->vb[i].divisor > 1) P->vd[nvd++] = (VkVertexInputBindingDivisorDescription){i, k->vb[i].divisor};
        }
    }
    P->vds = (VkPipelineVertexInputDivisorStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO, .vertexBindingDivisorCount = nvd, .pVertexBindingDivisors = P->vd};
    P->vi = (VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .pNext = nvd ? &P->vds : NULL, .vertexBindingDescriptionCount = nvb, .pVertexBindingDescriptions = P->vb,
                                                   .vertexAttributeDescriptionCount = nva, .pVertexAttributeDescriptions = P->va};
    P->ia = (VkPipelineInputAssemblyStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = (VkPrimitiveTopology)k->topo};
    P->tess = !mesh && (sh[3] || sh[4]); P->mesh = mesh;
    if (P->tess) {
        P->ts.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
        if (k->topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
            P->ts.patchControlPoints = k->patch_cp;
            P->domain_origin.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO;
            P->domain_origin.domainOrigin = VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
            P->ts.pNext = &P->domain_origin;
        } else P->ts.patchControlPoints = 3;   // pre-rasterization libraries made speculatively without a draw topology
    }
    P->vp = (VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};   // one viewport, as nvn_mtl.m draws
    P->rs = (VkPipelineRasterizationStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .depthClampEnable = k->depth_clamp && V.depth_clamp,
        .polygonMode = (VkPolygonMode)k->poly_mode, .lineWidth = 1.0f};
    P->ms = (VkPipelineMultisampleStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = (VkSampleCountFlagBits)(k->samples ? k->samples : 1), .alphaToCoverageEnable = k->a2c};
    P->ds = (VkPipelineDepthStencilStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .maxDepthBounds = 1.0f};
    for (int i = 0; i < k->ncolor; i++)
        P->cb[i] = (VkPipelineColorBlendAttachmentState){k->att[i].en, (VkBlendFactor)k->att[i].src, (VkBlendFactor)k->att[i].dst, (VkBlendOp)k->att[i].op,
                                                          (VkBlendFactor)k->att[i].srca, (VkBlendFactor)k->att[i].dsta, (VkBlendOp)k->att[i].opa, k->att[i].mask};
    P->bs = (VkPipelineColorBlendStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .logicOpEnable = k->logic_en, .logicOp = (VkLogicOp)k->logic_op, .attachmentCount = k->ncolor, .pAttachments = P->cb};
    static const VkDynamicState base[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_LINE_WIDTH};
    uint32_t nd = 0;
    for (size_t i = 0; i < sizeof base / sizeof *base; i++)   // (a mesh pipeline may not name the primitive topology or restart: it has no input assembly)
        if (!mesh || (base[i] != VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY && base[i] != VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE)) P->dyn[nd++] = base[i];
    if (!k->vin_static && !mesh) P->dyn[nd++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    if (V.depth_bounds) P->dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS;   // NVN's SetDepthBounds, set at the draw (vka_draw.c); the pipeline's own (0, 1) otherwise
    P->dy = (VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = nd, .pDynamicStates = P->dyn};
    for (int i = 0; i < k->ncolor; i++) P->cf[i] = (VkFormat)k->cfmt[i];
    P->ri = (VkPipelineRenderingCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = k->ncolor, .pColorAttachmentFormats = P->cf,
                                            .depthAttachmentFormat = (VkFormat)k->dfmt, .stencilAttachmentFormat = (VkFormat)k->sfmt};
    P->ci = (VkGraphicsPipelineCreateInfo){VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = vka_classic_rp() ? P->ri.pNext : &P->ri, .stageCount = P->ns, .pStages = P->ss, .pVertexInputState = mesh ? NULL : &P->vi,
        .pInputAssemblyState = mesh ? NULL : &P->ia,
        .pTessellationState = P->tess ? &P->ts : NULL, .pViewportState = &P->vp, .pRasterizationState = &P->rs, .pMultisampleState = &P->ms, .pDepthStencilState = &P->ds, .pColorBlendState = &P->bs,
        .pDynamicState = &P->dy, .layout = lay->layout};
    if (vka_classic_rp()) { P->ci.renderPass = vka_rp_compat(P->cf, k->ncolor, (VkFormat)k->dfmt, (VkFormat)k->sfmt, k->samples); P->ci.subpass = 0; }   // DM_VK_CLASSIC_RP
    P->set0 = lay->set0;
    return 1;
}
static const char *stage_name(VkShaderStageFlagBits b) { return b == VK_SHADER_STAGE_VERTEX_BIT ? "vertex" : b == VK_SHADER_STAGE_FRAGMENT_BIT ? "fragment" : b == VK_SHADER_STAGE_GEOMETRY_BIT ? "geometry"
                                                              : b == VK_SHADER_STAGE_TASK_BIT_EXT ? "task" : b == VK_SHADER_STAGE_MESH_BIT_EXT ? "mesh" : "tessellation"; }
// Pipelines being made now (whole pipelines, any thread): the watchdog's dump names them (vka_pso_wait_dump), so a stop inside the driver's compiler says which shaders
// (a frame-pointer backtrace ends in the stripped driver). Slots are claimed with a compare-and-swap; a build that finds none full is simply not listed
enum { NBUILD = 16 };
static struct { _Atomic pid_t tid; _Atomic uint64_t t0, vs, fs; const char *_Atomic what; } g_build[NBUILD];
static void vka_pso_wait_dump(void) {
    uint64_t t = now_ns(); int n = 0;
    for (int i = 0; i < NBUILD; i++) { pid_t id = atomic_load(&g_build[i].tid); if (!id) continue; n++;
        fprintf(stderr, "[dm] [vk] %s being made by thread %d for %.1f s: shaders %016llx %016llx\n", atomic_load(&g_build[i].what), (int)id, (t - atomic_load(&g_build[i].t0)) / 1e9,
                (unsigned long long)atomic_load(&g_build[i].vs), (unsigned long long)atomic_load(&g_build[i].fs)); }
    if (!n) fprintf(stderr, "[dm] [vk] no pipeline being made\n");
}
void crash_set_wait_dump(void (*fn)(void));
static void build_reg(void) { crash_set_wait_dump(vka_pso_wait_dump); }
static int build_begin(const char *what, uint64_t vs, uint64_t fs) {
    static pthread_once_t o = PTHREAD_ONCE_INIT; pthread_once(&o, build_reg);
    for (int i = 0; i < NBUILD; i++) { pid_t z = 0; if (atomic_compare_exchange_strong(&g_build[i].tid, &z, -1)) {
        atomic_store(&g_build[i].what, what); atomic_store(&g_build[i].vs, vs); atomic_store(&g_build[i].fs, fs); atomic_store(&g_build[i].t0, now_ns()); atomic_store(&g_build[i].tid, gettid()); return i; } }
    return -1;
}
// Shaders (pre-rasterization or compute keys) whose build took DM_VK_PREWARM_HEAVY_MS or more on this driver, kept beside its pipeline cache (<cache file>.heavy, a hex key
// a line, appended as they are found). Turnip compiles some of them again every run, cache hit or not (Ocarina of Time: vertex b1f06157308e3b22 8.6-18 s in each of four
// runs), and prewarm threads that start them in the same second all pass the age check of pw_heavy_hold: three at once took 58,619 maps of 65,530. A known one is held
// from its start
enum { NHEAVY = 1024 };
static uint64_t g_heavy[NHEAVY]; static _Atomic int g_heavy_n; static char g_heavy_path[1100]; static pthread_mutex_t g_heavy_mu = PTHREAD_MUTEX_INITIALIZER;
static int heavy_has(uint64_t k) { int n = atomic_load(&g_heavy_n); for (int i = 0; i < n; i++) if (g_heavy[i] == k) return 1; return 0; }
static void heavy_add(uint64_t k, int save) {
    pthread_mutex_lock(&g_heavy_mu);
    int n = atomic_load(&g_heavy_n);
    if (k && n < NHEAVY && !heavy_has(k)) {
        g_heavy[n] = k; atomic_store(&g_heavy_n, n + 1);
        if (!g_heavy_path[0] && g_pc_path[0]) snprintf(g_heavy_path, sizeof g_heavy_path, "%s.heavy", g_pc_path);
        FILE *f = save && g_heavy_path[0] ? fopen(g_heavy_path, "a") : NULL;
        if (f) { fprintf(f, "%016llx\n", (unsigned long long)k); fclose(f); }
    }
    pthread_mutex_unlock(&g_heavy_mu);
}
static void heavy_load(void) {
    if (!g_pc_path[0]) return;
    pthread_mutex_lock(&g_heavy_mu); snprintf(g_heavy_path, sizeof g_heavy_path, "%s.heavy", g_pc_path); pthread_mutex_unlock(&g_heavy_mu);
    FILE *f = fopen(g_heavy_path, "r"); if (!f) return;
    char ln[64]; while (fgets(ln, sizeof ln, f)) { uint64_t k = strtoull(ln, NULL, 16); if (k) heavy_add(k, 0); }
    fclose(f);
    VLOGQ(pso, "long compiles: %d shaders of earlier runs on this driver (%s): prewarm makes them one at a time (DM_VK_PREWARM_HEAVY_MS)", atomic_load(&g_heavy_n), g_heavy_path);
}
// Speculative compiles that did not finish (vka_pwbusy.h): while a prewarm key or an optimizer's twin builds, its shader key is in <cache file>.busy; a key still there at
// the next start was building when the process ended, and joins <cache file>.unfinished, which prewarm and the optimizer leave out on this driver (a workaround for a
// driver compiler that runs away on one shader: Pokopia's af8f64d9f5542ef2, 60-77 s and the process's memory maps on Qualcomm's). A build of it that finishes on any path
// takes it off the list (build_end)
void vka_pso_clean_exit(void);
static int g_spec_exiting;   // under g_unf_mu
static unsigned g_busy_owners[VKPB_MAX];
static vkpb_set g_busy, g_unf; static char g_busy_path[1100], g_unf_path[1100]; static pthread_mutex_t g_unf_mu = PTHREAD_MUTEX_INITIALIZER; static _Atomic int g_unf_n;
static _Atomic uint32_t g_pw_unf;   // prewarm keys left out for it this run
static void unf_write(const char *path, const vkpb_set *s) {   // caller holds g_unf_mu; a temporary file renamed over it, so a crash mid-write leaves the old one
    if (!path[0]) return;
    char b[VKPB_MAX * 17 + 1], tmp[1200]; size_t n = vkpb_format(s, b, sizeof b);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w"); if (!f) return;
    if (fwrite(b, 1, n, f) != n) { fclose(f); unlink(tmp); return; }
    if (fclose(f) || rename(tmp, path)) unlink(tmp);
}
static int unf_read(const char *path, vkpb_set *s) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    char b[VKPB_MAX * 17 + 64]; size_t n = fread(b, 1, sizeof b, f); fclose(f);
    return vkpb_parse(s, b, n);
}
static int unf_has(uint64_t k) { if (!k || !atomic_load(&g_unf_n)) return 0; pthread_mutex_lock(&g_unf_mu); int r = vkpb_has(&g_unf, k); pthread_mutex_unlock(&g_unf_mu); return r; }
static void unf_load(void) {   // once, at the pipeline cache's opening (pc_open_once), before the prewarm threads start
    if (!g_pc_path[0]) return;
    pthread_mutex_lock(&g_unf_mu);
    snprintf(g_busy_path, sizeof g_busy_path, "%s.busy", g_pc_path); snprintf(g_unf_path, sizeof g_unf_path, "%s.unfinished", g_pc_path);
    atexit(vka_pso_clean_exit);
    unf_read(g_unf_path, &g_unf);
    vkpb_set busy; memset(&busy, 0, sizeof busy); unf_read(g_busy_path, &busy);
    int added = vkpb_carry(&g_unf, &busy);
    for (int i = 0; i < busy.n; i++)
        VRED("pipeline compile of shader %016llx was still running when the process ended (an earlier run on this driver): prewarm and the optimizer leave it out from now "
             "on (%s); a draw that needs it still has it made", (unsigned long long)busy.k[i], g_unf_path);
    if (added) unf_write(g_unf_path, &g_unf);
    if (busy.n) unlink(g_busy_path);
    atomic_store(&g_unf_n, g_unf.n);
    if (g_unf.n && !added) VLOGQ(pso, "speculative compiles left out: %d shaders whose compile did not finish in an earlier run on this driver (%s)", g_unf.n, g_unf_path);
    pthread_mutex_unlock(&g_unf_mu);
}
static void spec_begin(uint64_t k) {   // a speculative build of shader k starts
    if (!k || !g_busy_path[0]) return;
    pthread_mutex_lock(&g_unf_mu); if (!g_spec_exiting && vkpg_busy_begin(&g_busy, g_busy_owners, k)) unf_write(g_busy_path, &g_busy); pthread_mutex_unlock(&g_unf_mu);
}
static void spec_end(uint64_t k) {
    if (!k || !g_busy_path[0]) return;
    pthread_mutex_lock(&g_unf_mu);
    if (vkpg_busy_end(&g_busy, g_busy_owners, k)) { if (g_busy.n) unf_write(g_busy_path, &g_busy); else unlink(g_busy_path); }
    pthread_mutex_unlock(&g_unf_mu);
}
static void unf_done(uint64_t k) {   // a build of shader k returned (build_end): off the unfinished list
    if (!k || !atomic_load(&g_unf_n)) return;
    pthread_mutex_lock(&g_unf_mu);
    if (vkpb_del(&g_unf, k)) {
        atomic_store(&g_unf_n, g_unf.n); unf_write(g_unf_path, &g_unf);
        VLOGQ(pso, "pipeline compile of shader %016llx finished this time: no longer left out of prewarm (%s)", (unsigned long long)k, g_unf_path);
    }
    pthread_mutex_unlock(&g_unf_mu);
}
static void build_end(int i) {
    if (i < 0) return;
    uint64_t vs = atomic_load(&g_build[i].vs), fs = atomic_load(&g_build[i].fs), age = now_ns() - atomic_load(&g_build[i].t0);
    const char *what = atomic_load(&g_build[i].what);
    atomic_store(&g_build[i].tid, 0);
    int ms = VKA_ENV("DM_VK_PREWARM_HEAVY_MS", 1000);
    uint64_t k = vs ? vs : fs;
    unf_done(k);
    if (age >= 1000000000ull) {   // in default play too, rare: a freeze names the compile it waited for and its thread (Dark Link, 2026-11-28: a 4.5 s frame, no line with the groups off)
        char tn[16] = "?"; pthread_getname_np(pthread_self(), tn, sizeof tn);
        VLOG("compile of %.1f s on %s: %s, shaders %016llx / %016llx", age / 1e9, tn, what ? what : "?", (unsigned long long)vs, (unsigned long long)fs);
    }
    if (k && ms > 0 && age >= (uint64_t)ms * 1000000ull && !heavy_has(k)) {
        heavy_add(k, 1);
        VLOGQ(pso, "long compile: %s of shader %016llx took %.1f s: remembered (%s), compiles hold for such shaders", what, (unsigned long long)k, age / 1e9, g_heavy_path[0] ? g_heavy_path : "this run only");
    }
}
// The same list in the log, with each thread's name (the memory maps thread's histogram, vka_mem.c maps_hist_log, DM_VK_MAPS_HIST): which compiles run while the maps
// outside the guest block climb
void vka_pso_builds_log(void) {
    uint64_t t = now_ns(); int n = 0;
    for (int i = 0; i < NBUILD; i++) {
        pid_t id = atomic_load(&g_build[i].tid); if (id <= 0) continue;
        char path[64], comm[32] = "?"; snprintf(path, sizeof path, "/proc/self/task/%d/comm", (int)id);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) { ssize_t k = read(fd, comm, sizeof comm - 1); close(fd); if (k > 0) { comm[k] = 0; if (comm[k - 1] == '\n') comm[k - 1] = 0; } }
        VLOGQ(mem, "  being made now: %s by thread %d '%s' for %.1f s (shaders %016llx %016llx)", atomic_load(&g_build[i].what), (int)id, comm,
             (t - atomic_load(&g_build[i].t0)) / 1e9, (unsigned long long)atomic_load(&g_build[i].vs), (unsigned long long)atomic_load(&g_build[i].fs));
        n++;
    }
    if (!n) VLOGQ(mem, "  being made now: no pipeline");
}
// The whole pipeline (optimized), with creation feedback (core in 1.3) for the line of a slow one: whether the pipeline cache had it and each stage's share. how: NULL = on the
// frame path (counted as the frame's), else where it was made (" in the background", " (prewarm)")
static VkPipeline full_pipeline(pstate *P, vka_shader *const sh[VKA_NSTAGE], const char *how) {
    VkPipelineCreationFeedback fb_all = {0}, fb_st[5]; memset(fb_st, 0, sizeof fb_st);
    VkPipelineCreationFeedbackCreateInfo fbi = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO, .pNext = P->ci.pNext, .pPipelineCreationFeedback = &fb_all,
                                                .pipelineStageCreationFeedbackCount = P->ns, .pPipelineStageCreationFeedbacks = fb_st};
    P->ci.pNext = &fbi;
    uint64_t t0 = now_ns();
    VkPipeline p = VK_NULL_HANDLE;
    const vka_shader *pre0 = P->mesh ? sh[7] : sh[0];
    int bslot = build_begin("whole graphics pipeline", pre0 ? pre0->key : 0, sh[1] ? sh[1]->key : 0);
    VkResult r = vk.vkCreateGraphicsPipelines(V.dev, g_pc, 1, &P->ci, NULL, &p);
    build_end(bslot);
    P->ci.pNext = fbi.pNext;
    uint64_t dns = now_ns() - t0; double ms_ = dns / 1e6;
    pthread_mutex_lock(&g_mu);
    if (r) { p = VK_NULL_HANDLE; g_nfail++; } else { g_ngfx++; g_made++; if (!how) g_frame_made++; }
    g_create_ms += ms_; if (!how) g_create_ns += dns;   // made in the background or by prewarm: not the frame's time
    pthread_mutex_unlock(&g_mu);
    if (r < 0) vka_rp_refused(P->ci.renderPass, r);   // classic render passes: that render pass is given to no later pipeline (VK_NULL_HANDLE with dynamic rendering: nothing)
    if (!how && !r && ms_ > 1000) vka_pso_save(2);   // a slow one on the frame path: saved within seconds, not at the next submission (see vka_pso_save)
    const vka_shader *pre = P->mesh ? sh[7] : sh[0];   // the vertex shader, or a mesh pipeline's mesh shader
    if (r) {   // every stage named: a geometry or tessellation shader in the pipeline is as likely to be the one the driver's compiler refused (DKB's terrain pipeline, 2026-11-07)
        static _Atomic int n;
        if (atomic_fetch_add(&n, 1) < 16) {
            char mid[96]; size_t o = 0; mid[0] = 0;
            if (!P->mesh && sh[3]) o += (size_t)snprintf(mid + o, sizeof mid - o, " tess control %016llx", (unsigned long long)sh[3]->key);
            if (!P->mesh && sh[4] && o < sizeof mid) o += (size_t)snprintf(mid + o, sizeof mid - o, " tess evaluation %016llx", (unsigned long long)sh[4]->key);
            if (!P->mesh && sh[2] && o < sizeof mid) o += (size_t)snprintf(mid + o, sizeof mid - o, " geometry %016llx", (unsigned long long)sh[2]->key);
            VRED("graphics pipeline (%s %016llx%s fragment %016llx, %u colour targets, topology %u): %d; its draws are skipped", P->mesh ? "mesh" : "vertex",
                 pre ? (unsigned long long)pre->key : 0ull, mid, sh[1] ? (unsigned long long)sh[1]->key : 0ull, P->ri.colorAttachmentCount, P->mesh ? 0u : P->ia.topology, r);
        }
    }
    else if (P->mesh) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32) VLOGQ(pso, "mesh pipeline: task %016llx mesh %016llx fragment %016llx, %.1f ms%s", sh[6] ? (unsigned long long)sh[6]->key : 0ull,
                                                                                      (unsigned long long)sh[7]->key, sh[1] ? (unsigned long long)sh[1]->key : 0ull, ms_, how ? how : ""); }
    else if (ms_ > 50) {
        static _Atomic int n;
        if (atomic_fetch_add(&n, 1) < 200) {
            char st[160]; size_t o = 0; st[0] = 0;
            for (uint32_t i = 0; i < P->ns && o < sizeof st; i++)
                o += (size_t)snprintf(st + o, sizeof st - o, "%s%s %.0f ms%s", i ? ", " : "", stage_name(P->ss[i].stage), (fb_st[i].flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) ? fb_st[i].duration / 1e6 : -1.0,
                                      (fb_st[i].flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? " (cached)" : "");
            VLOGQ(pso, "graphics pipeline (%s %016llx fragment %016llx) took %.0f ms%s (pipeline cache %s; %s)", P->mesh ? "mesh" : "vertex", pre ? (unsigned long long)pre->key : 0ull, sh[1] ? (unsigned long long)sh[1]->key : 0ull, ms_, how ? how : "",
                 !(fb_all.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) ? "?" : (fb_all.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? "hit" : "miss", st[0] ? st : "no stage times");
        }
    }
    return p;
}

// ---------- Graphics pipeline libraries (VK_EXT_graphics_pipeline_library, V.gpl) ----------
// Making a pipeline the cache lacks took 60-160 ms on the Adreno 840's own driver (500 ms at the phone's 1 GHz thermal cap), on the replay thread in the middle of a frame:
// the frame's GPU work waited for the rest of its recording, and the game's frame-rate controller, which times frame start to GPU end, dropped to 20 fps for a moment.
// With libraries the pipeline is linked without optimization from four parts, each kept by its own key: vertex input, the pre-rasterization shaders, the fragment shader
// and the fragment output. Parts recur far more than whole pipelines (a fragment shader with many vertex shaders, the same targets and blending), so a miss usually compiles
// one stage, or none. The optimized whole pipeline is then made on a background thread (into the pipeline cache) and takes the linked one's place in the map; draws recorded
// before that keep the linked one, which stays alive with the process like every pipeline here.
// Found 2026-11-03 (stutter-agent cold2gpl / cold3gpl / gpl-2335 logs): Qualcomm's Adreno 840 driver (build 718a07726a) refused EVERY pre-rasterization library with
// VK_ERROR_UNKNOWN (-13), 0 made in any run: no pipeline was ever linked, each miss paid a vertex-input library, a refused library and then the whole pipeline on the frame
// path (cold3gpl 70 ms a pipeline against 59 without GPL). The first refusal now runs a probe (pre_probe): the same library made with one thing changed at a time, each
// result logged; a change that makes it is adopted for the run (g_pre_adapt), and with none, GPL turns itself off after DM_VK_GPL_GIVEUP refusals (default 3) with no
// pre-rasterization library made, so a miss costs the whole pipeline only
enum { L_VI, L_PRE, L_FS, L_FO, L_PREFS, NLIB };
typedef struct { uint8_t topo; uint32_t vin_static; uint8_t va[sizeof(((vka_gkey *)0)->va)], vb[sizeof(((vka_gkey *)0)->vb)]; } vikey;
// rp: with classic render passes (DM_VK_CLASSIC_RP) the shader parts are made against the pipeline's render pass (vka_rp_compat), which must be the same for every part
// of one link; the fragment output's key holds the formats and samples that pick it
typedef struct { uint64_t mod_id[4]; VkShaderStageFlagBits stage[4]; uint32_t pin[4]; uint8_t gl[4]; VkPipelineLayout layout; VkRenderPass rp; uint8_t depth_clamp, poly_mode, tess, vin_static, patch_cp; } prekey;
typedef struct { uint64_t mod_id; uint32_t pin, afunc; VkPipelineLayout layout; VkRenderPass rp; uint8_t samples, a2c, vin_static; } fskey;
typedef struct { uint32_t cfmt[8], dfmt, sfmt; uint8_t ncolor, samples, a2c, logic_en, logic_op, vin_static, att[8][8]; } fokey;
typedef struct { prekey pre; fskey fs; } prefskey;
static kmap g_lib[NLIB] = {{.klen = sizeof(vikey)}, {.klen = sizeof(prekey)}, {.klen = sizeof(fskey)}, {.klen = sizeof(fokey)}, {.klen = sizeof(prefskey)}};
static uint64_t g_nlib[NLIB], g_nlinked, g_nopt; static double g_lib_ms, g_link_ms;
static const char *const g_lib_name[NLIB] = {"vertex input", "pre-rasterization", "fragment shader", "fragment output", "pre-rasterization + fragment shader"};
enum { A_NOCACHE = 1, A_RETAIN = 2, A_NORI = 4, A_COMBINED = 8 };
static unsigned g_pre_adapt; static int g_pre_probed, g_pre_refused; static _Atomic int g_gpl_off;
// With classic render passes (DM_VK_CLASSIC_RP) too: until 2026-11-11 they turned the libraries off, so every pipeline the cache lacked was made whole and optimized, and
// the asynchronous threads (DM_VK_PSO_ASYNC), meant to link, compiled whole pipelines instead (Turnip on the Adreno 840: 0.2-3.8 s each in Ocarina of Time's market,
// a backlog of 431 that drained for minutes). The libraries take the pipeline's render pass instead (gpl_link)
static int gpl_on(void) { return V.gpl && !atomic_load(&g_gpl_off); }
// A library's map value: the library, LIB_REFUSED (the driver refused it: the whole pipeline is made instead) or LIB_BUSY (a thread is making it). Several threads link
// (the replay thread, the DM_VK_PSO_ASYNC threads) and often miss the same part at once (one fragment shader under many vertex shaders): the first claims the key with
// LIB_BUSY and makes it, the others wait for it on g_lib_cv instead of compiling it again (each copy a slow compile, a second map entry and a leaked library). A thread
// holds at most one claim and gives it up before it asks for its next part, so the waits cannot form a cycle
#define LIB_REFUSED ((void *)(uintptr_t)1)
#define LIB_BUSY ((void *)(uintptr_t)2)
static pthread_cond_t g_lib_cv = PTHREAD_COND_INITIALIZER;
// The shader libraries made ahead (DM_VK_PSO_LIBS_AHEAD, la_main below): g_la_self marks its thread. A frame path that waits for the part that thread is making waits for a
// nice-10 build: the thread is raised to the waiter's priority for the rest of it (la_main puts itself back at nice 10 before its next job), as busy_wait does for prewarm.
// g_la_claim[i]: the part thread i is making now (kind under g_mu; -1 none); g_la_self is 1 + its slot (DM_VK_PSO_LIBS_AHEAD=<n> threads, at most LA_MAX)
enum { LA_MAX = 8 };
static _Thread_local int g_la_self;
static struct { _Atomic pid_t tid; int kind; uint64_t h; } g_la_claim[LA_MAX];
static _Atomic uint64_t g_la_made_pre, g_la_made_fs, g_la_ns, g_la_max_ns;
static void la_raise(int kind, uint64_t h) {   // caller holds g_mu
    for (int i = 0; i < LA_MAX; i++) {
        pid_t t = atomic_load(&g_la_claim[i].tid);
        if (t <= 0 || g_la_claim[i].kind != kind || g_la_claim[i].h != h) continue;
        errno = 0; int me = getpriority(PRIO_PROCESS, 0); if (!(me == -1 && errno)) setpriority(PRIO_PROCESS, (id_t)t, me);
    }
}
// A slow shader part (lib_make, LIB_WHY_MS): was its shader compiled before under another key, and in what do those keys differ (caller holds g_mu). Dark Link (2026-11-28): a known
// heavy shader compiled again for a new draw, and nothing said whether its layout (set 0 is the union of both shaders' bindings, and Turnip puts each binding's offset in the
// code) or draw state (alpha test, samples) made the key new
// ponytail: a scan of one map, only at a compile over 1 s; index the parts by module if it is ever needed more often
static void lib_why(int kind, const void *key, char *out, size_t cap) {
    static const char *const name[] = {"layout", "subgroup size", "specialization", "render pass", "depth clamp", "polygon mode", "tessellation", "vertex input", "alpha test", "samples", "alpha to coverage"};
#define PRE_OF(k) (kind == L_FS ? NULL : kind == L_PRE ? (const prekey *)(k) : &((const prefskey *)(k))->pre)
#define FS_OF(k) (kind == L_PRE ? NULL : kind == L_FS ? (const fskey *)(k) : &((const prefskey *)(k))->fs)
    const prekey *p = PRE_OF(key); const fskey *f = FS_OF(key);
    unsigned n = 0, d = 0;
    const kmap *m = &g_lib[kind];
    for (size_t i = 0; i < m->cap; i++) {
        const void *k = m->e[i].key;
        if (!k || !memcmp(k, key, m->klen)) continue;
        const prekey *q = PRE_OF(k); const fskey *g = FS_OF(k);
        if ((p && memcmp(p->mod_id, q->mod_id, sizeof p->mod_id)) || (f && f->mod_id != g->mod_id)) continue;   // another shader
        n++;
        if (p) d |= (p->layout != q->layout) | (!!memcmp(p->pin, q->pin, sizeof p->pin)) << 1 | (!!memcmp(p->gl, q->gl, sizeof p->gl)) << 2 | (p->rp != q->rp) << 3
                  | (p->depth_clamp != q->depth_clamp) << 4 | (p->poly_mode != q->poly_mode) << 5 | (p->tess != q->tess || p->patch_cp != q->patch_cp) << 6 | (p->vin_static != q->vin_static) << 7;
        if (f) d |= (f->layout != g->layout) | (f->pin != g->pin) << 1 | (f->rp != g->rp) << 3 | (f->vin_static != g->vin_static) << 7 | (f->afunc != g->afunc) << 8
                  | (f->samples != g->samples) << 9 | (f->a2c != g->a2c) << 10;
    }
#undef PRE_OF
#undef FS_OF
    if (!n) { snprintf(out, cap, "its shader's first part: nothing to share"); return; }
    size_t o = (size_t)snprintf(out, cap, "its shader was compiled %u time%s before under another key, differing in:", n, n == 1 ? "" : "s");
    for (unsigned b = 0; b < sizeof name / sizeof name[0]; b++) if (d & (1u << b) && o < cap) o += (size_t)snprintf(out + o, cap - o, " %s", name[b]);
}
static VkPipeline lib_make(int kind, const void *key, size_t klen, VkGraphicsPipelineCreateInfo *ci, VkGraphicsPipelineLibraryFlagsEXT part, int *refused, uint64_t vs, uint64_t fs) {
    uint64_t h = fnv(key, klen, 1469598103934665603ull);
    pthread_mutex_lock(&g_mu);
    void *hit;
    while ((hit = km_get(&g_lib[kind], key, h)) == LIB_BUSY) { if (!g_la_self) la_raise(kind, h); pthread_cond_wait(&g_lib_cv, &g_mu); }   // (looked up again: an adaptation may have emptied the map meanwhile)
    if (!hit) { km_put(&g_lib[kind], key, h, LIB_BUSY); if (g_la_self) { g_la_claim[g_la_self - 1].kind = kind; g_la_claim[g_la_self - 1].h = h; } }
    pthread_mutex_unlock(&g_mu);
    if (hit) return hit == LIB_REFUSED ? VK_NULL_HANDLE : (VkPipeline)hit;
    int shp = kind == L_PRE || kind == L_PREFS;
    VkGraphicsPipelineLibraryCreateInfoEXT li = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, .pNext = shp && (g_pre_adapt & A_NORI) ? NULL : ci->pNext, .flags = part};
    ci->pNext = &li; ci->flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | (g_pre_adapt & A_RETAIN ? VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT : 0);
    uint64_t t0 = now_ns();
    int bs = build_begin(g_lib_name[kind], vs, fs);
    VkPipeline p = VK_NULL_HANDLE; VkResult r = vk.vkCreateGraphicsPipelines(V.dev, shp && (g_pre_adapt & A_NOCACHE) ? VK_NULL_HANDLE : g_pc, 1, ci, NULL, &p);
    build_end(bs);
    ci->pNext = li.pNext;
    uint64_t dns = now_ns() - t0; double ms_ = dns / 1e6;
    pthread_mutex_lock(&g_mu);
    if (r) p = VK_NULL_HANDLE; else g_nlib[kind]++;
    g_lib_ms += ms_;
    void **slot = km_slot(&g_lib[kind], key, h);   // (gone if an adaptation emptied the map while it was made: then not kept, as it was made without the adaptation)
    if (slot) *slot = p ? (void *)p : LIB_REFUSED;
    if (g_la_self) g_la_claim[g_la_self - 1].kind = -1;
    pthread_cond_broadcast(&g_lib_cv);
    // At 250 ms, not 1 s: the freezes after Dark Link (aw149, 2026-11-28) were 0.5-0.9 s waits for vk-psoasync's part compile; not in the boot hold, which compiles thousands
    enum { LIB_WHY_MS = 250 };
    char why[200] = "";
    if (ms_ >= LIB_WHY_MS && kind != L_VI && kind != L_FO && !atomic_load_explicit(&g_prep, memory_order_relaxed)) lib_why(kind, key, why, sizeof why);
    pthread_mutex_unlock(&g_mu);
    if (why[0]) {
        char tn[16] = "?"; pthread_getname_np(pthread_self(), tn, sizeof tn);
        VLOG("%s of %.0f ms on %s, shaders %016llx / %016llx: %s", g_lib_name[kind], ms_, tn, (unsigned long long)vs, (unsigned long long)fs, why);
    }
    if (g_la_self && !r) {   // (vertex input and fragment output are never made ahead)
        if (kind == L_PRE || kind == L_PREFS) atomic_fetch_add(&g_la_made_pre, 1);
        if (kind == L_FS || kind == L_PREFS) atomic_fetch_add(&g_la_made_fs, 1);
        atomic_fetch_add(&g_la_ns, dns); uint64_t m = atomic_load(&g_la_max_ns); while (dns > m && !atomic_compare_exchange_weak(&g_la_max_ns, &m, dns)) {}
    }
    const char *ahead = g_la_self ? " ahead" : "";   // made by la_main, not on a draw's path
    if (r) { if (refused) *refused = r; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("graphics pipeline library (%s)%s: %d; the whole pipeline is made instead", g_lib_name[kind], ahead, r); }
    else if (ms_ > 50) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 100) VLOGQ(pso, "graphics pipeline library (%s) took %.0f ms%s", g_lib_name[kind], ms_, ahead); }
    return p;
}
// Each library names only the dynamic states of its own part (the Adreno 840's driver refused a pre-rasterization library given the whole list, VK_ERROR_UNKNOWN);
// the link takes them from the libraries
static int dyn_part(VkDynamicState d) {
    switch (d) {
    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT: case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY: case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE: return L_VI;
    case VK_DYNAMIC_STATE_VIEWPORT: case VK_DYNAMIC_STATE_SCISSOR: case VK_DYNAMIC_STATE_LINE_WIDTH: case VK_DYNAMIC_STATE_DEPTH_BIAS: case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:
    case VK_DYNAMIC_STATE_CULL_MODE: case VK_DYNAMIC_STATE_FRONT_FACE: case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE: return L_PRE;
    case VK_DYNAMIC_STATE_BLEND_CONSTANTS: return L_FO;
    default: return L_FS;   // depth and stencil tests, depth bounds
    }
}
static void dyn_of(const pstate *P, int part, VkDynamicState *out, VkPipelineDynamicStateCreateInfo *dy) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < P->dy.dynamicStateCount; i++) { int d = dyn_part(P->dyn[i]); if (d == part || (part == L_PREFS && (d == L_PRE || d == L_FS))) out[n++] = P->dyn[i]; }
    *dy = (VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = n, .pDynamicStates = out};
}
// One try of the probe: the library made (and destroyed), its result
static VkResult try_lib(VkGraphicsPipelineCreateInfo ci, VkGraphicsPipelineLibraryFlagsEXT part, VkPipelineCache pc, VkPipelineCreateFlags extra) {
    VkGraphicsPipelineLibraryCreateInfoEXT li = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, .pNext = ci.pNext, .flags = part};
    ci.pNext = &li; ci.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | extra;
    int bs = build_begin("linked graphics pipeline", 0, 0);
    VkPipeline p = VK_NULL_HANDLE; VkResult r = vk.vkCreateGraphicsPipelines(V.dev, pc, 1, &ci, NULL, &p);
    build_end(bs);
    if (!r && p) vk.vkDestroyPipeline(V.dev, p, NULL);
    return r;
}
// The probe at the first refused pre-rasterization library (once a run): the same library with one thing changed at a time, then all the simplifications together. Logged as one
// line; returns the adaptation to use from now on (0 = none of the adoptable ones made it)
static unsigned pre_probe(const VkGraphicsPipelineCreateInfo *ci0, const pstate *P, const VkPipelineShaderStageCreateInfo *pre, uint32_t npre, const VkPipelineShaderStageCreateInfo *fs, VkResult first) {
    char line[900]; size_t o = 0; line[0] = 0;
#define NOTE(name, r) do { if (o < sizeof line) o += (size_t)snprintf(line + o, sizeof line - o, "%s%s %s", o ? ", " : "", name, (r) ? "refused" : "made"); \
                           if ((r) && o < sizeof line) o += (size_t)snprintf(line + o, sizeof line - o, " (%d)", (int)(r)); } while (0)
    VkPipelineCreateFlags RET = VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT;
    VkResult r_same = try_lib(*ci0, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("again as made", r_same);
    VkResult r_nc = try_lib(*ci0, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, VK_NULL_HANDLE, 0); NOTE("no pipeline cache", r_nc);
    VkResult r_ret = try_lib(*ci0, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, RET); NOTE("RETAIN_LINK_TIME_OPTIMIZATION_INFO", r_ret);
    VkGraphicsPipelineCreateInfo c = *ci0; c.pNext = NULL;
    VkResult r_nori = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("no VkPipelineRenderingCreateInfo", r_nori);
    VkViewport vp0 = {0, 0, 64, 64, 0, 1}; VkRect2D sc0 = {{0, 0}, {64, 64}};
    VkPipelineViewportStateCreateInfo vps = P->vp; vps.pViewports = &vp0; vps.pScissors = &sc0;
    c = *ci0; c.pViewportState = &vps; c.pDynamicState = NULL;
    VkResult r_nodyn = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("no dynamic state", r_nodyn);
    VkPipelineShaderStageCreateInfo st[4]; int pinned = 0;
    for (uint32_t i = 0; i < npre; i++) { st[i] = pre[i]; st[i].pSpecializationInfo = NULL; }
    c = *ci0; c.pStages = st;
    VkResult r_nospec = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("no specialization constants", r_nospec);
    for (uint32_t i = 0; i < npre; i++) { st[i] = pre[i]; if (st[i].pNext) pinned = 1; st[i].pNext = NULL; }
    if (pinned) { VkResult r = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("no subgroup size pins", r); }
    if (npre > 1) { c = *ci0; c.stageCount = 1; c.pStages = pre; c.pTessellationState = NULL; VkResult r = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("first stage only", r); }
    {   // The pipeline layout with independent sets (diagnostic: a pipeline of such a layout binds only with it, not adopted)
        VkDescriptorSetLayout sets[3] = {P->set0, vka_bindless_layout(), vka_pfb_layout()}; VkPipelineLayout il = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, .setLayoutCount = !sets[1] ? 1 : sets[2] ? 3 : 2, .pSetLayouts = sets};
        if (P->set0 && !vk.vkCreatePipelineLayout(V.dev, &pi, NULL, &il)) { c = *ci0; c.layout = il; VkResult r = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, g_pc, 0); NOTE("independent-sets layout", r); vk.vkDestroyPipelineLayout(V.dev, il, NULL); }
    }
    VkResult r_comb = VK_ERROR_UNKNOWN;
    {   // Pre-rasterization and the fragment shader in one library
        VkPipelineShaderStageCreateInfo both[5]; uint32_t nb = 0; for (uint32_t i = 0; i < npre; i++) both[nb++] = pre[i]; if (fs) both[nb++] = *fs;
        VkDynamicState dl[24]; VkPipelineDynamicStateCreateInfo dy; dyn_of(P, L_PREFS, dl, &dy);
        c = *ci0; c.stageCount = nb; c.pStages = both; c.pMultisampleState = &P->ms; c.pDepthStencilState = &P->ds; c.pDynamicState = &dy;
        r_comb = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, g_pc, 0); NOTE("with the fragment shader", r_comb);
        c.pDynamicState = NULL; c.pViewportState = &vps;
        VkResult r = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, g_pc, 0); NOTE("with the fragment shader, no dynamic state", r);
    }
    {   // Everything at once: no cache, no rendering info, no dynamic state, no specialization constants, no pins, the first stage only
        VkPipelineShaderStageCreateInfo s1 = pre[0]; s1.pSpecializationInfo = NULL; s1.pNext = NULL;
        c = *ci0; c.pNext = NULL; c.pViewportState = &vps; c.pDynamicState = NULL; c.stageCount = 1; c.pStages = &s1; c.pTessellationState = NULL;
        VkResult r = try_lib(c, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, VK_NULL_HANDLE, RET); NOTE("all simplified", r);
    }
#undef NOTE
    unsigned a = !r_same ? 0 : !r_nc ? A_NOCACHE : !r_ret ? A_RETAIN : !r_nori ? A_NORI : !r_comb ? A_COMBINED : 0;
    VLOGQ(pso, "graphics pipeline library probe (pre-rasterization refused with %d; vertex %s, %u stage%s): %s; %s", first, npre ? stage_name(pre[0].stage) : "-", npre, npre == 1 ? "" : "s", line,
         !r_same ? "the second try made it (a transient refusal)" : a == A_NOCACHE ? "adopted: libraries without the pipeline cache" : a == A_RETAIN ? "adopted: RETAIN_LINK_TIME_OPTIMIZATION_INFO"
         : a == A_NORI ? "adopted: no VkPipelineRenderingCreateInfo" : a == A_COMBINED ? "adopted: one library for pre-rasterization and the fragment shader" : "nothing adoptable");
    return a;
}
// The keys and create infos of P's two shader parts, pre-rasterization and fragment shader (gpl_link; la_main makes the same parts ahead through gpl_shader_parts). Its
// members point at one another and into P: filled in place, never copied
typedef struct {
    VkDynamicState dl[NLIB][24]; VkPipelineDynamicStateCreateInfo dy[NLIB];
    VkPipelineShaderStageCreateInfo pre[4], *fs; uint32_t npre; VkPipelineRenderingCreateInfo ri0; prefskey key; VkRenderPass rp; uint64_t vs_key, fs_key;
} gpl_parts;
static void gpl_keys(pstate *P, const vka_gkey *k, gpl_parts *G) {
    const vka_shader *pre0 = P->mesh ? P->sh[7] : P->sh[0];
    G->vs_key = pre0 ? pre0->key : 0;
    G->fs_key = P->sh[1] ? P->sh[1]->key : 0;
    for (int i = 0; i < NLIB; i++) dyn_of(P, i, G->dl[i], &G->dy[i]);
    VkPipelineShaderStageCreateInfo *pre = G->pre, *fs = NULL; uint32_t npre = 0;
    for (uint32_t i = 0; i < P->ns; i++) { if (P->ss[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs = &P->ss[i]; else if (npre < 4) pre[npre++] = P->ss[i]; }
    G->fs = fs; G->npre = npre;
    G->ri0 = (VkPipelineRenderingCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};   // the shader parts take only the view mask (0); the formats are the output's
    memset(&G->key, 0, sizeof G->key);   // the part maps compare every byte, including padding
    prekey *pk = &G->key.pre; fskey *fk = &G->key.fs;
    for (uint32_t i = 0; i < npre; i++) { pk->mod_id[i] = vka_shader_module_id(pre[i].module); pk->stage[i] = pre[i].stage; pk->gl[i] = pre[i].pSpecializationInfo != NULL;
                                          pk->pin[i] = pre[i].pNext ? ((const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *)pre[i].pNext)->requiredSubgroupSize : 0; }
    VkRenderPass rp = G->rp = P->ci.renderPass;   // (VK_NULL_HANDLE with dynamic rendering; pstate_fill sets it for classic render passes)
    pk->layout = P->ci.layout; pk->rp = rp; pk->depth_clamp = (uint8_t)P->rs.depthClampEnable; pk->poly_mode = (uint8_t)P->rs.polygonMode; pk->tess = (uint8_t)P->tess; pk->vin_static = (uint8_t)k->vin_static;
    pk->patch_cp = (uint8_t)k->patch_cp;
    if (fs) { fk->mod_id = vka_shader_module_id(fs->module); fk->afunc = fs->pSpecializationInfo ? P->afunc : 0; fk->pin = fs->pNext ? ((const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *)fs->pNext)->requiredSubgroupSize : 0; }
    fk->layout = P->ci.layout; fk->rp = rp; fk->samples = (uint8_t)P->ms.rasterizationSamples; fk->a2c = (uint8_t)P->ms.alphaToCoverageEnable; fk->vin_static = (uint8_t)k->vin_static;
}
// 1 = both shader parts of G are made already (in the map, neither refused nor being made): a link of them compiles no shader
static int gpl_ready(const gpl_parts *G) {
    int r;
    pthread_mutex_lock(&g_mu);
    if (g_pre_adapt & A_COMBINED) {
        void *v = km_get(&g_lib[L_PREFS], &G->key, fnv(&G->key, sizeof G->key, 1469598103934665603ull)); r = v && v != LIB_BUSY && v != LIB_REFUSED;
    } else {
        void *a = km_get(&g_lib[L_PRE], &G->key.pre, fnv(&G->key.pre, sizeof G->key.pre, 1469598103934665603ull));
        void *b = km_get(&g_lib[L_FS], &G->key.fs, fnv(&G->key.fs, sizeof G->key.fs, 1469598103934665603ull));
        r = a && a != LIB_BUSY && a != LIB_REFUSED && b && b != LIB_BUSY && b != LIB_REFUSED;
    }
    pthread_mutex_unlock(&g_mu);
    return r;
}
// DM_VK_GPL_PAR_FS (restart, default 0 while it is measured): when neither shader part of a pipeline is made or being made, its fragment shader library is made on a
// helper thread while the caller makes the pre-rasterization one, so a draw waits for the longer of the two instead of both (Turnip on the Adreno 740, Ocarina of
// Time's first area visits, 2026-11-29: 600-935 ms a new pre-rasterization library, 57-446 ms a new fragment one, one after the other on the frame path)
static _Atomic uint64_t g_par_fs;   // fragment libraries made on the helper thread (the [vk] graphics pipeline libraries line)
static int par_fs_on(void) { static _Atomic int v = -1; int r = atomic_load(&v); if (r < 0) { r = VKA_ENV("DM_VK_GPL_PAR_FS", 0) != 0; atomic_store(&v, r); } return r; }
typedef struct { gpl_parts *G; VkGraphicsPipelineCreateInfo cf; VkPipeline p; } par_fs_job;
static void *par_fs_main(void *a) {
    par_fs_job *j = a; pthread_setname_np(pthread_self(), "vk-fspart"); vka_fp_host("vk-fspart");
    j->p = lib_make(L_FS, &j->G->key.fs, sizeof j->G->key.fs, &j->cf, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, NULL, 0, j->G->fs_key);
    return NULL;
}
static int par_fs_want(const gpl_parts *G) {
    if (!par_fs_on() || g_la_self || !G->fs) return 0;   // (the libraries made ahead stay on their one background thread)
    pthread_mutex_lock(&g_mu);
    int r = !km_get(&g_lib[L_PRE], &G->key.pre, fnv(&G->key.pre, sizeof G->key.pre, 1469598103934665603ull)) &&
            !km_get(&g_lib[L_FS], &G->key.fs, fnv(&G->key.fs, sizeof G->key.fs, 1469598103934665603ull));
    pthread_mutex_unlock(&g_mu);
    return r;
}
// The two shader parts of P into part[*nparts..] (one with A_COMBINED), each made once, with the refusal's probe and the give-up. 0 = a part failed
static int gpl_shader_parts(pstate *P, gpl_parts *G, VkPipeline *part, uint32_t *nparts) {
    VkPipelineShaderStageCreateInfo *pre = G->pre, *fs = G->fs; uint32_t npre = G->npre; VkRenderPass rp = G->rp; uint64_t vs_key = G->vs_key, fs_key = G->fs_key;
    if (g_pre_adapt & A_COMBINED) {
        VkPipelineShaderStageCreateInfo both[5]; uint32_t nb = 0; for (uint32_t i = 0; i < npre; i++) both[nb++] = pre[i]; if (fs) both[nb++] = *fs;
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &G->ri0, .stageCount = nb, .pStages = both, .pTessellationState = P->tess ? &P->ts : NULL,
                                           .pViewportState = &P->vp, .pRasterizationState = &P->rs, .pMultisampleState = &P->ms, .pDepthStencilState = &P->ds, .pDynamicState = &G->dy[L_PREFS], .layout = P->ci.layout,
                                           .renderPass = rp};
        if (!(part[(*nparts)++] = lib_make(L_PREFS, &G->key, sizeof G->key, &ci, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, NULL, vs_key, fs_key))) return 0;
    } else {
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &G->ri0, .stageCount = npre, .pStages = pre, .pTessellationState = P->tess ? &P->ts : NULL,
                                           .pViewportState = &P->vp, .pRasterizationState = &P->rs, .pDynamicState = &G->dy[L_PRE], .layout = P->ci.layout, .renderPass = rp};
        int refused = 0;
        VkGraphicsPipelineCreateInfo ci_probe = ci;   // (lib_make chains its own structure onto ci and restores it)
        VkGraphicsPipelineCreateInfo cf = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &G->ri0, .stageCount = fs ? 1 : 0, .pStages = fs, .pMultisampleState = &P->ms,
                                           .pDepthStencilState = &P->ds, .pDynamicState = &G->dy[L_FS], .layout = P->ci.layout, .renderPass = rp};
        par_fs_job pj = {G, cf, VK_NULL_HANDLE}; pthread_t pth; int par = par_fs_want(G) && !vka_compiler_thread(&pth, par_fs_main, &pj);   // (joined before this returns)
        if (!(part[(*nparts)++] = lib_make(L_PRE, &G->key.pre, sizeof G->key.pre, &ci, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, &refused, vs_key, 0))) {
            if (par) pthread_join(pth, NULL);   // (its fragment library stays in the map)
            if (refused && !__atomic_load_n(&g_nlib[L_PRE], __ATOMIC_RELAXED)) {
                int first = 0;
                pthread_mutex_lock(&g_mu); int nref = ++g_pre_refused; if (!g_pre_probed) { g_pre_probed = 1; first = 1; } pthread_mutex_unlock(&g_mu);
                // DM_VK_GPL_PROBE=1 (default 0 since 2026-11-03): the probe makes ~11-13 libraries synchronously on the replay thread, a 1-6 s hitch in the middle of a frame at
                // every run's first refusal; it is a one-off diagnostic run (android/STUTTER-TEST.md step 1), not something every run should pay for
                if (first && VKA_ENV("DM_VK_GPL_PROBE", 0)) {
                    unsigned a = pre_probe(&ci_probe, P, pre, npre, fs, (VkResult)refused);
                    if (a) { pthread_mutex_lock(&g_mu); g_pre_adapt = a; for (int i = L_PRE; i < NLIB; i += L_PREFS - L_PRE) { free(g_lib[i].e); g_lib[i].e = NULL; g_lib[i].cap = g_lib[i].n = 0; } pthread_mutex_unlock(&g_mu); }   // (the refused pre-rasterization entries: tried again with the adaptation)
                }
                int giveup = VKA_ENV("DM_VK_GPL_GIVEUP", 3);
                if (!g_pre_adapt && giveup > 0 && nref >= giveup && !atomic_exchange(&g_gpl_off, 1))
                    VLOGQ(pso, "graphics pipeline libraries: off for this run: %d pre-rasterization libraries refused and none made (the probe found nothing to adopt); a pipeline the cache lacks is made whole (DM_VK_GPL_GIVEUP=0 keeps trying)", nref);
            }
            return 0;
        }
        if (par) { pthread_join(pth, NULL); atomic_fetch_add(&g_par_fs, 1); }
        if (!(part[(*nparts)++] = par ? pj.p : lib_make(L_FS, &G->key.fs, sizeof G->key.fs, &cf, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, NULL, 0, fs_key))) return 0;
    }
    return 1;
}
// The parts of P, each made once; then the link. VK_NULL_HANDLE = a part failed (the caller makes the whole pipeline). *ready (NULL: not asked): both shader parts were
// made already when the link started (gpl_ready)
static VkPipeline gpl_link(pstate *P, const vka_gkey *k, int *ready) {
    gpl_parts G; gpl_keys(P, k, &G);
    if (ready) *ready = gpl_ready(&G);
    VkRenderPass rp = G.rp; uint64_t vs_key = G.vs_key, fs_key = G.fs_key;
    VkPipeline part[4]; uint32_t nparts = 0;
    {   vikey key; memset(&key, 0, sizeof key); key.topo = k->topo; key.vin_static = k->vin_static;
        if (k->vin_static) { memcpy(key.va, k->va, sizeof key.va); memcpy(key.vb, k->vb, sizeof key.vb); }
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pVertexInputState = &P->vi, .pInputAssemblyState = &P->ia, .pDynamicState = &G.dy[L_VI]};
        if (!(part[nparts++] = lib_make(L_VI, &key, sizeof key, &ci, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, NULL, 0, 0))) return VK_NULL_HANDLE; }
    if (!gpl_shader_parts(P, &G, part, &nparts)) return VK_NULL_HANDLE;
    {   fokey key; memset(&key, 0, sizeof key);
        memcpy(key.cfmt, k->cfmt, sizeof key.cfmt); key.dfmt = k->dfmt; key.sfmt = k->sfmt; key.ncolor = k->ncolor; key.samples = (uint8_t)P->ms.rasterizationSamples; key.a2c = k->a2c;
        key.logic_en = k->logic_en; key.logic_op = k->logic_op; key.vin_static = (uint8_t)k->vin_static; memcpy(key.att, k->att, sizeof key.att);
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &P->ri, .pMultisampleState = &P->ms, .pColorBlendState = &P->bs, .pDynamicState = &G.dy[L_FO],
                                           .renderPass = rp};   // (with a render pass the formats come from it; P->ri is then ignored)
        if (!(part[nparts++] = lib_make(L_FO, &key, sizeof key, &ci, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, NULL, 0, 0))) return VK_NULL_HANDLE; }
    // The link takes the compiled libraries alone. The shader modules are used only when a shader part is made.
    VkPipelineLibraryCreateInfoKHR libs = {VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, .libraryCount = nparts, .pLibraries = part};
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &libs, .layout = P->ci.layout, .renderPass = rp};   // no LINK_TIME_OPTIMIZATION: the fast link
    uint64_t t0 = now_ns();
    int bs = build_begin("graphics pipeline (no cache)", vs_key, fs_key);
    VkPipeline p = VK_NULL_HANDLE; VkResult r = vk.vkCreateGraphicsPipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &p);
    build_end(bs);
    pthread_mutex_lock(&g_mu); g_link_ms += (now_ns() - t0) / 1e6; if (!r) { g_nlinked++; __atomic_store_n(&g_nlinked_pub, g_nlinked, __ATOMIC_RELAXED); } pthread_mutex_unlock(&g_mu);
    if (r) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("graphics pipeline link: %d; the whole pipeline is made instead", r); return VK_NULL_HANDLE; }
    return p;
}

// DM_VK_PREWARM_OVERLAP=1: every background compile on its own, ungated (the default on drivers other than Turnip before 2026-11-11); default 0: the gate below
static int pso_overlap(void) { return VKA_ENV("DM_VK_PREWARM_OVERLAP", 0) != 0; }
static int pso_heavy_ms(void) { return VKA_ENV("DM_VK_PREWARM_HEAVY_MS", 1000); }
static uint64_t pso_heavy_ns(void) { int ms = pso_heavy_ms(); return ms > 0 ? (uint64_t)ms * 1000000ull : 0; }

// Whether a pipeline thread holds its next compile: while a build anywhere in the process (frame path, asynchronous, prewarm) has run for heavy_ns or more, or while
// another build of the same pre-rasterization or compute shader (key) runs.
// Hold work (the boot predictions, vka_prediction.inc, and the library's compute pass, hold_compute) keeps its gate token here, so that an end of the hold forced while it
// still builds (a second Skip, DM_VK_PREDICT_STOP_MS: prep_end) hands the slot back at once, puts the thread at nice 19 and keeps that build from holding a frame build of
// the same shader (pw_heavy_hold); its own gate_leave then gives nothing back (hw_enter, hw_leave, hw_release below)
enum { HW_MAX = 16 };
static struct { _Atomic int tok; _Atomic pid_t tid; } g_hw[HW_MAX];   // tok: 0 none, the gate token + 2 while its build holds the gate, -1 handed back by a forced end
static int hw_released(pid_t tid) { for (int i = 0; i < HW_MAX; i++) if (atomic_load(&g_hw[i].tok) == -1 && atomic_load(&g_hw[i].tid) == tid) return 1; return 0; }
static int pw_heavy_hold(uint64_t key, uint64_t heavy_ns) {
    uint64_t t = now_ns(); int mine = key && heavy_has(key);
    for (int i = 0; i < NBUILD; i++) {
        if (atomic_load(&g_build[i].tid) <= 0 || hw_released(atomic_load(&g_build[i].tid))) continue;
        uint64_t vs = atomic_load(&g_build[i].vs);
        uint64_t fs = atomic_load(&g_build[i].fs);
        if (t - atomic_load(&g_build[i].t0) >= heavy_ns || (key && (vs == key || fs == key)) || (mine && ((vs && heavy_has(vs)) || (fs && heavy_has(fs))))) return 1;
    }
    return 0;
}
// The background compiles' gate (vka_psogate.h): the asynchronous threads' compiles (draws wait for them) first, the optimizer's and prewarm's after them, as many at once
// as MemAvailable and the memory maps' headroom allow (DM_VK_PSO_SLOTS at most, default 4; 1 on Turnip, gate_cap), a shader known to compile long (.heavy) alone. It replaced one mutex
// (g_pw_one) that on Turnip ran every background compile one at a time in whatever order the threads reached it: with Ocarina of Time's market, 431 pipelines that
// draws waited for queued behind 751 prewarm keys, and after them still drained at one pipeline at a time with 1.7 GB of memory and half the maps budget free.
// The memory and maps it reads are refreshed at most every 500 ms, by the thread that finds them stale, outside the gate's lock (/proc/self/maps takes milliseconds)
static uint64_t mem_avail_mb(void);
int plat_maps_count(int *max);
static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_gate_cv = PTHREAD_COND_INITIALIZER;
static vkpg_state g_gate; static _Atomic int g_gate_slots = 1, g_gate_slots_logged, g_gate_maps = -1, g_gate_mx; static _Atomic uint64_t g_gate_spec_held, g_gate_spec_since, g_gate_spec_cached; static _Atomic uint64_t g_gate_t, g_gate_frame_wait_ns, g_gate_spec_wait_ns;
// DM_VK_PSO_SLOTS's default: 1 on Turnip (driverID), 4 elsewhere (vka_psogate.h vkpg_cap_default)
// RAM saver (DM_VK_RAM_SAVER) defaults to 1 while playing: each compile in the driver holds tens to hundreds of MiB while it runs
// During the boot hold (g_prep, vka_pso_prepare_hold below) the cap is DM_VK_PREPARE_SLOTS (VKPG_CAP_MAX, 8) if that is more, on Turnip too: the game submits
// nothing while it holds, and the device loss that keeps Turnip at one compile in play (docs/reference/rendering.md "Concurrent background pipeline compiles lose the
// device on Turnip"; Mario Kart World, Adreno 840) came with the GPU busy. Ocarina of Time on the Thor (Adreno 740, 2026-11-29): a fresh cache's 4,335 seed keys took
// ~40 min on one compile and 514-521 s on four, three holds with no lost device. vkpg_slots still gives fewer while MemAvailable or the memory maps' headroom are
// short, and a known long compile still runs alone (vkpg_may_enter)
static _Atomic int g_prep;
static int gate_cap(void) {
    int holding = atomic_load_explicit(&g_prep, memory_order_relaxed);
    // VKA_ENV caches the default at each call site. The hold can end without a switch change.
    int cap = !holding && VKA_ENV("DM_VK_RAM_SAVER", 0) > 0 ? VKA_ENV("DM_VK_PSO_SLOTS", 1)
                                                           : VKA_ENV("DM_VK_PSO_SLOTS", vkpg_cap_default(V.driver_id == VK_DRIVER_ID_MESA_TURNIP));
    return vkpg_hold_cap(cap, holding, VKA_ENV("DM_VK_PREPARE_SLOTS", VKPG_CAP_MAX));
}
static int gate_slots(void) {
    uint64_t t = now_ns(), last = atomic_load(&g_gate_t);
    if ((!last || t - last >= 500000000ull) && atomic_compare_exchange_strong(&g_gate_t, &last, t)) {
        int mx = 0, maps = plat_maps_count(&mx);
        uint64_t av = mem_avail_mb();
        int cap = gate_cap(), n = vkpg_slots(av, maps, mx, cap), was = atomic_exchange(&g_gate_slots, n);
        atomic_store(&g_gate_maps, maps); atomic_store(&g_gate_mx, mx);
        if ((n != was || !last) && atomic_fetch_add(&g_gate_slots_logged, 1) < 32)
            VLOGQ(pso, "background pipeline compiles: %d at once (was %d): MemAvailable %llu MiB, memory maps %d of %d (DM_VK_PSO_SLOTS at most %d%s)", n, was, (unsigned long long)av, maps, mx,
                 cap, atomic_load(&g_prep) ? ", DM_VK_PREPARE_SLOTS while the boot hold runs" : getenv("DM_VK_PSO_SLOTS") ? "" : VKA_ENV("DM_VK_RAM_SAVER", 0) > 0 ? ", 1 by default with RAM saver"
                 : V.driver_id == VK_DRIVER_ID_MESA_TURNIP ? ", 1 on Turnip by default" : "");
    }
    return atomic_load(&g_gate_slots);
}
// When the maps went over the speculative builds' share (0: under it now): nxhost_prepare_progress, pw_wait_maps
static void spec_since(int over) { uint64_t none = 0; if (over) atomic_compare_exchange_strong(&g_gate_spec_since, &none, now_ns()); else atomic_store(&g_gate_spec_since, 0); }
// frame: a compile a draw waits for (an asynchronous thread's); heavy: its shader is in the .heavy list; cached (NULL: a build that compiles): a speculative build that
// can be made from the driver's pipeline cache alone (pw_main): over the maps' share it enters with *cached = 1 and must not compile (vkpg_spec_mode).
// Returns the token gate_leave takes (-1: not gated)
static int gate_enter(int frame, int heavy, int *cached) {
    if (cached) *cached = 0;
    if (pso_overlap()) return -1;
    uint64_t t0 = now_ns(); int waited = 0, mode;
    for (;;) {
        int slots = gate_slots();   // (outside the lock: a refresh reads /proc/self/maps)
        pthread_mutex_lock(&g_gate_mu);
        vkpg_state o = g_gate;   // the others: this thread's own wait left out
        if (waited) { if (frame) { if (heavy) o.frame_heavy_wait--; else o.frame_wait--; } else { if (heavy) o.spec_heavy_wait--; else o.spec_wait--; } }
        // a speculative compile waits while the maps are over vkpg_spec_ok's share (the count is the slots' own, read every 0.5 s); the frame's never does
        // (one that can be made from the driver's cache alone goes on over the share, up to the maps' budget: vkpg_spec_mode)
        mode = frame ? 2 : vkpg_spec_mode(atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT), cached && V.cache_ctl);
        int held = !mode;
        if (!frame) spec_since(mode != 2);
        if (mode == 1 && !atomic_exchange(&g_gate_spec_cached, 1))
            VLOGQ(pso, "prewarm goes on with the pipelines the driver's cache holds, none compiled: memory maps %d of %d (from %d %% of vm.max_map_count a compile waits; these go on up to %d %%)",
                 atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT), VKPG_MAPS_BUDGET_PCT);
        if (held && !atomic_exchange(&g_gate_spec_held, 1))
            VLOGQ(pso, "speculative pipeline compiles (prewarm, optimizer) wait: memory maps %d of %d (from %d %% of vm.max_map_count; the driver's compiles leave maps behind), the frame's compiles go on",
                 atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT));
        if (!held && vkpg_may_enter(&o, slots, frame, heavy)) break;   // (with the lock held)
        if (!waited) { waited = 1; if (frame) { if (heavy) g_gate.frame_heavy_wait++; else g_gate.frame_wait++; } else { if (heavy) g_gate.spec_heavy_wait++; else g_gate.spec_wait++; } }
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 250000000; if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        pthread_cond_timedwait(&g_gate_cv, &g_gate_mu, &ts);   // (timed: memory freed elsewhere raises the slots without a gate_leave)
        pthread_mutex_unlock(&g_gate_mu);
        pause_point();
    }
    if (waited) { if (frame) { if (heavy) g_gate.frame_heavy_wait--; else g_gate.frame_wait--; } else { if (heavy) g_gate.spec_heavy_wait--; else g_gate.spec_wait--; } }
    g_gate.busy++; if (heavy) g_gate.heavy_busy++;
    pthread_mutex_unlock(&g_gate_mu);
    if (waited) atomic_fetch_add(frame ? &g_gate_frame_wait_ns : &g_gate_spec_wait_ns, now_ns() - t0);
    if (cached) *cached = mode == 1;
    return heavy ? 1 : 0;
}
static void gate_leave(int tok) {
    if (tok < 0) return;
    pthread_mutex_lock(&g_gate_mu);
    g_gate.busy--; if (tok) g_gate.heavy_busy--;
    pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
static _Atomic int g_hw_n; static _Thread_local int g_hw_i = -1;
static int hw_enter(int heavy, int *cached) {
    if (g_hw_i < 0) { int i = atomic_fetch_add(&g_hw_n, 1); g_hw_i = i < HW_MAX ? i : HW_MAX; }   // (a thread past HW_MAX keeps its slot to the end, as a prewarm key does)
    int tok = gate_enter(0, heavy, cached);
    if (g_hw_i < HW_MAX && tok >= 0) { atomic_store(&g_hw[g_hw_i].tid, gettid()); atomic_store(&g_hw[g_hw_i].tok, tok + 2); }
    return tok;
}
static void hw_leave(int tok) {
    if (g_hw_i >= HW_MAX || tok < 0) { gate_leave(tok); return; }
    if (atomic_exchange(&g_hw[g_hw_i].tok, 0) >= 2) gate_leave(tok);   // (-1: handed back already)
}
static int hw_release(void) {   // the forced end of the hold (prep_end): every hold build's slot back, its thread at nice 19
    int n = 0;
    for (int i = 0; i < HW_MAX; i++) {
        int v = atomic_load(&g_hw[i].tok);
        if (v < 2 || !atomic_compare_exchange_strong(&g_hw[i].tok, &v, -1)) continue;
        pthread_mutex_lock(&g_gate_mu); g_gate.busy--; if (v == 3) g_gate.heavy_busy--; pthread_cond_broadcast(&g_gate_cv); pthread_mutex_unlock(&g_gate_mu);
        setpriority(PRIO_PROCESS, (id_t)atomic_load(&g_hw[i].tid), 19); n++;
    }
    return n;
}
static int pred_live(void);
static int hw_hold(int tok, uint64_t key) {   // gate_hold for hold work: no wait past a stop of the hold (0: stopped, the caller leaves at once)
    uint64_t h = pso_heavy_ns();
    if (!h) return pred_live();
    if (tok >= 0) h = UINT64_MAX;
    while (pw_heavy_hold(key, h)) { if (!pred_live()) return 0; usleep(50000); pause_point(); }
    return pred_live();
}
// A job's shaders against the .heavy list: its pre-rasterization (or compute) shader or its fragment shader
static int gate_heavy(const vka_shader *pre, const vka_shader *fs) { return (pre && heavy_has(pre->key)) || (fs && heavy_has(fs->key)); }
// The hold of pw_heavy_hold inside the gate: another build of the same shader (the driver would compile it twice), or a known long one outside the gate (the frame
// path's own compute and mesh pipelines). Its age clause (any build past DM_VK_PREWARM_HEAVY_MS) is the ungated threads' only: in the gate the slots already follow
// memory and the maps, and the age clause made every slot wait for any 1 s compile (most of the market's whole pipelines on Turnip took 1-3 s). The time held, ns
static uint64_t gate_hold(int tok, uint64_t key) {
    uint64_t h = pso_heavy_ns(), t0 = 0;
    if (!h) return 0;
    if (tok >= 0) h = UINT64_MAX;
    while (pw_heavy_hold(key, h)) { if (!t0) t0 = now_ns(); usleep(50000); pause_point(); }
    return t0 ? now_ns() - t0 : 0;
}

// The background thread that makes the optimized pipelines, one after another, oldest first; each takes its linked pipeline's place in its map entry
// Queued jobs keep the shaders, layout and state. The optimizer's pstate_fill pins the shaders and gets their current modules when the job runs.
typedef struct opt_job { struct opt_job *next; gval *g; vka_shader *sh[VKA_NSTAGE]; vka_layout lay; vka_gkey k; } opt_job;
static opt_job *g_opt_head, **g_opt_tail = &g_opt_head; static pthread_mutex_t g_opt_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_opt_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_opt_waiting;
static void *opt_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk-psopt"); vka_fp_host("vk-psopt");
    // Under the game's threads, as the prewarm and asynchronous threads: nothing waits for an optimized pipeline (its linked one draws meanwhile). Before 2026-11-10 it kept
    // the priority of the thread that queued its first job: nice 10 when that was an asynchronous thread, but the replay thread's -8 without DM_VK_PSO_ASYNC (the default),
    // so every optimized compile (60-130 ms each on Turnip) competed with the recording and the game's threads for a core
    setpriority(PRIO_PROCESS, 0, 10);
    pso_pin_bg();
    for (;;) {
        pause_point();
        pthread_mutex_lock(&g_opt_mu);
        while (!g_opt_head) pthread_cond_wait(&g_opt_cv, &g_opt_mu);
        opt_job *j = g_opt_head; g_opt_head = j->next; if (!g_opt_head) g_opt_tail = &g_opt_head;
        pthread_mutex_unlock(&g_opt_mu);
        const vka_shader *pre = j->sh[7] ? j->sh[7] : j->sh[0];
        uint64_t key = pre ? pre->key : (j->sh[1] ? j->sh[1]->key : 0);
        int left = unf_has(key);   // its compile did not finish in an earlier run (unf_load): the linked pipeline stays
        int tok = left ? -1 : gate_enter(0, gate_heavy(pre, j->sh[1]), NULL);   // speculative: its linked pipeline draws meanwhile
        if (!left) gate_hold(tok, key);
        pstate *P = left ? NULL : calloc(1, sizeof *P);
        if (P) spec_begin(key);
        VkPipeline p = P && pstate_fill(P, j->sh, &j->lay, &j->k) ? full_pipeline(P, j->sh, " in the background") : VK_NULL_HANDLE;
        if (P) spec_end(key);
        if (!left) gate_leave(tok);
        pthread_mutex_lock(&g_mu);
        if (p) { __atomic_store_n(&j->g->p, p, __ATOMIC_RELEASE); __atomic_store_n(&j->g->linked, 0, __ATOMIC_RELEASE); g_nopt++; }   // a failure keeps the linked pipeline (logged)
        g_opt_waiting--;
        pthread_mutex_unlock(&g_mu);
        pstate_free(P); free(j);
    }
    return NULL;
}
static void opt_queue(gval *g, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k) {
    static int ok;
    opt_job *j = malloc(sizeof *j); if (!j) return;
    j->next = NULL; j->g = g; memcpy(j->sh, sh, sizeof j->sh); j->lay = *lay; j->k = *k;
    if (!ok) { pthread_t th; static _Atomic int tried; if (!atomic_exchange(&tried, 1)) { ok = !vka_compiler_thread(&th, opt_main, NULL); if (ok) pthread_detach(th); else VRED("pipeline optimizer thread not started: linked pipelines stay"); } }
    if (!ok) { free(j); return; }
    pthread_mutex_lock(&g_mu); g_opt_waiting++; pthread_mutex_unlock(&g_mu);
    pthread_mutex_lock(&g_opt_mu); *g_opt_tail = j; g_opt_tail = &j->next; pthread_cond_signal(&g_opt_cv); pthread_mutex_unlock(&g_opt_mu);
}

// ---------- A program's shader libraries made ahead (DM_VK_PSO_LIBS_AHEAD, 2026-11-24) ----------
// A pipeline seen for the first time compiled its pre-rasterization and fragment shader libraries on the frame path (Turnip on the Adreno 740: 50-877 ms a
// pre-rasterization library, 55-306 ms a fragment one; the first kill of an enemy in Ocarina of Time froze the game 4.6 s for 30 pipelines). Prewarm makes whole pipelines
// of recorded keys only. Both library keys hold the pipeline layout, which is made from the union of the stages' bindings (vka_layout_of), so a library can be made ahead
// only for a known set of stages: a program. The game creates its programs while it loads (nvnProgramSetShaders, vka_shader.c mtl_prog_prefetch), and each new one is
// queued here with its stage keys; DM_VK_PSO_LIBS_AHEAD=<n> threads (vk-pslib, nice 10; at most 8) resolve its shaders and, unless a pipeline of the same five stages is known already (the prewarm list
// as loaded or a pipeline noted this run: its whole pipelines are in the driver's cache), makes its two shader libraries in a state guessed from earlier pipelines
// (vka_libsahead.h), through the same code a link uses (gpl_shader_parts) and the speculative gate the optimizer uses. Its first draw then links, or compiles only what the
// guess missed. DM_VK_PSO_LIBS_AHEAD (restart, 0 since 0.3.51-aw51: on Ocarina of Time it built for the whole session and removed none of the frame path's compiles,
// docs/reference/rendering.md); 0: no thread and no learning. DM_VK_PSO_LIBS_AHEAD_MB (restart, 512): nothing more is made ahead while the
// driver's pipeline cache is larger than that (its size asked at most every 32 libraries made or 10 s)
typedef struct la_job { struct la_job *next; uint64_t serial, key[6]; unsigned n; } la_job;
static la_job *g_la_head, **g_la_tail = &g_la_head; static pthread_mutex_t g_la_qmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_la_cv = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t g_la_mu = PTHREAD_MUTEX_INITIALIZER; static vkla_state g_la; static int g_la_init;   // the donors and the known programs (vka_libsahead.h), under g_la_mu
static _Atomic int g_la_up;   // the thread: 0 not started, 1 running, -1 not started (failed)
static _Atomic uint64_t g_la_seen, g_la_known, g_la_queued, g_la_done, g_la_unres, g_la_budget, g_la_gpl, g_la_nodonor, g_la_other, g_la_left, g_la_flinks, g_la_fready;
static int la_threads(void) { static _Atomic int v = -1; int r = atomic_load(&v); if (r < 0) { r = VKA_ENV("DM_VK_PSO_LIBS_AHEAD", 0); r = r < 0 ? 0 : r > LA_MAX ? LA_MAX : r; atomic_store(&v, r); } return r; }
static int la_on(void) { return la_threads() != 0; }
int vka_pso_libs_ahead_on(void) { return la_on(); }
static vkla_state *la_state(void) { if (!g_la_init) { vkla_init(&g_la); g_la_init = 1; } return &g_la; }   // caller holds g_la_mu
// A pipeline key met: a prewarm record at load, a pipeline noted this run (pw_note); key: its five stage keys (pwrec.key); known: its program counts as known
static void la_learn(const uint64_t key[5], const void *kb, uint32_t klen, int known) {
    if (!la_on()) return;
    vka_gkey k; memset(&k, 0, sizeof k); memcpy(&k, kb, klen < sizeof k ? klen : sizeof k);
    pthread_mutex_lock(&g_la_mu); vkla_learn(la_state(), key, &k, known); pthread_mutex_unlock(&g_la_mu);
}
static int la_known(const uint64_t key[5]) { pthread_mutex_lock(&g_la_mu); int r = vkla_prog_has(&la_state()->known, key); pthread_mutex_unlock(&g_la_mu); return r; }
// The driver's pipeline cache over DM_VK_PSO_LIBS_AHEAD_MB (0: no limit). Its size is asked (vkGetPipelineCacheData without a buffer: Mesa adds up its objects, nothing
// copied) at most every 32 libraries made or every 10 s. Only la_main calls it
static int la_over_budget(void) {   // (the la threads share it: under its own lock)
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static int mb = -1; static uint64_t t_last, made_last; static size_t size;
    pthread_mutex_lock(&mu);
    if (mb < 0) mb = VKA_ENV("DM_VK_PSO_LIBS_AHEAD_MB", 512);
    int over = 0;
    if (mb > 0 && g_pc) {
        uint64_t t = now_ns(), made = atomic_load(&g_la_made_pre) + atomic_load(&g_la_made_fs);
        if (!t_last || made - made_last >= 32 || t - t_last >= 10000000000ull) {
            size_t q = 0; if (vk.vkGetPipelineCacheData(V.dev, g_pc, &q, NULL) == VK_SUCCESS) size = q;
            t_last = t; made_last = made;
        }
        over = size > ((size_t)mb << 20);
    }
    pthread_mutex_unlock(&mu);
    return over;
}
static void la_one(const la_job *j) {
    if (!gpl_on()) { atomic_fetch_add(&g_la_gpl, 1); return; }
    vka_shader *sh[VKA_NSTAGE]; memset(sh, 0, sizeof sh);
    for (unsigned i = 0; i < j->n; i++) {
        // As a prewarm record's: the game's library, else the run-time layer, and a sampled keep's differing layer entry (vka_pwshader.inc). Thread-safe: the prewarm
        // threads resolve with it, the shader table under vka_shader.c's own lock
        vka_shader *s = vka_shader_by_key(j->key[i]);
        int st = s && s->e ? vka_nvn_stage(s->e->stage) : -1;
        if (st < 0) {
            static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("shader libraries ahead: program serial %llu left: shader %016llx not found in the library or the layer", (unsigned long long)j->serial, (unsigned long long)j->key[i]);
            atomic_fetch_add(&g_la_unres, 1); return;
        }
        if (st > 4) { atomic_fetch_add(&g_la_other, 1); return; }   // compute, task, mesh: a program whose stages the game's thread could not tell (no NVN2 control section)
        sh[st] = s;
    }
    if (!sh[0]) { atomic_fetch_add(&g_la_other, 1); return; }
    uint64_t k5[5]; for (int i = 0; i < 5; i++) k5[i] = sh[i] ? sh[i]->key : 0;
    vka_gkey k; int known, donor = 0;
    pthread_mutex_lock(&g_la_mu);
    known = vkla_prog_has(&la_state()->known, k5);
    if (!known) donor = vkla_guess(la_state(), k5[0], k5[1], (uint32_t)!V.vin_dyn, &k);
    pthread_mutex_unlock(&g_la_mu);
    if (known) { atomic_fetch_add(&g_la_known, 1); return; }
    if (!donor) { atomic_fetch_add(&g_la_nodonor, 1); return; }
    if (la_over_budget()) { atomic_fetch_add(&g_la_budget, 1); return; }
    vka_layout lay;
    if (!vka_layout_of(sh, 0, &lay)) { atomic_fetch_add(&g_la_unres, 1); return; }
    uint64_t key = sh[0]->key;
    if (unf_has(key)) { atomic_fetch_add(&g_la_left, 1); return; }   // its compile did not finish in an earlier run (unf_load): the frame path's
    int tok = gate_enter(0, gate_heavy(sh[0], sh[1]), NULL);   // speculative, as the optimizer's: after the asynchronous threads' compiles, within memory and the maps
    gate_hold(tok, key);
    pstate *P = calloc(1, sizeof *P);
    if (P) spec_begin(key);
    if (P && gpl_on() && pstate_fill(P, sh, &lay, &k)) { gpl_parts G; gpl_keys(P, &k, &G); VkPipeline part[2]; uint32_t np = 0; gpl_shader_parts(P, &G, part, &np);
        // known from now on: the same program created again is left alone instead of being looked up and queued once more
        pthread_mutex_lock(&g_la_mu); vkla_prog_add(&la_state()->known, k5); pthread_mutex_unlock(&g_la_mu); }
    if (P) spec_end(key);
    gate_leave(tok);
    pstate_free(P);
}
// Behind the prewarm threads and the optimizer: they share the gate's slots with this thread (one on Turnip), the boot hold waits for the prewarm's pipelines, and an
// optimized pipeline replaces a linked one that draws slower until it is there; what is made here is for a draw that has not come yet
static int pw_running(void);
static int la_behind(void) {
    if (pw_running()) return 1;
    pthread_mutex_lock(&g_mu); uint64_t w = g_opt_waiting; pthread_mutex_unlock(&g_mu);
    return w != 0;
}
static void *la_main(void *a) {
    int slot = (int)(intptr_t)a;
    pthread_setname_np(pthread_self(), "vk-pslib"); vka_fp_host("vk-pslib");
    pthread_mutex_lock(&g_mu); g_la_claim[slot].kind = -1; pthread_mutex_unlock(&g_mu);
    g_la_self = 1 + slot; atomic_store(&g_la_claim[slot].tid, gettid());
    while (!vka_ok()) usleep(200000);   // (programs are made while the game loads, maybe before the device: it is not made from here)
    pc_open();
    if (!slot) VLOG("shader libraries ahead: %d background thread%s (DM_VK_PSO_LIBS_AHEAD=<n>): a new program's pre-rasterization and fragment shader libraries are made in the state of "
         "earlier pipelines unless a pipeline of its stages is known, while the driver's pipeline cache is under %d MiB (DM_VK_PSO_LIBS_AHEAD_MB)%s", la_threads(), la_threads() == 1 ? "" : "s",
         VKA_ENV("DM_VK_PSO_LIBS_AHEAD_MB", 512),
         gpl_on() ? "" : "; graphics pipeline libraries are off: nothing is made");
    for (;;) {
        setpriority(PRIO_PROCESS, 0, 10);   // under the game's threads; back there if a waiting frame path raised it (la_raise)
        pause_point();
        pthread_mutex_lock(&g_la_qmu);
        while (!g_la_head) pthread_cond_wait(&g_la_cv, &g_la_qmu);
        la_job *j = g_la_head; g_la_head = j->next; if (!g_la_head) g_la_tail = &g_la_head;
        pthread_mutex_unlock(&g_la_qmu);
        pc_open();
        while (la_behind()) usleep(50000);
        la_one(j);
        atomic_fetch_add(&g_la_done, 1);
        free(j);
    }
    return NULL;
}
// The game's thread (mtl_prog_prefetch): a program set, its n stage keys (n 0: a compute, task or mesh program; n < 0: a stage key not known yet). Only queued: no
// Vulkan call, no shader looked up, never a wait for the thread
void vka_pso_libs_ahead(uint64_t serial, const uint64_t *key, int n) {
    if (!la_on()) return;
    atomic_fetch_add(&g_la_seen, 1);
    if (n <= 0) { atomic_fetch_add(n ? &g_la_unres : &g_la_other, 1); return; }
    if (!atomic_load(&g_la_up)) {
        static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&mu);
        if (!atomic_load(&g_la_up)) {
            int ok = 0;
            for (int i = 0; i < la_threads(); i++) { pthread_t th; if (!vka_compiler_thread(&th, la_main, (void *)(intptr_t)i)) { pthread_detach(th); ok++; } }
            if (!ok) VRED("shader libraries ahead: thread not started, made at the first draw");
            atomic_store(&g_la_up, ok ? 1 : -1);
        }
        pthread_mutex_unlock(&mu);
    }
    if (atomic_load(&g_la_up) < 0) return;
    la_job *j = calloc(1, sizeof *j); if (!j) return;
    j->serial = serial; j->n = (unsigned)(n > 6 ? 6 : n); memcpy(j->key, key, j->n * sizeof *key);
    atomic_fetch_add(&g_la_queued, 1);
    pthread_mutex_lock(&g_la_qmu); *g_la_tail = j; g_la_tail = &j->next; pthread_cond_signal(&g_la_cv); pthread_mutex_unlock(&g_la_qmu);
}
void vka_gpl_line(char *out, size_t n) {
    pthread_mutex_lock(&g_mu);
    if (n) snprintf(out, n, "libraries %llu vertex input / %llu pre-rasterization / %llu fragment shader / %llu fragment output / %llu combined, %.0f ms; %llu linked (%.1f ms), %llu optimized in the background, %llu waiting; "
                    "cache-only tries %llu hit / %llu missed (%.0f ms in the misses)%s",
                    (unsigned long long)g_nlib[L_VI], (unsigned long long)g_nlib[L_PRE], (unsigned long long)g_nlib[L_FS], (unsigned long long)g_nlib[L_FO], (unsigned long long)g_nlib[L_PREFS], g_lib_ms,
                    (unsigned long long)g_nlinked, g_link_ms, (unsigned long long)g_nopt, (unsigned long long)g_opt_waiting, (unsigned long long)g_probe_hit, (unsigned long long)g_probe_miss,
                    g_probe_miss_ns / 1e6, atomic_load(&g_gpl_off) ? "; OFF for this run (pre-rasterization refused)" : "");
    pthread_mutex_unlock(&g_mu);
    size_t o = n ? strlen(out) : 0;
    if (par_fs_on() && o + 2 < n) o += (size_t)snprintf(out + o, n - o, "; fragment shader libraries made beside their pre-rasterization one %llu (DM_VK_GPL_PAR_FS)", (unsigned long long)atomic_load(&g_par_fs));
    if (la_on() && o + 2 < n)
        snprintf(out + o, n - o, "; libraries ahead: programs %llu seen, %llu known (left), %llu queued, %llu pre-rasterization + %llu fragment made (%.0f ms, longest %.0f ms), "
                 "%llu waiting, dropped %llu unresolved / %llu over the cache budget / %llu GPL off / %llu no donor / %llu compute, task or mesh / %llu unfinished before; "
                 "frame-path links with both shader libraries ready %llu of %llu",
                 (unsigned long long)atomic_load(&g_la_seen), (unsigned long long)atomic_load(&g_la_known), (unsigned long long)atomic_load(&g_la_queued),
                 (unsigned long long)atomic_load(&g_la_made_pre), (unsigned long long)atomic_load(&g_la_made_fs), atomic_load(&g_la_ns) / 1e6, atomic_load(&g_la_max_ns) / 1e6,
                 (unsigned long long)(atomic_load(&g_la_queued) - atomic_load(&g_la_done)), (unsigned long long)atomic_load(&g_la_unres), (unsigned long long)atomic_load(&g_la_budget),
                 (unsigned long long)atomic_load(&g_la_gpl), (unsigned long long)atomic_load(&g_la_nodonor), (unsigned long long)atomic_load(&g_la_other), (unsigned long long)atomic_load(&g_la_left),
                 (unsigned long long)atomic_load(&g_la_fready), (unsigned long long)atomic_load(&g_la_flinks));
}
// The overlay's "Building shader libraries" line (Overlay.tick, beside the pipelines line): the percent of the programs queued so far that the thread has taken (0-99);
// -1 when the switch is off or nothing is waiting or in work (g_la_done counts a job once la_one returned)
__attribute__((visibility("default"))) int nxhost_pso_libs_progress(void) {
    if (!la_on()) return -1;
    uint64_t done = atomic_load(&g_la_done), queued = atomic_load(&g_la_queued);
    if (done >= queued) return -1;
    uint64_t pct = done * 100 / queued;
    return pct > 99 ? 99 : (int)pct;
}

// ---------- The prewarm list (2026-11-03) ----------
// The pipeline keys a run made on its frame path, kept beside the pipeline cache, one list per driver (vk_pipelines-<driver>.keys, vka_fpenv.h vka_pwlist_name) and made again by DM_VK_PREWARM background threads (default 2, nice 10)
// as soon as the next run makes its first pipeline: by the time the game reaches a scene, the pipelines it needs are in the map, and the frame path neither compiles nor
// even reads the cache for them. With the driver's pipeline cache warm each costs 1-4 ms on a background core; with it cold (a new driver) each is a compile, still off the
// frame path. A key names shaders by their library key and the state bytes (vka_gkey), not driver code, so one list serves every driver and survives a shader library
// change (a shader that is no longer in the library drops its records). Records whose shaders are missing are dropped at the next save; the list keeps at most
// DM_VK_PREWARM_KEEP records (default 16384), and a run makes at most DM_VK_PREWARM_MAX of them (default 8192): about 1 KB of host memory each, plus the driver's pipeline
// inst[0] / inst[1]: an instanced run's pipeline (vka_draw.c): its vertex / pixel shader is the variant of key[0] / key[1] for the uniform block in slot inst - 1 of the shader's
// own binding range (binding stage * DMSH_VK_STAGE_BINDINGS + slot; 0: the shader itself).
// Older lists have zeros there; an older build reading a newer list makes the plain pipeline of such a record, which is harmless
// The records' format, their check and the layout fingerprint: vka_pwlist.h
static pthread_mutex_t g_pw_mu = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *g_pw_buf; static size_t g_pw_len, g_pw_cap; static uint32_t g_pw_n; static int g_pw_dirty;   // every record (loaded, then new), under g_pw_mu
static _Thread_local uint64_t g_pw_build_hash;
static char g_pw_cost_path[1100];
static int g_pw_cost_dirty;
static pw_entry *g_pw_set; static size_t g_pw_setcap, g_pw_setn;   // their hashes
static uint8_t *g_pw_load; static size_t g_pw_load_len; static uint32_t g_pw_load_n;   // the loaded records, read by the prewarm threads (not changed after pw_load)
static _Atomic uint32_t g_pw_next, g_pw_next_mesh, g_pw_tix, g_pw_done, g_pw_made, g_pw_had, g_pw_bad; static int g_pw_threads; static uint64_t g_pw_t0;
// -2 opening, -1 disabled for this run, 0..99 checking recipes or saving, 100 complete,
// -3 some recipes failed, -4 the session is warm but its files could not be saved.
static _Atomic int g_prepare_state = -2;
static _Atomic uint32_t g_pw_checked, g_pw_failed, g_pw_left;
static uint32_t g_pw_target;
__attribute__((visibility("default"))) int nxhost_prepare_progress(void) {
    int state = atomic_load(&g_prepare_state);
    if (state != 0) return state;
    // Waiting for the memory maps (gate_enter) with no end in sight: incomplete, as far as the player is told. The overlay's line stood at its last percentage for the rest
    // of the session (Kirby Air Riders on Turnip: 86 % of 4,058 at half of the maps); the threads still go on if the count ever falls. Not while the builds go on from
    // the driver's cache (vkpg_spec_mode 1): those end by themselves
    if (vkpg_spec_stalled(atomic_load(&g_gate_spec_since), now_ns())
        && !vkpg_spec_mode(atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT), V.cache_ctl)) return -3;
    uint32_t checked = atomic_load(&g_pw_checked);
    return checked >= g_pw_target ? 99 : (int)((uint64_t)checked * 100 / g_pw_target);
}
static size_t pw_size(const pwrec *r) { return vka_pw_size(r); }
static pw_entry *pw_slot(uint64_t h) {
    if (!g_pw_setcap) return NULL;
    size_t j = h & (g_pw_setcap - 1);
    while (g_pw_set[j].cost.hash && g_pw_set[j].cost.hash != h) j = (j + 1) & (g_pw_setcap - 1);
    return &g_pw_set[j];
}
static int pw_set_add(uint64_t h) {
    if (!h) h = 1;
    pw_entry *slot = pw_slot(h);
    if (2 * (g_pw_setn + 1) > g_pw_setcap) {
        size_t cap = g_pw_setcap, nc = cap ? 2 * cap : 1024;
        pw_entry *old = g_pw_set, *entries = calloc(nc, sizeof *entries);
        if (!entries) return 0;
        g_pw_set = entries; g_pw_setcap = nc;
        for (size_t i = 0; i < cap; i++) if (old[i].cost.hash) *pw_slot(old[i].cost.hash) = old[i];
        free(old);
        slot = pw_slot(h);
    }
    slot->cost.hash = h; g_pw_setn++;
    return 1;
}
// A session counts once when gameplay requests this exact recipe. Speculative
// builds never teach the next run that a variant was used.
static void pw_observe(uint64_t hash, uint64_t cost_ns, int requested) {
    pw_entry *slot = pw_slot(hash ? hash : 1);
    if (!slot || !slot->cost.hash) return;
    if (requested && slot->starter_offset) {
        g_pw_buf[slot->starter_offset - 1 + offsetof(pwrec, bad)] = 0;
        slot->starter_offset = 0;
        g_pw_dirty = 1;
    }
    if (!g_pw_cost_path[0]) return;
    // RAM saver: remember that this device made it (saved with sessions 0), so the saver's prewarm can leave it to a pipeline cache hit at first use
    if (!slot->built && pw_pick_on()) { slot->built = 1; g_pw_cost_dirty = 1; }
    if (vka_pw_measure(slot, cost_ns, requested)) g_pw_cost_dirty = 1;
}
// Called under g_mu, once per prewarmed pipeline actually requested by the game.
static void pw_used(gval *g) {
    if (!g->pw_hash) return;
    pthread_mutex_lock(&g_pw_mu);
    pw_observe(g->pw_hash, 0, 1);
    pthread_mutex_unlock(&g_pw_mu);
    g->pw_hash = 0;
    if (g_sv_up) vka_save_request(&g_save_queue, VKA_SAVE_RECIPES);
}
static void pw_cost_load(void) {
    if (!g_pc_path[0]) return;
    snprintf(g_pw_cost_path, sizeof g_pw_cost_path, "%s.priority", g_pc_path);
    FILE *f = fopen(g_pw_cost_path, "rb");
    if (!f) return;
    char magic[8]; pw_cost cost;
    if (fread(magic, 1, sizeof magic, f) == sizeof magic && !memcmp(magic, "NXVKPRI1", 8)) {
        while (fread(&cost, sizeof cost, 1, f) == 1) {
            pw_entry *slot = pw_slot(cost.hash);
            // built only with the pipeline cache read back (g_pc_persisted): the pick defers a built recipe to first use as a cache hit, so after a cache that started
            // empty (another driver build, a stale library) the marks would turn those first uses into full compiles on the frame path; the run marks them again as it makes them
            if (slot && cost.hash && slot->cost.hash == cost.hash) { slot->cost = cost; slot->built = g_pc_persisted; }
        }
    }
    fclose(f);
}
// Every record is kept in memory for the run (the loaded ones first, then the new ones); DM_VK_PREWARM_KEEP applies when the list is written (pw_save keeps the newest).
// The cap was checked here against the count including the loaded records, so a list that had reached it took no new key ever again: it froze
static int pw_append(uint64_t hash, const pwrec *r, const void *kb) {   // caller holds g_pw_mu
    pw_entry *slot = pw_slot(hash ? hash : 1);
    if (slot && slot->cost.hash) return 0;
    size_t sz = pw_size(r);
    if (g_pw_len + sz > g_pw_cap) {
        size_t nc = g_pw_cap ? 2 * g_pw_cap : 65536;
        while (nc < g_pw_len + sz) nc *= 2;
        uint8_t *n = realloc(g_pw_buf, nc);
        if (!n) return 0;
        g_pw_buf = n; g_pw_cap = nc;
    }
    if (!pw_set_add(hash)) return 0;
    memcpy(g_pw_buf + g_pw_len, r, sizeof *r); memset(g_pw_buf + g_pw_len + sizeof *r, 0, sz - sizeof *r); memcpy(g_pw_buf + g_pw_len + sizeof *r, kb, r->klen);
    g_pw_len += sz; g_pw_n++;
    return 1;
}
// A graphics pipeline's stages as a record's five slots (vka_pwlist.h): a vertex pipeline's are its first five, a mesh pipeline's mesh, fragment and task
static void pw_slots(vka_shader *const sh[VKA_NSTAGE], vka_shader *s5[5], int *kind) {
    if (sh[7]) { *kind = VKA_PW_MESH; s5[0] = sh[7]; s5[1] = sh[1]; s5[2] = sh[6]; s5[3] = s5[4] = NULL; }
    else { *kind = VKA_PW_GFX; for (int i = 0; i < 5; i++) s5[i] = sh[i]; }
}
// A pipeline the frame path made: into the list unless it is there. sh: the record's five slots (vertex: sh[0..4]; mesh: mesh, fragment, task; compute: the shader)
static void pw_note(int kind, vka_shader *const sh[5], const void *kb, uint32_t klen, uint64_t cost_ns) {
    pwrec r; memset(&r, 0, sizeof r); r.kind = (uint8_t)kind; r.klen = klen;
    for (int i = 0; i < 5; i++) {   // an instanced variant: its base key and its binding, so the next run makes it ahead too (its pipeline was a frame-path hitch every run)
        if (!vka_shader_is_variant(sh[i])) { r.key[i] = sh[i] ? sh[i]->key : 0; continue; }
        uint32_t lo = sh[i]->e->stage * DMSH_VK_STAGE_BINDINGS, b = sh[i]->inst_bind - 1;
        if (kind != VKA_PW_GFX || i > 1 || !sh[i]->inst_bind || b < lo || b - lo >= DMSH_VK_STAGE_BINDINGS) return;
        r.key[i] = sh[i]->e->key; r.inst[i] = (uint8_t)(b - lo + 1);
    }
    if (kind == VKA_PW_GFX) la_learn(r.key, kb, klen, 1);   // (a donor of the libraries made ahead, its program known: also without a list file)
    if (!g_pw_path[0]) return;
    uint64_t h = vka_pw_hash(&r, kb);
    pthread_mutex_lock(&g_pw_mu);
    if (pw_append(h, &r, kb)) g_pw_dirty = 1;
    pw_observe(h, cost_ns, 1);
    pthread_mutex_unlock(&g_pw_mu);
    if (g_sv_up) vka_save_request(&g_save_queue, VKA_SAVE_RECIPES);
}
// A compute pipeline the frame path made: its record, with the retype masks as key bytes when its images are retyped (vka_pwlist.h VKA_PW_CS_IMAGE), so the next run's
// prewarm makes the module its dispatches use, not the base one they do not. Upstream writes the same masks under VKA_PW_CS (VKA_PW_CS_MASKS); pw_take reads both
static void pw_note_cs(vka_shader *cs, uint64_t umask, uint64_t smask, uint64_t cost_ns) {
    vka_shader *s5[5] = {cs, NULL, NULL, NULL, NULL}; vka_pw_images image = {umask, smask};
    int typed = (umask | smask) != 0;
    pw_note(typed ? VKA_PW_CS_IMAGE : VKA_PW_CS, s5, &image, typed ? sizeof image : 0, cost_ns);
}
// The records of one list into the run's (caller holds g_pw_mu), those already there skipped: the count taken, *skipped those with impossible values. -1 = not read (*why)
static int pw_take(const uint8_t *d, size_t len, uint32_t *skipped, const char **why, int starter) {
    size_t o; uint32_t want, n = 0, took = 0; int e = vka_pw_header(d, len, &o, &want);
    if (e) { *why = e == VKA_PW_LAYOUT ? "another key layout (an older or newer host)" : e == VKA_PW_FORMAT ? "another format" : "too short"; return -1; }
    pwrec r; const uint8_t *kb; int ok;
    while (n < want && vka_pw_next(d, len, &o, &r, &kb, &ok)) {
        n++;
        if (!ok) { (*skipped)++; continue; }
        if (r.kind == VKA_PW_CS && r.klen == VKA_PW_CS_MASKS) r.kind = VKA_PW_CS_IMAGE;   // upstream's record of a retyped compute pipeline: the same two masks, kept as ours
        if (starter && !vka_pw_is_compute(r.kind)) {   // a starter of the other vertex input mode is never made here, and its program would read as known to the predictor (vkpr_train)
            uint32_t vs = 0;
            if (r.klen >= offsetof(vka_gkey, vin_static) + sizeof vs) memcpy(&vs, kb + offsetof(vka_gkey, vin_static), sizeof vs);
            if (vs != (uint32_t)!V.vin_dyn) continue;
        }
        uint64_t hash = vka_pw_hash(&r, kb);
        size_t offset = g_pw_len;
        r.bad = starter ? 2 : 0;   // eligible for replay; exclude from local saves until requested in gameplay
        if (pw_append(hash, &r, kb)) {
            took++;
            if (starter) pw_slot(hash ? hash : 1)->starter_offset = offset + 1;
        }
    }
    return (int)took;
}
// Generated and named imports both carry their exact-build starter beside pack.tsv.
static int pw_pack_seed(void) {
    const char *dir = dm_module_dir();
    char path[1200];
    if (!dir || !*dir || snprintf(path, sizeof path, "%s/vk_prewarm.keys", dir) >= (int)sizeof path) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    struct stat st;
    int added = 0;
    uint32_t skipped = 0;
    const char *why = "invalid or unreadable file";
    if (!fstat(fileno(f), &st) && S_ISREG(st.st_mode) && st.st_size >= (off_t)sizeof(pwhdr2) && st.st_size <= (64 << 20)) {
        size_t n = (size_t)st.st_size;
        uint8_t *data = malloc(n);
        if (data && fread(data, 1, n, f) == n && !memcmp(data, VKA_PW_MAGIC2, 8)) {
            why = NULL;
            added = pw_take(data, n, &skipped, &why, 1);
        }
        free(data);
    }
    fclose(f);
    if (why) VLOGQ(pso, "pack starter %s: %s", path, why);
    if (skipped) VLOGQ(pso, "pack starter %s: %u invalid records skipped", path, skipped);
    return added > 0 ? added : 0;
}

// The game's lists beside own (in its directory, the game's): every vk_pipelines*<suffix> file there but own, one per driver met. What a game draws is the same on
// every driver, so a driver takes the others' lists too (pw_load: recorded keys, pred_files_load: declared programs), and a scene played on another driver is made
// ahead instead of first met on the frame path (Zora's River on a driver new to it: 62 pipelines first met, 50 of them declared on another driver). The compiled
// pipelines (<cache>, .pstore) stay the driver's own. The next path into out, 0 at the end (*dd opened on the first call, closed at the end)
static int game_list_next(DIR **dd, const char *own, const char *suffix, char *out, size_t n) {
    const char *slash = strrchr(own, '/'), *t = getenv("DM_TEMP");
    if (!slash || !g_pw_shared[0] || !t || !*t) return 0;   // only the default names in DM_TEMP, the game's own folder (.keys name no title; HOME may be every game's)
    int dl = (int)(slash - own); size_t sl = strlen(suffix);
    if (!*dd) { char dir[1100]; snprintf(dir, sizeof dir, "%.*s", dl, own); if (!(*dd = opendir(dir))) return 0; }
    for (struct dirent *de; (de = readdir(*dd)); ) {
        size_t l = strlen(de->d_name);
        if (strncmp(de->d_name, "vk_pipelines", 12) || l < sl || strcmp(de->d_name + l - sl, suffix)) continue;
        if (snprintf(out, n, "%.*s/%s", dl, own, de->d_name) >= (int)n || !strcmp(out, own)) continue;
        return 1;
    }
    closedir(*dd); *dd = NULL;
    return 0;
}
// The run's list: this device's own (<cache>.keys, the keys of its earlier runs, in the order they were first made), then the profile's seed list for those it lacks
// (vka_pwlist.h; DM_VK_PREWARM_SEED=0 leaves it out). On a first start the seed is the whole list: the prewarm threads make the pipelines the game's first scenes need
// while the game plays its logos and menus, where before every one was made on the frame path at the first 3D frame (Ocarina of Time: 128 pipelines, 79 s)
static void pw_load(void) {
    if (!g_pw_path[0]) return;
    uint32_t skipped = 0; const char *why = NULL; int own = -1, seed = -1;
    FILE *f = fopen(g_pw_path, "rb");
    // No list of this driver's yet: the one every driver shared before 2026-11-18 (vka_fpenv.h vka_pwlist_name), once, so an update does not start cold. It may hold
    // other drivers' keys, which this driver's list (written from it at the next save) keeps; a vertex key of the other vertex input path is not made (pw_main). The
    // shared file stays for the other drivers
    if (!f && g_pw_shared[0] && (f = fopen(g_pw_shared, "rb"))) { VLOGQ(pso, "prewarm list %s: none yet; the list every driver shared before, %s, taken as its start", g_pw_path, g_pw_shared); g_pw_dirty = 1; }
    uint8_t *d = NULL; long sz = 0;
    if (f) { fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET); d = sz > 0 ? malloc((size_t)sz) : NULL; if (d && fread(d, 1, (size_t)sz, f) != (size_t)sz) { free(d); d = NULL; } fclose(f); }
    pthread_mutex_lock(&g_pw_mu);
    if (!f) VLOGQ(pso, "prewarm list %s: none yet (written as this run makes pipelines)", g_pw_path);
    else if ((own = d ? pw_take(d, (size_t)sz, &skipped, &why, 0) : -1) < 0) { VLOGQ(pso, "prewarm list %s: %s, not used (rewritten as this run makes pipelines)", g_pw_path, d ? why : "unreadable"); g_pw_dirty = 1; }
    if (skipped) { VLOGQ(pso, "prewarm list %s: %u records with impossible values skipped (dropped at the next save)", g_pw_path, skipped); g_pw_dirty = 1; }
    free(d);
    if (dm_vk_prewarm_seed_len && VKA_ENV("DM_VK_PREWARM_SEED", 1)) {
        uint32_t sk = 0; const char *sw = NULL;
        seed = pw_take(dm_vk_prewarm_seed, dm_vk_prewarm_seed_len, &sk, &sw, 0);
        if (seed < 0) VRED("prewarm seed of the profile (vk_prewarm.bin, %u bytes): %s, not used: dm/tools/vk_prewarm.py makes it again from a run of this host", (unsigned)dm_vk_prewarm_seed_len, sw);
        else if (seed) g_pw_dirty = 1;   // (kept in this device's list from now on: the next save writes them)
    }
    int pack = VKA_ENV("DM_VK_PREWARM_SEED", 1) ? pw_pack_seed() : 0;
    // The game's lists of its other drivers (game_list_next), taken as the pack starter's: made ahead, in this driver's list once a draw needs one
    int others = 0;
    { DIR *dd = NULL; char p[1200];
      while (game_list_next(&dd, g_pw_path, ".keys", p, sizeof p)) {
          size_t n = 0; const uint8_t *od = vka_cache_map(p, &n); uint32_t sk = 0; const char *ow = NULL;
          int t = od ? pw_take(od, n, &sk, &ow, 1) : -1;
          if (od) munmap((void *)od, n);
          if (t > 0) others += t;
      } }
    pw_cost_load();
    g_pw_load = malloc(g_pw_len ? g_pw_len : 1); if (g_pw_load) { memcpy(g_pw_load, g_pw_buf, g_pw_len); g_pw_load_len = g_pw_len; g_pw_load_n = g_pw_n; }
    pthread_mutex_unlock(&g_pw_mu);
    // The shader libraries made ahead (la_main): the loaded vertex pipelines' states are its donors, their programs known when prewarm makes them (pw_start's switch)
    int pw_on = VKA_ENV("DM_VK_PREWARM", V.qcom_old ? 0 : 4) > 0;
    for (size_t o = 0; la_on() && g_pw_load && o + sizeof(pwrec) <= g_pw_load_len;) {
        pwrec r; memcpy(&r, g_pw_load + o, sizeof r);
        if (r.kind == VKA_PW_GFX && vka_pw_rec_ok(&r, g_pw_load + o + sizeof r)) la_learn(r.key, g_pw_load + o + sizeof r, r.klen, pw_on);
        o += pw_size(&r);
    }
    VLOGQ(pso, "prewarm list %s: %u pipeline keys (%d local, %d from the compiled seed, %d additional from the pack starter, %d from the game's lists of other drivers)",
         g_pw_path, g_pw_load_n, own > 0 ? own : 0, seed > 0 ? seed : 0, pack, others);
}
static int pw_save(void) {   // the saver thread or a forced save: the list when it changed; -1 = not written
    if (!g_pw_path[0]) return 0;
    pthread_mutex_lock(&g_pw_mu);
    if (g_pw_cost_dirty) {
        size_t len = 8;
        uint8_t *buf = malloc(len + g_pw_setn * sizeof(pw_cost));
        if (buf) {
            memcpy(buf, "NXVKPRI1", 8);
            int saver = pw_pick_on();   // (with the saver's pick, made-but-never-requested entries too: pw_observe's built mark)
            for (size_t i = 0; i < g_pw_setcap; i++) if (g_pw_set[i].cost.sessions || (saver && g_pw_set[i].built)) {
                memcpy(buf + len, &g_pw_set[i].cost, sizeof(pw_cost)); len += sizeof(pw_cost);
            }
            g_pw_cost_dirty = 0;
            pthread_mutex_unlock(&g_pw_mu);
            int ok = vka_cache_replace(g_pw_cost_path, buf, len);
            free(buf);
            pthread_mutex_lock(&g_pw_mu);
            if (!ok) g_pw_cost_dirty = 1;
        }
    }
    if (!g_pw_dirty) { pthread_mutex_unlock(&g_pw_mu); return 0; }
    // Records the prewarm threads found broken (a shader not in the library any more) are left out
    size_t len = 0; uint32_t n = 0; uint8_t *out = malloc(sizeof(pwhdr2) + g_pw_len);
    if (!out) { pthread_mutex_unlock(&g_pw_mu); return -1; }
    // At most DM_VK_PREWARM_KEEP records, the newest: the oldest loaded ones go first (a key no run has needed for a while)
    uint32_t good = 0; for (size_t o = 0; o < g_pw_len;) { pwrec r; memcpy(&r, g_pw_buf + o, sizeof r); if (!r.bad) good++; o += pw_size(&r); }
    int keep = VKA_ENV("DM_VK_PREWARM_KEEP", 16384); uint32_t drop = keep > 0 && good > (uint32_t)keep ? good - (uint32_t)keep : 0;
    for (size_t o = 0; o < g_pw_len;) { pwrec r; memcpy(&r, g_pw_buf + o, sizeof r); size_t sz = pw_size(&r);
        if (!r.bad) { if (drop) drop--; else { memcpy(out + sizeof(pwhdr2) + len, g_pw_buf + o, sz); len += sz; n++; } } o += sz; }
    g_pw_dirty = 0;
    pthread_mutex_unlock(&g_pw_mu);
    pwhdr2 h; memset(&h, 0, sizeof h); memcpy(h.magic, VKA_PW_MAGIC2, 8); h.gkey_size = sizeof(vka_gkey); h.n = n; h.layout = vka_pw_layout(); memcpy(out, &h, sizeof h);
    int ok = vka_cache_replace(g_pw_path, out, sizeof h + len);
    if (!ok) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 2) VRED("prewarm list not written to %s", g_pw_path); pthread_mutex_lock(&g_pw_mu); g_pw_dirty = 1; pthread_mutex_unlock(&g_pw_mu); }
    free(out);
    return ok ? (int)n : -1;
}
static void pw_mark_bad(size_t off) {   // the record at off of the loaded list: dropped at the next save (the loaded records are the first ones of g_pw_buf, in the same order)
    pthread_mutex_lock(&g_pw_mu);
    if (off + sizeof(pwrec) <= g_pw_len) { g_pw_buf[off + offsetof(pwrec, bad)] = 1; g_pw_dirty = 1; }
    pthread_mutex_unlock(&g_pw_mu);
}
// Why a pipeline the frame path made was not made ahead (the first DM_VK_PREWARM_WHY of them, 64; 0 = none): the loaded list's records with the same shaders, and the
// fields in which the nearest of them differs from the key asked for. "no record with these shaders" = new to the list (an area or effect no earlier run reached: prewarm
// cannot help, only GPL or a faster compile); fields named = the list held a pipeline of the same shaders in another state (a state the key keeps that earlier runs did
// not meet, or a field the key should not keep because the pipeline does not depend on it)
// where: " on the frame path", or " in the background" for an asynchronous one (DM_VK_PSO_ASYNC, or a late blended draw's with DM_VK_PSO_ASYNC_BLEND; ms then counts from the miss)
// extra: after the time, e.g. whether the program was known and its shader libraries ready (DM_VK_PSO_LIBS_AHEAD, gfx_build); "" none
static void pw_explain(int kind, vka_shader *const sh[5], const vka_gkey *k, uint32_t klen, double ms, int linked, const char *where, const char *extra) {
    static _Atomic int nlog; int lim = VKA_ENV("DM_VK_PREWARM_WHY", 64);
    if (!g_pw_load || atomic_load(&nlog) >= lim || atomic_fetch_add(&nlog, 1) >= lim) return;
    static const struct { const char *name; size_t lo, hi; } F[] = {
        {"colour formats", offsetof(vka_gkey, cfmt), offsetof(vka_gkey, dfmt)}, {"depth format", offsetof(vka_gkey, dfmt), offsetof(vka_gkey, sfmt)},
        {"stencil format", offsetof(vka_gkey, sfmt), offsetof(vka_gkey, ncolor)}, {"colour count", offsetof(vka_gkey, ncolor), offsetof(vka_gkey, samples)},
        {"samples", offsetof(vka_gkey, samples), offsetof(vka_gkey, topo)}, {"topology", offsetof(vka_gkey, topo), offsetof(vka_gkey, poly_mode)},
        {"polygon mode", offsetof(vka_gkey, poly_mode), offsetof(vka_gkey, depth_clamp)}, {"depth clamp", offsetof(vka_gkey, depth_clamp), offsetof(vka_gkey, a2c)},
        {"alpha to coverage", offsetof(vka_gkey, a2c), offsetof(vka_gkey, logic_en)}, {"logic op", offsetof(vka_gkey, logic_en), offsetof(vka_gkey, gl_depth)},
        {"GL depth", offsetof(vka_gkey, gl_depth), offsetof(vka_gkey, fs_variant)}, {"fragment variant", offsetof(vka_gkey, fs_variant), offsetof(vka_gkey, alpha_func)},
        {"alpha func", offsetof(vka_gkey, alpha_func), offsetof(vka_gkey, gs_fx)}, {"geometry claim", offsetof(vka_gkey, gs_fx), offsetof(vka_gkey, vin_u)},
        {"vertex input retype", offsetof(vka_gkey, vin_u), offsetof(vka_gkey, tex_u)}, {"texture retype", offsetof(vka_gkey, tex_u), offsetof(vka_gkey, att)}, {"blend", offsetof(vka_gkey, att), offsetof(vka_gkey, vin_static)},
        {"static vertex input", offsetof(vka_gkey, vin_static), sizeof(vka_gkey)}};
    enum { NF = sizeof F / sizeof F[0] };
    uint64_t want[5]; for (int i = 0; i < 5; i++) want[i] = sh[i] ? sh[i]->key : 0;
    int same_sh = 0, best = -1; unsigned bestmask = 0;
    for (size_t o = 0; o + sizeof(pwrec) <= g_pw_load_len;) {
        pwrec r; memcpy(&r, g_pw_load + o, sizeof r); const uint8_t *kb = g_pw_load + o + sizeof r; o += pw_size(&r);
        if (r.kind != kind || memcmp(r.key, want, sizeof want)) continue;
        same_sh++;
        vka_gkey rk; memset(&rk, 0, sizeof rk); memcpy(&rk, kb, r.klen < sizeof rk ? r.klen : sizeof rk);
        const uint8_t *a = (const uint8_t *)&rk, *b = (const uint8_t *)k; int nd = 0; unsigned mask = 0;
        for (int f = 0; f < NF; f++) { size_t hi = F[f].hi < klen ? F[f].hi : klen; if (F[f].lo < hi && memcmp(a + F[f].lo, b + F[f].lo, hi - F[f].lo)) { nd++; mask |= 1u << f; } }
        if (best < 0 || nd < best) { best = nd; bestmask = mask; }
    }
    char d[256] = ""; size_t q = 0;
    for (int f = 0; f < NF && q < sizeof d; f++) if (bestmask >> f & 1) q += (size_t)snprintf(d + q, sizeof d - q, "%s%s", q ? ", " : "", F[f].name);
    if (!same_sh) VLOGQ(pso, "pipeline made%s (%.1f ms%s%s), not in the prewarm list: no record with these shaders (%s %016llx fs %016llx; first met in this run)", where,
                       ms, linked ? ", linked" : "", extra, kind == VKA_PW_MESH ? "mesh" : "vs", (unsigned long long)want[0], (unsigned long long)want[1]);
    else VLOGQ(pso, "pipeline made%s (%.1f ms%s%s), not in the prewarm list: %d records with these shaders, the nearest differs in %s", where,
              ms, linked ? ", linked" : "", extra, same_sh, d[0] ? d : "nothing: the same key (the prewarm threads had not reached it yet)");
}
static gval *gfx_obtain(const gkey_full *fk, uint64_t h, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int prewarm, int *made);
static VkPipeline cs_obtain(vka_shader *cs, const vka_layout *lay, int prewarm, int *made, uint64_t umask, uint64_t smask, int frame);
static int gfx_cached(const gkey_full *fk, uint64_t h, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int *made);
static int cs_cached(vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask, int *made);
static int g_prep_floor, g_prep_guard;
static _Atomic int g_prep_low;
static int prep_low_memory(uint64_t available) {
    if (vkpg_low_memory(available, g_prep_floor) && !atomic_exchange(&g_prep_low, 1))
        VLOG("pipeline preparation stopped with %llu MiB available (floor %d MiB)", (unsigned long long)available, g_prep_floor);
    return atomic_load(&g_prep_low);
}
// A record met over the maps' share that the driver's cache lacks needs a compile, which waits for the maps as every speculative build did: a long compile's own maps
// are back within seconds of its end. A wait with no end (vkpg_spec_stalled: the maps the driver keeps for each pipeline made) leaves the record to the frame path,
// which compiles it when a draw needs it. 1: under the share again and through the gate (*tok); 0: left, the gate not held
static int pw_wait_maps(int *tok, int heavy) {
    gate_leave(*tok); *tok = -1;
    while (!vkpg_spec_stalled(atomic_load(&g_gate_spec_since), now_ns())) {
        gate_slots();   // (the count, read again every 0.5 s)
        int ok = vkpg_spec_ok(atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT));
        spec_since(!ok);
        if (ok) {
            int over = 0; *tok = gate_enter(0, heavy, &over);
            if (!over && !prep_low_memory(g_prep_floor ? mem_avail_mb() : 0)) return 1;
            gate_leave(*tok); *tok = -1;   // (over the share again by the time the gate opened)
        }
        if (prep_low_memory(g_prep_floor ? mem_avail_mb() : 0)) break;
        usleep(250000); pause_point();
    }
    return 0;
}
// MemAvailable in MiB (/proc/meminfo; 0 = not known)
static uint64_t mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r"); char line[128]; uint64_t kb = 0;
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "MemAvailable:", 13)) { kb = strtoull(line + 13, NULL, 10); break; }
    if (f) fclose(f);
    return kb >> 10;
}
static _Atomic uint64_t g_pw_memwait_ns, g_pw_heavywait_ns;
// A record of a run that drew mesh draws through compute (vka_memu.c): a compute form or a vertex shader of a task / mesh shader, whose keys are no library keys
static int pw_memu_rec(const pwrec *r) {
    if (r->kind == VKA_PW_MESH) return 0;
    for (int s = 0; s < (vka_pw_is_compute(r->kind) ? 1 : 5); s++) if (r->key[s] && vka_shader_memu_key(r->key[s])) return 1;
    return 0;
}
static int pw_saver_heavy(const pwrec *r) {
    for (int s = 0; s < 5; s++) {
        uint64_t key = r->key[s];
        if (s < 2 && r->inst[s]) key ^= VKA_INST_KEY_XOR;
        if (key && heavy_has(key)) return 1;
    }
    return 0;
}
// DM_VK_PREWARM_PICK (restart, default 1): the prewarm pick (vka_pw_saver_keep) and its bookkeeping (built marks, saved with sessions 0). It came with RAM saver and is the
// default since 2026-12-09: Ocarina, 4 pairs of 12-minute runs, image-making long frames 30 -> 13 and peak GPU memory 4.61 -> 4.28 GB, fps equal, while the saver's budget
// never bound; 0 prewarms every recipe as before
static int pw_pick_on(void) { return VKA_ENV("DM_VK_PREWARM_PICK", 1) != 0; }
static size_t *g_pw_order;
static uint32_t g_pw_mesh;
static int pw_order(int saver) {
    uint32_t n = g_pw_load_n, measured = 0, eligible = 0, max_sessions = 0, min_ms = 0;
    uint64_t min_sessions = 0;
    if (saver) {
        for (size_t i = 0; i < g_pw_setcap; i++)
            if (g_pw_set[i].cost.sessions > max_sessions) max_sessions = g_pw_set[i].cost.sessions;
        min_sessions = vka_pw_min_sessions(max_sessions, VKA_ENV("DM_VK_RAM_SAVER_PREWARM_PCT", 12));
        int ms = VKA_ENV("DM_VK_RAM_SAVER_PREWARM_MS", 50);
        min_ms = ms > 0 ? (uint32_t)ms : 0;
    }
    vka_pw_pick *items = malloc((size_t)n * sizeof *items);
    g_pw_order = malloc((size_t)g_pw_target * sizeof *g_pw_order);
    if (!items || !g_pw_order) { free(items); free(g_pw_order); return 0; }
    size_t off = 0;
    for (uint32_t i = 0; i < n; i++) {
        size_t rec_off = off;
        pwrec r; memcpy(&r, g_pw_load + rec_off, sizeof r);
        off += pw_size(&r);
        uint64_t h = vka_pw_hash(&r, g_pw_load + rec_off + sizeof r);
        pw_entry *entry = pw_slot(h ? h : 1);
        uint64_t score = entry ? vka_pw_score(entry->cost.peak_ms, entry->cost.sessions) : 0;
        measured += score != 0;
        if (saver) {
            // The import pass uses base compute pipelines, and mesh predictions count on recorded base compute recipes.
            int required = r.kind == VKA_PW_CS || r.kind == VKA_PW_MESH;
            const pw_cost *cost = entry && entry->built ? &entry->cost : NULL;   // NULL: never made here, made ahead once
            if (!vka_pw_saver_keep(saver, cost, min_sessions, min_ms, !required && pw_saver_heavy(&r), required)) continue;
        }
        uint32_t lane = r.kind == VKA_PW_MESH ? 0 : vka_pw_is_compute(r.kind) ? 1 : 2;
        // Base compute pipelines are also compiled during import. Give unplayed starter
        // graphics first use of this window, while retaining the device's learned order.
        if (r.kind == VKA_PW_CS && entry && entry->starter_offset) lane = 3;
        items[eligible] = (vka_pw_pick){score, rec_off, eligible, lane};
        eligible++;
    }
    if (g_pw_target > eligible) g_pw_target = eligible;
    int ok = !g_pw_target || vka_pw_order(items, eligible, g_pw_target, g_pw_order, &g_pw_mesh);
    free(items);
    if (ok) VLOGQ(pso, "prewarm order: %u/%u recipes with measured gameplay demand, %u selected (%u native mesh)", measured, n, g_pw_target, g_pw_mesh);
    else free(g_pw_order);
    if (ok && saver)
        VLOG("prewarm pick (DM_VK_PREWARM_PICK): %u of %u keys made ahead (sessions >= %llu of max %u, or >= %u ms, or heavy); %u left to first use",
             g_pw_target, n, (unsigned long long)min_sessions, max_sessions, min_ms, n - g_pw_target);
    return ok;
}
// ---------- The boot hold (DM_VK_PREPARE; upstream pull requests 575 and 576, fitted to this fork) ----------
// DM_VK_PREPARE (restart; default 1; 0 off), every game: the selected prewarm keys are made before the game goes on. The game's first
// submission (mtl_prepare, vka_exec.c) starts the prewarm threads if nothing has yet (pc_open) and, while they run, waits in vka_pso_prepare_hold until vkpg_hold
// lets it go: every prewarm thread done (failed records count as done: pw_main ends with the list either way), the player skips (nxhost_pso_prepare_skip), the
// threads stalled for memory maps that do not come back (nothing more gets made), the device lost, or DM_VK_PREPARE_MAX_S passes. That limit is 0 (none) by default,
// unlike upstream's 90 s: the owner's decision, so that the selected keys can finish before play starts. Upstream holds
// at the frame path's next pipeline call, inside the graphics gate (dm_gfx_enter), where going to the background (dm_gfx_suspend on the launcher's main thread) waited
// for the hold to end; here it holds before the submission enters the gate, as the Mac's first-submission prepare step does, so a suspend drains and returns at once.
// Meanwhile the gate admits DM_VK_PREPARE_SLOTS compiles at once (gate_cap; Turnip its own 1), the guest clock stands still (prep_clock), the prewarm threads save the
// pipeline cache themselves (pw_main), and the launcher covers the picture from DM_VK_PREPARE_SHOW_MS (1000) into the hold (nxhost_pso_prepare_status, PrepareScreen).
// With the pipeline cache warm a key costs milliseconds and the hold is over in a second or two
static pthread_mutex_t g_prep_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_prep_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_prep_t0; static int g_prep_froze;   // (under g_prep_mu)
// The guest clock stands still while the hold runs (hle_os.c reason 3, the host's prepare step; upstream nxnative 8d888054f): the game's render thread waits in its
// submission, but its other threads go on, and one that bounds its wait for the render thread by the frame's budget (nn::os::GetSystemTick) skipped hundreds of frames
// over a long prepare and moved on to tearing down what frame 1 still drew (Vanillaware's frame loop: 13 Sentinels: Aegis Rim, a SIGSEGV on the Mac). Guest reads of
// the clock wait until the hold ends. Weak: a unit that links this file without the host has no guest clock. Called under g_prep_mu, so a hold that ends while it
// starts cannot leave the clock frozen; g_prep_froze remembers whether this hold froze it (DM_VK_PREPARE_CLOCK read once)
void guest_clock_freeze_for(int reason, int on) __attribute__((weak));
static void prep_clock(int on) {
    if (on) g_prep_froze = guest_clock_freeze_for && VKA_ENV("DM_VK_PREPARE_CLOCK", 1);
    if (g_prep_froze) guest_clock_freeze_for(3, on);
    if (!on) g_prep_froze = 0;
}
// Hold work (the boot predictions, vka_prediction.inc, and the library's compute pass, hold_compute): g_pred_busy builds running now. While there are, an end of the hold
// (prep_end: Skip, DM_VK_PREPARE_MAX_S, a lost device) first sets g_pred_stop, which no new one passes, the launcher says they are being finished (nxhost_pso_prepare_status)
// and the last one to return ends it (pred_leave): nothing compiles during play. A second Skip ("Start now", g_pred_force) or DM_VK_PREDICT_STOP_MS (120000) after the stop
// ends it at once: their gate slots are handed back (hw_release), and a prediction that returns later is discarded and its shader never predicted again on this driver
// (pred_one). g_prep_decided: the first submission has decided on the hold (prep_arm)
static _Atomic int g_pred_busy, g_pred_stop, g_pred_force; static const char *g_pred_why; static int g_prep_decided; static uint64_t g_pred_stop_ns;   // (the last three under g_prep_mu)
static _Atomic unsigned g_pred_total, g_pred_checked, g_pred_heavy0;   // g_pred_heavy0: the plan's first prediction with a .heavy shader (they come last), the total if none
static void prep_end(const char *why) {   // why NULL: the stop's own reason (the hold's loop, pred_leave)
    pthread_mutex_lock(&g_prep_mu);
    int late = 0;
    if (atomic_load(&g_pred_busy) && atomic_load(&g_prep)) {
        if (!atomic_exchange(&g_pred_stop, 1)) { g_pred_why = why; g_pred_stop_ns = now_ns(); pthread_cond_broadcast(&g_prep_cv); }   // (the hold's loop looks every 100 ms now)
        if (!atomic_load(&g_pred_force) && now_ns() - g_pred_stop_ns < (uint64_t)VKA_ENV("DM_VK_PREDICT_STOP_MS", 120000) * 1000000ull) { pthread_mutex_unlock(&g_prep_mu); return; }
        late = atomic_load(&g_pred_busy);
    }
    if (!why) why = g_pred_why ? g_pred_why : "boot predictions stopped";
    int was = atomic_exchange(&g_prep, 0);
    if (was) prep_clock(0);
    pthread_cond_broadcast(&g_prep_cv);
    pthread_mutex_unlock(&g_prep_mu);
    if (!was) return;
    int freed = late ? hw_release() : 0;   // (first: a frame's compile waits for no build of the hold from here on)
    atomic_store(&g_gate_t, 0);   // the slots read again at the next compile: gate_cap's own from now on
    VLOG("prepare: the game goes on (%s) after %.1f s: %u of %u pipeline keys checked, %u made, %u already in the pipeline cache, %u incompatible, %u left for the frame path%s",
         why, (now_ns() - g_prep_t0) / 1e9, (unsigned)atomic_load(&g_pw_checked), g_pw_target, (unsigned)atomic_load(&g_pw_made), (unsigned)atomic_load(&g_pw_had),
         (unsigned)atomic_load(&g_pw_bad), (unsigned)atomic_load(&g_pw_left), atomic_load(&g_pw_done) < (uint32_t)g_pw_threads ? "; the prewarm threads go on with what is left" : "");
    if (late) VRED("prepare: %d builds of the hold still compiling (%s): the game goes on, %d gate slots handed back, what the predictions make is discarded and their "
                   "shaders are never predicted again on this driver", late, atomic_load(&g_pred_force) ? "Start now" : "DM_VK_PREDICT_STOP_MS passed", freed);
}
// Why vkpg_hold let the game go, for the log
static const char *const PREP_WHY[] = {"", "DM_VK_PREPARE=0", "every key checked", "the device was lost", "the prewarm threads wait for memory maps that do not come back",
                                       "DM_VK_PREPARE_MAX_S passed"};
static int prep_state(int on) {
    uint64_t t = now_ns();
    int stalled = vkpg_spec_stalled(atomic_load(&g_gate_spec_since), t)   // (as nxhost_prepare_progress reports it: incomplete, no build allowed at these maps)
        && !vkpg_spec_mode(atomic_load(&g_gate_maps), atomic_load(&g_gate_mx), VKA_ENV("DM_VK_SPEC_MAPS_PCT", VKPG_SPEC_PCT), V.cache_ctl);
    return vkpg_hold(on, g_pw_threads, (int)atomic_load(&g_pw_done), atomic_load(&g_prep) ? t - g_prep_t0 : 0, VKA_ENV("DM_VK_PREPARE_MAX_S", 0), stalled, vka_hung());
}
// RssAnon of /proc/self/status in MiB (-1: unreadable)
static long rss_anon_mb(void) {
    FILE *f = fopen("/proc/self/status", "re"); char l[128]; long kb = -1;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "RssAnon: %ld", &kb) == 1) break;
    if (f) fclose(f);
    return kb < 0 ? -1 : kb / 1024;
}
// When the boot hold ends with every key checked (pw_main's last thread): what its compiles freed goes back to Android, and the prediction store's file leaves the page cache.
// The allocator keeps freed blocks' pages for reuse, and the hold's parallel compiles peak high: after a 980 s hold of predictions the process held ~0.7 GB more anonymous
// memory than a start without one (2026-11-30, Water Temple: wtm1 against wtm2). When the area then loaded (+4 GB in 30 s) Android swapped out 950 MB of the process,
// 525 MB of it the guest's, which the game faults back in as it plays; a start without the hold swapped 3 MB. M_PURGE (bionic, API 28+) returns the free pages.
// The store was read and appended (~400 MB a long hold) through the page cache: written out here, then dropped (vka_cache_drop_pages leaves dirty pages)
static void hold_give_back(void) {
    long a0 = rss_anon_mb(); uint64_t t0 = now_ns();
    mallopt(M_PURGE, 0);
    uint64_t t1 = now_ns();
    pred_store_uncache();
    VLOG("memory after the boot hold: anonymous %ld -> %ld MiB (the compiles' free heap given back in %.0f ms); prediction store written out and out of the page cache in %.0f ms",
         a0, rss_anon_mb(), (t1 - t0) / 1e6, (now_ns() - t1) / 1e6);
}
static void hold_plan(void);
static _Atomic int g_pre_skip; static int pw_running(void);   // 342: Skip on the screen before the first submission (nxhost_pso_prepare_status's prewarm count): no hold then
// The hold starts once, at the first submission, and only while prewarm threads run: checked and set under g_prep_mu, which prep_end also takes, so the last thread's
// end either comes after the hold is on (and ends it) or before the check (and there is no hold)
static void prep_arm(void) {
    pc_open();   // (starts the prewarm threads if no pipeline call has yet)
    pthread_mutex_lock(&g_prep_mu);
    int st = prep_state(VKA_ENV("DM_VK_PREPARE", 1) && !atomic_load(&g_pre_skip));
    if (st == VKPG_HOLD_ON) { g_prep_t0 = now_ns(); atomic_store(&g_prep, 1); prep_clock(1); }
    g_prep_decided = 1; pthread_cond_broadcast(&g_prep_cv);   // (prewarm threads past their keys wait for this to predict: pred_phase)
    pthread_mutex_unlock(&g_prep_mu);
    if (st != VKPG_HOLD_ON) { if (g_pw_threads) VLOGQ(pso, "prepare: no boot hold (%s)", PREP_WHY[st]); return; }
    hold_plan();   // (the game is held: its whole count before the screen shows)
    atomic_store(&g_gate_t, 0);   // the slots read again at the next compile, with DM_VK_PREPARE_SLOTS
    VLOGQ(pso, "prepare: the game waits at its first submission until the prewarm threads are done (the boot hold, DM_VK_PREPARE=0 off): %u pipeline keys, %u checked so far, "
         "limit %d s (DM_VK_PREPARE_MAX_S, 0 none), guest clock %s", g_pw_target, (unsigned)atomic_load(&g_pw_checked), VKA_ENV("DM_VK_PREPARE_MAX_S", 0), g_prep_froze ? "frozen" : "running");
}
// From mtl_prepare (vka_exec.c), on the game's submitting thread at each submission, outside the graphics gate and holding no pipeline lock: one atomic load once the
// hold is over. The suspend (mtl_drain) pauses the prewarm threads until the game submits again, which this submission cannot do while it waits: so once the app is
// no longer suspended (dm_guest_suspended, seen at two checks in a row: the suspend pauses the threads before it suspends the guest), they are resumed here
int dm_guest_suspended(void) __attribute__((weak));
void vka_pso_prepare_hold(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, prep_arm);
    if (!atomic_load_explicit(&g_prep, memory_order_acquire)) return;
    int awake = 0;
    pthread_mutex_lock(&g_prep_mu);
    while (atomic_load(&g_prep)) {
        int st = prep_state(1);
        if (st != VKPG_HOLD_ON || atomic_load(&g_pred_stop)) {
            pthread_mutex_unlock(&g_prep_mu); prep_end(st != VKPG_HOLD_ON ? PREP_WHY[st] : NULL); pthread_mutex_lock(&g_prep_mu);
            if (!atomic_load(&g_prep)) break;   // (else boot predictions are compiling: the last to return ends it, pred_leave, or DM_VK_PREDICT_STOP_MS passes)
        }
        if (atomic_load(&g_pso_paused) && dm_guest_suspended && !dm_guest_suspended()) { if (++awake >= 2) { vka_pso_pause(0); awake = 0; } } else awake = 0;
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
        if (!atomic_load(&g_pred_stop)) ts.tv_sec++;
        else if ((ts.tv_nsec += 100000000) >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        pthread_cond_timedwait(&g_prep_cv, &g_prep_mu, &ts);
    }
    pthread_mutex_unlock(&g_prep_mu);
}
// The library's compute pass in the hold (hold_compute, before pw_main): its entries and how many are checked, for the status; g_hold_planned: the hold's whole count
// is known (hold_plan)
static _Atomic unsigned g_hc_total, g_hc_checked; static _Atomic int g_hold_planned;
// For the launcher (Native.prepareStatus, PrepareScreen): "<checked> <total> <seconds left or -1> <step> <builds being finished after a Skip, 0 none>" while the hold runs,
// its whole count is known and it has run DM_VK_PREPARE_SHOW_MS, else "". One count over the hold's steps, the total fixed from its start: the recorded keys, the library's
// compute entries still to make, the planned predictions. Step: the first not yet taken in that order (0 recorded, 1 compute, 2 predicted, 3 the predictions with a
// .heavy shader, last and DM_VK_PREDICT_HEAVY at once). The time left is the current step's pace (vkpg_eta_left)
static pthread_mutex_t g_eta_mu = PTHREAD_MUTEX_INITIALIZER; static vkpg_eta g_prep_eta = {.step = -1};
__attribute__((visibility("default"))) void nxhost_pso_prepare_status(char *buf, size_t n) {
    if (!n) return;
    buf[0] = 0;
    // 342: before the first submission decides on the hold, the prewarm threads already run (Asterwake 1.0.13 arms the hold there, not at pw_start): the screen shows
    // their keys from the start, else a long prewarm left only "starting..." on screen (Ocarina of Time: 5596 keys, 26 s compiles on PanVK)
    if (!atomic_load(&g_prep) && !g_prep_decided && pw_running() && g_pw_target && !atomic_load(&g_pre_skip)) {   // 345: only before the first submission (after it the hold's own count, or no screen over a running game)
        uint32_t done = atomic_load(&g_pw_checked);
        if (done < g_pw_target && (now_ns() - g_pw_t0) / 1e6 >= VKA_ENV("DM_VK_PREPARE_SHOW_MS", 1000)) snprintf(buf, n, "%u %u -1 0 0", (unsigned)done, (unsigned)g_pw_target);
        return;
    }
    if (!atomic_load(&g_prep)) return;
    double s = (now_ns() - g_prep_t0) / 1e9;
    if (!atomic_load(&g_hold_planned) || s * 1000.0 < VKA_ENV("DM_VK_PREPARE_SHOW_MS", 1000)) {   // 345: the hold's first second: the prewarm count goes on (an empty answer closes the screen for good)
        uint32_t done = atomic_load(&g_pw_checked);
        if (g_pw_target && done < g_pw_target && (now_ns() - g_pw_t0) / 1e6 >= VKA_ENV("DM_VK_PREPARE_SHOW_MS", 1000)) snprintf(buf, n, "%u %u -1 0 0", (unsigned)done, (unsigned)g_pw_target);
        return;
    }
    uint32_t tot = g_pw_target + atomic_load(&g_hc_total) + atomic_load(&g_pred_total), done = atomic_load(&g_pw_checked) + atomic_load(&g_hc_checked) + atomic_load(&g_pred_checked);
    if (done > tot) done = tot;
    unsigned hc = atomic_load(&g_hc_total), pt = atomic_load(&g_pred_total), h0 = atomic_load(&g_pred_heavy0);
    int step = atomic_load(&g_pw_checked) < g_pw_target ? 0 : atomic_load(&g_hc_checked) < hc ? 1 : pt ? (h0 < pt && atomic_load(&g_pred_checked) >= h0 ? 3 : 2) : hc ? 1 : 0;
    pthread_mutex_lock(&g_eta_mu); int eta = vkpg_eta_left(&g_prep_eta, step, s, done, tot); pthread_mutex_unlock(&g_eta_mu);
    int lim = VKA_ENV("DM_VK_PREPARE_MAX_S", 0);
    if (lim > 0 && (eta < 0 || s + eta > lim)) eta = lim - s > 0 ? (int)(lim - s + 0.5) : 0;   // (a limit set ends the hold whatever is left: never promise more than that)
    snprintf(buf, n, "%u %u %d %d %d", (unsigned)done, (unsigned)tot, eta, step, atomic_load(&g_pred_stop) ? atomic_load(&g_pred_busy) : 0);
}
__attribute__((visibility("default"))) void nxhost_pso_prepare_skip(void) {
    if (!atomic_load(&g_prep)) atomic_store(&g_pre_skip, 1);   // 343: Skip without a hold closes the prewarm count   // 342: Skip before the hold: none is armed at the first submission
    if (atomic_load(&g_pred_stop)) atomic_store(&g_pred_force, 1);   // (a second Skip while the hold's builds are finished, "Start now": the game goes on at once)
    prep_end("the player skipped the rest");
}
// After the first submission decided on the hold (prep_arm; a prewarm thread past its keys before then waits for it): 1 while it runs and no stop came
static int hold_decided(void) {
    pthread_mutex_lock(&g_prep_mu);
    while (!g_prep_decided && !vka_hung()) { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_sec++; pthread_cond_timedwait(&g_prep_cv, &g_prep_mu, &ts); }
    int on = atomic_load(&g_prep) && !atomic_load(&g_pred_stop) && !vka_hung();
    pthread_mutex_unlock(&g_prep_mu);
    return on;
}
// ---------- The library's compute pipelines in the boot hold ----------
// The import's offline compute pass (nxhost_vk_prepare_compute, vka_shader.c) builds the base pipeline of every compute entry of the game's library into this driver's cache,
// and its record (DM_VK_IMPORT_PROGRESS, which GameActivity passes too) says when that is done. The hold's keys hold only the compute pipelines play used, so after a driver
// change the pass ran again beside the game although the game had just been played. Unless the record is complete, the prewarm threads take that list here, after their keys
// and before the predictions, with the same calls (the library's shader, vka_layout_of, vka_prepare_compute_pipeline: a cache hit when built before), through the gate and only
// while the hold runs (hold work: pred_enter). The last one out writes the record complete only when every entry was made or is one this renderer skips (NDVE), none failed,
// nothing stopped, and the cache was saved (vka_compute_pass_done); any shortfall writes nothing, and the offline pass runs as before
static pthread_once_t g_hc_once = PTHREAD_ONCE_INIT; static uint64_t *g_hc_keys; static unsigned g_hc_n;
static _Atomic unsigned g_hc_next, g_hc_ok, g_hc_skip, g_hc_in; static _Atomic int g_hc_short, g_hc_end;
static int pred_enter(void); static void pred_leave(void);
// A declaration-only hold takes just its predictions. RAM saver can defer every loaded recipe while the library compute pass still has work.
static void hc_list(void) { if (g_pw_load_n) g_hc_n = vka_compute_pass_list(&g_hc_keys); }
static int hc_one(uint64_t key) {   // 1 made, 0 one this renderer skips, -1 failed or not made (the cache alone, over the maps' share), -2 the hold stopped
    vka_shader *sh[VKA_NSTAGE] = {0}; vka_layout lay;
    if (!pred_enter()) return -2;
    int ok = (sh[5] = vka_shader_by_key(key)) && vka_layout_of(sh, 1, &lay);
    pred_leave();
    if (!ok) return -1;
    if (VKA_ENV("DM_VK_SKIP_NDVE", 1) && vka_is_ndve_key(key)) return 0;
    int cached = 0, tok = hw_enter(gate_heavy(sh[5], NULL), &cached);
    if (!hw_hold(tok, key) || !pred_enter()) { hw_leave(tok); return -2; }
    int r = -1;
    if (prep_low_memory(g_prep_floor ? mem_avail_mb() : 0)) r = -2;
    else if (!cached && !(g_prep_guard && unf_has(key))) {
        if (g_prep_guard) spec_begin(key);
        r = vka_prepare_compute_pipeline(sh[5], &lay);
        if (g_prep_guard) spec_end(key);
    }
    pred_leave(); hw_leave(tok);
    return r;
}
static void hold_compute(void) {
    pthread_once(&g_hc_once, hc_list);
    if (!g_hc_n || !hold_decided()) return;
    atomic_fetch_add(&g_hc_in, 1);
    for (uint32_t i; (i = atomic_fetch_add(&g_hc_next, 1)) < g_hc_n;) {
        pause_point();
        int r = hc_one(g_hc_keys[i]);
        if (r == -2) { atomic_store(&g_hc_short, 1); break; }
        atomic_fetch_add(&g_hc_checked, 1);
        if (r > 0) atomic_fetch_add(&g_hc_ok, 1); else if (!r) atomic_fetch_add(&g_hc_skip, 1); else atomic_store(&g_hc_short, 1);
        if (r > 0 && atomic_load(&g_prep)) vka_pso_save(0);
    }
    if (atomic_fetch_sub(&g_hc_in, 1) != 1 || atomic_exchange(&g_hc_end, 1)) return;   // (the last one out, once: one that comes later finds no entry left)
    unsigned ok = atomic_load(&g_hc_ok), skip = atomic_load(&g_hc_skip);
    int saved = !atomic_load(&g_hc_short) && ok + skip == g_hc_n && vka_compute_pass_done(g_hc_n, skip);
    VLOGQ(pso, "library compute pipelines in the boot hold: %u of %u made or already in the cache, %u this renderer skips; the import's record %s", ok, g_hc_n, skip,
          saved ? "written complete (no offline pass for this driver)" : "left as it was (the offline pass makes the rest)");
}
// When the hold starts (prep_arm, the game held): its whole count, so the screen's total never moves: the library's compute entries still to make and the predictions'
// plan (from <cache>.progs, the profile's list and what the game declared so far), beside the recorded keys
static void hold_plan(void) {
    pthread_once(&g_hc_once, hc_list);
    atomic_store(&g_hc_total, g_hc_n);
    if (g_pred_on) pred_plan_once();
    atomic_store(&g_hold_planned, 1);
}

static void *pw_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk-prewarm"); vka_fp_host("vk-prewarm");
    pc_open();   // wait until pw_start has published the actual number of workers
    setpriority(PRIO_PROCESS, 0, 10);   // this thread (Linux: per-thread nice), under the game's threads
    pso_pin_bg();
    uint32_t n = g_pw_target, nm = g_pw_mesh, me = atomic_fetch_add(&g_pw_tix, 1);
    const size_t *offs = g_pw_order;
    // Every thread but the first waits while the phone has less than DM_VK_PREWARM_MEM_MB (default 2048) available: compiles take the driver hundreds of MB each, and
    // with the game's first 3D scene loaded the phone had 1.1-1.9 GB left; four threads then ran it out (Turnip run t-tur1c: MemAvailable 0.38 GB, mprotect failing with
    // ENOMEM, a crash at 83 s). The first thread goes on as the frame path would make the same pipelines one at a time anyway
    uint32_t mem_mb = (uint32_t)VKA_ENV("DM_VK_PREWARM_MEM_MB", 2048);
    // Each build goes through the gate (gate_enter: the frame's compiles first, as many at once as memory allows, a known long one alone) and holds while another build
    // of the same shader runs (gate_hold); with DM_VK_PREWARM_OVERLAP=1 each thread builds on its own and holds while any long compile runs (DM_VK_PREWARM_HEAVY_MS)
    for (;; atomic_fetch_add(&g_pw_checked, 1)) {
        pause_point();
        uint64_t wait_start = 0;
        while (me > 0 && mem_mb && atomic_load(&g_pw_next) < n && atomic_load(&g_pw_checked) < n) {
            uint64_t available = mem_avail_mb();
            if (prep_low_memory(available) || !available || available >= mem_mb) break;
            if (!wait_start) wait_start = now_ns();
            usleep(250000);
            pause_point();
        }
        if (wait_start) atomic_fetch_add(&g_pw_memwait_ns, now_ns() - wait_start);
        if (atomic_load(&g_prep_low)) break;
        uint32_t i = me == 0 ? atomic_fetch_add(&g_pw_next_mesh, 1) : nm;   // the mesh thread: the next mesh record while there is one
        if (i >= nm) { uint32_t q = atomic_fetch_add(&g_pw_next, 1); i = nm + q; }
        if (i >= n) break;
        pwrec r; memcpy(&r, g_pw_load + offs[i], sizeof r);
        const uint8_t *kb = g_pw_load + offs[i] + sizeof r;
        vka_shader *sh[VKA_NSTAGE]; memset(sh, 0, sizeof sh); int bad = !vka_pw_rec_ok(&r, kb);
        if (bad) {}
        else if (!V.memu && pw_memu_rec(&r)) continue;   // (mesh draws native here: a run through compute's compute forms and vertex pipelines are not made, the record kept)
        else if (vka_pw_is_compute(r.kind)) {
            if (r.kind == VKA_PW_CS_IMAGE && !VKA_ENV("DM_VK_IMG_RETYPE", 1)) continue;
            if (!(sh[5] = vka_shader_by_key(r.key[0])) || sh[5]->e->stage != DMSH_VK_STAGE_CS) bad = 1;
        }
        else if (r.kind == VKA_PW_MESH && V.memu) continue;   // (mesh draws through compute: no mesh pipeline, the record kept; their compute forms and vertex pipelines have records of their own)
        else if (r.kind == VKA_PW_MESH) {   // the frame path's stages of a mesh draw (vka_draw.c): task 6, mesh 7, fragment 1
            if (!(sh[7] = vka_shader_by_key(r.key[0])) || !(sh[1] = vka_shader_by_key(r.key[1])) || (r.key[2] && !(sh[6] = vka_shader_by_key(r.key[2])))) bad = 1;
        }
        else {
            int patch = kb[offsetof(vka_gkey, topo)] == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
            if (patch && (!V.tess || !VKA_ENV("DM_VK_TESS", 1))) continue;
            for (int s = 0; s < 5; s++) if (r.key[s] && vka_shader_variant_key(r.key[s])) bad = 2;   // an older list's instanced variant: dropped quietly
            for (int s = 0; s < 5 && !bad; s++) if (r.key[s] && !(sh[s] = vka_shader_by_key(r.key[s]))) bad = 1;
            if (!bad && patch && (sh[3]->e->stage != DMSH_VK_STAGE_TCS || sh[4]->e->stage != DMSH_VK_STAGE_TES)) bad = 1;
            // A mesh shader's generated vertex shader with a pixel shader whose inputs it does not write: no draw pairs them, so a record of an older host (before
            // 73ed0b5c a draw met twice in a look-ahead took its first meeting's vertex shader: docs/reference/rendering.md "Mesh draws through compute matched to the
            // wrong meeting of a record"), which Qualcomm's driver refuses with -13 at every start. Dropped
            if (!bad && sh[0] && sh[0]->memu == 2 && !vka_memu_vs_feeds(sh[0], sh[1])) {
                bad = 3; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOGQ(pso, "prewarm: record of vertex %016llx and pixel %016llx dropped: the mesh shader's vertex shader does not write the pixel shader's inputs (a record of an older host)",
                                                                                (unsigned long long)sh[0]->key, (unsigned long long)sh[1]->key);
            }
        }
        vka_layout lay;
        if (!bad && !vka_layout_of(sh, vka_pw_is_compute(r.kind), &lay)) bad = 1;
        int skip = 0;   // an instanced run's pipeline with instancing off: not made, kept in the list
        for (int s = 0; s < 2 && !bad && !skip && r.kind == VKA_PW_GFX; s++) if (r.inst[s] && !(sh[s] = vka_inst_variant(sh[s], sh[s]->e->stage * DMSH_VK_STAGE_BINDINGS + r.inst[s] - 1u))) skip = 1;
        if (skip) continue;
        int tok = -1, cached = 0, heavy = 0, left = 0; uint64_t key = 0;   // cached: over the maps' share, from the driver's cache alone (gate_enter); left: not made, the frame path's to compile
        if (!bad) {   // through the gate after the frame's compiles (gate_enter), then held while another build of this shader runs (gate_hold)
            const vka_shader *pre = vka_pw_is_compute(r.kind) ? sh[5] : r.kind == VKA_PW_MESH ? sh[7] : sh[0];
            key = pre ? pre->key : 0;
            if (unf_has(key)) {   // its compile did not finish in an earlier run on this driver (unf_load): left out, the record kept
                if (atomic_fetch_add(&g_pw_unf, 1) < 4) VLOGQ(pso, "prewarm leaves out %s pipeline of shader %016llx: its compile did not finish in an earlier run on this driver",
                                                              vka_pw_is_compute(r.kind) ? "a compute" : r.kind == VKA_PW_MESH ? "a mesh" : "a graphics", (unsigned long long)key);
                continue;
            }
            heavy = gate_heavy(pre, vka_pw_is_compute(r.kind) ? NULL : sh[1]);
            tok = gate_enter(0, heavy, &cached);
            atomic_fetch_add(&g_pw_heavywait_ns, gate_hold(tok, key));
            if (prep_low_memory(g_prep_floor ? mem_avail_mb() : 0)) { gate_leave(tok); break; }
            spec_begin(key);
        }
        int made = 0, built = 0;
        uint64_t start = now_ns();
        g_pw_build_hash = vka_pw_hash(&r, kb);
        if (!g_pw_build_hash) g_pw_build_hash = 1;
        if (bad) { atomic_fetch_add(&g_pw_bad, 1); pw_mark_bad(offs[i]); }
        else if (vka_pw_is_compute(r.kind)) {
            vka_pw_images image = {0};
            if (r.kind == VKA_PW_CS_IMAGE) memcpy(&image, kb, sizeof image);
            // Over the maps' share: from the driver's cache alone; one it lacks waits for the maps as every one did, unless that wait has no end (pw_wait_maps)
            if (cached && cs_cached(sh[5], &lay, image.uint_mask, image.sint_mask, &made)) built = made;
            else if (cached && !pw_wait_maps(&tok, heavy)) left = 1;
            else {
                VkPipeline p = cs_obtain(sh[5], &lay, 1, &made, image.uint_mask, image.sint_mask, 0);
                built = made && p;
                if (made && !p) atomic_fetch_add(&g_pw_failed, 1);
            }
        }
        else {
            vka_gkey k; memset(&k, 0, sizeof k); memcpy(&k, kb, r.klen < sizeof k ? r.klen : sizeof k);
            if (k.vin_static != (uint32_t)!V.vin_dyn) { bad = 1; atomic_fetch_add(&g_pw_bad, 1); }   // keep this record for devices using the other vertex input mode
            else {
                gkey_full fk; memset(&fk, 0, sizeof fk); memcpy(fk.sh, sh, sizeof fk.sh); fk.layout = lay.layout; fk.k = k;
                size_t len = k.vin_static ? sizeof fk : offsetof(gkey_full, k.va);
                uint64_t h = fnv(&fk, len, 1469598103934665603ull);
                if (cached && gfx_cached(&fk, h, sh, &lay, &k, &made)) built = made;   // (as the compute ones above)
                else if (cached && !pw_wait_maps(&tok, heavy)) left = 1;
                else {
                    gval *g = gfx_obtain(&fk, h, len, sh, &lay, &k, 1, &made);
                    VkPipeline p = g ? __atomic_load_n(&g->p, __ATOMIC_ACQUIRE) : VK_NULL_HANDLE;
                    built = made && p;
                    if (g && !p) atomic_fetch_add(&g_pw_failed, 1);
                }
            }
        }
        if (built) {
            uint64_t elapsed = now_ns() - start;
            pthread_mutex_lock(&g_pw_mu);
            pw_observe(g_pw_build_hash, elapsed, 0);
            pthread_mutex_unlock(&g_pw_mu);
        }
        spec_end(key);   // (key is set only where spec_begin ran; a record found bad after it is ended too)
        gate_leave(tok);
        if (left) atomic_fetch_add(&g_pw_left, 1); else if (made) atomic_fetch_add(&g_pw_made, 1); else if (!bad) atomic_fetch_add(&g_pw_had, 1);
        // Saves come from the replay thread's submissions (vka_pso_save), and the boot hold keeps the game from submitting: a run stopped or killed in the hold kept
        // none of its compiles, and the next run made them again (upstream: Ocarina of Time on Turnip, runs stopped at 90 s and 200 s of a 204 s hold saved nothing).
        // While the hold runs, the prewarm threads ask for the save themselves, due on the same DM_VK_PCACHE_SAVE_S schedule, on the saver thread
        if (made && atomic_load(&g_prep)) vka_pso_save(0);
        setpriority(PRIO_PROCESS, 0, 10);   // back under the game's threads if a waiting frame path raised it (busy_wait)
    }
    if (!atomic_load(&g_prep_low)) hold_compute();   // (the library's compute pipelines, inside the hold only, unless the import's record says they are made)
    if (!atomic_load(&g_prep_low)) pred_phase();     // (DM_VK_PREDICT: the boot predictions, inside the hold only)
    if (atomic_fetch_add(&g_pw_done, 1) + 1 == (uint32_t)g_pw_threads) {
        int held = atomic_load(&g_prep);   // (0: the hold ended before, the game plays: no purge under its threads' allocations)
        prep_end(atomic_load(&g_prep_low) ? "memory reserve reached" : "every key checked");   // (the boot hold: the game goes on while the summary and the save below run)
        free(g_pw_order);
        if (g_pred_on && V.memu) pred_mesh_summary();
        VLOGQ(pso, "prewarm: %u of %u pipeline keys in %.1f s on %d threads: %u made, %u already there, %u incompatible (missing shaders or another device's keys); the frame path waited %.0f ms for them; "
             "threads waited %.1f s for memory (DM_VK_PREWARM_MEM_MB), %.1f s for a long compile (DM_VK_PREWARM_HEAVY_MS); %u left out (a compile that did not finish before)",
             atomic_load(&g_pw_checked), n, (now_ns() - g_pw_t0) / 1e9, g_pw_threads, (unsigned)atomic_load(&g_pw_made),
             (unsigned)atomic_load(&g_pw_had), (unsigned)atomic_load(&g_pw_bad), atomic_load(&g_pw_wait_ns) / 1e6, atomic_load(&g_pw_memwait_ns) / 1e9,
             atomic_load(&g_pw_heavywait_ns) / 1e9, (unsigned)atomic_load(&g_pw_unf));
        { uint64_t mm, mf; vka_shader_mod_stats(&mm, &mf);
          VLOGQ(shader, "shader modules after prewarm: %llu made, %llu given back to the driver, %llu held (vka_modhold.h)", (unsigned long long)mm, (unsigned long long)mf, (unsigned long long)(mm - mf)); }
        pthread_mutex_lock(&g_save_mu);
        int saved = save_now();
        pthread_mutex_unlock(&g_save_mu);
        if (held) hold_give_back();
        int complete = !atomic_load(&g_prep_low) && atomic_load(&g_pw_checked) == g_pw_target && !atomic_load(&g_pw_failed) && !atomic_load(&g_pw_left);
        int state = !complete ? -3 : saved ? 100 : -4;
        VLOGQ(pso, "background preparation: %u/%u recipes checked, %u driver failures, cache saved %d, status %d; %u left for the frame path (the driver's cache lacks them and a compile waits for the memory maps)",
             atomic_load(&g_pw_checked), g_pw_target, atomic_load(&g_pw_failed), saved, state, atomic_load(&g_pw_left));
        atomic_store(&g_prepare_state, state);
    }
    return NULL;
}
// DM_VK_PREWARM threads (default 4, at most 4; 2 before 2026-11-08). With the pipeline cache warm a key costs a few milliseconds (297 in 0.1 s on 2 threads); with it
// cold each is a compile of 60-100 ms, some vertex and mesh ones 2-9 s on Qualcomm's compiler, and Ocarina of Time's title scene alone needs about 130, so the list is
// done before the game's first 3D frame only on more threads. They run at nice 10, under the game's threads, during logos and menus that leave most cores idle.
// Default off on Qualcomm's driver before 512.800 (V.qcom_old): 512.676 appears to keep about 6 MB of memory outside the process per pipeline (MemAvailable against the pipeline count), and the list's ~650 pipelines
// took MemAvailable from 3.3 GB to 1.1-1.6 GB in Fire Emblem Fortune's Weave's opening (321 made without it); the low-memory killer then ended the game in the class showcase. DM_VK_PREWARM=<n> wins
// On a first run without recorded draws, warm only the objects actually described
// by the archive. These modules and descriptor layouts are reused in this process.
static _Atomic int g_source_progress = -2;
__attribute__((visibility("default"))) int nxhost_source_progress(void) {
    return atomic_load(&g_source_progress);
}
static void *pw_source_main(void *file) {
    FILE *f = file;
    pthread_setname_np(pthread_self(), "vk-programs");
    vka_fp_host("vk-programs");
    pc_open();
    setpriority(PRIO_PROCESS, 0, 10);
    unsigned max = (unsigned)VKA_ENV("DM_VK_PREWARM_MAX", 8192);
    uint64_t reserve = (uint32_t)VKA_ENV("DM_VK_PREWARM_MEM_MB", 2048);
    // Snapshot the bounded plan so the denominator is the work selected for this run.
    struct { uint64_t vertex, fragment; } pairs[128] = {0};
    unsigned total = 0, checked = 0, ready = 0;
    char line[96];
    while (total < 128 && total < max && fgets(line, sizeof line, f)) {
        unsigned long long vertex, fragment;
        unsigned files;
        char extra;
        if (sscanf(line, "%16llx %16llx %u %c", &vertex, &fragment, &files, &extra) == 3 && files) {
            pairs[total].vertex = vertex;
            pairs[total].fragment = fragment;
        }
        total++;   // malformed or unavailable pairs count as checked, never usable
    }
    int read_error = ferror(f), memory_cutoff = 0;
    fclose(f);
    if (total) atomic_store(&g_source_progress, 0);
    while (checked < total) {
        pause_point();
        if (reserve && mem_avail_mb() < reserve) { memory_cutoff = 1; break; }
        if (pairs[checked].vertex && pairs[checked].fragment)
            ready += vka_prepare_source_pair(pairs[checked].vertex, pairs[checked].fragment);
        checked++;
        if (checked < total) atomic_store(&g_source_progress, (int)(checked * 100 / total));
    }
    int state = read_error || memory_cutoff || ready != total ? -3 : !total ? -1 : 100;
    VLOGQ(pso, "source shader preparation: %u/%u archive stage pairs checked, %u usable with live modules and layouts, memory cutoff %d, read error %d, status %d",
         checked, total, ready, memory_cutoff, read_error, state);
    atomic_store(&g_source_progress, state);
    return NULL;
}
static void pw_source_start(void) {
    const char *lib = vka_shader_lib_path(), *slash = strrchr(lib, '/');
    char path[1100];
    if (!slash) { atomic_store(&g_source_progress, -1); return; }
    if (snprintf(path, sizeof path, "%.*s/source-programs.tsv", (int)(slash - lib), lib) >= (int)sizeof path) {
        atomic_store(&g_source_progress, -3); return;
    }
    FILE *f = fopen(path, "r");
    if (!f) { atomic_store(&g_source_progress, errno == ENOENT ? -1 : -3); return; }
    pthread_t thread;
    if (!pthread_create(&thread, NULL, pw_source_main, f)) pthread_detach(thread);
    else { fclose(f); atomic_store(&g_source_progress, -3); }
}
static int pw_running(void) { return g_pw_threads > 0 && atomic_load(&g_pw_done) < (uint32_t)g_pw_threads; }   // (after pc_open: the threads are counted; each adds to g_pw_done as it ends)
static void pw_start(void) {
    g_prep_floor = VKA_ENV("DM_VK_PSO_PREP_MIN_AVAIL_MB", 1024);
    g_prep_guard = VKA_ENV("DM_VK_PSO_PREP_GUARD", 1);
    int nt = VKA_ENV("DM_VK_PREWARM", V.qcom_old ? 0 : 4);
    uint32_t max = (uint32_t)VKA_ENV("DM_VK_PREWARM_MAX", 8192);
    g_pw_target = g_pw_load_n < max ? g_pw_load_n : max;
    if (nt > 0 && max && !g_pw_load_n) pw_source_start();
    else atomic_store(&g_source_progress, -1);
    int mesh_hold = g_pred_on && V.memu && max && VKA_ENV("DM_VK_PREPARE", 1);
    if (nt <= 0 || (!g_pw_target && !mesh_hold)) { atomic_store(&g_prepare_state, -1); if (g_pw_load_n) VLOGQ(pso, "prewarm: off (%s): %u keys not made ahead", getenv("DM_VK_PREWARM") ? "DM_VK_PREWARM=0" : "default on Qualcomm's driver before 512.800; DM_VK_PREWARM=4 on", g_pw_load_n); return; }
    int saver = pw_pick_on();   // (DM_VK_PREWARM_PICK, default the saver)
    if (saver) heavy_load();   // select with the shaders earlier runs found long on this driver
    if (g_pw_target && !pw_order(saver)) { atomic_store(&g_prepare_state, -3); return; }
    // With the boot hold, as many threads as its slots (DM_VK_PREPARE_SLOTS); once play starts, the gate's play cap applies. Without the hold, at most 4 threads.
    int hold = VKA_ENV("DM_VK_PREPARE", 1) ? VKA_ENV("DM_VK_PREPARE_SLOTS", VKPG_CAP_MAX) : 0;
    if (hold > nt) nt = hold;
    if (nt > (hold ? VKPG_CAP_MAX : 4)) nt = hold ? VKPG_CAP_MAX : 4;
    if (!saver) heavy_load();   // the shaders earlier runs found long on this driver (build_end)
    g_pw_t0 = now_ns(); g_pw_threads = 0;
    atomic_store(&g_prepare_state, 0);
    for (int i = 0; i < nt; i++) { pthread_t th; if (!vka_compiler_thread(&th, pw_main, NULL)) { pthread_detach(th); g_pw_threads++; } }
    if (!g_pw_threads) { free(g_pw_order); atomic_store(&g_prepare_state, -3); }
    VLOGQ(pso, "prewarm: %u pipeline keys of earlier runs made ahead on %d background threads (DM_VK_PREWARM=0 off)", saver ? g_pw_target : g_pw_load_n, g_pw_threads);
}

// ---------- Graphics pipelines: the lookup ----------
// The entry of a key, made by this thread when no one has it (made = 1). A key another thread is making (busy): the frame path waits for it (the time goes to the [longframe]
// line's prewarm wait), a prewarm thread goes on to its next key
// The frame path waits for another thread making the same key (caller holds g_mu). A prewarm thread runs at nice 10, under the game's threads, so the frame waited for a
// low-priority build (a priority inversion, worse than making it itself): that thread is raised to the waiter's priority for the rest of its build (pw_main puts itself back
// at nice 10 before its next key)
static void busy_wait(gval *g) {
    uint64_t t0 = now_ns();
    if (g->pw && g->tid > 0) { errno = 0; int me = getpriority(PRIO_PROCESS, 0); if (!(me == -1 && errno)) setpriority(PRIO_PROCESS, (id_t)g->tid, me); }
    while (g->busy) pthread_cond_wait(&g_busy_cv, &g_mu);
    atomic_fetch_add(&g_pw_wait_ns, now_ns() - t0);
}
// DM_VK_PSO_ASYNC=N (restart; default 0 = off; without it DM_VK_PSO_ASYNC_BLEND, below, still sends the draws that can come late here): a stopgap for frame-path pipelines on slow compilers (Turnip on the Adreno 740 made Donkey Kong Bananza's fragment shader
// libraries in 77-213 ms, 96 pipelines and 13.7 s of frame waits in 40 s of wall punching). The frame path still makes the cache-only try (a fraction of a millisecond when
// the pipeline cache has it); on a miss the entry is made on one of N background threads (at most 4) and its draws are skipped until it is there, as Eden's asynchronous
// shaders do. A skipped draw is missing from that frame only where the game draws its targets again every frame; a pass into a target the game drew in neither of the two
// frames before (one it draws once and keeps: Unreal Engine 5's colour grading volume, whose skipped draw left Orbitals' menus black) waits for its pipeline instead
// (vka_pso_redrawn, vka_draw.c pass_redrawn; counted as "waited"). Mesh pipelines are still made on the frame path; compute pipelines go through the same queue
// (DM_VK_CS_ASYNC, cs_obtain). Open: the cause, slow library compiles on Turnip, is not addressed. cs: a compute job (sh[5] its shader, g an entry of g_cs; len, k unused)
int vka_pso_redrawn = 1;
static _Atomic uint64_t g_as_kept;   // frame-path builds for passes whose targets are not drawn every frame
typedef struct as_job { struct as_job *next; gval *g; size_t len; vka_shader *sh[VKA_NSTAGE]; vka_layout lay; vka_gkey k; uint64_t t0, cost; int cs, load; uint64_t umask, smask; } as_job;   // umask, smask: a compute job's retyped images (cs_obtain); load: from the prediction store first (ps_obtain)
static as_job *g_as_head, **g_as_tail = &g_as_head; static pthread_mutex_t g_as_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_as_cv = PTHREAD_COND_INITIALIZER;
static _Atomic uint64_t g_as_queued, g_as_made, g_as_skips, g_as_ns, g_as_lat_max_ns; static _Atomic int g_as_depth, g_as_depth_max;
static _Atomic int g_csw_busy;   // a compute compile a dispatch waits for, running on its own thread (DM_VK_CS_WAIT_MS, csw_wait)
static _Atomic uint64_t g_csw_n, g_csw_late, g_csw_ns;   // dispatches that waited, those whose pipeline was not made in time, the frame's time waiting
// The queue's order (vka_psogate.h vkpg_take_oldest): the job of least predicted cost first, the oldest in its turn. DM_VK_PSO_ORDER=0 (restart): arrival order, as
// before 2026-11-11. DM_VK_PSO_FAIR_MS (restart, 2000; 0 never): how long the oldest job waits before it takes turns with the cheapest. Under g_as_mu: g_as_credit (ns)
static int g_as_order = -1; static uint64_t g_as_fair_ns; static int64_t g_as_credit; static uint64_t g_as_cheap_n, g_as_old_n, g_as_lat_cheap_ns, g_as_lat_old_ns;
// A job's predicted cost: the SPIR-V bytes of its stages (a library part's compile on Turnip grew with them: ~25-170 ms under 70 KB, 1.6-3.8 s for the market's
// shaders of 88-130 KB), a shader in the .heavy list (it took DM_VK_PREWARM_HEAVY_MS or more before) counted as 64 MiB more, so after every unknown one
static uint64_t as_cost(vka_shader *const sh[VKA_NSTAGE]) {
    uint64_t c = 0;
    for (int i = 0; i < VKA_NSTAGE; i++) {   // every stage: a mesh pipeline's task and mesh shaders (6, 7) too
        const vka_shader *s = sh[i]; if (!s) continue;
        const dmsh_vk_module *m = s->lib && s->e ? vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE) : NULL;
        c += m ? m->size : 65536;
        if (heavy_has(s->key)) c += 64ull << 20;
    }
    return c;
}
static void gfx_build(gval *g, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int prewarm, int async, uint64_t t_make);
static void cs_build(gval *g, vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask, int prewarm, int async);
// The prediction store (DM_VK_PREDICT, vka_prediction.inc): a miss whose exact recipe it holds is made from its blob, compiling nothing. 0: not there or not made (the caller's
// normal path then)
static int ps_has(vka_shader *const sh[VKA_NSTAGE], const vka_gkey *k, size_t len);
static int ps_obtain(gval *g, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, uint64_t t_make, int bg);
static void *as_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk-psoasync"); vka_fp_host("vk-psoasync");
    setpriority(PRIO_PROCESS, 0, 10);   // under the game's threads, as the prewarm threads: no frame waits for these builds (their draws are skipped instead)
    pso_pin_bg();
    for (;;) {
        pause_point();
        pthread_mutex_lock(&g_as_mu);
        while (!g_as_head) pthread_cond_wait(&g_as_cv, &g_as_mu);
        // The oldest (the head) in its turn, else the cheapest (the first of least cost: arrival order among equals)
        as_job **pp = &g_as_head; int oldest = 1;
        if (g_as_order && !vkpg_take_oldest(now_ns() - g_as_head->t0, g_as_fair_ns, g_as_credit)) {
            for (as_job **q = &g_as_head; *q; q = &(*q)->next) if ((*q)->cost < (*pp)->cost) pp = q;
            oldest = pp == &g_as_head;   // (the cheapest is the oldest: counted as an oldest pick)
        }
        as_job *j = *pp; *pp = j->next;
        if (g_as_tail == &j->next) g_as_tail = pp;
        pthread_mutex_unlock(&g_as_mu);
        if (j->load && ps_obtain(j->g, j->len, j->sh, &j->lay, &j->k, j->t0, 1)) { atomic_fetch_add(&g_as_made, 1); atomic_fetch_sub(&g_as_depth, 1); free(j); continue; }   // (before the gate: a store load compiles nothing; one that fails is compiled below)
        const vka_shader *pre = j->cs ? j->sh[5] : j->sh[7] ? j->sh[7] : j->sh[0];
        uint64_t key = pre ? pre->key : (j->sh[1] ? j->sh[1]->key : 0);
        int tok = gate_enter(1, gate_heavy(pre, j->cs ? NULL : j->sh[1]), NULL);   // the frame's: its draws (dispatches) are skipped until it is made, so it goes before the speculative ones
        gate_hold(tok, key);
        uint64_t t0 = now_ns();
        if (j->cs) cs_build(j->g, j->sh[5], &j->lay, j->umask, j->smask, 0, 1);
        else gfx_build(j->g, j->len, j->sh, &j->lay, &j->k, 0, 1, j->t0);
        gate_leave(tok);
        uint64_t t1 = now_ns(), lat = t1 - j->t0, cur = atomic_load(&g_as_lat_max_ns);
        while (lat > cur && !atomic_compare_exchange_weak(&g_as_lat_max_ns, &cur, lat)) {}
        pthread_mutex_lock(&g_as_mu);
        if (oldest) { g_as_credit -= (int64_t)(t1 - t0); g_as_old_n++; g_as_lat_old_ns += lat; } else { g_as_credit += (int64_t)(t1 - t0); g_as_cheap_n++; g_as_lat_cheap_ns += lat; }
        if (g_as_credit > (int64_t)g_as_fair_ns) g_as_credit = (int64_t)g_as_fair_ns;   // (cheap time saved up while nothing was old does not buy a run of oldest picks later)
        pthread_mutex_unlock(&g_as_mu);
        atomic_fetch_add(&g_as_ns, t1 - t0); atomic_fetch_add(&g_as_made, 1); atomic_fetch_sub(&g_as_depth, 1);
        free(j);
    }
    return NULL;
}
static int g_as_n;
static void as_start(void) {
    int v = VKA_ENV("DM_VK_PSO_ASYNC", 0); v = v < 0 ? 0 : v > 4 ? 4 : v;
    g_as_order = VKA_ENV("DM_VK_PSO_ORDER", 1) != 0; { int f = VKA_ENV("DM_VK_PSO_FAIR_MS", 2000); g_as_fair_ns = f > 0 ? (uint64_t)f * 1000000ull : (uint64_t)INT64_MAX; }   // (0: the oldest never takes a turn)
    for (int i = 0; i < v; i++) { pthread_t th; if (!vka_compiler_thread(&th, as_main, NULL)) { pthread_detach(th); g_as_n++; } }
    if (v) VLOGQ(pso, "asynchronous pipelines: %d of %d background threads (DM_VK_PSO_ASYNC): a pipeline the cache lacks is made off the frame path and its draws are skipped until then", g_as_n, v);
}
static int as_threads(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, as_start); return g_as_n; }
static void as_queue(gval *g, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, uint64_t t0, int load) {
    as_job *j = malloc(sizeof *j);
    if (!j) { gfx_build(g, len, sh, lay, k, 0, 0, t0); return; }
    j->next = NULL; j->g = g; j->len = len; memcpy(j->sh, sh, sizeof j->sh); j->lay = *lay; j->k = *k; j->t0 = t0; j->cost = load ? 0 : as_cost(sh); j->cs = 0; j->load = load;
    int d = atomic_fetch_add(&g_as_depth, 1) + 1, m = atomic_load(&g_as_depth_max);
    while (d > m && !atomic_compare_exchange_weak(&g_as_depth_max, &m, d)) {}
    atomic_fetch_add(&g_as_queued, 1);
    pthread_mutex_lock(&g_as_mu); *g_as_tail = j; g_as_tail = &j->next; pthread_cond_signal(&g_as_cv); pthread_mutex_unlock(&g_as_mu);
}
// DM_VK_PSO_ASYNC_BLEND (restart; default 1, 0 = off: every draw waits as with DM_VK_PSO_ASYNC=0): without DM_VK_PSO_ASYNC threads, the draws that can come late
// (vka_lateblend.h: blended into every target they write, no depth or stencil write, no memory write, no mesh pipeline) still go to the background when their pipeline
// is new: one thread (as_main: nice 10, the shared gate and its DM_VK_PSO_SLOTS), started at the first such miss, makes it and those draws are skipped until then; every
// other draw waits on the frame path as before, and a pass into a target the game keeps waits whatever its draws (vka_pso_redrawn). Killing a Peahat in Ocarina of Time
// the first time froze the game 4.6 s over four frames for 30 new pipelines, 29 of them its particle effect's (docs/reference/rendering.md "Blended effect draws
// waited on the frame path for their pipelines"). The effect then appears a few frames late the first time; an opaque first-sight pipeline still waits.
// With DM_VK_PSO_ASYNC on this mode does nothing (those threads take every draw already)
vklb_draw vka_pso_late = {.depth_write = 1};   // (until a draw fills it: not late)
static _Atomic int g_lb_n;   // the late-draw thread started (1) or not
static _Atomic uint64_t g_lb_linked;   // late draws linked on the frame path instead, their two shader libraries made already (DM_VK_PSO_LIBS_AHEAD, gfx_obtain)
static int g_lb_on, g_lb_layer;
// DM_VK_PSO_ASYNC_LAYER (restart; default 1, 0 = off: only the blend rule): with the mode on, a draw whose program has a shader of the run-time layer may come late too, whatever
// its blend. Its draws were skipped for seconds until the layer had the shader, and when a layer arrived the programs it completed all made their pipelines on the frame path in
// the same frames, the game standing still for each new one (Turnip: 0.1-0.3 s each on the Thor, as the Peahat's 30 above). Now the scene fills in over the next frames instead;
// a pass into a target the game keeps still waits (vka_pso_redrawn), and a pipeline the cache has is made at once on the frame path as for any late draw
static void lb_conf(void) { g_lb_on = VKA_ENV("DM_VK_PSO_ASYNC_BLEND", 1) != 0 && as_threads() == 0; g_lb_layer = VKA_ENV("DM_VK_PSO_ASYNC_LAYER", 1) != 0; }
int vka_pso_late_on(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, lb_conf); return g_lb_on; }
static void lb_start(void) {
    pthread_t th;
    if (!vka_compiler_thread(&th, as_main, NULL)) { pthread_detach(th); atomic_store(&g_lb_n, 1); }
    VLOGQ(pso, "late blended draws: %s (DM_VK_PSO_ASYNC_BLEND): a draw that blends into its targets and writes no depth or stencil is skipped while its new pipeline is made in the background; "
         "every other draw waits for its pipeline", atomic_load(&g_lb_n) ? "one background thread" : "no thread could be started, every draw waits");
}
static int lb_threads(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, lb_start); return atomic_load(&g_lb_n); }
static int layer_prog(vka_shader *const sh[VKA_NSTAGE]) {
    if (!g_lb_layer) return 0;
    for (int i = 0; i < VKA_NSTAGE; i++) if (vka_shader_from_layer(sh[i])) return 1;
    return 0;
}
// This draw may come late (the pass's rule, vka_pso_redrawn, is the caller's): the mode in effect, not a mesh pipeline, and the rule on the key's blend and the draw's state,
// or a program with a shader of the run-time layer (DM_VK_PSO_ASYNC_LAYER)
static inline int late_draw(vka_shader *const sh[VKA_NSTAGE], const vka_gkey *k) { return !sh[7] && vka_pso_late_on() && (vklb_late_ok(k, &vka_pso_late) || layer_prog(sh)); }
void vka_pso_async_line(char *out, size_t n) {
    if (!n) return;
    out[0] = 0;
    if (as_threads() <= 0) {
        if (atomic_load(&g_lb_n) <= 0) return;
        snprintf(out, n, "late blended draws (DM_VK_PSO_ASYNC_BLEND): %llu skipped while their pipeline was made in the background (%llu pipelines queued, %llu made, %.0f ms in all, "
                 "longest wait from the miss %.0f ms), %llu made on the frame path for targets not drawn every frame, %llu linked on the frame path with both shader libraries ready",
                 (unsigned long long)atomic_load(&g_as_skips), (unsigned long long)atomic_load(&g_as_queued), (unsigned long long)atomic_load(&g_as_made), atomic_load(&g_as_ns) / 1e6,
                 atomic_load(&g_as_lat_max_ns) / 1e6, (unsigned long long)atomic_load(&g_as_kept), (unsigned long long)atomic_load(&g_lb_linked));
        return;
    }
    pthread_mutex_lock(&g_as_mu);
    uint64_t cn = g_as_cheap_n, on = g_as_old_n; double cl = cn ? g_as_lat_cheap_ns / 1e6 / cn : 0.0, ol = on ? g_as_lat_old_ns / 1e6 / on : 0.0;
    pthread_mutex_unlock(&g_as_mu);
    snprintf(out, n, "asynchronous: %llu queued, %llu made (%.0f ms in all, longest wait from the miss %.0f ms), deepest queue %d, draws skipped waiting %llu, "
             "%llu made on the frame path for targets not drawn every frame; "
             "background compiles %d at once (%s), their gate held the frame's %.0f ms and the speculative ones %.0f ms; "
             "taken %s: %llu cheapest (mean wait %.0f ms), %llu oldest (mean wait %.0f ms); "
             "compute dispatches that waited for their pipeline %llu, %llu of them not made in time, %.0f ms in all (DM_VK_CS_WAIT_MS)",
             (unsigned long long)atomic_load(&g_as_queued), (unsigned long long)atomic_load(&g_as_made), atomic_load(&g_as_ns) / 1e6, atomic_load(&g_as_lat_max_ns) / 1e6,
             atomic_load(&g_as_depth_max), (unsigned long long)atomic_load(&g_as_skips), (unsigned long long)atomic_load(&g_as_kept), atomic_load(&g_gate_slots), pso_overlap() ? "ungated: DM_VK_PREWARM_OVERLAP=1" : "by memory, DM_VK_PSO_SLOTS",
             atomic_load(&g_gate_frame_wait_ns) / 1e6, atomic_load(&g_gate_spec_wait_ns) / 1e6,
             g_as_order ? "least cost first, the oldest in turn (DM_VK_PSO_ORDER)" : "in arrival order (DM_VK_PSO_ORDER=0)",
             (unsigned long long)cn, cl, (unsigned long long)on, ol,
             (unsigned long long)atomic_load(&g_csw_n), (unsigned long long)atomic_load(&g_csw_late), atomic_load(&g_csw_ns) / 1e6);
}
static gval *gfx_obtain(const gkey_full *fk, uint64_t h, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int prewarm, int *made) {
    *made = 0;
    int async = !prewarm && !sh[7] && as_threads() > 0, kept = (async && !vka_pso_redrawn) || vka_tf_shader(sh[0]);
    if (kept) async = 0;   // a pass into a target the game keeps: its draws must not be skipped (vka_draw.c pass_redrawn)
    if (!async && !kept && !prewarm && late_draw(sh, k)) {   // DM_VK_PSO_ASYNC_BLEND: a draw that can come late, in a pass the game draws again (else it waits, counted as kept)
        if (!vka_pso_redrawn) kept = 1; else async = lb_threads() > 0;
    }
    pthread_mutex_lock(&g_mu);
    gval *g = km_get(&g_gfx, fk, h);
    if (g) {
        if (!prewarm) pw_used(g);
        if (g->busy && (prewarm || async)) { pthread_mutex_unlock(&g_mu); return prewarm ? NULL : g; }
        if (g->busy && kept) atomic_fetch_add(&g_as_kept, 1);
        if (g->busy) busy_wait(g);
        pthread_mutex_unlock(&g_mu);
        return g;
    }
    g = calloc(1, sizeof *g); g->busy = 1; g->pw = (uint8_t)(prewarm != 0); g->tid = prewarm ? gettid() : 0; g->pw_hash = prewarm ? g_pw_build_hash : 0; km_put(&g_gfx, fk, h, g);
    pthread_mutex_unlock(&g_mu);
    uint64_t t_make = now_ns();
    if (async) {
        pc_open();
        VkPipeline p = VK_NULL_HANDLE; int ready = 0;
        pstate *P = calloc(1, sizeof *P);
        if (P && gpl_on() && pstate_fill(P, sh, lay, k)) {   // (the cache-only try needs pipelineCreationCacheControl, which GPL is on with)
            P->ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            uint64_t t0 = now_ns();
            VkResult r = vk.vkCreateGraphicsPipelines(V.dev, g_pc, 1, &P->ci, NULL, &p);
            uint64_t dns = now_ns() - t0;
            if (r != VK_SUCCESS) p = VK_NULL_HANDLE;
            if (r < 0) vka_rp_refused(P->ci.renderPass, r);   // (a refusal, not VK_PIPELINE_COMPILE_REQUIRED)
            pthread_mutex_lock(&g_mu);
            if (p) { g_ngfx++; g_made++; g_frame_made++; g_probe_hit++; g_create_ms += dns / 1e6; } else { g_probe_miss++; g_probe_miss_ns += dns; }
            g_create_ns += dns;
            pthread_mutex_unlock(&g_mu);
            // DM_VK_PSO_ASYNC_BLEND (no DM_VK_PSO_ASYNC threads) with the libraries made ahead: when both shader parts are made already, the link costs milliseconds and
            // compiles no shader, so the draw is linked here instead of skipped (the effect is not late). DM_VK_PSO_ASYNC's own threads keep their behaviour
            if (!p && as_threads() == 0 && la_on()) { gpl_parts G; gpl_keys(P, k, &G); ready = gpl_ready(&G); }
        }
        pstate_free(P);
        if (p) {
            pw_note(VKA_PW_GFX, sh, k, (uint32_t)(len - offsetof(gkey_full, k)), now_ns() - t_make); pw_explain(VKA_PW_GFX, sh, k, (uint32_t)(len - offsetof(gkey_full, k)), (now_ns() - t_make) / 1e6, 0, " on the frame path", "");
            pthread_mutex_lock(&g_mu); __atomic_store_n(&g->p, p, __ATOMIC_RELEASE); __atomic_store_n(&g->busy, 0, __ATOMIC_RELEASE); pthread_cond_broadcast(&g_busy_cv); pthread_mutex_unlock(&g_mu);
            *made = 1;
            return g;
        }
        if (ready) { atomic_fetch_add(&g_lb_linked, 1); gfx_build(g, len, sh, lay, k, 0, 2, t_make); *made = 1; return g; }   // (published before it returns: never skipped)
        // A prediction in the store (DM_VK_PREDICT): loaded on the background thread ahead of any compile when it has nothing queued or running, else here: either way
        // in milliseconds, compiling nothing, never behind a compile's gate slot; a load that fails is compiled as any miss
        int load = ps_has(sh, k, len);
        if (load && atomic_load(&g_as_depth) > 0) { if (ps_obtain(g, len, sh, lay, k, t_make, 0)) { *made = 1; return g; } load = 0; }
        as_queue(g, len, sh, lay, k, t_make, load);
        *made = 1;
        return g;
    }
    if (kept) atomic_fetch_add(&g_as_kept, 1);
    if (!prewarm && ps_obtain(g, len, sh, lay, k, t_make, 0)) { *made = 1; return g; }   // (a prediction in the store: made from its blob here, compiling nothing)
    gfx_build(g, len, sh, lay, k, prewarm, 0, t_make);
    *made = 1;
    return g;
}
// A new entry g (busy) made and published. async: 1 a frame-path miss made on a background thread (as_main): linked from parts like the frame path, its time not the
// frame's; 2 on the frame path, gfx_obtain's cache-only try having just missed (a late draw whose shader libraries are made already): not tried again
static void gfx_build(gval *g, size_t len, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int prewarm, int async, uint64_t t_make) {
    pc_open();
    uint64_t compile_start = now_ns();
    VkPipeline p = VK_NULL_HANDLE; int linked = 0, bg = async == 1, ready = -1;   // ready: a frame-path link's shader libraries were made already (-1: no such link)
    pstate *P = calloc(1, sizeof *P);
    if (P && pstate_fill(P, sh, lay, k)) {   // (else logged by vka_shader_module)
        if (bg && gpl_on() && !P->mesh) {
            uint64_t t1 = now_ns();
            p = gpl_link(P, k, NULL);
            if (p) { linked = 1; pthread_mutex_lock(&g_mu); g_ngfx++; g_create_ms += (now_ns() - t1) / 1e6; pthread_mutex_unlock(&g_mu); }
        }
        else if (!prewarm && !bg && gpl_on() && !P->mesh) {   // (a mesh pipeline is made whole: the libraries here are cut for vertex input pipelines)
            // The pipeline cache may already hold the optimized one (made in an earlier run): then it is made at once (a fraction of a millisecond), else linked from parts
            VkResult r = VK_PIPELINE_COMPILE_REQUIRED; uint64_t dns = 0;
            if (async != 2) {
                P->ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                uint64_t t0 = now_ns();
                int bs = build_begin("graphics pipeline (cache probe)", 0, 0);
                r = vk.vkCreateGraphicsPipelines(V.dev, g_pc, 1, &P->ci, NULL, &p);
                build_end(bs);
                P->ci.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                if (r < 0) vka_rp_refused(P->ci.renderPass, r);   // (a refusal, not VK_PIPELINE_COMPILE_REQUIRED)
                dns = now_ns() - t0;
            }
            if (r == VK_SUCCESS && p) { pthread_mutex_lock(&g_mu); g_ngfx++; g_made++; g_frame_made++; g_probe_hit++; g_create_ms += dns / 1e6; g_create_ns += dns; pthread_mutex_unlock(&g_mu); }
            else {
                // A miss that took long: the driver compiled before answering COMPILE_REQUIRED (the try then costs a compile and saves nothing)
                if (async != 2) { pthread_mutex_lock(&g_mu); g_probe_miss++; g_probe_miss_ns += dns; g_create_ns += dns; pthread_mutex_unlock(&g_mu); }
                p = VK_NULL_HANDLE;
                uint64_t t1 = now_ns();
                p = gpl_link(P, k, la_on() ? &ready : NULL);
                if (ready >= 0) { atomic_fetch_add(&g_la_flinks, 1); if (ready) atomic_fetch_add(&g_la_fready, 1); }
                if (p) { uint64_t d2 = now_ns() - t1; linked = 1; pthread_mutex_lock(&g_mu); g_ngfx++; g_frame_made++; g_create_ms += d2 / 1e6; g_create_ns += d2; pthread_mutex_unlock(&g_mu); }
                else { uint64_t d2 = now_ns() - t1; pthread_mutex_lock(&g_mu); g_create_ns += d2; pthread_mutex_unlock(&g_mu); }   // the refused parts' time is the frame's too
            }
        }
        if (!p && !linked) p = full_pipeline(P, sh, prewarm ? " (prewarm)" : bg ? " in the background (asynchronous)" : NULL);
    }
    pstate_free(P);
    if (!prewarm) { int kind; vka_shader *s5[5]; pw_slots(sh, s5, &kind);
                    // With the libraries made ahead, the frame path's line says whether its program was known before this pipeline (pw_note adds it) and whether the link
                    // found its shader libraries made
                    char extra[96] = "";
                    if (!bg && kind == VKA_PW_GFX && la_on()) {
                        uint64_t k5[5]; for (int i = 0; i < 5; i++) k5[i] = !s5[i] ? 0 : vka_shader_is_variant(s5[i]) ? s5[i]->e->key : s5[i]->key;
                        snprintf(extra, sizeof extra, "; program %s%s", la_known(k5) ? "known before" : "new", ready < 0 ? "" : ready ? ", shader libraries ready" : ", shader libraries compiled");
                    }
                    if (p) pw_note(kind, s5, k, (uint32_t)(len - offsetof(gkey_full, k)), now_ns() - compile_start);
                    pw_explain(kind, s5, k, (uint32_t)(len - offsetof(gkey_full, k)), (now_ns() - t_make) / 1e6, linked, bg ? " in the background" : " on the frame path", extra); }
    pthread_mutex_lock(&g_mu);
    __atomic_store_n(&g->linked, (uint8_t)linked, __ATOMIC_RELEASE); __atomic_store_n(&g->p, p, __ATOMIC_RELEASE); __atomic_store_n(&g->busy, 0, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&g_busy_cv);
    pthread_mutex_unlock(&g_mu);
    if (linked) opt_queue(g, sh, lay, k);
}
static VkPipeline graphics_from_cache(VkPipelineCache cache, VkPipelineCreateFlags flags, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k) {
    VkPipeline p = VK_NULL_HANDLE;
    pstate *P = calloc(1, sizeof *P);
    if (P && pstate_fill(P, sh, lay, k)) {
        P->ci.flags |= flags;
        if (vk.vkCreateGraphicsPipelines(V.dev, cache, 1, &P->ci, NULL, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    }
    pstate_free(P);
    return p;
}
// A speculative build over the maps' share (gate_enter's cached): the whole pipeline, made only if the driver's pipeline cache holds it
// (FAIL_ON_PIPELINE_COMPILE_REQUIRED: nothing is compiled), and entered in the map already made, so that no draw waits for it or meets it unmade.
// 1: the key has its entry (*made: this call made it); 0: the cache lacks it or it cannot be made this way: the caller's to compile or to leave
static int gfx_cached(const gkey_full *fk, uint64_t h, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int *made) {
    *made = 0;
    pthread_mutex_lock(&g_mu); int have = km_get(&g_gfx, fk, h) != NULL; pthread_mutex_unlock(&g_mu);
    if (have) return 1;
    pc_open();
    uint64_t t0 = now_ns();
    VkPipeline p = graphics_from_cache(g_pc, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, sh, lay, k);
    if (!p) return 0;
    gval *g = calloc(1, sizeof *g);
    pthread_mutex_lock(&g_mu);
    int mine = g && !km_get(&g_gfx, fk, h);   // (else a draw made it meanwhile: that one stays)
    if (mine) { g->p = p; g->pw = 1; g->pw_hash = g_pw_build_hash; km_put(&g_gfx, fk, h, g); g_ngfx++; g_made++; g_create_ms += (now_ns() - t0) / 1e6; }
    pthread_mutex_unlock(&g_mu);
    if (!mine) { int there = g != NULL; free(g); vk.vkDestroyPipeline(V.dev, p, NULL); return there; }
    *made = 1; return 1;
}
_Thread_local int vka_pso_wait;   // set by the pipeline calls of a draw or dispatch: the NULL they return is a pipeline still being made on the asynchronous threads (not a refusal), vka.h
static inline VkPipeline gval_use(gval *g) {
    vka_pso_wait = 0;
    if (!g) return VK_NULL_HANDLE;
    if (__atomic_load_n(&g->linked, __ATOMIC_ACQUIRE)) atomic_fetch_add_explicit(&g_hy_draws, 1, memory_order_relaxed);
    VkPipeline p = __atomic_load_n(&g->p, __ATOMIC_ACQUIRE);
    if (!p && __atomic_load_n(&g->busy, __ATOMIC_ACQUIRE)) { atomic_fetch_add_explicit(&g_as_skips, 1, memory_order_relaxed); vka_pso_wait = 1; }
    return p;
}
VkPipeline vka_gfx_pipeline(vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k) {
    static gkey_full fk, last; static gval *last_g;
    // With vertex input dynamic state the key's static vertex input (va, vb: two thirds of it) stays zero: only what comes before it is hashed and compared with the
    // previous draw's key (draws in a row often share their pipeline). The entry's pipeline is read at each draw: the optimized one replaces a linked one in place
    size_t len = k->vin_static ? sizeof fk : offsetof(gkey_full, k.va);
    memset(&fk, 0, len);   // (the rest stays zero: vin_static is the device's, the same for every key)
    memcpy(fk.sh, sh, sizeof fk.sh); fk.layout = lay->layout; memcpy(&fk.k, k, len - offsetof(gkey_full, k));
    // (DM_VK_PSO_ASYNC_BLEND: the previous draw's entry still made in the background is skipped only by a draw that may come late; any other draw with the same key asks
    // gfx_obtain, which waits for it. Without that thread no entry is left busy here, and DM_VK_PSO_ASYNC's own threads keep their behaviour. A late draw linked on the
    // frame path because its shader libraries were made ahead returns its entry made, as any frame-path one)
    if (last_g && !memcmp(&fk, &last, len)
        && !(atomic_load_explicit(&g_lb_n, memory_order_relaxed) && __atomic_load_n(&last_g->busy, __ATOMIC_ACQUIRE) && !(vka_pso_redrawn && late_draw(sh, k)))) return gval_use(last_g);
    int made;
    gval *g = gfx_obtain(&fk, fnv(&fk, len, 1469598103934665603ull), len, sh, lay, k, 0, &made);
    memcpy(&last, &fk, len); last_g = g;
    return gval_use(g);
}

// Successful calls to the Vulkan driver, grouped by the thread that needed the pipeline.
enum { CS_FRAME, CS_ASYNC, CS_PREP, CS_PATHS };
typedef struct { uint64_t hit, miss, unknown, typed, create_ns, failed; } cs_feedback;
static cs_feedback g_cs_feedback[CS_PATHS];
static pthread_mutex_t g_cs_feedback_mu = PTHREAD_MUTEX_INITIALIZER;

static const char *cs_cache_status(VkPipelineCreationFeedback fb) {
    if (!(fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)) return "unknown";
    return (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? "hit" : "miss";
}

static void cs_measure(unsigned path, VkPipelineCreationFeedback fb, VkResult result, uint64_t ns, int typed) {
    pthread_mutex_lock(&g_cs_feedback_mu);
    cs_feedback *s = &g_cs_feedback[path];
    if (result == VK_SUCCESS) {
        if (!(fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)) s->unknown++;
        else if (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) s->hit++;
        else s->miss++;
        s->typed += typed;
        s->create_ns += ns;
    } else {
        s->failed++;
    }
    pthread_mutex_unlock(&g_cs_feedback_mu);
}

__attribute__((visibility("default"))) void nxhost_compute_feedback(uint64_t values[6]) {
    pthread_mutex_lock(&g_cs_feedback_mu);
    cs_feedback s = g_cs_feedback[CS_FRAME];
    pthread_mutex_unlock(&g_cs_feedback_mu);
    values[0] = s.hit; values[1] = s.miss; values[2] = s.unknown;
    values[3] = s.typed; values[4] = s.create_ns; values[5] = s.failed;
}

void vka_compute_report_log(void) {
    cs_feedback snap[CS_PATHS];
    pthread_mutex_lock(&g_cs_feedback_mu);
    memcpy(snap, g_cs_feedback, sizeof snap);
    pthread_mutex_unlock(&g_cs_feedback_mu);
    const char *paths[] = {"frame", "async", "preparation"};
    for (unsigned i = 0; i < CS_PATHS; i++) {
        cs_feedback s = snap[i];
        if ((s.hit || s.miss || s.unknown || s.failed) && (LOG_ON(pso) || vka_hung()))
            VLOG("compute cache report: %s hit=%llu miss=%llu unknown=%llu typed=%llu create_ms=%.1f failed=%llu",
                 paths[i], (unsigned long long)s.hit, (unsigned long long)s.miss, (unsigned long long)s.unknown,
                 (unsigned long long)s.typed, s.create_ns / 1e6, (unsigned long long)s.failed);
    }
}

// ---------- Compute pipelines ----------
typedef struct { vka_shader *cs; VkPipelineLayout layout; uint64_t umask, smask; } ckey;   // masks: storage images retyped for integer textures (vka_shader_img_module)
static kmap g_cs = {.klen = sizeof(ckey)};
// DM_VK_CS_ASYNC (live; default 1, effective only with DM_VK_PSO_ASYNC threads; 0 = the frame waits): a compute pipeline a dispatch needs and the map lacks is made on the
// asynchronous threads (as_main, the graphics misses' queue and its order: least predicted cost first, a .heavy shader last, DM_VK_PSO_ORDER), its dispatches skipped until
// it is there, as the graphics misses' draws are (unless it is made within DM_VK_CS_WAIT_MS, csw_wait below). With pipelineCreationCacheControl the frame path first asks the pipeline cache alone (FAIL_ON_PIPELINE_COMPILE_REQUIRED):
// a pipeline an earlier run made costs no skip. Until 2026-11-15 compute pipelines were always made on the frame path: Ocarina of Time's effect shaders (3,587 compute
// programs in cs_effect.bin, too many to prewarm them all) took 3.5-4.4 s each on Qualcomm's driver the first time an effect appeared (9e52219432f52a98, the Deku Seed
// shot: a 3.7 s frame mid-play). A skipped dispatch leaves its outputs as they were: a particle effect is missing or frozen for those frames; work the game keeps (a
// buffer written once, indirect arguments) stays stale until dispatched again. Pipelines with retyped images (umask / smask, vka_draw.c cs_pipe) go the same way: their
// dispatches are skipped until they are made, never run with the base pipeline (which would read the integer texels as floats). Until 2026-11-18 they were made on the
// frame path, and the base pipeline that prewarm or this queue had made was never dispatched: Pokémon Pokopia's particle and light compute shaders (6bef3d23a8ddeafd,
// af8f64d9f5542ef2 and others, 1-2.5 s each on Turnip) froze the game for about 5 s twice in its first minutes, every run (their records now carry the masks: pw_note_cs)
static int cs_async_on(void) { return VKA_ENV("DM_VK_CS_ASYNC", 1) && as_threads() > 0; }
static void cs_queue(gval *g, vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask) {
    as_job *j = calloc(1, sizeof *j);
    if (!j) { cs_build(g, cs, lay, umask, smask, 0, 0); return; }
    j->g = g; j->sh[5] = cs; j->lay = *lay; j->t0 = now_ns(); j->cost = as_cost(j->sh); j->cs = 1; j->umask = umask; j->smask = smask;
    int d = atomic_fetch_add(&g_as_depth, 1) + 1, m = atomic_load(&g_as_depth_max);
    while (d > m && !atomic_compare_exchange_weak(&g_as_depth_max, &m, d)) {}
    atomic_fetch_add(&g_as_queued, 1);
    pthread_mutex_lock(&g_as_mu); *g_as_tail = j; g_as_tail = &j->next; pthread_cond_signal(&g_as_cv); pthread_mutex_unlock(&g_as_mu);
}
// DM_VK_CS_WAIT_MS (live; default 150; 0 = no wait: the dispatch is skipped at once, as before 2026-11-19): with DM_VK_CS_ASYNC, a dispatch whose compute
// pipeline neither the map nor the pipeline cache has waits up to this long for it before it is skipped. A skipped dispatch is lost for good when the game keeps what it
// wrote: Fire Emblem Fortune's Weave does compute work once as a scene loads, and on a cold start (no pipeline cache) the first dialogue scene's sky stayed black, with the
// far hills and trees, until a restart with the cache warm (Thor, Turnip, 2026-11-18; DM_VK_CS_ASYNC=0 drew it right in the same cold start). The compiles there took
// 50-70 ms, while the slow ones the queue is for take seconds (Ocarina of Time's effects 3.5-4.4 s on Qualcomm's driver, Pokopia's 1-2.5 s on Turnip): those still cost
// the frame no more than the wait, then their dispatches are skipped until made, as before. The compile starts at once on a thread of its own, outside the queue and the gate
// (a queued job could wait behind a graphics compile of seconds on Turnip's one slot): the same one-beside-the-background compiles that compute misses on the frame path
// were before 2026-11-15. One at a time: while one runs past its wait, a further miss goes to the queue and its dispatches are skipped
// late: set under g_mu by a waiter that gave up while g was still busy (the thread then frees the slot); refs: the waiter's and the thread's
typedef struct { gval *g; vka_shader *cs; vka_layout lay; uint64_t umask, smask; int late; _Atomic int refs; } csw_job;   // (no module: here cs_build makes and holds it, vka_modhold.h)
static void csw_put(csw_job *j) { if (atomic_fetch_sub(&j->refs, 1) == 1) free(j); }
static void *csw_main(void *a) {
    csw_job *j = a;
    pthread_setname_np(pthread_self(), "vk-cswait"); vka_fp_host("vk-cswait");
    cs_build(j->g, j->cs, &j->lay, j->umask, j->smask, 0, 1);   // (async: its time is not the frame's; the wait counts it, csw_wait)
    // The slot is freed by whoever learns last that the compile is over: a waiter that saw g made frees it at once, so its next miss can start a compile (until
    // 2026-11-19's phone run this thread freed it after publishing g, and a miss right after an in-time compile found the slot taken and was skipped); a waiter that gave
    // up (late, set under g_mu before this publish could take it) leaves it to this thread
    pthread_mutex_lock(&g_mu); int late = j->late; pthread_mutex_unlock(&g_mu);
    if (late) atomic_store(&g_csw_busy, 0);
    csw_put(j);
    return NULL;
}
// The compile of g (busy, just put in the map) on its own thread, and the wait of up to ms for it: 1 made (or refused) in time, 0 still being made (the dispatch is
// skipped), -1 not started (another waited compile still runs, or no thread): the caller queues it
static int csw_wait(gval *g, vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask, int ms) {
    int z = 0;
    if (!atomic_compare_exchange_strong(&g_csw_busy, &z, 1)) return -1;
    csw_job *j = malloc(sizeof *j);
    if (!j) { atomic_store(&g_csw_busy, 0); return -1; }
    *j = (csw_job){g, cs, *lay, umask, smask, 0, 2};
    uint64_t t0 = now_ns();
    pthread_t th;
    if (vka_compiler_thread(&th, csw_main, j)) { free(j); atomic_store(&g_csw_busy, 0); return -1; }
    pthread_detach(th);
    struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl);
    uint64_t ns = (uint64_t)dl.tv_nsec + (uint64_t)ms * 1000000ull;
    dl.tv_sec += (time_t)(ns / 1000000000ull); dl.tv_nsec = (long)(ns % 1000000000ull);
    pthread_mutex_lock(&g_mu);
    while (__atomic_load_n(&g->busy, __ATOMIC_ACQUIRE)) if (pthread_cond_timedwait(&g_busy_cv, &g_mu, &dl)) break;
    int done = !__atomic_load_n(&g->busy, __ATOMIC_ACQUIRE);
    if (!done) j->late = 1;   // (under g_mu: the thread reads it after it publishes g)
    uint64_t dt = now_ns() - t0;
    g_create_ns += dt;   // (the frame's time: the [longframe] line's pipelines)
    pthread_mutex_unlock(&g_mu);
    if (done) atomic_store(&g_csw_busy, 0);
    csw_put(j);
    atomic_fetch_add(&g_csw_n, 1); atomic_fetch_add(&g_csw_ns, dt);
    if (done) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VLOGQ(pso, "compute pipeline %016llx made in %.0f ms while its dispatch waited (DM_VK_CS_WAIT_MS)", (unsigned long long)cs->key, dt / 1e6); }
    else {
        atomic_fetch_add(&g_csw_late, 1);
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VLOGQ(pso, "compute pipeline %016llx not made in %d ms (DM_VK_CS_WAIT_MS): its dispatches are skipped until it is", (unsigned long long)cs->key, ms);
    }
    return done;
}
// All compute builds and cache-only probes use the same module, layout, subgroup size and dispatch flags.
typedef struct {
    VkPipeline p;
    VkPipelineCreationFeedback fb;
    VkResult result;
    uint32_t subgroup;
    uint64_t driver_ns;
} cs_result;
static cs_result cs_create(VkPipelineCache cache, VkPipelineCreateFlags flags, vka_shader *cs, const vka_layout *lay,
                           uint64_t umask, uint64_t smask, int track) {
    cs_result out = {.result = VK_ERROR_INITIALIZATION_FAILED};
    vka_shader *one[] = {cs}; vka_shader_pin(one, 1);
    VkShaderModule mod = umask | smask ? vka_shader_img_module(cs, umask, smask) : vka_shader_cs_module(cs);
    if (mod) {
        out.subgroup = (cs->e->flags & DMSH_VK_F_SUBGROUP) ? vka_shader_sg_pin(DMSH_VK_STAGE_CS) : 0;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = out.subgroup};
        for (unsigned i = 0; i < cs->e->bind_count; i++)
            if (cs->b[i].kind == DMSH_VK_KIND_SHARED_SPILL) flags |= VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        VkPipelineCreationFeedbackCreateInfo feedback = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO, .pPipelineCreationFeedback = &out.fb};
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = &feedback, .flags = flags, .layout = lay->layout,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = out.subgroup ? &rsg : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}};
        int bs = track ? build_begin("compute pipeline", cs->key, 0) : -1;
        uint64_t start = now_ns();
        out.result = vk.vkCreateComputePipelines(V.dev, cache, 1, &ci, NULL, &out.p);
        out.driver_ns = now_ns() - start;
        if (track) build_end(bs);
    }
    vka_shader_unpin(one, 1);
    if (out.result != VK_SUCCESS) out.p = VK_NULL_HANDLE;
    return out;
}
static int ps_load_cs(vka_shader *cs, const vka_layout *lay, int prewarm, cs_result *out);
static int cs_shared_over(const vka_shader *cs) {
    uint32_t max = V.props.limits.maxComputeSharedMemorySize;
    return max && cs->e->shared > max && !VKA_ENV("DM_VK_CS_SHARED_OVER", 0);
}
static VkPipeline cs_obtain(vka_shader *cs, const vka_layout *lay, int prewarm, int *made, uint64_t umask, uint64_t smask, int frame) {
    *made = 0; vka_pso_wait = 0;
    if (VKA_ENV("DM_VK_SKIP_NDVE", 1) && vka_is_ndve_key(cs->key)) return VK_NULL_HANDLE;
    if ((umask | smask) && !vka_shader_img_ok(cs, umask, smask)) return VK_NULL_HANDLE;   // (a retyped module that cannot be made: the caller takes the base pipeline)
    ckey k; memset(&k, 0, sizeof k); k.cs = cs; k.layout = lay->layout; k.umask = umask; k.smask = smask;
    uint64_t h = fnv(&k, sizeof k, 1469598103934665603ull);
    int async = frame && !prewarm && cs_async_on();
    pthread_mutex_lock(&g_mu);
    gval *g = km_get(&g_cs, &k, h);
    if (g) {
        if (!prewarm) pw_used(g);
        if (g->busy && (prewarm || async)) {   // (a frame dispatch: skipped while another thread makes it)
            pthread_mutex_unlock(&g_mu);
            if (async) { atomic_fetch_add_explicit(&g_as_skips, 1, memory_order_relaxed); vka_pso_wait = 1; }
            return VK_NULL_HANDLE;
        }
        if (g->busy) busy_wait(g);
        VkPipeline p = g->p; pthread_mutex_unlock(&g_mu); return p;
    }
    g = calloc(1, sizeof *g); g->busy = 1; g->pw = (uint8_t)(prewarm != 0); g->tid = prewarm ? gettid() : 0; g->pw_hash = prewarm ? g_pw_build_hash : 0; km_put(&g_cs, &k, h, g);
    pthread_mutex_unlock(&g_mu);
    *made = 1;
    if (async) {
        pc_open();
        uint32_t smax = V.props.limits.maxComputeSharedMemorySize;
        if (V.cache_ctl && !(smax && cs->e->shared > smax)) {   // the cache-only try (one over the shared memory limit: cs_build says why it is not made)
            uint64_t t0 = now_ns();
            cs_result probe = cs_create(g_pc, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, cs, lay, umask, smask, 0);
            VkPipeline p = probe.p; uint64_t dns = now_ns() - t0;
            pthread_mutex_lock(&g_mu);
            g_create_ns += dns;
            if (p) { g_ncs++; g_made++; g_frame_made++; g_probe_hit++; g_create_ms += dns / 1e6; g->p = p; g->busy = 0; pthread_cond_broadcast(&g_busy_cv); }
            else { g_probe_miss++; g_probe_miss_ns += dns; }
            pthread_mutex_unlock(&g_mu);
            if (p) cs_measure(CS_FRAME, probe.fb, probe.result, dns, (umask | smask) != 0);
            if (p) { pw_note_cs(cs, umask, smask, dns); return p; }
        }
        int wms = VKA_ENV("DM_VK_CS_WAIT_MS", 150);
        int w = wms > 0 ? csw_wait(g, cs, lay, umask, smask, wms) : -1;
        if (w > 0) return __atomic_load_n(&g->p, __ATOMIC_ACQUIRE);   // (made in time; NULL: refused, cs_build logged it)
        if (w == 0) { atomic_fetch_add_explicit(&g_as_skips, 1, memory_order_relaxed); vka_pso_wait = 1; return VK_NULL_HANDLE; }   // still being made on its thread
        cs_queue(g, cs, lay, umask, smask);
        atomic_fetch_add_explicit(&g_as_skips, 1, memory_order_relaxed); vka_pso_wait = 1;
        return VK_NULL_HANDLE;
    }
    cs_build(g, cs, lay, umask, smask, prewarm, 0);
    return __atomic_load_n(&g->p, __ATOMIC_ACQUIRE);
}
// gfx_cached's compute form: 1 the key has its entry or is never made (*made: this call made it), 0 the driver's cache lacks it
static int cs_cached(vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask, int *made) {
    *made = 0;
    if (VKA_ENV("DM_VK_SKIP_NDVE", 1) && vka_is_ndve_key(cs->key)) return 1;   // (never made: cs_obtain)
    ckey k; memset(&k, 0, sizeof k); k.cs = cs; k.layout = lay->layout; k.umask = umask; k.smask = smask;
    uint64_t h = fnv(&k, sizeof k, 1469598103934665603ull);
    pthread_mutex_lock(&g_mu); int have = km_get(&g_cs, &k, h) != NULL; pthread_mutex_unlock(&g_mu);
    if (have) return 1;
    if ((umask | smask) && !vka_shader_img_ok(cs, umask, smask)) return 1;   // (a retyped module that cannot be made: nothing to make, as cs_obtain answers)
    uint32_t smax = V.props.limits.maxComputeSharedMemorySize;
    if (smax && cs->e->shared > smax) return 0;   // (cs_build's to refuse, with its line)
    pc_open();
    uint64_t t0 = now_ns();
    cs_result probe = cs_create(g_pc, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, cs, lay, umask, smask, 0);
    VkPipeline p = probe.p;
    if (!p) return 0;
    uint64_t dns = now_ns() - t0;
    cs_measure(CS_PREP, probe.fb, probe.result, dns, (umask | smask) != 0);
    gval *g = calloc(1, sizeof *g);
    pthread_mutex_lock(&g_mu);
    int mine = g && !km_get(&g_cs, &k, h);   // (else a dispatch made it meanwhile: that one stays)
    if (mine) { g->p = p; g->pw = 1; g->pw_hash = g_pw_build_hash; km_put(&g_cs, &k, h, g); g_ncs++; g_made++; g_create_ms += dns / 1e6; }
    pthread_mutex_unlock(&g_mu);
    if (!mine) { int there = g != NULL; free(g); vk.vkDestroyPipeline(V.dev, p, NULL); return there; }
    *made = 1; return 1;
}
// A new compute entry g (busy) made and published. async: a frame-path miss made on an asynchronous thread (cs_queue), its time not the frame's
static void cs_build(gval *g, vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask, int prewarm, int async) {
    pc_open();
    uint64_t t0 = now_ns();
    cs_result built = {.result = VK_ERROR_FEATURE_NOT_PRESENT};
    int over = 0;
    // Shared memory past the device's limit is invalid usage (the driver may refuse, crash or run it with less). The translator keeps a program's shared memory past
    // DMSH_VK_SHARED_MAX in a storage buffer (DMSH_VK_KIND_SHARED_SPILL), and e->shared is then what stays in workgroup memory; a program still over this device's
    // limit (a library built before the spill, or a device under DMSH_VK_SHARED_MAX) is not made and its dispatches are skipped. docs/reference/shaders.md "Compute
    // programs over the device's shared memory". DM_VK_CS_SHARED_OVER=1 makes them anyway (an A/B: what the driver does with them)
    if (cs_shared_over(cs)) {
        over = 1;
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VRED("compute program %016llx takes %u bytes of shared memory, the device at most %u: not made, its dispatches are skipped (the first 16 are logged; the count is in the pipeline line)", (unsigned long long)cs->key, cs->e->shared, V.props.limits.maxComputeSharedMemorySize);
    } else {
        int predict = g_pred_on && (cs->memu == 1 || cs->memu == 3) && !(umask | smask);
        if (!predict || !ps_load_cs(cs, lay, prewarm, &built)) built = cs_create(g_pc, 0, cs, lay, umask, smask, 1);
        cs_measure(prewarm ? CS_PREP : async ? CS_ASYNC : CS_FRAME, built.fb, built.result, built.driver_ns, (umask | smask) != 0);
    }
    VkPipeline p = built.p; VkResult r = built.result;
    pthread_mutex_lock(&g_mu);
    if (over) { p = VK_NULL_HANDLE; g_ncs_over++; } else if (r) { p = VK_NULL_HANDLE; g_nfail++; } else { g_ncs++; g_made++; if (!prewarm && !async) g_frame_made++; }
    { uint64_t dns = now_ns() - t0; g_create_ms += dns / 1e6; if (!prewarm && !async) g_create_ns += dns; }
    __atomic_store_n(&g->p, p, __ATOMIC_RELEASE); __atomic_store_n(&g->busy, 0, __ATOMIC_RELEASE); pthread_cond_broadcast(&g_busy_cv);
    pthread_mutex_unlock(&g_mu);
    if (r && !over) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VRED("compute pipeline %016llx: %d; its dispatches are skipped", (unsigned long long)cs->key, r); }
    { double ms_ = (now_ns() - t0) / 1e6;
      static _Atomic int slow[CS_PATHS];
      unsigned path = prewarm ? CS_PREP : async ? CS_ASYNC : CS_FRAME;
      if (!r && ms_ > 50 && atomic_fetch_add(&slow[path], 1) < 200)
          VLOGQ(pso, "compute pipeline %016llx took %.0f ms%s (driver cache %s, image masks %016llx/%016llx, subgroup %u)",
               (unsigned long long)cs->key, ms_, prewarm ? " (prewarm)" : async ? " in the background (asynchronous)" : "",
               cs_cache_status(built.fb), (unsigned long long)umask, (unsigned long long)smask, built.subgroup);
      // (noted before the save, so the save that follows a long one has its key: until 2026-11-15 the save came first and the key waited for the next one)
      if (!prewarm && !r) pw_note_cs(cs, umask, smask, now_ns() - t0);   // (one not made stays out of the prewarm list)
      if (!prewarm && !r && ms_ > 1000) vka_pso_save(2); }
}
VkPipeline vka_cs_pipeline(vka_shader *cs, const vka_layout *lay) { int made; return cs_obtain(cs, lay, 0, &made, 0, 0, 0); }
// Import is a headless process. Only the driver's compiled cache survives it.
int vka_prepare_compute_pipeline(vka_shader *cs, const vka_layout *lay) {
    if (VKA_ENV("DM_VK_SKIP_NDVE", 1) && vka_is_ndve_key(cs->key)) return 0;
    gval temporary = {0};
    cs_build(&temporary, cs, lay, 0, 0, 1, 0);
    if (!temporary.p) return -1;
    vk.vkDestroyPipeline(V.dev, temporary.p, NULL);
    return 1;
}
#include "vka_prediction.inc"
VkPipeline vka_cs_pipeline_frame(vka_shader *cs, const vka_layout *lay) { int made; return cs_obtain(cs, lay, 0, &made, 0, 0, 1); }
VkPipeline vka_cs_pipeline_img(vka_shader *cs, const vka_layout *lay, uint64_t umask, uint64_t smask) { int made; return cs_obtain(cs, lay, 0, &made, umask, smask, 1); }
#endif
