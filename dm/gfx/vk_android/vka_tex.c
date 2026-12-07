// NVN textures as Vulkan images, and the texture / sampler pools as update-after-bind descriptor arrays.
// An image lives in its own device memory, not over the pool: Vulkan's optimal tiling is not the Tegra block-linear layout. A texture the CPU filled (packaged data, WriteTexels,
// a CPU write the dirty tracker saw: mtl_tex_cpu_written) is deswizzled from its pool storage (nvn_tex.c layout, tex/nvn_deswizzle.c) into scratch memory and copied in;
// every other texture starts cleared to zero and is GPU content from then on (render targets, copy destinations), as nvn_mtl.m's private textures are.
// Images are found by the texture's serial (the game copies texture objects by value). A texture over the same storage and shape as a live one shares its image, so a clear through
// one object and a present through another meet. Every image stays in VK_IMAGE_LAYOUT_GENERAL after its first use: no layout tracking until the draw path needs it
#if defined(__ANDROID__)
#include "vka_diag.h"   // EVOLVED: 288 part F
#include "vka.h"
#include "vka_poolslot.h"
#include "vka_dsplanes.h"
#include "vka_sparse_rule.h"
#include "../nvn/nvn_mtl.h"
#include "../tex/nvn_deswizzle.h"
#include "../nvn/dmsh_abi_vk.h"
#include "../nvn/nvn_dirty.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "vka_zshare.h"
#include "vka_gml.h"
#include "vka_texlimit.h"
#include "vka_lowram.h"
#include "vka_spvpatch.h"
#include "game_profile.h"
#include "vka_texown.h"
#include "vka_wbfollow.h"
#include "vka_block_linear_spv.h"   // the block-linear write-back shader (tiled_wb_record)
#include "../nvn/nvn_tex.h"
#include "vka_preup.h"   // EVOLVED: 286 item 2
#include <sched.h>

__attribute__((weak)) int dm_codec_is_video_mem(const void *mem, uint64_t size, uint32_t *stride) { (void)mem; (void)size; (void)stride; return 0; }
__attribute__((weak)) uint64_t dm_codec_video_gen(const void *mem) { (void)mem; return 0; }
__attribute__((weak)) uint64_t dm_codec_video_epoch(void) { return 1; }    // (no codec: no video pool, ever)
__attribute__((weak)) uint64_t dm_codec_video_writes(void) { return 0; }
__attribute__((weak)) int dm_movie_playing(void) { return 0; }
uint64_t vka_frame(void);

// ---------- Formats ----------
typedef struct { VkFormat vk; uint8_t kind, srgb; } fmt_ent;
static fmt_ent fmt_ent_of(int f) {
#define C(v) (fmt_ent){VK_FORMAT_##v, 0, 0}
#define U(v) (fmt_ent){VK_FORMAT_##v, 1, 0}
#define S(v) (fmt_ent){VK_FORMAT_##v, 2, 0}
#define SRGB(v) (fmt_ent){VK_FORMAT_##v, 0, 1}
    if (f >= 0x79 && f <= 0x86) return (fmt_ent){(VkFormat)(VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 2 * (f - 0x79)), 0, 0};   // the 14 ASTC block sizes are in the same order in both enums
    if (f >= 0x87 && f <= 0x94) return (fmt_ent){(VkFormat)(VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 2 * (f - 0x87)), 0, 1};
    switch (f) {
    case 0x01: case 0x51: case 0x52: return f == 0x01 ? C(R8_UNORM) : f == 0x51 ? U(R8_UINT) : S(R8_SINT);
    case 0x02: return C(R8_SNORM); case 0x03: return U(R8_UINT); case 0x04: return S(R8_SINT);
    case 0x05: return C(R16_SFLOAT); case 0x06: return C(R16_UNORM); case 0x07: return C(R16_SNORM); case 0x08: case 0x53: return U(R16_UINT); case 0x09: case 0x54: return S(R16_SINT);
    case 0x0A: return C(R32_SFLOAT); case 0x0B: case 0x55: return U(R32_UINT); case 0x0C: case 0x56: return S(R32_SINT);
    case 0x0D: return C(R8G8_UNORM); case 0x0E: return C(R8G8_SNORM); case 0x0F: case 0x57: return U(R8G8_UINT); case 0x10: case 0x58: return S(R8G8_SINT);
    case 0x11: return C(R16G16_SFLOAT); case 0x12: return C(R16G16_UNORM); case 0x13: return C(R16G16_SNORM); case 0x14: case 0x59: return U(R16G16_UINT); case 0x15: case 0x5A: return S(R16G16_SINT);
    case 0x16: return C(R32G32_SFLOAT); case 0x17: case 0x5B: return U(R32G32_UINT); case 0x18: case 0x5C: return S(R32G32_SINT);
    case 0x22: return C(R32G32B32_SFLOAT); case 0x23: case 0x61: return U(R32G32B32_UINT); case 0x24: case 0x62: return S(R32G32B32_SINT);
    case 0x25: case 0x6D: return C(R8G8B8A8_UNORM); case 0x26: case 0x6E: return C(R8G8B8A8_SNORM); case 0x27: case 0x6F: case 0x63: return U(R8G8B8A8_UINT); case 0x28: case 0x70: case 0x64: return S(R8G8B8A8_SINT);
    case 0x29: case 0x71: return C(R16G16B16A16_SFLOAT); case 0x2A: case 0x72: return C(R16G16B16A16_UNORM); case 0x2B: case 0x73: return C(R16G16B16A16_SNORM);
    case 0x2C: case 0x74: case 0x65: return U(R16G16B16A16_UINT); case 0x2D: case 0x75: case 0x66: return S(R16G16B16A16_SINT);
    case 0x2E: case 0x76: return C(R32G32B32A32_SFLOAT); case 0x2F: case 0x77: case 0x67: return U(R32G32B32A32_UINT); case 0x30: case 0x78: case 0x68: return S(R32G32B32A32_SINT);
    case 0x31: return (fmt_ent){VK_FORMAT_S8_UINT, 4, 0};
    case 0x32: return (fmt_ent){VK_FORMAT_D16_UNORM, 3, 0};
    case 0x33: return (fmt_ent){VK_FORMAT_X8_D24_UNORM_PACK32, 3, 0};
    case 0x34: return (fmt_ent){VK_FORMAT_D32_SFLOAT, 3, 0};
    case 0x35: return (fmt_ent){VK_FORMAT_D24_UNORM_S8_UINT, 5, 0};
    case 0x36: return (fmt_ent){VK_FORMAT_D32_SFLOAT_S8_UINT, 5, 0};
    case 0x37: case 0x38: return SRGB(R8G8B8A8_UNORM);
    case 0x39: return C(A4B4G4R4_UNORM_PACK16);   // Maxwell's packed formats start with R in the low bits
    case 0x3A: case 0x3B: return C(A1B5G5R5_UNORM_PACK16);
    case 0x3C: return C(B5G6R5_UNORM_PACK16); case 0x95: return C(R5G6B5_UNORM_PACK16);
    case 0x3D: return C(A2B10G10R10_UNORM_PACK32); case 0x3E: case 0x6B: return U(A2B10G10R10_UINT_PACK32); case 0x69: return C(A2B10G10R10_SNORM_PACK32); case 0x6A: case 0x6C: return S(A2B10G10R10_SINT_PACK32);
    case 0x3F: return C(B10G11R11_UFLOAT_PACK32); case 0x40: return C(E5B9G9R9_UFLOAT_PACK32);
    case 0x41: return C(BC1_RGB_UNORM_BLOCK); case 0x42: return C(BC1_RGBA_UNORM_BLOCK); case 0x43: return C(BC2_UNORM_BLOCK); case 0x44: return C(BC3_UNORM_BLOCK);
    case 0x45: return SRGB(BC1_RGB_UNORM_BLOCK); case 0x46: return SRGB(BC1_RGBA_UNORM_BLOCK); case 0x47: return SRGB(BC2_UNORM_BLOCK); case 0x48: return SRGB(BC3_UNORM_BLOCK);
    case 0x49: return C(BC4_UNORM_BLOCK); case 0x4A: return C(BC4_SNORM_BLOCK); case 0x4B: return C(BC5_UNORM_BLOCK); case 0x4C: return C(BC5_SNORM_BLOCK);
    case 0x4D: return C(BC7_UNORM_BLOCK); case 0x4E: return SRGB(BC7_UNORM_BLOCK); case 0x4F: return C(BC6H_SFLOAT_BLOCK); case 0x50: return C(BC6H_UFLOAT_BLOCK);
    case 0x99: case 0x9A: return C(B8G8R8A8_UNORM); case 0x9B: case 0x9C: return SRGB(B8G8R8A8_UNORM);
    }
#undef C
#undef U
#undef S
#undef SRGB
    return (fmt_ent){VK_FORMAT_UNDEFINED, 0, 0};
}
static VkFormat srgb_twin(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB; case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: return VK_FORMAT_BC1_RGB_SRGB_BLOCK; case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case VK_FORMAT_BC2_UNORM_BLOCK: return VK_FORMAT_BC2_SRGB_BLOCK; case VK_FORMAT_BC3_UNORM_BLOCK: return VK_FORMAT_BC3_SRGB_BLOCK; case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_BC7_SRGB_BLOCK;
    default: return f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK ? (VkFormat)(f + 1) : f;
    }
}
static VkFormat raw_unorm_twin(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return f;
    }
}
static VkFormatFeatureFlags feats(VkFormat f) {
    static struct { VkFormat f; VkFormatFeatureFlags ff; } cache[128]; static int n; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < n; i++) if (cache[i].f == f) { VkFormatFeatureFlags ff = cache[i].ff; pthread_mutex_unlock(&mu); return ff; }
    VkFormatProperties p; vk.vkGetPhysicalDeviceFormatProperties(V.pd, f, &p);
    if (n < 128) cache[n++].f = f, cache[n - 1].ff = p.optimalTilingFeatures;
    pthread_mutex_unlock(&mu);
    return p.optimalTilingFeatures;
}
static int fmt_of_slow(int nf, vka_fmt *o);
// By NVN format, answered once (the draws ask for every target and texture view: ~3% of the replay thread in format lookups and the feature cache's lock)
int vka_fmt_of(int nf, vka_fmt *o) {
    static _Atomic uint8_t st[512]; static vka_fmt memo[512];   // st: 0 unknown, 1 has a format (memo), 2 none
    if (nf >= 0 && nf < 512) {
        int k = atomic_load_explicit(&st[nf], memory_order_acquire);
        if (k == 1) { *o = memo[nf]; return 1; }
        if (k == 2) return 0;
        vka_fmt f; int ok = fmt_of_slow(nf, &f);
        if (ok) { memo[nf] = f; *o = f; }
        atomic_store_explicit(&st[nf], ok ? 1 : 2, memory_order_release);
        return ok;
    }
    return fmt_of_slow(nf, o);
}
static int fmt_of_slow(int nf, vka_fmt *o) {
    fmt_ent e = fmt_ent_of(nf); int bw, bh, bpb = nvn_fmt_bpb(nf, &bw, &bh);
    if (e.vk == VK_FORMAT_D24_UNORM_S8_UINT && !(feats(e.vk) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) e.vk = VK_FORMAT_D32_SFLOAT_S8_UINT;
    if (e.vk == VK_FORMAT_X8_D24_UNORM_PACK32 && !(feats(e.vk) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) e.vk = VK_FORMAT_D32_SFLOAT;
    if (e.vk == VK_FORMAT_UNDEFINED || !bpb || !(feats(e.vk) & (VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))) {
        static uint64_t logged[4]; unsigned b = (unsigned)nf & 255;
        if (!(__atomic_fetch_or(&logged[b >> 6], 1ull << (b & 63), __ATOMIC_RELAXED) >> (b & 63) & 1)) VRED("NVN format %#x has no Vulkan format on this device (VkFormat %d)", nf, e.vk);
        return 0;
    }
    *o = (vka_fmt){e.vk, e.srgb ? srgb_twin(e.vk) : e.vk, e.kind, e.srgb, (uint8_t)bpb, (uint8_t)bw, (uint8_t)bh};
    return 1;
}
static VkImageAspectFlags aspect_of(int kind) { return kind == 3 ? VK_IMAGE_ASPECT_DEPTH_BIT : kind == 4 ? VK_IMAGE_ASPECT_STENCIL_BIT : kind == 5 ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT; }
static int compressed(const vka_fmt *f) { return f->bw > 1 || f->bh > 1; }

uint64_t vka_n_bar;   // full barriers recorded (vka_exec.c replay statistics)
// DM_VK_XP_TS=mask (experiment, live): a bottom-of-pipe timestamp (Turnip: a wait for idle) at chosen sites, to find which one the Turnip LRZ hang needs
// (docs/reference/rendering.md "Turnip hangs in the first 3D frame of a cold run"): 1 after a pass end's barrier, 2 at an upload batch's end, 4 before a depth pass begins,
// 8 after every other full barrier
void vka_xp_ts(VkCommandBuffer cb, int site) {
    static PFN_vkCmdWriteTimestamp wr; static PFN_vkCmdResetQueryPool rs; static VkQueryPool qp; static int ok = -1; static _Atomic uint32_t qi;
    if (!(VKA_ENV("DM_VK_XP_TS", 0) & site) || !cb) return;
    if (ok < 0) {
        ok = 0; wr = (PFN_vkCmdWriteTimestamp)vk.vkGetDeviceProcAddr(V.dev, "vkCmdWriteTimestamp"); rs = (PFN_vkCmdResetQueryPool)vk.vkGetDeviceProcAddr(V.dev, "vkCmdResetQueryPool");
        PFN_vkCreateQueryPool cr = (PFN_vkCreateQueryPool)vk.vkGetDeviceProcAddr(V.dev, "vkCreateQueryPool");
        VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4096};
        if (wr && rs && cr && !cr(V.dev, &ci, NULL, &qp)) ok = 1; else VRED("DM_VK_XP_TS: no timestamp query pool");
    }
    if (!ok) return;
    uint32_t q = atomic_fetch_add(&qi, 1) % 4096;
    if (cb == vka_rp_cb()) vka_enc_sync();
    rs(cb, qp, q, 1); wr(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q);
}
// EVOLVED: 284 M6 — full barriers by site (file:line), for the "[m] barriers:" line (a small table; the recording threads add, a window line reads; the GPU time of each
// is in the profiled frame's report: vka_gp_mark)
static struct { const char *file; int line; _Atomic uint64_t n; } g_m6[48];
void vka_m6_take(char *b, size_t nb, double frames) {
    int idx[48], k = 0; for (int i = 0; i < 48; i++) if (g_m6[i].file && atomic_load(&g_m6[i].n)) idx[k++] = i;
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) if (atomic_load(&g_m6[idx[j]].n) > atomic_load(&g_m6[idx[i]].n)) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    size_t o = 0; uint64_t tot = 0; b[0] = 0; for (int i = 0; i < k; i++) tot += atomic_load(&g_m6[idx[i]].n);
    o += (size_t)snprintf(b + o, nb - o, "%.1f a frame;", frames > 0 ? tot / frames : 0.0);
    for (int i = 0; i < k && i < 6 && o < nb; i++) o += (size_t)snprintf(b + o, nb - o, " %s:%d %.1f", g_m6[idx[i]].file, g_m6[idx[i]].line, frames > 0 ? atomic_load(&g_m6[idx[i]].n) / frames : 0.0);
    for (int i = 0; i < 48; i++) atomic_store(&g_m6[i].n, 0);
}
void vka_m12_barriertime(char *b, size_t nb, double frames) {   // EVOLVED: 285 item 12 / 286 item 8 — the top 6 full-barrier sites of the window (before vka_m6_take clears them): count, kind, masks; no GPU time
    int idx[48], k = 0; for (int i = 0; i < 48; i++) if (g_m6[i].file && atomic_load(&g_m6[i].n)) idx[k++] = i;
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) if (atomic_load(&g_m6[idx[j]].n) > atomic_load(&g_m6[idx[i]].n)) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    size_t o = 0; b[0] = 0;
    for (int i = 0; i < k && i < 6 && o < nb; i++) o += (size_t)snprintf(b + o, nb - o, "%s%s:%d %.2f a frame", i ? "; " : "", g_m6[idx[i]].file, g_m6[idx[i]].line, frames > 0 ? atomic_load(&g_m6[idx[i]].n) / frames : 0.0);
    if (o < nb) snprintf(b + o, nb - o, "%sfull: global memory barrier, srcStage ALL_COMMANDS dstStage ALL_COMMANDS, srcAccess MEMORY_WRITE dstAccess MEMORY_READ|MEMORY_WRITE (vka_barrier_at)", k ? "; each " : "none; ");
}
void vka_barrier_at(VkCommandBuffer cb, const char *file, int line) {
    vka_n_bar++;
    if (VKA_DIAG) { unsigned h = ((unsigned)(uintptr_t)file * 31u + (unsigned)line) % 48u; for (unsigned i = 0; i < 48; i++) { unsigned s = (h + i) % 48; if (!g_m6[s].file) { g_m6[s].file = file; g_m6[s].line = line; }
        if (g_m6[s].file == file && g_m6[s].line == line) { atomic_fetch_add_explicit(&g_m6[s].n, 1, memory_order_relaxed); break; } } }   // (288 part F: the loop runs only at level 1, see the test above it)
    { extern uint64_t vka_disp_cleared; VkCommandBuffer p = cb; if (cb && atomic_compare_exchange_strong(&vka_disp_pend, &p, VK_NULL_HANDLE)) vka_disp_cleared++; }   // this barrier also orders the dispatches before it (vka_disp_settle)
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (vka_gp_active) vka_gp_mark(cb, file, line);
    vka_xp_ts(cb, 8);
}
void vka_img_barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = from, .newLayout = to, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
        .subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}

// ---------- Images by serial ----------
typedef struct view_ent { struct view_ent *next; VkImageView v; VkFormat f; VkImageViewType t; VkImageAspectFlags asp; uint32_t l0, nl, a0, na; VkComponentMapping swz; } view_ent;
#define VKA_SMAP_IM vka_img
#include "vka_smap.h"
static vksm g_smap;   // (under g_tmu) texture serial -> image; the entry's im NULL = a texture that has no image (format refused)
static vka_img **g_live; static int g_nlive, g_livecap; static uint64_t g_live_gen;   // g_live_gen: raised when an image joins or leaves g_live (vka_tex_prepare's sorted list)
// Live images (2026-11-10): the list (g_live), each image's place in it and chains by storage address (vka_livemap.h). A new texture looked for an image of its storage and
// shape (vka_tex_get, same_shape) and for a GPU-written image over its storage (gpu_image_over) by walking every live image, and an image that went was looked for in the list
// the same way: Mario Kart World's race starts make 750-1,100 textures in one frame beside 2,600 live images, 2-6 million image reads, in frames where the replay thread
// spent 160-217 ms of its own CPU time (phone, Adreno 840 at a heat-capped 2.2 GHz; the walks' share was not measured: the [longframe] line's "new images" says it now)
#define VKA_LIVE_T vka_img
#include "vka_livemap.h"
static vkl_index g_lvx;   // (under g_tmu)
static void live_add(vka_img *im) { if (vkl_add(&g_live, &g_nlive, &g_livecap, &g_lvx, im)) g_live_gen++; }   // caller holds g_tmu
static void live_del(vka_img *im) { if (vkl_del(g_live, &g_nlive, &g_lvx, im)) g_live_gen++; }                // caller holds g_tmu; nothing when im is not live
static vka_img *live_first(const uint8_t *mem, int *k) { return vkl_first(g_live, g_nlive, &g_lvx, mem, k); }   // the live images whose storage starts at mem: the first, then live_next
static vka_img *live_next(const vka_img *im, const uint8_t *mem, int *k) { return vkl_next(g_live, g_nlive, &g_lvx, im, mem, k); }
static vksm g_cpuw;   // (under g_tmu) serials the CPU wrote before their image existed (a set: vksm with no images)
static pthread_mutex_t g_tmu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_img_bytes;
// Since start, for the diagnostics (`ctl stats`, the `image cache pressure` line): what the cache made and what it took back. An eviction a scene undoes by asking for the same
// texture again is the cost the whole limit exists to weigh, so both sides are counted
static uint64_t g_img_made_n, g_img_made_b, g_img_evict_n, g_img_evict_b;
static vksoft_set g_soft_hard; static uint64_t g_soft_n, g_soft_bytes, g_soft_made, g_soft_whole;   // (under g_tmu) soft textures ("Soft textures" below): live, the storage bytes left out, made, made whole
static int g_zwant;   // (under g_tmu) img_create_ may make a zero-shared image: vka_tex_get's new image whose content is ST_ZERO ("Zero-shared images" below)
static int g_rswant;   // PEANUTS: (under g_tmu) img_create_ makes the image at DM_RES_SCALE times the texture's size (vka_resscale.inc rs_set_locked)

// The images' memory for the stats line: all of it, and the part whose content the GPU wrote (render targets, copy and storage destinations); the rest was filled from the
// texture's storage in guest memory, which stays in its memory pool, so those bytes are held twice
uint64_t vka_tex_mem_nolock(int *n) { if (n) *n = g_nlive; return g_img_bytes + vka_imem_zbytes_nolock(); }   // (zero-shared allocations counted once each)
uint64_t vka_tex_mem(int *n, uint64_t *gpu_written) {
    pthread_mutex_lock(&g_tmu); uint64_t all = g_img_bytes + vka_imem_zbytes(), gw = 0;
    for (int i = 0; i < g_nlive; i++) if (g_live[i]->gpu_owned) gw += g_live[i]->bytes;
    if (n) *n = g_nlive; if (gpu_written) *gpu_written = gw;
    pthread_mutex_unlock(&g_tmu); return all;
}
// The images' bytes by where their content came from, and the part whose memory requirements would let it live on its texture's storage in the pool (the memory type the
// pools use, a size within the storage, the storage's offset aligned as the image needs): what binding images onto pool memory could give back. Only measured: an image over
// its storage would overwrite the guest's block-linear bytes with the driver's layout, so a texture the CPU rewrites in part (streamed mip levels) would re-upload garbage;
// only content no CPU write follows is a candidate (docs/reference/rendering.md "Images filled from pool storage hold texture bytes twice on the Vulkan replay")
void vka_tex_alias_stats(char *b, size_t n) {
    uint64_t by[3][2] = {{0}}, gw = 0; int cnt[3] = {0};
    pthread_mutex_lock(&g_tmu);
    for (int i = 0; i < g_nlive; i++) { const vka_img *im = g_live[i]; if (im->gpu_owned) { gw += im->bytes; continue; }
        int m = im->mode < 3 ? im->mode : 0; by[m][0] += im->bytes; cnt[m]++; if (im->pool_fit) by[m][1] += im->bytes; }
    pthread_mutex_unlock(&g_tmu);
    snprintf(b, n, "images not GPU-written: cleared %.0f MB (%d, %.0f MB would fit their storage), filled once %.0f MB (%d, %.0f MB fit), tracked %.0f MB (%d, %.0f MB fit); GPU-written %.0f MB",
             by[0][0] / 1e6, cnt[0], by[0][1] / 1e6, by[1][0] / 1e6, cnt[1], by[1][1] / 1e6, by[2][0] / 1e6, cnt[2], by[2][1] / 1e6, gw / 1e6);
}
static _Atomic uint64_t g_view_made, g_view_conv, g_upl_n;   // EVOLVED: 281 item 2 — the slow dispatch line's counts (vka_tex_view_counts)
static _Atomic uint64_t g_mem_press; static uint64_t g_m9_psi;
uint64_t vka_tex_psi_events(void) { return g_m9_psi; }   // EVOLVED: 282 item 10 — under memory pressure: the image cache's ceiling (three quarters of its use when the pressure began), 0 = none
static _Atomic uint32_t g_tgen, *g_tver, *g_sver;   // the recording thread's view memo: see unref_locked
static _Atomic uint8_t *g_tisbuf;                   // per texture ID: registered as a buffer texture (vka_tex_id_is_buffer)
static smap_ent *map_get(uint64_t s) { return vksm_get(&g_smap, s); }
static void map_put(uint64_t s, vka_img *im) { vksm_put(&g_smap, s, im); }   // (no memory for a new key: the texture has no entry, so its next lookup makes its image again; the old image goes when its refs do)
static void map_del(uint64_t s) { if (vksm_del(&g_smap, s)) atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release); }   // a tombstone (never a valid serial)
static void map_del_im(vka_img *im) { if (im && vksm_del_im(&g_smap, im)) atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release); }
static int cpuw_take(uint64_t s, int add) {   // add: insert; else: remove and say whether it was there
    if (add) { vksm_put(&g_cpuw, s, NULL); return 0; }
    return vksm_del(&g_cpuw, s);
}

static void img_destroy(void *arg) {
    vka_img *im = arg;
    if (im->par) {   // a level child: its views only (the image and its memory are its parent's)
        for (view_ent *v = im->views, *n; v; v = n) { n = v->next; vk.vkDestroyImageView(V.dev, v->v, NULL); free(v); }
        free(im->snap); free(im); return; }
    if (im->zold) { img_destroy(im->zold); im->zold = NULL; }   // (the zero-shared image it left: no holder is left either)
    for (view_ent *v = im->views, *n; v; v = n) { n = v->next; vk.vkDestroyImageView(V.dev, v->v, NULL); free(v); }
    if (im->rs) { vks_free(im->rs); vks_va_give(im->va); }   // (its binds dropped or run first)
    if (im->img) vk.vkDestroyImage(V.dev, im->img, NULL);
    vka_imem_free(&im->m);   // after the image: its run or allocation (vka_after: the GPU is done with it)
    free(im->snap); free(im);
}
static inline void im_unhold_locked(vka_img *im) {
    if (!im) return;
    if (im->holds > 0) im->holds--;
    if (!im->holds && im->zold) {
        vka_after(vka_fence_last() + 1, img_destroy, im->zold);
        im->zold = NULL;
    }
}
#define VIEWS(im) (*(view_ent **)&(im)->views)

// The recording thread's memo of texture ID -> view (vka_tex_id_view_rec) and sampler ID -> sampler (vka_samp_id_rec): an entry holds while the ID was not registered
// again (g_tver / g_sver, per ID) and no texture mapping was dropped or image let go since (g_tgen). It saves the table lock and the lookups 3-4 times a texture binding
static vka_img *g_big[64]; static int g_nbig;   // large images (DM_VK_BIGIMG_MB), for the storage overlap check (big_note)
static vka_img *g_lrz_prev;   // the depth image of the last pass that had one (vka_lrz_touch), under g_tmu
static void unref_locked(vka_img *im) {
    // EVOLVED: 282 item 7 — the generation moves only when the image is let go (its last reference): a reference dropped from an image still alive changes no view
    // the memos hold. Raised on every reference (until 281), it moved many times a frame and emptied both recording memos, so every sampled texture of a dispatch took
    // the whole lookup (1c2548f4c2ad048a: 7.1 ms of image resolution) and the shader-image memo never hit
    if (--im->refs) return;
    atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release);
    if (g_lrz_prev == im) g_lrz_prev = NULL;   // (vka_lrz_touch)
    map_del_im(im);
    if (im->par) {   // a level child: destroyed after its last use, then its reference on the parent let go (the parent's image outlives the child's views' use)
        vka_img *p = im->par; uint64_t f = im->last_fence ? im->last_fence : (vka_fence_last() + 1);
        p->nkids--; if (f > p->last_fence) p->last_fence = f;
        vka_after(f, img_destroy, im);
        unref_locked(p); return; }
    live_del(im);
    for (int i = 0; i < g_nbig; i++) if (g_big[i] == im) { g_big[i] = g_big[--g_nbig]; break; }
    g_img_bytes -= im->bytes;
    if (im->soft) { g_soft_n--; g_soft_bytes -= im->soft_saved; }
    uint64_t f = im->last_fence ? im->last_fence : (vka_fence_last() + 1);
    vka_after(f, img_destroy, im);
}

// Textures of one memory and shape share an image (one storage, many texture objects: a clear through one and a present through another meet), and so do ones of another
// uncompressed colour format of the same texel size whose formats (storage and view) the image's format list takes: they see the image through views in their own format.
// A texture whose format the list lacks gets its own image of its format, and the pair is learned (Learned view formats, below), so the images made from then on, and in
// the next runs from their first use, take it and are shared. Shared without the format, its views fell back to the image's format (vka_view): DKB's R11G11B10 HDR target
// over an RGBA8 texture's memory was drawn and sampled as RGBA8 UNORM, and a colour attachment view in another format than the pipeline's rendering format breaks a valid
// usage rule. The split loses a bit-for-bit reinterpretation between the two formats through the memory in that run, which the format list never allowed anyway; it stays
// for the run without DM_TEMP's file, once the table is full, or under DM_VK_VIEW_LEARN=0. Not compressed textures of another format: a view takes only a format of the image's own compatibility class (BC1 and BC4 blocks have one size, as BC3, BC5, BC7 and ASTC 4x4 blocks have, but no view
// reinterprets one as the other), and view learning takes uncompressed pairs only, so a BC4 texture over a BC1 image's memory was sampled through the BC1 view: garbage.
// Such a texture gets its own image, filled from its own storage; what it loses is GPU content passing between the two through the memory, which compressed textures
// (never render targets) do not have
static int img_lists(const vka_img *a, VkFormat v) {   // the image's format list takes views in v (img_create)
    return vkfl_has(&a->fl, a->f.vk, v);
}
static int vl_learn(VkFormat a, VkFormat b, uint32_t w, uint32_t h);
static pthread_mutex_t g_vlmu;
static int same_shape(const vka_img *a, const tex_t *t, const vka_fmt *f, int learn) {   // learn = 0: a diagnostic's question (vka_cap_shared), nothing learned or logged
    if (a->mem != t->mem || a->d.target != t->d.target || a->d.width != t->d.width || a->d.height != t->d.height || a->d.depth != t->d.depth || a->d.levels != t->d.levels || a->d.samples != t->d.samples) return 0;
    if (a->f.vk == f->vk) return 1;
    if (!(a->f.kind <= 2 && f->kind <= 2 && a->f.bpb == f->bpb && !compressed(&a->f) && !compressed(f))) return 0;
    int lv = img_lists(a, f->vk), lw = img_lists(a, f->view);
    if (lv && lw) return 1;
    if (!learn) return 0;
    pthread_mutex_lock(&g_vlmu);   // (under g_tmu: the order vka_view takes them in)
    uint32_t lw_ = a->rsc ? (uint32_t)a->d.width : a->w, lh_ = a->rsc ? (uint32_t)a->d.height : a->h;   // PEANUTS: learned by the texture's size, which a scaled image's (DM_RES_SCALE) is not
    int learned = (!lv && vl_learn(a->f.vk, f->vk, lw_, lh_)) | (!lw && f->view != f->vk && vl_learn(a->f.vk, f->view, lw_, lh_));   // PEANUTS: lw_, lh_
    pthread_mutex_unlock(&g_vlmu);
    static struct { VkFormat a, b; } seen[16]; static int ns; int k = 0;   // (under g_tmu)
    while (k < ns && !(seen[k].a == a->f.vk && seen[k].b == f->vk)) k++;
    if (k == ns && ns < 16) { seen[ns].a = a->f.vk; seen[ns++].b = f->vk;
        VLOG("textures of VkFormat %d and %d over the same memory (%ux%u): separate images, the first's format list cannot take the second%s", a->f.vk, f->vk, a->w, a->h,
             learned ? " (learned: images of the first format and this size made from now on, and in the next runs, take it and are shared)" : ""); }
    return 0;
}

// ---------- Learned view formats ----------
// Textures of one memory and shape share one image (same_shape) when the image's format list takes their formats: content passes between them through it, whatever the
// operation (draws, copies, clears, presents, write-back). Images keep Adreno's compression with a short format list (own format, sRGB twin) instead of a bare
// MUTABLE_FORMAT, and an image cannot take a new format once made, so the formats are learned: a texture of another format over the memory (same_shape), or a view asked
// in a format outside the list (vka_view: a texture view's own format), records the pair (image format, other format, size), and every image made from then on with that
// format and size takes the other format in its list (MUTABLE_FORMAT; that image loses UBWC). The pairs are kept in $DM_TEMP/vk_view_formats.txt, so the next run makes
// the image right from its first use. Meanwhile the texture gets its own image (same_shape), and a view keeps the fallback to the image's own format ([RED]) for the life
// of an image made before the pair was learned (its views are in use; replacing it would mean rebinding every view and descriptor); so it stays in a run without DM_TEMP,
// once the table is full (64 pairs) or with 4 formats learned for that image format and size (VL_PER_IMAGE).
// A pair is taken (learned, or read from the file) only when both formats are uncompressed colour formats (kind 0) of one texel size: a format list may hold only formats
// compatible with the image's, and a bad pair in the file (an older build's, a hand edit) would break that rule on every image of its format in every run. The file is
// written whole (a temporary file renamed over it), so a run that ends while writing leaves the old one. DM_VK_VIEW_LEARN=0: nothing learned or read (views in the image's
// own format, as before)
typedef struct { VkFormat a, b; uint32_t w, h; } vlearn;
enum { NVL = 64 };
static vlearn g_vl[NVL]; static int g_nvl, g_vl_loaded; static char g_vl_path[1024]; static pthread_mutex_t g_vlmu = PTHREAD_MUTEX_INITIALIZER;
enum { VL_PER_IMAGE = VKFL_MAX };   // learned formats one image takes at most (vka_img.fl.x)   // under g_vlmu
static int vl_bytes(VkFormat v) {   // bytes per texel of an uncompressed colour (kind 0..2) format of the textures (an image's own format or its sRGB view format), else 0
    for (int nf = 1; nf < 0x100; nf++) {
        fmt_ent e = fmt_ent_of(nf); int bw = 0, bh = 0, bpb;
        if (e.vk == VK_FORMAT_UNDEFINED || !(e.vk == v || (e.srgb && srgb_twin(e.vk) == v) || raw_unorm_twin(e.vk) == v)) continue;
        return e.kind <= 2 && (bpb = nvn_fmt_bpb(nf, &bw, &bh)) && bw == 1 && bh == 1 ? bpb : 0;
    }
    return 0;
}
static int vl_pair_ok(VkFormat a, VkFormat b) { int n = vl_bytes(a); return n && a != b && n == vl_bytes(b); }
static void vl_save(void) {   // caller holds g_vlmu
    if (!g_vl_path[0]) return;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.%d.tmp", g_vl_path, (int)getpid());
    FILE *f = fopen(tmp, "we"); if (!f) { VRED("learned view formats: cannot write %s (errno %d): the pairs learned now are not kept", tmp, errno); return; }
    for (int i = 0; i < g_nvl; i++) fprintf(f, "%u %u %u %u\n", (unsigned)g_vl[i].a, (unsigned)g_vl[i].b, g_vl[i].w, g_vl[i].h);
    int bad = fflush(f) != 0 || ferror(f); bad |= fclose(f) != 0;
    if (bad || rename(tmp, g_vl_path)) { VRED("learned view formats: cannot write %s (errno %d): the pairs learned now are not kept", g_vl_path, errno); unlink(tmp); }
}
static void vl_load(void) {   // caller holds g_vlmu
    if (g_vl_loaded) return; g_vl_loaded = 1;
    const char *t = getenv("DM_TEMP"); if (!t || !*t) return;
    snprintf(g_vl_path, sizeof g_vl_path, "%s/vk_view_formats.txt", t);
    FILE *f = fopen(g_vl_path, "re"); if (!f) return;
    char ln[128]; int dropped = 0;
    while (g_nvl < NVL && fgets(ln, sizeof ln, f)) {
        unsigned a, b, w, h; char more;
        if (sscanf(ln, "%u %u %u %u %c", &a, &b, &w, &h, &more) != 4 || (!w) != (!h) || !vl_pair_ok((VkFormat)a, (VkFormat)b)) { dropped++; continue; }
        int dup = 0, same = 0;
        for (int i = 0; i < g_nvl; i++) { dup |= g_vl[i].a == (VkFormat)a && g_vl[i].b == (VkFormat)b && g_vl[i].w == w && g_vl[i].h == h; same += g_vl[i].a == (VkFormat)a && g_vl[i].w == w && g_vl[i].h == h; }
        if (dup || same >= VL_PER_IMAGE) { dropped++; continue; }
        g_vl[g_nvl++] = (vlearn){(VkFormat)a, (VkFormat)b, w, h};
    }
    fclose(f);
    if (g_nvl || dropped) VLOG("learned view formats %s: %d pairs (images of those formats and sizes take the second format in their format list)%s", g_vl_path, g_nvl,
                               dropped ? "; dropped lines that are not a pair of uncompressed colour formats of one texel size, duplicates and those past 4 for one format and size (the file is written again without them)" : "");
    if (dropped) vl_save();
}
// img: the texture has image intent (NVN_TEXTURE_FLAGS_IMAGE, or bound to an image slot): it also takes the pairs learned from shader-image views, which are kept for every
// size (w = h = 0 in the table). Those come from a texture view in another format of the same texel size that a compute pass binds as a storage image (Ocarina of Time binds
// its RGBA8, R11G11B10 and RGB9E5 targets as r32ui images for atomics and packed writes), and dynamic resolution gives the target a new size every few frames: a pair keyed
// by the size missed at each one, and the pass read and wrote through the target's own format (or nothing)
static int vl_formats(VkFormat a, uint32_t w, uint32_t h, int img, VkFormat *out, int max) {   // caller holds g_vlmu
    if (!VKA_ENV("DM_VK_VIEW_LEARN", 1)) return 0;
    vl_load(); int n = 0;
    for (int i = 0; i < g_nvl && n < max; i++) if (g_vl[i].a == a && ((g_vl[i].w == w && g_vl[i].h == h) || (img && !g_vl[i].w && !g_vl[i].h))) { int dup = 0; for (int k = 0; k < n; k++) dup |= out[k] == g_vl[i].b; if (!dup) out[n++] = g_vl[i].b; }   // (vl_learn and vl_load keep at most VL_PER_IMAGE a format and size)
    return n;
}
static int vl_learn(VkFormat a, VkFormat b, uint32_t w, uint32_t h) {   // caller holds g_vlmu; 1 = new
    if (!VKA_ENV("DM_VK_VIEW_LEARN", 1) || !vl_pair_ok(a, b)) return 0;
    vl_load();
    int same = 0;
    for (int i = 0; i < g_nvl; i++) { if (g_vl[i].a == a && g_vl[i].b == b && g_vl[i].w == w && g_vl[i].h == h) return 0; same += g_vl[i].a == a && g_vl[i].w == w && g_vl[i].h == h; }
    if (g_nvl == NVL || same >= VL_PER_IMAGE) {
        static int nr; if (nr++ < 4) VRED("learned view formats: VkFormat %d as a view of VkFormat %d (%ux%u) not learned: %s", b, a, w, h, same >= VL_PER_IMAGE ? "that image format and size has 4 already" : "the table is full (64 pairs)");
        return 0;
    }
    g_vl[g_nvl++] = (vlearn){a, b, w, h};
    vl_save();
    return 1;
}

static VkImageViewType view_type(int target, uint32_t layers) {
    switch (target) {
    case NVN_TEXTURE_TARGET_1D: return VK_IMAGE_VIEW_TYPE_2D; case NVN_TEXTURE_TARGET_1D_ARRAY: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;   // one-row 2D images (img_create)
    case NVN_TEXTURE_TARGET_3D: return VK_IMAGE_VIEW_TYPE_3D;
    case NVN_TEXTURE_TARGET_2D_ARRAY: case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case NVN_TEXTURE_TARGET_CUBEMAP: return layers >= 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY: return layers >= 12 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

uint64_t nvn_pool_live(const void *pool, unsigned *flags, int *sparse); void nvn_pool_use(int on);   // hle_nvn.c: the replay reads a texture's pool only through it (the game may have finalized it)
uint64_t nvn_pool_fin(void);
static int pool_sparse(const void *pool) { int sp = 0; return pool && nvn_pool_live(pool, NULL, &sp) && sp; }
static unsigned pool_flags(const void *pool) { unsigned f = 0; nvn_pool_live(pool, &f, NULL); return f; }
uint64_t nvn_sparse_gen(void); uint64_t nvn_sparse_copy(const void *pool, void *dst, uint64_t a, uint64_t n);   // hle_nvn.c: sparse virtual pools
int nvn_sparse_since(const void *pool, uint64_t a, uint64_t n, uint64_t gen, uint64_t stamp); void nvn_sparse_protect(const void *pool, uint64_t a, uint64_t n);
int nvn_sparse_any(const void *pool, uint64_t a, uint64_t n); int nvn_sparse_mapped(const void *pool, uint64_t a, uint64_t n);
static void upload(vka_img *im, const tex_t *t, VkCommandBuffer cb);
static uint64_t g_rows_up;   // bytes of partial row re-uploads (upload_rows_tracked)

// ---------- Sparse textures: images of their mapped levels ----------
// A sampled texture of a sparse virtual pool holds what the physical pages mapped behind it hold (hle_nvn.c), and games map only part of it: Mario Kart World's 8192x8192 x 68-layer
// ASTC 8x8 arrays (1.45 GB each, 12 levels) have 25 to 130 MB mapped at the title, its levels from 2048 or 1024 texels down; 45 such textures were 8.8 GB uploaded in one frame
// ("Sparse texture arrays made at their full size" in docs/reference/nvn-objects.md). Vulkan's answer, sparse residency, does not fit them on the Adreno 840: its 3 GiB of sparse
// address space is under the 6.8 GB these textures span. So the image holds only the levels where pages are mapped: image level 0 is the texture's finest level with a mapped
// page in any layer (base), the finer ones are left out. A view or a target of a left-out level starts at the image's level 0 (the finest data there is). Sampling with an
// implicit level of detail picks the same texels as with the whole chain (normalized coordinates on an image 2^base times smaller: the level of detail is base lower, which is
// the level the image numbers from 0), except that the levels finer than base read base; an explicit level of detail, a texel fetch with a level or a size query sees the image's
// numbering (open, nvn-objects.md). Each level and layer is uploaded from the page table only when its pages or mappings change, unmapped pages as zero texels; when a finer level
// is mapped the image is made again with it (rebase), and when the finest mapped level becomes two or more levels coarser it is made again without the finer ones, which frees them.
// DM_VK_SPARSE_LEVELS=0 makes every sparse texture at its full size (the earlier behaviour)
static int sparse_sampled(const tex_t *t, const vka_fmt *f) {   // a sparse pool's texture whose content is its storage (storage_mode ST_SPARSE)
    const nvn_texdesc *d = &t->d;
    return t->mem && t->pool && pool_sparse(t->pool) && d->samples <= 1 && f->kind < 3 && d->target != NVN_TEXTURE_TARGET_BUFFER
        && !(d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE));
}
// A sparse pool's SPARSE texture whose content is the GPU's (a render target or shader image: COMPRESSIBLE or IMAGE, which sparse_sampled leaves out): on the Switch only
// its mapped 64 KB pages have memory. Mario Kart World 1.8.0 makes ten of them after its first frames (16384x16384 R8, 8192x8192 RG16 / R16 terrain render targets, kartnative's
// note: 8-26 MB mapped each), 3.4 GB as dense images. A residency image from level 0 (the game renders into it), its tiles bound behind the mapped pages and nothing uploaded (sparse_bind)
static int sparse_gpu(const tex_t *t, const vka_fmt *f) {
    const nvn_texdesc *d = &t->d;
    return t->mem && t->pool && (d->flags & NVN_TEXTURE_FLAGS_SPARSE) && (d->flags & (NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE)) && pool_sparse(t->pool) && d->samples <= 1
        && f->kind < 3 && (d->target == NVN_TEXTURE_TARGET_2D || d->target == NVN_TEXTURE_TARGET_2D_ARRAY) && !(d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET));
}
static int sparse_levels_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_SPARSE_LEVELS"); on = !e || atoi(e) != 0; } return on; }
static void sub_range(const nvn_texdesc *d, const nvn_texlayout *L, uint32_t lv, uint32_t ly, uint64_t *off, uint64_t *len) {   // level lv of layer ly in the storage
    uint32_t n = d->levels ? d->levels : 1;
    uint64_t o = nvn_tex_level_offset(d, lv), e = lv + 1 < n ? nvn_tex_level_offset(d, lv + 1) : L->layer_size;
    *off = (uint64_t)ly * L->layer_size + o; *len = e > o ? e - o : 0;
}
// The finest level with a mapped page in any layer (the image's base); the coarsest level when nothing is mapped. 3D textures keep every level (their depth halves with the level too).
// *vmin: the finest level from which every level of every layer is wholly mapped (the coarsest when none is), where views start (nvn_mtl.m sparse_view: the translator drops
// TEX's level-of-detail clamp and residency predicate, so a game that clamps its samples to the mapped levels would read the unmapped tiles of a partly mapped level as zeros)
static uint32_t sparse_base(const void *pool, const uint8_t *mem, const nvn_texdesc *d, const nvn_texlayout *L, uint32_t *vmin) {
    uint32_t n = d->levels ? d->levels : 1, layers = L->layers ? L->layers : 1, b = n - 1, r = n;
    if (vmin) *vmin = 0;
    if (d->target == NVN_TEXTURE_TARGET_3D || !sparse_levels_on()) return 0;
    for (uint32_t lv = 0; lv + 1 < n && b == n - 1; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) { uint64_t o, l; sub_range(d, L, lv, ly, &o, &l); if (l && nvn_sparse_any(pool, (uint64_t)(uintptr_t)mem + o, l)) { b = lv; break; } }
    for (int full = 1; r > b && full; ) {
        for (uint32_t ly = 0; ly < layers && full; ly++) { uint64_t o, l; sub_range(d, L, r - 1, ly, &o, &l); full = !l || nvn_sparse_mapped(pool, (uint64_t)(uintptr_t)mem + o, l); }
        if (full) r--;
    }
    if (vmin) *vmin = r < n ? r : n - 1;
    return b;
}
// A sparse residency image (vka_sparse.c) instead of a dense one: a sampled sparse pool texture, 2D or 2D array, single-sampled, with NVN tiled levels from base on, whose dense
// image from base would take DM_VK_SPARSE_RES_MB (default 32) or more; or a GPU-written one (sparse_gpu) from level 0. Smaller ones stay dense (the tiles' bookkeeping and binds cost more than they save)
static int res_candidate(const tex_t *t, const vka_fmt *f, uint32_t base) {
    const nvn_texdesc *d = &t->d; uint32_t tw, th, td;
    if (!vks_on() || !(sparse_sampled(t, f) || (base == 0 && sparse_gpu(t, f))) || (d->target != NVN_TEXTURE_TARGET_2D && d->target != NVN_TEXTURE_TARGET_2D_ARRAY) || d->samples > 1) return 0;
    int ntl = nvn_tex_sparse_tiles(d, &tw, &th, &td);
    if (ntl <= (int)base || td != 1) return 0;
    // DEF-A A5: from a coarser start (base > 0) with one tiled level or none left (ntl - base <= 1), a residency image is the packed mip tail alone: the image creation
    // then refused it ("no sparse residency … NVN tiled levels N from N") after the address space was spent finding that out. The capped dense image instead (img_create)
    // DEF-B M1: from any base (vka_sparse_rule.h); img_create_ cuts the count again at the driver's mip tail, the path A5 missed
    if (!vks_rule_worth(vks_rule_tiled(ntl - (int)base, UINT32_MAX, UINT32_MAX))) return 0;
    uint64_t lo = nvn_tex_level_offset(d, base), ly = t->L.layer_size > lo ? t->L.layer_size - lo : 0;
    return (double)ly * (t->L.layers ? t->L.layers : 1) >= VKA_ENVF("DM_VK_SPARSE_RES_MB", 32.0) * 1048576.0;
}
static vka_img *img_create_(const tex_t *t, const vka_fmt *f, uint32_t base, int res, int *why, uint64_t *need);
// A sparse texture with no residency image (its format has no sparse residency, or the residency image was refused) is a dense image from base: Mario Kart World's 8192x8192 x68
// terrain arrays are 1.45 GB of ASTC 8x8 and 6.08 GB of BC6H each that way, of which the game maps 3-12%. The Adreno 840 gives sparse residency to no block-compressed format
// (probe 2026-11-03: vkGetPhysicalDeviceSparseImageFormatProperties returns no properties for any BC, ETC2 or ASTC format, with any usage, flags or format list; RGBA8 and
// RGBA16F have 128x128 / 128x64 tiles), and an uncompressed residency image would take 16x (ASTC 8x8 to RGBA8) or 8x (BC6H to RGBA16F) the bytes of each mapped tile and more
// sparse address space than the device has (4 GiB). So a dense image of a sparse texture starts at the finest level from base whose levels take at most DM_VK_SPARSE_DENSE_MB
// (default 128; NVN storage bytes, which the Vulkan image's size is close to; 0: no cap): its finer levels are left out and sampled from that level, as for the address space (bfloor). A platform limit, logged
static uint64_t dense_bytes(const nvn_texdesc *d, const nvn_texlayout *L, uint32_t b) {
    uint64_t lo = nvn_tex_level_offset(d, b); return (L->layer_size > lo ? L->layer_size - lo : 0) * (L->layers ? L->layers : 1);
}
static uint32_t dense_floor(const nvn_texdesc *d, const nvn_texlayout *L, uint32_t b) {
    double cap = VKA_ENVF("DM_VK_SPARSE_DENSE_MB", 128.0) * 1048576.0; uint32_t n = d->levels ? d->levels : 1;
    if (cap <= 0 || d->target == NVN_TEXTURE_TARGET_3D || !sparse_levels_on()) return b;
    while (b + 1 < n && (double)dense_bytes(d, L, b) > cap) b++;
    return b;
}
// The image of texture t from level base: a sparse residency image when it is one (res_candidate). One that does not fit the sparse address space starts at a coarser level
// (bfloor: its finer levels are left out, sampled from the coarser one; a platform limit, logged), down to where it is no candidate any more, then dense from there
static vka_img *img_create(const tex_t *t, const vka_fmt *f, uint32_t base) {
    uint32_t b = base; uint64_t need = 0; int wlast = 0, tail = 0;   // (the address space the last finer level asked for and did not get: once that much is free, a finer start is tried again, sparse_refresh)
    for (; res_candidate(t, f, b); b++) {
        int why = 0; vka_img *im = img_create_(t, f, b, 1, &why, &need); wlast = why; tail |= why == 4;
        if (im) {
            im->bfloor = b > base ? b : 0; im->bneed = need;   // (0: nothing left out; a later rebase may go finer)
            if (b > base) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) { char st[256]; vks_stats(st, sizeof st);
                VRED("sparse texture serial %llu %ux%u layers %u format %#x: levels %u-%u left out, the sparse address space is full (%s)", (unsigned long long)t->serial, t->d.width, t->d.height,
                     im->layers, t->d.format, base, b - 1, st); } }
            return im;
        }
        if (why != 1 || !sparse_sampled(t, f)) { b = base; break; }   // refused for another reason (3: the format has no sparse residency at this shape), or a GPU-written one (drawn into at level 0: no coarser start): dense from base
    }
    uint32_t bd = sparse_sampled(t, f) ? dense_floor(&t->d, &t->L, b) : b;   // (at most DM_VK_SPARSE_DENSE_MB from there)
    { uint32_t tw, th, td; int ntl;   // DEF-A A5: res_candidate's tail rule took this one dense
      if (b > 0 && vks_on() && (sparse_sampled(t, f) || sparse_gpu(t, f)) && (ntl = nvn_tex_sparse_tiles(&t->d, &tw, &th, &td)) > (int)b - 1 && ntl - (int)b <= 1) {
          static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)
              VRED("sparse texture serial %llu %ux%u layers %u format %#x: %d tiled level(s) from level %u, no residency image for a mip tail; dense from level %u",
                   (unsigned long long)t->serial, t->d.width, t->d.height, t->L.layers, t->d.format, ntl - (int)b, b, bd); } }
    if (bd > b) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)
        VRED("sparse texture serial %llu %ux%u layers %u format %#x: no residency image; dense from level %u (levels %u-%u left out: %.0f MiB from level %u, %.0f MiB from level %u, DM_VK_SPARSE_DENSE_MB)",
             (unsigned long long)t->serial, t->d.width, t->d.height, t->L.layers, t->d.format, bd, b, bd - 1, dense_bytes(&t->d, &t->L, b) / 1048576.0, b, dense_bytes(&t->d, &t->L, bd) / 1048576.0, bd); }
    if (tail) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)   // DEF-B M1: the driver's mip tail took the residency image (img_create_, why 4)
        VRED("sparse texture serial %llu %ux%u layers %u format %#x: dense from level %u (mip tail only in the driver's residency image)", (unsigned long long)t->serial, t->d.width, t->d.height, t->L.layers, t->d.format, bd); }
    int capped = bd > b; b = bd;
    vka_img *im = img_create_(t, f, b, 0, NULL, NULL);
    // dcap only when residency is not to be tried again (a transient refusal, 2, retries it at the next finer start: sparse_refresh does not clamp it)
    if (im) { im->bfloor = b > base ? b : 0; im->bneed = need; im->dcap = (uint8_t)(capped && wlast != 2); }
    if (im && b > base && !capped) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)
        VRED("sparse texture serial %llu %ux%u format %#x: dense from level %u (levels %u-%u left out: the sparse address space is full)", (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, b, base, b - 1); }
    return im;
}
// res: a sparse residency image; *why (with res, on NULL): 1 = the sparse address space is full, 2 = refused otherwise (a dense one may be made), 3 = the format has no sparse
// residency at this shape (a dense one may be made)
static vka_img *img_create_(const tex_t *t, const vka_fmt *f, uint32_t base, int res, int *why, uint64_t *need) {
    const nvn_texdesc *d = &t->d;
    if (d->target == NVN_TEXTURE_TARGET_BUFFER) { VRED_ONCE("texture buffers are not images yet (first: serial %llu)", (unsigned long long)t->serial); return NULL; }
    vka_img *im = calloc(1, sizeof *im);
    im->serial = t->serial; im->mem = t->mem; im->d = *d; im->L = t->L; im->f = *f; im->refs = 1;
    im->last_frame = vka_frame();
    im->last_fence = vka_fence_last();
    int is3d = d->target == NVN_TEXTURE_TARGET_3D, is1d = d->target == NVN_TEXTURE_TARGET_1D || d->target == NVN_TEXTURE_TARGET_1D_ARRAY;
    im->w = d->width ? d->width : 1; im->h = is1d ? 1 : d->height ? d->height : 1; im->depth = is3d ? (d->depth ? d->depth : 1) : 1;
    uint32_t vstride = 0;
    int is_vid = dm_codec_is_video_mem(im->mem, im->L.size, &vstride);
    if (is_vid) {
        im->is_video = 1;
        im->d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
        if (!im->d.stride) im->d.stride = vstride ? vstride : 7680;
        VLOG("video texture serial %llu %ux%u: mem=%p size=%llu is_vid=%d vstride=%u flags=%#x",
             (unsigned long long)im->serial, im->w, im->h, (const void *)im->mem, (unsigned long long)im->L.size, is_vid, im->d.stride, im->d.flags);
    }
    if (t->pool && pool_sparse(t->pool)) im->vpool = t->pool;
    im->pool = t->pool; im->pfin = nvn_pool_fin(); im->pgen = nvn_pool_live(t->pool, NULL, NULL);   // (the count first: a pool event in between is seen at the next check)
    // 1D and 1D-array textures are one-row 2D / 2D-array images, as nvn_mtl.m makes them: the translator declares every such read as a 2D one (no Dim1D in any DKB module),
    // and Vulkan has no 2D view of a 1D image, so a 1D image read as unbound
    im->layers = is3d ? 1 : t->L.layers ? t->L.layers : 1; im->levels = d->levels ? d->levels : 1; im->samples = d->samples > 1 ? (uint32_t)d->samples : 1;
    if (base >= im->levels || is3d) base = 0;
    im->base = base; im->levels -= base; im->w = im->w >> base ? im->w >> base : 1; im->h = im->h >> base ? im->h >> base : 1;
    im->aspect = aspect_of(f->kind);
    VkFormatFeatureFlags ff = feats(f->vk);
    VkImageUsageFlags u = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((ff & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) && !compressed(f)) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (ff & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((ff & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && (d->flags & NVN_TEXTURE_FLAGS_IMAGE)) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    // Views in another format: only an 8-bit / BC / ASTC UNORM image as its sRGB twin (NVN sRGB formats are stored as UNORM, and UNORM textures have sRGB views; the
    // only reinterpretation DKB's level makes). A two-entry format list instead of a bare MUTABLE_FORMAT keeps Adreno's UBWC compression on the image; every other image
    // takes views of its own format only
    // DM_VK_UBWC=0: every colour image MUTABLE_FORMAT without a list, as before (any view format; no UBWC on Adreno)
    int ubwc = VKA_ENV("DM_VK_UBWC", 1);   // live: images made from now on
    VkFormat alt = f->kind == 0 && srgb_twin(f->vk) != f->vk ? srgb_twin(f->vk) :
                   f->kind == 0 && raw_unorm_twin(f->vk) != f->vk ? raw_unorm_twin(f->vk) : VK_FORMAT_UNDEFINED;
    im->fl = (vkfl){0};
    if (ubwc && f->kind <= 2) { VkFormat x[VKFL_MAX]; pthread_mutex_lock(&g_vlmu); im->fl.nx = vl_formats(f->vk, im->w, im->h, (d->flags & NVN_TEXTURE_FLAGS_IMAGE) != 0, x, VL_PER_IMAGE); pthread_mutex_unlock(&g_vlmu); for (int k = 0; k < im->fl.nx; k++) im->fl.x[k] = (uint32_t)x[k]; }   // learned view formats
    if (ubwc) im->fl.alt = (uint32_t)alt; else im->fl.any = f->kind <= 2;
    uint32_t fls[2 + VKFL_MAX]; int nfl = ubwc ? vkfl_entries(&im->fl, (uint32_t)f->vk, fls) : 0;   // (own format first, no UNDEFINED entry)
    VkImageFormatListCreateInfo fli = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, .viewFormatCount = (uint32_t)nfl, .pViewFormats = (const VkFormat *)fls};
    VkImageCreateFlags fl = nfl || im->fl.any ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    // A texture with image intent whose own format has no storage use (RGB9E5, R11G11B10 on some drivers) but a listed view format has (R32_UINT): storage use through
    // that view (EXTENDED_USAGE); views in formats without it leave storage out (vka_view)
    if (!(u & VK_IMAGE_USAGE_STORAGE_BIT) && (d->flags & NVN_TEXTURE_FLAGS_IMAGE) && ubwc && f->kind <= 2)
        for (int k = 0; k < im->fl.nx; k++) if (feats((VkFormat)im->fl.x[k]) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) { u |= VK_IMAGE_USAGE_STORAGE_BIT; fl |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT; break; }
    if (!res && !is3d && !is1d && im->w == im->h && im->layers >= 6 && im->layers % 6 == 0 && im->samples == 1) fl |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    uint32_t rtw = 0, rth = 0, rtd = 0; int ntl = res ? nvn_tex_sparse_tiles(d, &rtw, &rth, &rtd) : 0;
    if (res) {   // the format takes sparse residency at this shape, with the usage it would have (storage use dropped: sampled sparse textures have none)
        VkImageFormatProperties sp = {0}; uint32_t nsp = 0;
        VkImageCreateFlags sfl = fl | VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        int gpu = !sparse_sampled(t, f);   // (sparse_gpu: drawn into, so its attachment and storage use stay, or no residency image)
        if (!gpu) u &= ~(VkImageUsageFlags)VK_IMAGE_USAGE_STORAGE_BIT;
        VkResult r1 = vk.vkGetPhysicalDeviceImageFormatProperties(V.pd, f->vk, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, u, sfl, &sp), r2 = r1;
        if (r1 && !gpu) { u &= ~(VkImageUsageFlags)VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; r2 = vk.vkGetPhysicalDeviceImageFormatProperties(V.pd, f->vk, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, u, sfl, &sp); }
        if (!r2 && sp.maxArrayLayers >= im->layers && sp.maxMipLevels >= im->levels)
            vk.vkGetPhysicalDeviceSparseImageFormatProperties(V.pd, f->vk, VK_IMAGE_TYPE_2D, VK_SAMPLE_COUNT_1_BIT, u, VK_IMAGE_TILING_OPTIMAL, &nsp, NULL);
        if (!nsp || ntl <= (int)base) {   // logged once per VkFormat (up to 8 formats), with what refused it
            static _Atomic int seen[8]; int k = 0; for (; k < 8; k++) { int e = 0; if (atomic_compare_exchange_strong(&seen[k], &e, (int)f->vk) || e == (int)f->vk) break; }
            static _Atomic int logged[8]; if (k < 8 && !atomic_exchange(&logged[k], 1))
                VRED("VkFormat %d (serial %llu): no sparse residency at %ux%u x%u levels %u: format query %d/%d (layers %u levels %u), %u sparse format properties, usage %#x, flags %#x%s, NVN tiled levels %d from %u: dense images instead",
                     f->vk, (unsigned long long)t->serial, im->w, im->h, im->layers, im->levels, r1, r2, sp.maxArrayLayers, sp.maxMipLevels, nsp, u, sfl, nfl ? " (format list)" : "", ntl, base);
            *why = 3; free(im); return NULL; }
        fl = sfl;
    }
    // A 3D texture is drawn into slice by slice (NVN render target views of its slices, or all of them layered): 2D / 2D-array views of slices need this (Vulkan 1.1 maintenance1)
    if (is3d && (u & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) fl |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    // Zero-shared images (below): a large GPU-content image the caller makes (g_zwant: vka_tex_get, its content ST_ZERO) is made to alias the zeroed memory of its create info
    int zs = g_zwant && VKA_ENV("DM_VK_ZSHARE", 1) && vkz_candidate(t->L.size, (uint64_t)(VKA_ENVF("DM_VK_ZSHARE_MB", 4.0) * 1048576.0),
                                                                    vkz_max(f->kind >= 3, V.driver_id == VK_DRIVER_ID_MESA_TURNIP, (int64_t)VKA_ENVF("DM_VK_ZSHARE_MAX_MB", -1.0)), res, im->samples, is3d, compressed(f),
                                                                    (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_DISPLAY)) != 0);
    if (zs) fl |= VK_IMAGE_CREATE_ALIAS_BIT;
    if (g_rswant) { im->w = vkrs_dim(im->w, vka_rs_q); im->h = vkrs_dim(im->h, vka_rs_q); im->rsc = 1; zs = 0; fl &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_ALIAS_BIT; }   // PEANUTS: a scaled render target (vka_resscale.inc): its format list above is the texture's own size's, so it shares as before
    VkImageType it = is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    VkImageFormatProperties ip;
    for (int k = 0; k < 3 && vk.vkGetPhysicalDeviceImageFormatProperties(V.pd, f->vk, it, VK_IMAGE_TILING_OPTIMAL, u, fl, &ip); k++)
        u &= k == 0 ? ~(VkImageUsageFlags)VK_IMAGE_USAGE_STORAGE_BIT : ~(VkImageUsageFlags)(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    im->usage = u; im->cflags = fl; im->nvf = (uint32_t)nfl; memcpy(im->vf, fls, sizeof im->vf);   // (fls: 2 + VKFL_MAX entries, as vf)
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = nfl ? &fli : NULL, .flags = fl, .imageType = it, .format = f->vk, .extent = {im->w, im->h, im->depth}, .mipLevels = im->levels,
        .arrayLayers = im->layers, .samples = (VkSampleCountFlagBits)im->samples, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = u, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VkResult r = vk.vkCreateImage(V.dev, &ci, NULL, &im->img);
    if (r && res) { VRED_ONCE("sparse residency image of serial %llu: vkCreateImage %d: dense images instead", (unsigned long long)t->serial, r); *why = 2; free(im); return NULL; }
    if (res) {   // DEF-B M1: the levels left to bind tile by tile once the driver's mip tail is counted (vka_sparse_rule.h): one or none, no residency image
        uint32_t mt0 = vks_mtfl(im->img, im->levels), tl = vks_rule_tiled(ntl - (int)base, mt0, im->levels);
        if (!vks_rule_worth(tl)) {
            static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)
                VRED("sparse texture serial %llu %ux%u layers %u format %#x: %u levels by tile from level %u (NVN tiled %d, driver mip tail from %u): no residency image",
                     (unsigned long long)t->serial, im->w, im->h, im->layers, d->format, tl, base, ntl - (int)base, mt0);
            vk.vkDestroyImage(V.dev, im->img, NULL); free(im); *why = 4; return NULL; }
    }
    if (r) { VRED("texture serial %llu %ux%ux%u format %#x (VkFormat %d) levels %u layers %u samples %u: vkCreateImage %d", (unsigned long long)t->serial, im->w, im->h, im->depth, d->format, f->vk, im->levels, im->layers, im->samples, r); free(im); return NULL; }
    VkMemoryRequirements mr; vk.vkGetImageMemoryRequirements(V.dev, im->img, &mr);
    uint32_t mt = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0); if (mt == UINT32_MAX) mt = vka_mem_type(mr.memoryTypeBits, 0, 0);
    if (res) {   // no memory of its own: tiles bound as the page table maps them (vks_tile), the rest now (vks_new)
        int ok = mt != UINT32_MAX && mr.alignment && 0x10000 % mr.alignment == 0;
        if (ok && !vks_va_take(mr.size)) { vk.vkDestroyImage(V.dev, im->img, NULL); free(im); *why = 1; *need = mr.size; return NULL; }
        if (ok && !(im->rs = vks_new(im->img, mt, im->w, im->h, im->levels, im->layers, rtw, rth, (uint32_t)ntl - base))) { vks_va_give(mr.size); ok = 0; }
        else if (!ok) VRED_ONCE("sparse residency image of serial %llu: memory alignment %llu, type %u: dense images instead", (unsigned long long)t->serial, (unsigned long long)mr.alignment, mt);
        if (!ok) { vk.vkDestroyImage(V.dev, im->img, NULL); free(im); *why = 2; return NULL; }
        im->va = mr.size; im->rs_tw = rtw; im->rs_th = rth; im->bytes = 0;
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32) { char st[256]; vks_stats(st, sizeof st);
            VLOG("sparse residency image: serial %llu %ux%u layers %u levels %u+%u format %#x, tiles %ux%u, %u levels by tile, %.0f MiB of address space (%s)", (unsigned long long)t->serial, im->w, im->h,
                 im->layers, base, im->levels, d->format, rtw, rth, vks_tiled(im->rs), mr.size / 1048576.0, st); }
        return im;
    }
    int fresh = 0;
    if (zs && mt != UINT32_MAX) {   // the key: the whole create info (ALIAS_BIT in its flags), the format list, the memory type and requirements (images that may alias consistently)
        struct { VkImageCreateFlags fl; VkFormat f; VkImageType it; uint32_t w, h, dp, lv, ly, sm; VkImageUsageFlags u; uint32_t mt, nfl; VkFormat fls[6]; VkDeviceSize size, al; } k;
        memset(&k, 0, sizeof k);
        k.fl = fl; k.f = f->vk; k.it = it; k.w = im->w; k.h = im->h; k.dp = im->depth; k.lv = im->levels; k.ly = im->layers; k.sm = im->samples; k.u = u; k.mt = mt; k.size = mr.size; k.al = mr.alignment;
        if (ci.pNext) { k.nfl = (uint32_t)nfl; memcpy(k.fls, fls, (size_t)nfl * sizeof *fls); }
        if ((r = vka_imem_bind_zero(im->img, mt, &mr, &k, (uint32_t)sizeof k, &im->m, &fresh))) zs = 0;   // (refused: the image's own memory, as before)
        else if (!im->m.z) zs = 0;   // (the table had no room: the allocation is its own)
    } else zs = 0;
    if (!im->m.dm && (r = vka_imem_bind(im->img, mt, &mr, &im->m))) {   // a run of a shared block, or a dedicated allocation (vka_imgmem.c)
        VRED("texture serial %llu: %llu bytes of image memory not allocated (%d; %.0f MiB in %d images, %llu image allocations, at most %u allocations)", (unsigned long long)t->serial,
             (unsigned long long)mr.size, r, g_img_bytes / 1048576.0, g_nlive, (unsigned long long)vka_imem_allocations(), V.props.limits.maxMemoryAllocationCount);
        vk.vkDestroyImage(V.dev, im->img, NULL); free(im); return NULL;
    }
    if (zs) {   // its bytes are the shared allocation's, counted once (vka_tex_mem)
        im->bytes = 0; if (fresh) vka_mem_grew(mr.size);
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32)
            VLOG("zero-shared image: texture serial %llu %ux%u layers %u levels %u format %#x flags %#x: %.1f MiB of zeroed memory %s (memory of its own at its first write)", (unsigned long long)t->serial,
                 im->w, im->h, im->layers, im->levels, d->format, d->flags, mr.size / 1048576.0, fresh ? "made for its create info" : "shared with images of the same create info");
    } else { im->bytes = mr.size; g_img_bytes += mr.size; vka_mem_grew(mr.size); }
    g_img_made_n++; g_img_made_b += im->bytes ? im->bytes : fresh ? mr.size : 0;   // (a zero-shared image's bytes are the shared allocation's: counted once, when it is made)
    if (mr.size >= (VkDeviceSize)(VKA_ENVF("DM_VK_BIGIMG_MB", 64.0) * 1048576.0)) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32)   // large images, for memory walls
        VLOG("large image: texture serial %llu %ux%ux%u layers %u levels %u (base %u) samples %u format %#x target %d flags %#x: %.1f MiB of image memory (storage %.1f MiB at %p, pool flags %#x)",
             (unsigned long long)t->serial, im->w, im->h, im->depth, im->layers, im->levels, im->base, im->samples, t->d.format, t->d.target, t->d.flags, mr.size / 1048576.0,
             t->L.size / 1048576.0, (void *)t->mem, pool_flags(t->pool)); }
    { VkBuffer sb; VkDeviceSize so;   // could the image be bound on its storage's own pool memory (HANDOFF "pool-aliased images")? Measured only (vka_tex_alias_stats)
      im->pool_fit = t->mem && V.guest_type < 32 && (mr.memoryTypeBits >> V.guest_type & 1) && mr.size <= t->L.size && vka_addr((uintptr_t)t->mem, t->L.size ? t->L.size : 1, &sb, &so, NULL)
                     && mr.alignment && so % mr.alignment == 0; }
    if ((u & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) && im->w >= 1024 && im->levels == 1 && im->layers == 1) { static int n; if (n++ < 6)   // UBWC shows as room for its metadata
        VLOG("target %ux%u VkFormat %d%s: %llu bytes (%.2f a texel)", im->w, im->h, f->vk, nfl ? " (format list)" : fl ? " (mutable)" : "", (unsigned long long)mr.size, (double)mr.size / ((double)im->w * im->h)); }
    return im;
}

// Where a new image's content comes from (nvn_mtl.m tex_mtl_, tex_from_storage, tex_cpu_content, tex_init_fill, tex_linear). On the Switch a texture is its storage: the GPU reads
// what the pool holds, whoever wrote it. The replay keeps images in memory of their own, so content the CPU put into the storage is copied in:
//   ST_TRACK: uploaded now and again whenever the CPU writes its pages (write-protected after each upload, nvn_dirty.c; vka_tex_prepare re-uploads at the next submission):
//     a packaged layout (BNTX assets: the game loads the file into the pool and sets the layout; only compressed formats used to be uploaded, so every uncompressed asset
//     texture, font sheets among them, read zeros: Donkey Kong Bananza's menus had their panels but no text), CPU-written ones (WriteTexels, packaged data), linear textures in a
//     pool the CPU can write (Metal makes those on the pool buffer itself: SMBW's glyph cache, rasterized into an R8 linear texture by the CPU), and block-compressed textures
//     whose storage holds data at their first use (the GPU cannot render into them)
//   ST_FILL: uploaded once: what a CPU_NO_ACCESS or CPU_UNCACHED pool, or a range the CPU flushed before the first use, holds (the CPU cannot or did not say it would write it again)
//   ST_ZERO: GPU content (render targets, copy destinations): cleared
// The GPU writing an image (gpu_owned) ends its tracking, as on Metal: its content is the GPU's from then on. DM_VK_TEX_TRACK=0 uploads ST_TRACK textures once (no write protection)
enum { ST_ZERO, ST_FILL, ST_TRACK, ST_SPARSE };
int nvn_flushed(const void *p, uint64_t n);   // hle_nvn.c
static int mem_any(const uint8_t *p, uint64_t n) { uint64_t i = 0, v; for (; i + 8 <= n; i += 8) { memcpy(&v, p + i, 8); if (v) return 1; } for (; i < n; i++) if (p[i]) return 1; return 0; }
static uint64_t g_st_up[4], g_reup;
// Time and bytes of uploads from guest memory (deswizzle / row copy into scratch and the copy commands), on the replay thread: the [longframe] line's "texture uploads ... MB / ms"
// (hle_nvn.c mtl_upload_ns_take, mtl_upload_bytes; stubs that said 0 until 2026-11-03)
static _Atomic uint64_t g_up_ns, g_up_bytes;
// EVOLVED: 284-fix1 M7 — the "[m] upload:" counters (vka_m7_upload_line, below upload())
static __thread uint64_t t_up_dec, t_up_cpy, t_up_rec;
static struct { uint64_t n, bytes, ns, dec, cpy, rec; } g_m7u[2][2][2]; static struct { uint64_t serial, bytes, ns; int rec, re, batch; } g_m7u_worst; static pthread_mutex_t g_m7u_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_m7p_n, g_m7p_bytes, g_m7p_ns;   // (the partial re-uploads over 2 MB: no split)
static uint64_t g_upl_long, g_upl_worst_ns, g_upl_worst_serial, g_upl_worst_bytes;   // EVOLVED: 283 phase 3.3 (the recording thread's own: no lock)
void vka_tex_upload_line(double frames) {   // every 300 frames (vka_exec.c), always
    VLOG("uploads in recording: %llu over 2 ms in the window (%.2f a frame); worst %.1f ms, texture serial %llu, %.1f MB (moving them out of the recording: not in 283, see NOTAS_283.md)",
         (unsigned long long)g_upl_long, frames > 0 ? g_upl_long / frames : 0.0, g_upl_worst_ns / 1e6, (unsigned long long)g_upl_worst_serial, g_upl_worst_bytes / 1048576.0);
    g_upl_long = g_upl_worst_ns = g_upl_worst_serial = g_upl_worst_bytes = 0;
}
uint64_t mtl_upload_ns_take(void) { return atomic_exchange(&g_up_ns, 0); }
uint64_t mtl_upload_bytes(void) { return atomic_load(&g_up_bytes); }
// New images (vka_tex_get: the search for one to share, the cache's prune, the image, its memory and its first content, the uploads above included), cumulative: the
// [longframe] line's "new images" (vka_perf.c mtl_frame_extra), which tells a frame of many first texture uses from one of slow uploads
static _Atomic uint64_t g_new_ns, g_new_n;
void vka_tex_new_stats(uint64_t *n, uint64_t *ns) { *n = atomic_load_explicit(&g_new_n, memory_order_relaxed); *ns = atomic_load_explicit(&g_new_ns, memory_order_relaxed); }
// mem_any over guest storage: pages the guest has not mapped are skipped (inaccessible; they read as zeros: unmapped_content)
static int mem_any_mapped(const uint8_t *c, const tex_t *t) {
    if (c != t->mem || !dm_guest_unmapped((uintptr_t)c, t->L.size)) return mem_any(c, t->L.size);
    for (uintptr_t p = (uintptr_t)c, e = p + t->L.size; p < e; ) {
        uintptr_t q = (p & ~(uintptr_t)0xFFF) + 0x1000; if (q > e) q = e;
        uint8_t pg[0x1000];   // copied, not read in place: the guest may unmap the page after the check (dm_guest_read_mapped)
        if (!dm_guest_unmapped(p, 1) && (dm_guest_read_mapped(pg, p, q - p), mem_any(pg, q - p))) return 1;
        p = q;
    }
    return 0;
}
// Switch 2 (NVN2) memory is coherent: the driver's FlushMappedRange / FlushTexels are bare returns, so the GPU reads what the CPU stored, flushed or not. A texture whose first
// use is a sample (a texture ID written into the sampled table: write_tex / id_view, g_first_sampled) that the GPU has not written holds what its storage holds, whatever its
// format. So on NVN2 an uncompressed texture in a pool the CPU can write is taken from its storage (tracked: re-uploaded when the CPU writes its pages, flushed or uncached pools
// too) when its first use is a sample, unless an image the GPU drew into already lies over the same storage (a render target sampled through another texture object keeps the GPU's
// content; one drawn only later is not seen here, and its draw ends the tracking: gpu_owned). Storage still all zero is tracked too: a later texture object of the same shape over a
// reused slot shares this image (same_shape) and never has a first use of its own, so the CPU's later fill must reach it through the tracking. The sampled table's descriptors are
// written for every dirty registered ID at each submission (vka_tex_prepare → write_tex), so a render target registered for sampling counts as sampled first when its draw comes later:
// its stale storage is uploaded (what the Switch shows too) until its first draw makes it GPU content.
// Mario Kart World stores its terrain tiles (260x260 R16 height, RG8 material, RGBA8 and R11G11B10F colour, 68x68 RGBA16; MINIMAL_LAYOUT, one CPU_CACHED | GPU_CACHED pool,
// flags 0x24) into reused slots before nvnTextureInitialize and never flushes them: as zero images its ground beside the roads came out flat and untextured. A texture first used
// as an attachment, a copy destination or a shader image stays GPU content. The rule and the finding follow kartnative (pahorema/kartnative, MIT: "Switch 2: uncompressed storage
// the CPU wrote before a texture's first sample", nvn_mtl.m tex_cpu_content). DM_VK_STORAGE_FIRST_USE=0 turns it off (to measure it)
static _Thread_local int g_first_sampled;
static int img_pool_dead(vka_img *im);
static int gpu_image_over(const uint8_t *mem) {   // caller holds g_tmu; images of finalized pools do not count (a new pool may lie at the same address)
    int k; for (vka_img *im = mem ? live_first(mem, &k) : NULL; im; im = live_next(im, mem, &k)) if (im->mem == mem && im->gpu_owned && !img_pool_dead(im)) return 1;
    return 0;
}
static int nvn2_sampled_content(const tex_t *t, const vka_fmt *f, unsigned pf, int sampled) {
    static int on = -1; if (on < 0) on = VKA_ENV("DM_VK_STORAGE_FIRST_USE", 1) != 0 && vka_nvn2();   // (vka_nvn2: captures too)
    const nvn_texdesc *d = &t->d;
    if (!on || !sampled || !t->pool || t->has_layout || compressed(f) || f->kind >= 3) return 0;
    if (pf & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL)) return 0;
    if (d->flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_SPARSE)) return 0;
    return !gpu_image_over(t->mem);
}
static uint64_t g_nvn2_first[2];   // textures taken from their storage at a first sample (nvn2_sampled_content): [0] with data, [1] storage all zero (tracked from zeros)
static int storage_mode(const tex_t *t, const uint8_t *c, const vka_fmt *f, int cpuw, int sampled) {   // c: the storage's content as the GPU will see it (t->mem or gw_content's copy)
    const nvn_texdesc *d = &t->d;
    if (!t->mem || d->samples > 1 || f->kind >= 3 || d->target == NVN_TEXTURE_TARGET_BUFFER) return ST_ZERO;
    // A sparse virtual pool's texture (nvn_mtl.m tex_from_storage): a sampled one holds what the CPU wrote into the physical pages mapped behind it (streamed textures), read
    // through the page table and uploaded again when its mappings or those pages change (ST_SPARSE); render targets and images are GPU content. Its address is reserved, inaccessible
    // memory where nothing is mapped (no host alias on Android), so mem_any and the other checks below must not read it
    int sp = 0; unsigned pf = 0; if (t->pool && !nvn_pool_live(t->pool, &pf, &sp)) return ST_ZERO;   // a finalized pool: its memory may be unmapped (treg_dead)
    if (sp) return sparse_sampled(t, f) ? ST_SPARSE : ST_ZERO;
    int linear = (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) != 0, comp = compressed(f);
    int is_vid = t->mem && dm_codec_is_video_mem(t->mem, t->L.size, NULL);
    int want = ST_ZERO;
    if (cpuw || t->has_layout) want = ST_TRACK;
    else if (linear && t->pool) want = ST_TRACK;
    else if (is_vid) want = ST_TRACK;
    else if (comp && !(d->flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_SPARSE)) && mem_any_mapped(c, t)) want = ST_TRACK;
    else if (nvn2_sampled_content(t, f, pf, sampled)) {
        int any = mem_any_mapped(c, t); uint64_t k = g_nvn2_first[!any]++; want = ST_TRACK;
        if (any && k < 4) VLOG("texture serial %llu %ux%ux%u format %#x pool flags %#x: written by the CPU before its first use, a sample (NVN2): uploaded from its storage, re-uploaded when it changes (%llu so far, %llu more with empty storage)",
                               (unsigned long long)t->serial, d->width, d->height, d->depth, d->format, pf, (unsigned long long)k + 1, (unsigned long long)g_nvn2_first[1]);
    }
    // EVOLVED: 272 — moceure/BananaNative#549 with its review's guards: a pool behind it (t->pool), no GPU image over the storage (a render target's memory is GPU content),
    // no block-compressed format (comp: handled above), and no LINEAR / LINEAR_RENDER_TARGET texture (linear: tracked above when it has a pool)
    else if (DM_GAME_TEX_DIRTY_UPLOAD && sampled && t->pool && !comp && !linear && !(d->flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_SPARSE))
             && !(pf & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL)) && !gpu_image_over(t->mem)) want = ST_TRACK;
    else if (!(d->flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE) && t->pool && ((pf & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED)) || nvn_flushed(t->mem, t->L.size))
             && mem_any_mapped(c, t)) want = ST_FILL;
    // No later CPU writes to follow: a pool the CPU cannot access, a virtual pool (its pages are not the storage's), storage outside every tracked pool, or tracking off
    int trk = VKA_ENV("DM_VK_TEX_TRACK", 1) != 0;   // live: textures made from now on
    if (want == ST_TRACK && !is_vid && (!trk || (pf & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL)) || !nvn_dirty_span(t->mem, t->L.size))) want = ST_FILL;
    // Diagnostic DM_VK_ZEROLOG=<n>: the first n textures made as zero images whose storage holds data (virtual pools left out: their range may be reserved, inaccessible memory) (what they are, and whether their first use was a sample)
    { int zl = VKA_ENV("DM_VK_ZEROLOG", 0); static _Atomic int nz;
      if (zl > 0 && want == ST_ZERO && !(pf & NVN_MEMORY_POOL_FLAGS_VIRTUAL) && atomic_load(&nz) < zl && mem_any_mapped(c, t) && atomic_fetch_add(&nz, 1) < zl)
          VLOG("zero image over data: serial %llu %ux%ux%u levels %u format %#x target %d flags %#x pool flags %#x layout %d sampled %d cpuw %d gpu over %d",
               (unsigned long long)t->serial, d->width, d->height, d->depth, d->levels, d->format, d->target, d->flags, pf, t->has_layout, sampled, cpuw, gpu_image_over(t->mem)); }
    return want;
}
static uint64_t mem_hash(const uint8_t *p, uint64_t n) { uint64_t h = 1469598103934665603ull, v; uint64_t i = 0; for (; i + 8 <= n; i += 8) { memcpy(&v, p + i, 8); h = (h ^ v) * 1099511628211ull; } for (; i < n; i++) h = (h ^ p[i]) * 1099511628211ull; return h; }
// GPU writes into guest memory. On the Switch a texture is its storage, so a copy, fill or inline update into that memory (or a shader's store into a storage buffer over it)
// changes what the texture reads from then on, in GPU order. Here a texture is an image of its own, which the CPU uploads from the storage when the replay records its first use
// (or again after a CPU write the dirty tracker saw). A GPU write is not a CPU write: it does not fault, and the CPU sees its bytes only when the submission holding it completes.
// Donkey Kong Bananza streams textures that way (a buffer copy into the pool, then the first draw with the texture, in the same submission): the image got the bytes the storage held
// before the copy (an earlier texture's or zeros; ASTC blocks of another block size or all zero decode to NaN on the Adreno 840, so its lamps, rocks and signs rendered as black
// cores with white bloom), and kept them, since no fault ever came. So each GPU write is kept here, in recording order (seq), with its submission's fence:
//   - an upload reads the storage as the GPU will see it at that point: the copies, fills and inline updates not yet done are applied over a copy of the storage (gw_content);
//   - once a write's fence is done, the images over its range whose upload did not include it (gw_seen) are uploaded again (vka_tex_prepare): writes whose bytes the host cannot
//     know at recording (shader stores, texture → buffer copies), and images first used before the write
// Images whose content is the GPU's (gpu_owned: render targets, copy destinations) keep it, as for CPU writes
enum { GW_COPY, GW_FILL, GW_UPDATE, GW_OPAQUE };
typedef struct { uint64_t lo, hi, src, seq, fence; uint32_t kind, value; uint8_t *data; } gw_t;
static gw_t *g_gw; static int g_ngw, g_gwcap; static uint64_t g_gwseq = 1, g_gw_over, g_gw_late;
static void gw_add(int kind, uint64_t dst, uint64_t n, uint64_t src, uint32_t value, const void *data) {
    if (!n) return;
    vka_tbuf_wrote(dst, n);   // (images of buffer textures over it are copied again at their next use)
    pthread_mutex_lock(&g_tmu);
    if (g_ngw == g_gwcap) { g_gwcap = g_gwcap ? 2 * g_gwcap : 256; g_gw = realloc(g_gw, (size_t)g_gwcap * sizeof *g_gw); }
    if (kind == GW_OPAQUE)   // the same range again in this submission (a storage buffer bound by draw after draw): one entry, at the newest place
        for (int i = g_ngw - 1; i >= 0 && i >= g_ngw - 16 && !g_gw[i].fence; i--) if (g_gw[i].kind == GW_OPAQUE && g_gw[i].lo == dst && g_gw[i].hi == dst + n) {
            gw_t w = g_gw[i]; memmove(&g_gw[i], &g_gw[i + 1], (size_t)(g_ngw - 1 - i) * sizeof *g_gw); w.seq = g_gwseq++; g_gw[g_ngw - 1] = w; pthread_mutex_unlock(&g_tmu); return; }
    if (kind == GW_UPDATE)   // the same inline update range again in this submission (Splatoon Raiders' 1,550 occlusion queries: 11,010 updates to 7 ranges): overwrite in place
        for (int i = g_ngw - 1; i >= 0 && i >= g_ngw - 16 && !g_gw[i].fence; i--) {
            if (g_gw[i].kind == GW_COPY) break;
            if (g_gw[i].kind == GW_UPDATE && g_gw[i].lo == dst && g_gw[i].hi == dst + n && g_gw[i].data) {
                memcpy(g_gw[i].data, data, (size_t)n);
                gw_t w = g_gw[i]; memmove(&g_gw[i], &g_gw[i + 1], (size_t)(g_ngw - 1 - i) * sizeof *g_gw); w.seq = g_gwseq++; g_gw[g_ngw - 1] = w;
                pthread_mutex_unlock(&g_tmu); return;
            }
            if (g_gw[i].lo < dst + n && dst < g_gw[i].hi) break;
        }
    uint8_t *cp = NULL; if (kind == GW_UPDATE && (cp = malloc(n))) memcpy(cp, data, n); else if (kind == GW_UPDATE) kind = GW_OPAQUE;
    g_gw[g_ngw++] = (gw_t){dst, dst + n, src, g_gwseq++, 0, (uint32_t)kind, value, cp};
    pthread_mutex_unlock(&g_tmu);
}
void vka_tex_gw_copy(uint64_t src, uint64_t dst, uint64_t n) { gw_add(GW_COPY, dst, n, src, 0, NULL); }
void vka_tex_gw_fill(uint64_t dst, uint64_t n, uint32_t value) { gw_add(GW_FILL, dst, n, 0, value, NULL); }
void vka_tex_gw_update(uint64_t dst, uint64_t n, const void *data) { gw_add(GW_UPDATE, dst, n, 0, 0, data); }
void vka_tex_gw_opaque(uint64_t dst, uint64_t n) { gw_add(GW_OPAQUE, dst, n, 0, 0, NULL); }
// Stores through raw global memory (an address the shader loaded: dmsh_abi.h DMSH_GMEM_LOG_*) land where only the GPU knows: each draw or dispatch with such stores gets a write
// log of its own, read once its submission is done; its pools (or, in an older ABI's page-hash log, its pages) become writes of unknown bytes, done (the images over them are
// uploaded again). The log's format is the playing library's (vka_gml.h, vka_shader_lib_differs): each buffer holds either, each log is bound at its format's size
enum { GML_N = 256 };
static struct { vka_span s; uint64_t fence; int used; unsigned differs; } g_gml[GML_N]; static int g_gml_init; static uint64_t g_gml_pages, g_gml_full, g_gml_none;
int vka_tex_gml_take(VkDescriptorBufferInfo *bi) {   // 0 = no log free (the caller binds an unread one)
    unsigned differs = vka_shader_lib_differs(); uint32_t n = vka_gml_bytes(differs);
    pthread_mutex_lock(&g_tmu);
    if (!g_gml_init) { g_gml_init = 1; for (int i = 0; i < GML_N; i++) if (!vka_static(VKA_GML_MAX_BYTES, V.sb_align, &g_gml[i].s)) break; }
    for (int i = 0; i < GML_N; i++) if (!g_gml[i].used && g_gml[i].s.ptr) {
        g_gml[i].used = 1; g_gml[i].fence = 0; g_gml[i].differs = differs; memset(g_gml[i].s.ptr, 0, n);
        *bi = (VkDescriptorBufferInfo){g_gml[i].s.buf, g_gml[i].s.off, n}; pthread_mutex_unlock(&g_tmu); return 1; }
    g_gml_none++; pthread_mutex_unlock(&g_tmu);
    VRED_ONCE("more than %d raw global memory write logs in flight: stores of later draws are not followed into textures", GML_N);
    return 0;
}
static int img_by_mem(const void *a, const void *b) { uintptr_t x = (uintptr_t)(*(vka_img *const *)a)->mem, y = (uintptr_t)(*(vka_img *const *)b)->mem; return x < y ? -1 : x > y; }
static void gw_grow(void) { if (g_ngw == g_gwcap) { g_gwcap = g_gwcap ? 2 * g_gwcap : 256; g_gw = realloc(g_gw, (size_t)g_gwcap * sizeof *g_gw); } }
typedef struct { uint64_t fence, lo[DMSH_GMEM_MAP_ENTRIES], hi[DMSH_GMEM_MAP_ENTRIES], bda[DMSH_GMEM_MAP_ENTRIES]; int nchunks; } gml_ctx;
static void gml_entry(void *arg, int k) {   // the bitmap: table entry k (1 + the chunk's index, as gmem_map numbers them) was written through
    gml_ctx *c = arg;
    if (c->nchunks < 0) c->nchunks = vka_mem_chunks(c->lo, c->hi, c->bda, DMSH_GMEM_MAP_ENTRIES - 1);
    if (k - 1 >= c->nchunks) return;
    uint64_t a = c->lo[k - 1], b = c->hi[k - 1];
    for (int j = g_ngw - 1; j >= 0 && j >= g_ngw - 32; j--) if (g_gw[j].kind == GW_OPAQUE && g_gw[j].lo <= a && g_gw[j].hi >= b) return;
    gw_grow(); g_gw[g_ngw++] = (gw_t){a, b, 0, g_gwseq++, c->fence, GW_OPAQUE, 0, NULL}; g_gml_pages += (b - a) >> 12;
}
static void gml_page(void *arg, uint64_t a) {   // the page-hash set of an older ABI: the 4 KiB page at a was written
    gml_ctx *c = arg;
    gw_grow(); g_gw[g_ngw++] = (gw_t){a, a + 4096, 0, g_gwseq++, c->fence, GW_OPAQUE, 0, NULL}; g_gml_pages++;
}
static void gml_poll(void) {   // caller holds g_tmu
    uint64_t done = vka_done();
    static gml_ctx c; c.nchunks = -1;   // (the chunks are read once a poll, at the first entry: gmem_map's numbering of this moment)
    for (int i = 0; i < GML_N; i++) {
        if (!g_gml[i].used || !g_gml[i].fence || g_gml[i].fence > done) continue;
        c.fence = g_gml[i].fence;
        int full = vka_gml_walk((const uint32_t *)g_gml[i].s.ptr, g_gml[i].differs, gml_entry, gml_page, &c); g_gml_full += full;
        if (full) VRED_ONCE("a raw global memory write log ran out of slots: some stores are not followed into textures");
        g_gml[i].used = 0;
    }
}
// DM_VK_NANSCAN storage watch: the first 64 bytes of every tracked texture's storage, checked at each submission; a change the dirty tracker did not see (no CPU fault) is logged
// with the compute shaders the submissions since its upload dispatched (a GPU writer)
enum { WD_N = 4096 }; static struct { uint64_t fence, key; } g_wd[WD_N]; static uint64_t g_nwd;
void vka_tex_watch_dispatch(uint64_t key) {
    uint64_t f = vka_fence_last() + 1;
    for (uint64_t i = g_nwd > 64 ? g_nwd - 64 : 0; i < g_nwd; i++) if (g_wd[i % WD_N].fence == f && g_wd[i % WD_N].key == key) return;
    g_wd[g_nwd % WD_N].fence = f; g_wd[g_nwd % WD_N].key = key; g_nwd++;
}
uint64_t vka_frame(void);
// The GPU's view of the same bytes: copied out of the pool's buffer in this submission, compared with what the CPU reads once it is done
typedef struct { vka_span s; const uint8_t *mem; uint64_t serial; } gv_t;
static void gview_report(void *arg) {
    gv_t *g = arg; char a[40], b[40]; for (int j = 0; j < 16; j++) { snprintf(a + 2 * j, 3, "%02x", g->s.ptr[j]); snprintf(b + 2 * j, 3, "%02x", g->mem[j]); }
    char sd[400]; void vka_mem_describe(uint64_t, char *, size_t); vka_mem_describe((uint64_t)(uintptr_t)g->mem, sd, sizeof sd);
    char mp_[200] = ""; { FILE *f = fopen("/proc/self/maps", "re"); char ln[512]; uintptr_t ad = (uintptr_t)g->mem;
        while (f && fgets(ln, sizeof ln, f)) { unsigned long lo, hi; if (sscanf(ln, "%lx-%lx", &lo, &hi) == 2 && ad >= lo && ad < hi) { ln[strcspn(ln, "\n")] = 0; snprintf(mp_, sizeof mp_, "%.120s", ln); break; } } if (f) fclose(f); }
    VLOG("NaN scan: watch: serial %llu at %p: the GPU reads %s, the CPU reads %s (%s); %s; maps %s", (unsigned long long)g->serial, (const void *)g->mem, a, b, memcmp(g->s.ptr, g->mem, 256) ? "DIFFERENT memory" : "the same", sd, mp_);
}
static void gview(VkCommandBuffer cb, const vka_img *im) {
    static gv_t g[16]; static int n; if (n >= 16 || !cb) return;
    VkBuffer b; VkDeviceSize o; if (!vka_addr((uint64_t)(uintptr_t)im->mem, 256, &b, &o, NULL)) return;
    gv_t *x = &g[n]; if (!vka_static(256, 16, &x->s)) return; n++;
    x->mem = im->mem; x->serial = im->serial;
    vka_barrier(cb); VkBufferCopy c = {o, x->s.off, 256}; vk.vkCmdCopyBuffer(cb, b, x->s.buf, 1, &c); vka_barrier(cb);
    vka_after(vka_fence_last() + 1, gview_report, x);
}
// DM_VK_NANSCAN: placed memory against mprotect, once. Six 4 KB pages of a placed pool: each written by the CPU, some protected read-only and back as the dirty tracker
// does, then copied by the GPU into a buffer; when the submission is done the GPU's bytes are compared with what the CPU reads
static uint8_t *g_pt; static vka_span g_pt_out;
static void ptest_report(void *arg) {
    (void)arg; static const char *what[6] = {"written, untouched", "written, then read-only, then read-write", "written, then read-only (still read-only)", "read-only then read-write, then written",
                                             "written, read-only, read-write, written again", "written, read-only and back 64 times"};
    for (int p = 0; p < 6; p++) { const uint8_t *c = g_pt + 4096 * p, *g = g_pt_out.ptr + 4096 * p; int d = 0; for (int i = 0; i < 4096; i++) d += c[i] != g[i];
        VLOG("NaN scan: placed memory test: page %d (%s): %d of 4096 bytes differ between the CPU (%02x%02x%02x%02x) and the GPU (%02x%02x%02x%02x)", p, what[p], d, c[0], c[1], c[2], c[3], g[0], g[1], g[2], g[3]); }
}
static void ptest(VkCommandBuffer cb) {
    static int done; if (done || !cb) return; done = 1;
    uint8_t *m = mmap(NULL, 1 << 16, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (m == MAP_FAILED) return;
    memset(m, 0x11, 1 << 16);
    mtl_pool_add(m, 1 << 16);
    VkBuffer b; VkDeviceSize o; if (!vka_addr((uint64_t)(uintptr_t)m, 6 * 4096, &b, &o, NULL) || !vka_static(6 * 4096, 16, &g_pt_out)) { VLOG("NaN scan: placed memory test: not placed"); return; }
    g_pt = m; uint8_t *P[6]; for (int i = 0; i < 6; i++) P[i] = m + 4096 * i;
    memset(P[0], 0xa0, 4096);
    memset(P[1], 0xa1, 4096); mprotect(P[1], 4096, PROT_READ); mprotect(P[1], 4096, PROT_READ | PROT_WRITE);
    memset(P[2], 0xa2, 4096); mprotect(P[2], 4096, PROT_READ);
    mprotect(P[3], 4096, PROT_READ); mprotect(P[3], 4096, PROT_READ | PROT_WRITE); memset(P[3], 0xa3, 4096);
    memset(P[4], 0x44, 4096); mprotect(P[4], 4096, PROT_READ); mprotect(P[4], 4096, PROT_READ | PROT_WRITE); memset(P[4], 0xa4, 4096);
    memset(P[5], 0xa5, 4096); for (int k = 0; k < 64; k++) { mprotect(P[5], 4096, PROT_READ); mprotect(P[5], 4096, PROT_READ | PROT_WRITE); }
    vka_barrier(cb); VkBufferCopy c = {o, g_pt_out.off, 6 * 4096}; vk.vkCmdCopyBuffer(cb, b, g_pt_out.buf, 1, &c); vka_barrier(cb);
    vka_after(vka_fence_last() + 1, ptest_report, NULL);
}
// An image whose texture's pool was finalized since the image was made (or is another pool now): the game may have unmapped its storage, so it is not read again (re-uploads,
// scans); the image keeps its content. Caller holds g_tmu and nvn_pool_use from this check until it is done reading the storage. Cheap: the table is looked up only when a
// pool was finalized since the image's last check
static int img_pool_dead(vka_img *im) {
    if (im->pdead) return 1;
    if (!im->pool || !im->pgen) return 0;
    uint64_t f = nvn_pool_fin(); if (f == im->pfin) return 0;
    im->pfin = f;
    if (nvn_pool_live(im->pool, NULL, NULL) == im->pgen) return 0;
    im->pdead = 1; im->track = 0;   // (vtrack stays: view_of's level cut follows it; every loop that refreshes checks pdead first)
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("texture serial %llu (storage %p): its pool %p was finalized: its image keeps its content, its storage is not read again", (unsigned long long)im->serial, (void *)im->mem, im->pool);
    return 1;
}
static void watch_scan(VkCommandBuffer cb) {   // caller holds g_tmu and nvn_pool_use
    ptest(cb);
    static int nlog;
    if (nlog >= 24) return;
    for (int i = 0; i < g_nlive && nlog < 24; i++) {
        vka_img *im = g_live[i];
        if (!im->track || im->gpu_owned || !im->mem || !im->up_fence || img_pool_dead(im)) continue;
        uint64_t h = mem_hash(im->mem, im->L.size < 64 ? im->L.size : 64);
        if (h == im->head) continue;
        im->head = h;
        if (nvn_dirty_since_span(im->span, im->mem, im->L.size, im->stamp)) continue;   // a CPU write the tracker saw
        char keys[300] = ""; size_t o = 0; int nk = 0;
        for (uint64_t j = g_nwd > WD_N ? g_nwd - WD_N : 0; j < g_nwd && nk < 12; j++) if (g_wd[j % WD_N].fence >= im->up_fence) { o += (size_t)snprintf(keys + o, sizeof keys - o, " %016llx@%llu", (unsigned long long)g_wd[j % WD_N].key, (unsigned long long)g_wd[j % WD_N].fence); nk++; }
        nlog++;
        char why[600], mp_[160] = ""; nvn_dirty_debug(im->span, im->mem, im->L.size, im->stamp, why, sizeof why);
        { FILE *f = fopen("/proc/self/maps", "re"); char ln[512]; uintptr_t a = (uintptr_t)im->mem; int nv = 0;
          while (f && fgets(ln, sizeof ln, f)) { nv++; unsigned long lo, hi; if (!mp_[0] && sscanf(ln, "%lx-%lx", &lo, &hi) == 2 && a >= lo && a < hi) { ln[strcspn(ln, "\n")] = 0; snprintf(mp_, sizeof mp_, "%.100s", ln); } }
          if (f) fclose(f); size_t k = strlen(mp_); snprintf(mp_ + k, sizeof mp_ - k, " (%d mappings)", nv); }
        char df[200] = ""; if (im->snap) { size_t n = im->L.size < 256 ? im->L.size : 256, k = 0; while (k < n && im->snap[k] == im->mem[k]) k++; k &= ~(size_t)15;
            size_t o = (size_t)snprintf(df, sizeof df, "first change at +%#zx: ", k); for (size_t j = k; j < k + 16 && j < n; j++) o += (size_t)snprintf(df + o, sizeof df - o, "%02x", im->snap[j]);
            o += (size_t)snprintf(df + o, sizeof df - o, " -> "); for (size_t j = k; j < k + 16 && j < n; j++) o += (size_t)snprintf(df + o, sizeof df - o, "%02x", im->mem[j]);
            memcpy(im->snap, im->mem, n); }
        VLOG("NaN scan: watch: %s; frame %llu", df, (unsigned long long)vka_frame());
        gview(cb, im);
        VLOG("NaN scan: watch: storage of texture serial %llu (%p+%#llx, format %#x %ux%u) changed with no CPU fault; uploaded in submission %llu, now %llu done / %llu recorded; compute since:%s; %s; maps: %s",
             (unsigned long long)im->serial, (const void *)im->mem, (unsigned long long)im->L.size, im->d.format, im->w, im->h, (unsigned long long)im->up_fence, (unsigned long long)vka_done(), (unsigned long long)vka_fence_last(), keys, why, mp_);
    }
}
void vka_tex_gw_commit(uint64_t fence) {   // the writes recorded since the last commit belong to this submission
    pthread_mutex_lock(&g_tmu);
    for (int i = g_ngw - 1; i >= 0 && !g_gw[i].fence; i--) g_gw[i].fence = fence;
    for (int i = 0; i < GML_N; i++) if (g_gml[i].used && !g_gml[i].fence) g_gml[i].fence = fence;
    pthread_mutex_unlock(&g_tmu);
}
// The storage [mem, mem + n) as the GPU sees it after the writes recorded so far: NULL = memory as it is (no pending write over it), else a malloc'd copy with the pending writes
// applied in order. *seen = the newest write the content includes with every older one (the writes not done and not applied, opaque ones, cap it). Caller holds g_tmu
static uint8_t *gw_content(const uint8_t *mem, uint64_t n, uint64_t *seen) {
    uint64_t a = (uint64_t)(uintptr_t)mem, b = a + n, done = vka_done(), cap = g_gwseq - 1; uint8_t *c = NULL;
    for (int i = 0; i < g_ngw; i++) {
        gw_t *w = &g_gw[i];
        if (w->fence && w->fence <= done) continue;   // landed: memory has it
        if (w->hi <= a || w->lo >= b) continue;
        if (w->kind == GW_OPAQUE) { if (w->seq - 1 < cap) cap = w->seq - 1; continue; }
        if (!c) { if (!(c = malloc(n))) { cap = 0; break; } dm_guest_read_mapped(c, (uintptr_t)mem, n); }
        uint64_t lo = w->lo > a ? w->lo : a, hi = w->hi < b ? w->hi : b;
        if (w->kind == GW_FILL) { for (uint64_t k = lo; k < hi; k++) { uint32_t v = w->value; c[k - a] = ((const uint8_t *)&v)[(k - w->lo) & 3]; } }
        else if (w->kind == GW_UPDATE) memcpy(c + (lo - a), w->data + (lo - w->lo), hi - lo);
        else {   // a copy: its source as the GPU will read it, which an earlier pending write over the source would change (then the write lands later: re-uploaded)
            const uint8_t *s = (const uint8_t *)(uintptr_t)(w->src + (lo - w->lo));
            for (int j = 0; j < i; j++) { const gw_t *x = &g_gw[j]; if ((!x->fence || x->fence > done) && x->lo < w->src + (hi - w->lo) && x->hi > w->src + (lo - w->lo)) { if (w->seq - 1 < cap) cap = w->seq - 1; break; } }
            memmove(c + (lo - a), s, hi - lo);
        }
    }
    *seen = cap;
    return c;
}
// Guest range [addr, addr + n) as the GPU sees it after the writes recorded so far (for a uniform buffer shadowed in scratch while inline updates are deferred in an open pass):
// 1 = known and written to out (or, when out is NULL, known without reading), 0 = an uncompleted opaque write or a copy from a range with a pending write overlaps [addr, addr + n)
int vka_tex_gw_read(uint64_t addr, uint64_t n, void *out) {
    if (!n) return 1;
    if (out) {
        if (vka_addr(addr, n, NULL, NULL, NULL)) memcpy(out, (const void *)(uintptr_t)addr, (size_t)n);
        else dm_guest_read_mapped(out, (uintptr_t)addr, (size_t)n);
    } else if (!vka_addr(addr, n, NULL, NULL, NULL) && dm_guest_unmapped((uintptr_t)addr, n)) return 0;
    pthread_mutex_lock(&g_tmu);
    uint64_t a = addr, b = a + n, done = vka_done(); uint8_t *c = out; int ok = 1;
    for (int i = 0; i < g_ngw; i++) {
        const gw_t *w = &g_gw[i];
        if (w->fence && w->fence <= done) continue;
        if (w->hi <= a || w->lo >= b) continue;
        if (w->kind == GW_OPAQUE) { ok = 0; break; }
        uint64_t lo = w->lo > a ? w->lo : a, hi = w->hi < b ? w->hi : b;
        if (w->kind == GW_COPY) {
            for (int j = 0; j < i; j++) {
                const gw_t *x = &g_gw[j];
                if ((!x->fence || x->fence > done) && x->lo < w->src + (hi - w->lo) && x->hi > w->src + (lo - w->lo)) { ok = 0; break; }
            }
            if (!ok) break;
            if (c) dm_guest_read_mapped(c + (lo - a), (uintptr_t)(w->src + (lo - w->lo)), (size_t)(hi - lo));
        } else if (c && w->kind == GW_FILL) {
            for (uint64_t k = lo; k < hi; k++) { uint32_t v = w->value; c[k - a] = ((const uint8_t *)&v)[(k - w->lo) & 3]; }
        } else if (c && w->kind == GW_UPDATE) {
            memcpy(c + (lo - a), w->data + (lo - w->lo), (size_t)(hi - lo));
        }
    }
    pthread_mutex_unlock(&g_tmu);
    return ok;
}
// Storage the guest has not mapped (all or part of it): its content as zeros, in a copy (NULL: all mapped). A memory pool is placed memory only once the GPU gets an address
// in it (vka_mem.c mtl_pool_need); before, placing mapped the whole pool read-write, and Mario Kart World 1.8.0 uploads a texture of a CPU_NO_ACCESS pool whose pages its
// SDK has not mapped (SIGSEGV in the deswizzle at 0x4074003000, phone m22)
static uint8_t *unmapped_content(const tex_t *t) {
    uint64_t u = dm_guest_unmapped((uintptr_t)t->mem, t->L.size); if (!u) return NULL;
    uint8_t *c = malloc(t->L.size); if (!c) return NULL;
    dm_guest_read_mapped(c, (uintptr_t)t->mem, t->L.size);
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("texture serial %llu: %llu of its %llu storage pages at %p are not mapped by the guest: read as zeros", (unsigned long long)t->serial,
                                                              (unsigned long long)u, (unsigned long long)((t->L.size + 4095) >> 12), (const void *)t->mem);
    return c;
}
static uint64_t ft_hash(uintptr_t lo, uintptr_t hi) {
    const uint8_t *p = (const uint8_t *)lo; size_t n = hi - lo, i = 0; uint64_t h = 0x9e3779b97f4a7c15ull ^ n, w;
    for (; i + 8 <= n; i += 8) { memcpy(&w, p + i, 8); h ^= w * 0x87c37b91114253d5ull; h = ((h << 31) | (h >> 33)) * 0x4cf5ad432745937full; }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h ^ (h >> 29);
}
static void img_edges_take(vka_img *im) {
    if (!im) return;
    im->edged = 0;
    if (im->vpool || !im->span || !im->mem) return;
    if (dm_guest_unmapped((uintptr_t)im->mem, im->L.size)) return;   // the edges are read in place: a page the guest has not mapped would fault
    uintptr_t pg = nvn_dirty_block_bytes(); if (!pg) pg = (uintptr_t)getpagesize();
    uintptr_t r[2][2], ia, ie;
    uintptr_t a = (uintptr_t)im->mem, e = a + im->L.size;
    ia = (a + pg - 1) & ~(pg - 1); ie = e & ~(pg - 1);
    if (ie <= ia) { r[0][0] = a; r[0][1] = e; r[1][0] = r[1][1] = 0; }
    else { r[0][0] = a; r[0][1] = ia; r[1][0] = ie; r[1][1] = e; }
    for (int i = 0; i < 2; i++) im->edge_h[i] = r[i][1] > r[i][0] ? ft_hash(r[i][0], r[i][1]) : 0;
    im->edged = !nvn_dirty_since_span(im->span, im->mem, im->L.size, im->stamp);
}
static int img_edges_clean(vka_img *im) {
    if (!im || !im->edged || im->vpool || !im->span || !im->mem) return 0;
    if (dm_guest_unmapped((uintptr_t)im->mem, im->L.size)) return 0;
    uintptr_t pg = nvn_dirty_block_bytes(); if (!pg) pg = (uintptr_t)getpagesize();
    uintptr_t r[2][2], ia, ie;
    uintptr_t a = (uintptr_t)im->mem, e = a + im->L.size;
    ia = (a + pg - 1) & ~(pg - 1); ie = e & ~(pg - 1);
    if (ie <= ia) { r[0][0] = a; r[0][1] = e; r[1][0] = r[1][1] = 0; ia = ie = 0; }
    else { r[0][0] = a; r[0][1] = ia; r[1][0] = ie; r[1][1] = e; }
    uint64_t st = nvn_dirty_now();
    nvn_dirty_protect(im->mem, im->L.size);
    int in_dirty = (ie > ia && nvn_dirty_since_span(im->span, (const void *)ia, ie - ia, im->stamp));
    int h0_bad = (r[0][1] > r[0][0] && ft_hash(r[0][0], r[0][1]) != im->edge_h[0]);
    int h1_bad = (r[1][1] > r[1][0] && ft_hash(r[1][0], r[1][1]) != im->edge_h[1]);
    if (in_dirty || h0_bad || h1_bad) return 0;
    im->stamp = st;
    img_edges_take(im);
    static uint64_t g_edge_skips;
    if (++g_edge_skips <= 8) VLOG("texture serial %llu %ux%u format %#x: only shared pages written beside it, re-upload skipped (%llu so far)",
                                  (unsigned long long)im->serial, im->w, im->h, im->d.format, (unsigned long long)g_edge_skips);
    return 1;
}
static void upload_tracked(vka_img *im, const tex_t *t, VkCommandBuffer cb) {   // stamp, protect, then read (nvn_mtl.m pkg_upload): a write during the copy is seen at the next check
    im->stamp = nvn_dirty_now(); nvn_dirty_protect(t->mem, t->L.size);
    img_edges_take(im);
    if (vka_nan_on()) im->hash = mem_hash(t->mem, t->L.size);
    uint8_t *c = im->vpool ? NULL : gw_content(t->mem, t->L.size, &im->gw_seen);   // (a sparse pool's storage is read through its page table: upload_)
    if (!c && !im->vpool) c = unmapped_content(t);
    if (c) { tex_t tc = *t; tc.mem = c; upload(im, &tc, cb); free(c); g_gw_over++; } else upload(im, t, cb);
    if (vka_nan_on()) { im->head = mem_hash(t->mem, t->L.size < 64 ? t->L.size : 64); im->up_fence = vka_fence_last() + 1;
        if (!im->snap) im->snap = malloc(256); if (im->snap) memcpy(im->snap, t->mem, t->L.size < 256 ? t->L.size : 256); }
}
static void upload_fill(vka_img *im, const tex_t *t, VkCommandBuffer cb) {   // the same without tracking (ST_FILL)
    uint8_t *c = im->vpool ? NULL : gw_content(t->mem, t->L.size, &im->gw_seen);
    if (!c && !im->vpool) c = unmapped_content(t);
    if (c) { tex_t tc = *t; tc.mem = c; upload(im, &tc, cb); free(c); g_gw_over++; } else upload(im, t, cb);
}
// A linear 2D texture of one level and layer whose pages the CPU wrote between byte lo and hi of its storage: only those rows again (Donkey Kong Bananza's glyph cache,
// 1024x8192 R8: the whole 8 MB was deswizzled and copied each time a glyph was rasterized into it). 0 = not such a texture (the caller uploads all of it)
static int upload_rows_tracked(vka_img *im, const tex_t *t, VkCommandBuffer cb, size_t lo, size_t hi) {
    const nvn_texdesc *d = &t->d; const vka_fmt *f = &im->f;
    if (!(im->is_video || (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) || im->levels > 1 || im->layers > 1 || im->depth > 1 || f->kind >= 3) return 0;
    uint32_t bx = (im->w + f->bw - 1) / f->bw, by = (im->h + f->bh - 1) / f->bh; size_t pitch = (size_t)bx * f->bpb, st = im->d.stride ? im->d.stride : d->stride ? d->stride : pitch;
    if (st < pitch) return 0;
    uint32_t r0 = (uint32_t)(lo / st), r1 = (uint32_t)((hi + st - 1) / st); if (r1 > by) r1 = by;
    if (r0 >= r1) r0 = 0, r1 = by;
    im->stamp = nvn_dirty_now(); nvn_dirty_protect(t->mem, t->L.size);   // stamp, protect, then read (upload_tracked)
    img_edges_take(im);
    vka_span s; if (!vka_scratch(pitch * (r1 - r0), 16, &s)) return 1;
    for (uint32_t y = r0; y < r1; y++) memcpy(s.ptr + (size_t)(y - r0) * pitch, t->mem + (size_t)y * st, pitch);
    uint32_t y0 = r0 * f->bh, y1 = r1 * f->bh > im->h ? im->h : r1 * f->bh;
    VkBufferImageCopy c = {s.off, bx * f->bw, (r1 - r0) * f->bh, {im->aspect, 0, 0, 1}, {0, (int32_t)y0, 0}, {im->w, y1 - y0, 1}};
    vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    g_rows_up += pitch * (r1 - r0);
    return 1;
}
// EVOLVED: 273 — DM_NVN_PARTIAL_UPLOAD (vka_partup.h; seedds/nxnative pkg_written, rewritten for this cache): a block-linear texture of several layers or levels whose
// pages the CPU wrote: only its (level, layer) pieces with a written page are deswizzled and copied. 0 = not such a texture, the switch off, or every piece written (the
// caller uploads all of it). On by default as on Metal (live: DM_NVN_PARTIAL_UPLOAD=0 reads whole textures again)
#include "vka_partup.h"
static uint64_t g_pu_parts, g_pu_skipped, g_pu_textures;
typedef struct { const void *span; const uint8_t *mem; uint64_t stamp; } pu_ctx;
static int pu_dirty(void *c, uint64_t off, uint64_t len) { pu_ctx *x = c; return nvn_dirty_since_span(x->span, x->mem + off, len, x->stamp); }
static int upload_parts_tracked(vka_img *im, const tex_t *t, VkCommandBuffer cb) {
    const nvn_texdesc *d = &t->d; const vka_fmt *f = &im->f;
    if (!VKA_ENV("DM_NVN_PARTIAL_UPLOAD", 1) || im->vpool || im->m.z || im->is_video || im->rsc || vka_nan_on() || f->kind >= 3 || d->target == NVN_TEXTURE_TARGET_3D || im->depth > 1
        || (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) || (im->levels < 2 && im->layers < 2) || im->base) return 0;
    uint64_t off[17]; unsigned levels = im->levels, layers = im->layers; uint8_t need[16 * 256]; unsigned nup = 0;
    if (levels > 16 || layers > 256 || levels > d->levels) return 0;
    pu_ctx x = {im->span, t->mem, im->stamp};
    uint64_t lsz = t->L.layer_size ? t->L.layer_size : t->L.size;
    for (unsigned l = 0; l < levels; l++) off[l] = nvn_tex_level_offset(d, l);
    off[levels] = lsz;   // (the last level's range runs to the layer's end: levels the image does not have count with it, a written page there reads it again)
    if (!vkpu_need(levels, layers, off, lsz, t->L.size, pu_dirty, &x, need, &nup) || nup == levels * layers) return 0;
    im->stamp = nvn_dirty_now(); nvn_dirty_protect(t->mem, t->L.size);   // stamp, protect, then read (upload_tracked)
    img_edges_take(im);
    for (unsigned lv = 0; lv < levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh;
        size_t pitch = (size_t)bx * f->bpb, piece = pitch * by;
        for (unsigned ly = 0; ly < layers; ly++) {
            if (!need[lv * layers + ly]) { g_pu_skipped++; continue; }
            vka_span sp; if (!vka_scratch(piece, 16, &sp)) return 1;
            if (nvn_deswizzle(d, lv, ly, t->mem, sp.ptr, pitch)) return 0;
            VkBufferImageCopy c = {sp.off, bx * f->bw, by * f->bh, {im->aspect, lv, ly, 1}, {0, 0, 0}, {w, h, 1}};
            vk.vkCmdCopyBufferToImage(cb, sp.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            g_pu_parts++;
            if (!(cb = vka_up_point(cb))) return 1;
        }
    }
    uint64_t k = ++g_pu_textures;
    if (k <= 4 || !(k & (k - 1))) VLOG("partial upload (DM_NVN_PARTIAL_UPLOAD): texture serial %llu %ux%u x%u levels %u: %u of %u pieces read again; %llu pieces read, %llu left as they were in %llu uploads",
                                       (unsigned long long)im->serial, im->w, im->h, layers, levels, nup, levels * layers, (unsigned long long)g_pu_parts, (unsigned long long)g_pu_skipped, (unsigned long long)k);
    return 1;
}
// A dense block-linear 2D texture whose pages the CPU wrote since im->stamp (old): only the bands (one row of GOB blocks, one range of the storage) with a written page
// (within lo..hi) are deswizzled and copied, runs of them through scratch memory, as upload_sparse_parts does. Splatoon Raiders keeps an 8192x8192 BC5 texture (85.3 MiB with its levels)
// in memory beside data the CPU writes every frame: the whole texture was deswizzled and copied 9-10 times a frame (850 MB, 255 ms) for a few 64 KiB blocks. DM_VK_BANDS=0 = whole
// texture again. 0 = not such a texture, or content the GPU has pending writes over (the caller uploads all of it)
static int upload_bands_tracked(vka_img *im, const tex_t *t, VkCommandBuffer cb, size_t lo, size_t hi, uint64_t old) {
    const nvn_texdesc *d = &t->d; const vka_fmt *f = &im->f;
    if (!VKA_ENV("DM_VK_BANDS", 1) || im->vpool || im->m.z || im->is_video || vka_nan_on() || f->kind >= 3 || d->target == NVN_TEXTURE_TARGET_3D || im->depth > 1 ||
        (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) || im->L.size < (1u << 20)) return 0;
    uint64_t seen; uint8_t *c = gw_content(t->mem, t->L.size, &seen);
    if (c) { free(c); return 0; }
    if ((c = unmapped_content(t))) { free(c); return 0; }
    im->gw_seen = seen;
    im->stamp = nvn_dirty_now(); nvn_dirty_protect(t->mem, t->L.size);   // stamp, protect, then read (upload_tracked)
    img_edges_take(im);
    uint64_t up = 0;
    uint8_t *bst = NULL; uint32_t bst_cap = 0;
    for (uint32_t lv = 0; lv < im->levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1;
        uint32_t bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh; size_t pitch = (size_t)bx * f->bpb;
        uint32_t tl = lv + im->base;   // (the texture's level: image level lv is texture level lv + base, a soft texture's)
        uint32_t band_rows = by; uint64_t band_bytes = 0;
        if (nvn_deswizzle_block_rows(d, tl) != (int)by || nvn_deswizzle_bands(d, tl, &band_rows, &band_bytes)) band_rows = by, band_bytes = 0;
        for (uint32_t ly = 0; ly < im->layers; ly++) {
            uint64_t off, len; sub_range(d, &im->L, tl, ly, &off, &len);
            if (!len || off + len <= lo || off >= hi) continue;
            uint32_t nb = band_bytes ? (by + band_rows - 1) / band_rows : 1;
            if (bst_cap < nb) { free(bst); bst_cap = nb; if (!(bst = malloc(bst_cap))) { bst_cap = 0; return 0; } }
            int any = 0;
            for (uint32_t k = 0; k < nb; k++) {
                uint64_t bo = band_bytes ? (uint64_t)k * band_bytes : 0, bl = band_bytes ? (bo < len ? (len - bo < band_bytes ? len - bo : band_bytes) : 0) : len;
                if (!bl || off + bo + bl <= lo || off + bo >= hi) { bst[k] = 0; continue; }
                bst[k] = nvn_dirty_since_span(im->span, t->mem + off + bo, bl, old); any |= bst[k];
            }
            if (!any) continue;
            for (uint32_t k = 0, k1; k < nb; k = k1) {
                k1 = k + 1;
                if (!bst[k]) continue;
                size_t maxrun = 16u << 20; if (maxrun < (size_t)band_rows * pitch) maxrun = (size_t)band_rows * pitch;
                while (k1 < nb && (size_t)(k1 + 1 - k) * band_rows * pitch <= maxrun && bst[k1]) k1++;
                if (!band_bytes) k1 = nb;
                uint32_t y0 = k * band_rows, y1 = k1 * band_rows < by ? k1 * band_rows : by;
                size_t sz = (size_t)(y1 - y0) * pitch;
                vka_span s; if (!vka_scratch(sz, 16, &s)) { free(bst); return 0; }
                if (nvn_deswizzle_rows(d, tl, ly, t->mem, s.ptr - (size_t)y0 * pitch, pitch, y0, y1)) {
                    VRED_ONCE("texture serial %llu format %#x target %d: no CPU deswizzle", (unsigned long long)t->serial, d->format, d->target); free(bst); return 0; }
                uint32_t py0 = y0 * f->bh, py1 = y1 * f->bh > h ? h : y1 * f->bh;
                VkBufferImageCopy cp = {s.off, bx * f->bw, (y1 - y0) * f->bh, {im->aspect, lv, ly, 1}, {0, (int32_t)py0, 0}, {w, py1 - py0, 1}};
                vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                up += sz;
                if (!(cb = vka_up_point(cb))) { free(bst); return 0; }
            }
        }
    }
    free(bst);
    atomic_fetch_add_explicit(&g_up_bytes, up, memory_order_relaxed);
    return 1;
}
// A zero texel block: zeros, except ASTC, whose all-zero block is a reserved mode (the error colour): a void-extent block of colour (0, 0, 0, 0) there
static int is_astc(VkFormat v) { return v >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && v <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK; }
static const uint8_t k_astc_zero[16] = {0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static void astc_zero_blocks(uint8_t *p, size_t n) {   // the zeros of unmapped pages, as zero texels
    for (size_t i = 0; i + 16 <= n; i += 16) { uint64_t a, b; memcpy(&a, p + i, 8); memcpy(&b, p + i + 8, 8); if (!(a | b)) memcpy(p + i, k_astc_zero, 16); }
}
// Zero texels without staging: a buffer of zero blocks (first half) and of ASTC's zero blocks (second half), the source of every unmapped part of a sparse texture
enum { ZHALF = 2 << 20 };
static VkBuffer g_zbuf; static int g_zstate;   // 0 not tried, 1 made, -1 failed
static int zero_src(void) {
    if (g_zstate) return g_zstate > 0;
    g_zstate = -1;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 2 * ZHALF, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VkBuffer b; VkDeviceMemory m = VK_NULL_HANDLE; void *p = NULL;
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &b)) return 0;
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, b, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &m) || vk.vkBindBufferMemory(V.dev, b, m, 0) || vk.vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)) {
        VRED("zero texel buffer not made: unmapped parts of sparse textures go through scratch memory"); if (m) vk.vkFreeMemory(V.dev, m, NULL); vk.vkDestroyBuffer(V.dev, b, NULL); return 0; }
    memset(p, 0, ZHALF);
    for (size_t k = 0; k < ZHALF; k += 16) memcpy((uint8_t *)p + ZHALF + k, k_astc_zero, 16);
    vk.vkUnmapMemory(V.dev, m);
    g_zbuf = b; g_zstate = 1; return 1;
}
// Block rows [y0, y1) of image level i, layer ly (w x h texels, bx blocks a row, pitch bytes a row) as zero texels from the zero buffer: 0 = not done (no buffer, or a row wider
// than it), the caller zeroes them through scratch memory
static int zero_rows(vka_img *im, VkCommandBuffer cb, uint32_t i, uint32_t ly, uint32_t w, uint32_t h, uint32_t bx, size_t pitch, uint32_t y0, uint32_t y1) {
    const vka_fmt *f = &im->f; uint32_t per = (uint32_t)(ZHALF / pitch);
    if (!per || !zero_src()) return 0;
    VkBufferImageCopy rg[64]; uint32_t n = 0;
    for (uint32_t y = y0; y < y1; y += per) {
        uint32_t ye = y + per < y1 ? y + per : y1, py0 = y * f->bh, py1 = ye * f->bh > h ? h : ye * f->bh;
        rg[n++] = (VkBufferImageCopy){is_astc(f->vk) ? ZHALF : 0, bx * f->bw, 0, {im->aspect, i, ly, 1}, {0, (int32_t)py0, 0}, {w, py1 - py0, 1}};
        if (n == 64) { vk.vkCmdCopyBufferToImage(cb, g_zbuf, im->img, VK_IMAGE_LAYOUT_GENERAL, n, rg); n = 0; }
    }
    if (n) vk.vkCmdCopyBufferToImage(cb, g_zbuf, im->img, VK_IMAGE_LAYOUT_GENERAL, n, rg);
    return 1;
}
// Tiles across image level i of a sparse residency image (its tile width in texels from the format's granularity)
static uint32_t rs_ntx(const vka_img *im, uint32_t i) { uint32_t w = im->w >> i ? im->w >> i : 1; return (w + im->rs_tw - 1) / im->rs_tw; }
// Image level i is bound tile by tile, and its bands are its rows of 64 KB tiles (one band = one tile high, tiles across x 64 KB): 1. A tiled level whose bands are not that
// shape (never seen) has all its tiles bound and is uploaded as a dense one
static int res_level(vka_img *im, uint32_t i, uint32_t band_rows, uint64_t band_bytes) {
    if (!im->rs || i >= vks_tiled(im->rs)) return 0;
    uint32_t ntx = rs_ntx(im, i), h = im->h >> i ? im->h >> i : 1, nty = (h + im->rs_th - 1) / im->rs_th;
    if (band_rows * im->f.bh == im->rs_th && band_bytes == (uint64_t)ntx * 0x10000) return 1;
    VRED_ONCE("sparse texture serial %llu level %u: bands of %u block rows / %llu bytes are not rows of %ux%u tiles: the level is bound whole", (unsigned long long)im->serial, i + im->base,
              band_rows, (unsigned long long)band_bytes, im->rs_tw, im->rs_th);
    for (uint32_t ly = 0; ly < im->layers; ly++) for (uint32_t ty = 0; ty < nty; ty++) for (uint32_t tx = 0; tx < ntx; tx++) vks_tile(im->rs, i, ly, tx, ty, 1);
    return 0;
}
// The bound tiles of bands [k, k1) of image level i, layer ly from staging s (rows from block row y0 at pitch): one copy region per run of bound tiles in a band
static void copy_bound(vka_img *im, VkCommandBuffer cb, const vka_span *s, uint32_t i, uint32_t ly, uint32_t w, uint32_t h, size_t pitch, uint32_t band_rows, uint32_t k, uint32_t k1, uint32_t y0) {
    const vka_fmt *f = &im->f; uint32_t ntx = rs_ntx(im, i), bx = (w + f->bw - 1) / f->bw;
    VkBufferImageCopy rg[32]; uint32_t n = 0;
    for (uint32_t kk = k; kk < k1; kk++) {
        uint32_t r0 = kk * band_rows, py0 = r0 * f->bh; if (py0 >= h) break;
        uint32_t py1 = (r0 + band_rows) * f->bh > h ? h : (r0 + band_rows) * f->bh;
        for (uint32_t tx = 0, t1; tx < ntx; tx = t1 + 1) {
            for (t1 = tx; t1 < ntx && vks_tile_bound(im->rs, i, ly, t1, kk); t1++) {}
            if (t1 == tx) continue;
            uint32_t px0 = tx * im->rs_tw, px1 = t1 * im->rs_tw > w ? w : t1 * im->rs_tw;
            rg[n++] = (VkBufferImageCopy){s->off + (VkDeviceSize)(r0 - y0) * pitch + (VkDeviceSize)(px0 / f->bw) * f->bpb, bx * f->bw, (py1 - py0 + f->bh - 1) / f->bh * f->bh,
                                          {im->aspect, i, ly, 1}, {(int32_t)px0, (int32_t)py0, 0}, {px1 - px0, py1 - py0, 1}};
            if (n == 32) { vk.vkCmdCopyBufferToImage(cb, s->buf, im->img, VK_IMAGE_LAYOUT_GENERAL, n, rg); n = 0; }
        }
    }
    if (n) vk.vkCmdCopyBufferToImage(cb, s->buf, im->img, VK_IMAGE_LAYOUT_GENERAL, n, rg);
}
// Levels and layers of a sparse texture's image whose pages or mappings changed since (gen, stamp), or all of them, gathered from the page table and deswizzled by bands:
// a band is one row of GOB blocks (8 << block height block rows), which is one range of the storage. Bands with nothing mapped are zero texels from the zero buffer, bands that
// did not change (all = 0) are left alone, and runs of mapped bands go through scratch memory of at most 16 MiB a run, gathered from the page table (unmapped pages of a
// band as zero texels): the staging is about what is mapped, never a whole level (Mario Kart World 1.8.0's 6144x6144 RGBA8 array levels, 144 MiB each, have about half of
// their pages mapped at boot, and its 8192x8192 x68 arrays' levels a few MiB in all). 3D textures go by whole levels, as before. Each run is a point where the upload
// batch may go to the queue (vka_up_point)
static void upload_sparse_parts(vka_img *im, VkCommandBuffer cb, uint64_t gen, uint64_t stamp, int all, int bind_only) {
    const nvn_texdesc *d = &im->d; const vka_fmt *f = &im->f; uint64_t mem = (uint64_t)(uintptr_t)im->mem;
    uint8_t *part = NULL, *bst = NULL; uint64_t cap = 0, up = 0, mapped = 0, zeroed = 0; unsigned nsub = 0, nzero = 0; uint32_t bst_cap = 0;
    int is3d = d->target == NVN_TEXTURE_TARGET_3D;
    for (uint32_t i = 0; i < im->levels && cb; i++) {
        uint32_t lv = i + im->base, w = im->w >> i ? im->w >> i : 1, h = im->h >> i ? im->h >> i : 1;
        uint32_t bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh;
        size_t pitch = (size_t)bx * f->bpb;
        // Bands: block rows and storage bytes of each (a 3D level: one band of all of it)
        uint32_t band_rows = by; uint64_t band_bytes = 0;
        if (is3d || nvn_deswizzle_block_rows(d, lv) != (int)by || nvn_deswizzle_bands(d, lv, &band_rows, &band_bytes)) band_rows = by, band_bytes = 0;
        for (uint32_t ly = 0; ly < im->layers && cb; ly++) {
            uint64_t off, len; sub_range(d, &im->L, lv, ly, &off, &len);
            if (!len || (!all && !nvn_sparse_since(im->vpool, mem + off, len, gen, stamp))) continue;
            uint32_t nb = band_bytes ? (by + band_rows - 1) / band_rows : 1;
            // Band k: 0 = left alone, 1 = zero texels, 2 = from the page table
            #define BAND_OFF(k) ((uint64_t)(k) * band_bytes)
            #define BAND_LEN(k) (band_bytes ? (BAND_OFF(k) < len ? (len - BAND_OFF(k) < band_bytes ? len - BAND_OFF(k) : band_bytes) : 0) : len)
            // (a band is redone only when it changed: unmapped since the last upload counts, so a run never mixes changed and unchanged bands)
            #define BAND_CHANGED(k) (all || nvn_sparse_since(im->vpool, mem + off + BAND_OFF(k), BAND_LEN(k), gen, stamp))
            #define BAND_STATE(k) (!BAND_LEN(k) ? all : !BAND_CHANGED(k) ? 0 : nvn_sparse_any(im->vpool, mem + off + BAND_OFF(k), BAND_LEN(k)) ? 2 : 1)
            int any = 0;
            // A sparse residency image's tiled level (vka_sparse.c): a band is one row of 64 KB tiles. Each changed tile is bound when a page of it is mapped and unbound when
            // none is; a band with a bound tile is gathered (2) and only its bound tiles copied, the rest is left alone (0: unbound tiles read 0, no zero texels)
            int rt = res_level(im, i, band_rows, band_bytes);
            if (bind_only && !rt) continue;   // (a GPU-written image's levels past the tiled ones are bound whole, vks_new; their content is the GPU's)
            if (bst_cap < nb) { free(bst); bst_cap = nb; if (!(bst = malloc(bst_cap))) { bst_cap = 0; VRED("sparse texture serial %llu: band states not allocated", (unsigned long long)im->serial); goto out; } }
            for (uint32_t k = 0; k < nb; k++) {
                if (!rt) { bst[k] = (uint8_t)BAND_STATE(k); continue; }
                int b2 = 0;
                if (BAND_CHANGED(k)) for (uint32_t tx = 0; tx < rs_ntx(im, i); tx++) {
                    uint64_t po = off + BAND_OFF(k) + (uint64_t)tx * 0x10000;
                    b2 |= vks_tile(im->rs, i, ly, tx, k, po < off + len && nvn_sparse_any(im->vpool, mem + po, 0x10000));
                }
                bst[k] = b2 ? 2 : 0;
            }
            if (bind_only) continue;
            for (uint32_t k = 0, k1; k < nb && cb; k = k1) {
                int st = bst[k]; k1 = k + 1;
                size_t maxrun = 16u << 20; if (maxrun < (size_t)band_rows * pitch) maxrun = (size_t)band_rows * pitch;
                while (k1 < nb && (size_t)(k1 + 1 - k) * band_rows * pitch <= maxrun && bst[k1] == st) k1++;
                if (!band_bytes) k1 = nb;
                uint32_t y0 = k * band_rows, y1 = k1 * band_rows < by ? k1 * band_rows : by;
                if (!st) continue;
                any = 1;
                size_t sz = (size_t)(y1 - y0) * pitch * (is3d ? (im->depth >> i ? im->depth >> i : 1) : 1);
                if (st == 1 && !is3d && zero_rows(im, cb, i, ly, w, h, bx, pitch, y0, y1)) { zeroed += sz; continue; }
                vka_span s; if (!vka_scratch(sz, 16, &s)) { VRED("sparse texture serial %llu: no scratch memory for level %u layer %u (%zu bytes)", (unsigned long long)im->serial, lv, ly, sz); goto out; }
                if (st == 1) { if (is_astc(f->vk)) for (size_t q = 0; q + 16 <= sz; q += 16) memcpy(s.ptr + q, k_astc_zero, 16); else memset(s.ptr, 0, sz); zeroed += sz; }
                else {
                    uint64_t so = off + BAND_OFF(k), sl = band_bytes ? BAND_OFF(k1) - BAND_OFF(k) : len;
                    if (so + sl > off + len) sl = off + len - so;
                    if (sl > cap) { free(part); cap = sl; if (!(part = malloc(cap))) { VRED("sparse texture serial %llu: copy of %llu bytes not allocated", (unsigned long long)im->serial, (unsigned long long)sl); goto out; } }
                    mapped += sl - nvn_sparse_copy(im->vpool, part, mem + so, sl);
                    if (is_astc(f->vk)) astc_zero_blocks(part, sl);
                    // the deswizzler reads level lv of layer ly at its offset in the whole storage, and writes row y at y * pitch: part holds just this run's bytes
                    if (nvn_deswizzle_rows(d, lv, ly, (const uint8_t *)((uintptr_t)part - (uintptr_t)so), s.ptr - (size_t)y0 * pitch, pitch, y0, y1)) {
                        VRED_ONCE("texture serial %llu format %#x target %d: no CPU deswizzle", (unsigned long long)im->serial, d->format, d->target); goto out; }
                    up += sz;
                }
                uint32_t py0 = y0 * f->bh, py1 = y1 * f->bh > h ? h : y1 * f->bh;
                uint32_t dz = is3d ? (im->depth >> i ? im->depth >> i : 1) : 1;
                VkBufferImageCopy c = {s.off, bx * f->bw, (y1 - y0) * f->bh, {im->aspect, i, ly, 1}, {0, (int32_t)py0, 0}, {w, py1 - py0, dz}};
                if (rt) copy_bound(im, cb, &s, i, ly, w, h, pitch, band_rows, k, k1, y0);   // only the bound tiles (an unbound one takes no write)
                else vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                cb = vka_up_point(cb);
            }
            #undef BAND_STATE
            #undef BAND_CHANGED
            #undef BAND_LEN
            #undef BAND_OFF
            nsub += any; if (any && !nvn_sparse_any(im->vpool, mem + off, len)) nzero++;
        }
    }
out:
    free(part); free(bst);
    static _Atomic int nl; if (nsub && atomic_fetch_add(&nl, 1) < 64)
        VLOG("sparse texture serial %llu %ux%u layers %u levels %u+%u of %u format %#x: %u levels x layers uploaded (%u with nothing mapped), %.1f MiB through staging, %.1f MiB of zero texels, %.1f MiB of pages mapped behind them%s",
             (unsigned long long)im->serial, im->d.width, im->d.height, im->layers, im->base, im->levels, im->base + im->levels, d->format, nsub, nzero, up / 1048576.0, zeroed / 1048576.0, mapped / 1048576.0, all ? "" : " (changed since the last upload)");
}
static void upload_sparse(vka_img *im, VkCommandBuffer cb, int all) {   // generation and stamp, protect the physical pages behind it, then read (nvn_mtl.m pkg_upload)
    uint64_t gen = im->vgen, stamp = im->stamp;
    im->vgen = nvn_sparse_gen(); im->stamp = nvn_dirty_now(); nvn_sparse_protect(im->vpool, (uint64_t)(uintptr_t)im->mem, im->L.size);
    upload_sparse_parts(im, cb, gen, stamp, all, 0);
}
// A GPU-written sparse texture's residency image (sparse_gpu): its tiles bound where pages are mapped and unbound where none is, nothing read (all: every tile; else those whose
// mappings changed since). Open: a tile bound again starts with what its memory slot held (the Switch keeps the physical page's content), not cleared
static void sparse_bind(vka_img *im, VkCommandBuffer cb, int all) {
    uint64_t gen = im->vgen, stamp = im->stamp;
    im->vgen = nvn_sparse_gen(); im->stamp = nvn_dirty_now();
    upload_sparse_parts(im, cb, gen, stamp, all, 1);
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 24)
        VLOG("sparse GPU-written texture serial %llu %ux%u layers %u levels %u format %#x: tiles bound %s, %.1f MiB bound of %.1f MiB of address space", (unsigned long long)im->serial, im->w, im->h, im->layers,
             im->levels, im->d.format, all ? "at its first use" : "again (its mappings changed)", vks_img_bytes(im->rs) / 1048576.0, im->va / 1048576.0);
}
static void dirty(int **list, int *n, int *cap, uint8_t **flag, int nslots, int id);
static int *g_tdirty, g_ntd, g_tdcap; static uint8_t *g_tdflag;
typedef struct { tex_t t; view_t v; uint8_t has_v, img; uint64_t pgen; } treg_ent;   // pgen: the texture's pool's Initialize serial at registration (nvn_pool_live)
static treg_ent *g_treg; static int g_ntreg;   // indexed by host texture ID
// The image made again from texture level base (caller holds g_tmu): the old image, its memory and views go when the GPU is done with them, and the texture IDs that name it
// are written again at this submission (vka_tex_prepare); then everything is uploaded
static uint64_t g_rebase;
static unsigned redirty_ids(vka_img *im) {   // the texture IDs registered with im's texture, written again at this submission (caller holds g_tmu)
    unsigned nid = 0;
    for (int id = 1; id < g_ntreg; id++) { if (!g_treg[id].t.serial) continue; smap_ent *e = map_get(g_treg[id].t.serial); if (e && e->im == im) { dirty(&g_tdirty, &g_ntd, &g_tdcap, &g_tdflag, 1 << 20, id); nid++; } }
    return nid;
}
static int img_rebase(vka_img *im, uint32_t base, VkCommandBuffer cb) {
    tex_t t = {0}; t.serial = im->serial; t.d = im->d; t.L = im->L; t.mem = (uint8_t *)im->mem; t.pool = (pool_t *)im->vpool;   // (the pool: a sparse residency image again)
    if (im->usage & VK_IMAGE_USAGE_STORAGE_BIT) t.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;   // (made with storage use, or upgraded to it: its storage use and learned formats stay)
    vka_img *n = img_create(&t, &im->f, base);
    if (!n) return 0;
    // Going finer but the address space (which still counts this image's own) did not take it: the image stays as it is, rather than one at a coarser level or dense
    // (and a sparse image is not swapped for a dense one from a finer level: a large memory jump when only the residency image was refused)
    if ((base < im->base && (n->base >= im->base || (im->rs && !n->rs))) || (n->base == im->base && n->levels == im->levels && !!n->rs == !!im->rs)) {
        int floored = base < im->base;
        uint64_t need = n->bneed > im->va ? n->bneed : im->va + 1;   // (a start finer than im->base asks for more than im itself: n's ask may be of a coarser level)
        if (n->dcap) im->dcap = 1;   // (its dense images are capped: sparse_refresh does not make this one again)
        g_img_bytes -= n->bytes; img_destroy(n);
        if (floored) { im->bfloor = im->base; im->bneed = need; }   // (tried again once what the finer level asked for is free)
        return 0;
    }
    vka_img *old = calloc(1, sizeof *old);
    if (!old) { g_img_bytes -= n->bytes; img_destroy(n); return 0; }
    old->img = im->img; old->m = im->m; old->views = im->views; old->rs = im->rs; old->va = im->va;
    uint32_t ob = im->base, ol = im->levels; uint64_t obytes = im->bytes;
    g_img_bytes -= im->bytes;
    im->img = n->img; im->m = n->m; im->views = NULL; im->usage = n->usage; im->cflags = n->cflags; im->nvf = n->nvf; memcpy(im->vf, n->vf, sizeof im->vf); im->w = n->w; im->h = n->h; im->levels = n->levels; im->base = n->base; im->bytes = n->bytes; im->fl = n->fl;
    im->rs = n->rs; im->va = n->va; im->rs_tw = n->rs_tw; im->rs_th = n->rs_th; im->bfloor = n->bfloor; im->bneed = n->bneed; im->dcap = n->dcap;   // (old's address space, still counted, goes back
                                                                                                                           // at its img_destroy: a finer start is tried again once enough is free)
    free(n);
    vka_after(vka_fence_last() + 1, img_destroy, old);
    vka_img_barrier(cb, im->img, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    unsigned nid = redirty_ids(im);
    if (g_rebase++ < 32) VLOG("sparse texture serial %llu %ux%u format %#x: levels %u+%u → %u+%u (%.1f → %.1f MiB of image memory, %u texture IDs written again)", (unsigned long long)im->serial, im->d.width, im->d.height,
                              im->d.format, ob, ol, im->base, im->levels, obytes / 1048576.0, im->bytes / 1048576.0, nid);
    return 1;
}
// A sparse texture whose pages or mappings changed: its finest mapped level moved finer, or two or more levels coarser, → made again; else the changed parts uploaded
static void sparse_refresh(vka_img *im, VkCommandBuffer cb) {
    uint32_t vmin, b = sparse_base(im->vpool, im->mem, &im->d, &im->L, &vmin);
    if (b < im->bfloor && vks_va_free() < im->bneed) b = im->bfloor;   // (levels left out for the sparse address space; tried again once what the finer level asked for is free: a
                                                                          // rebase counts the old image's address space until it goes, vka_after, and a finer start must fit beside the current image)
    if (im->dcap && !im->rs) { uint32_t bd = dense_floor(&im->d, &im->L, b); if (bd > b) b = bd; }   // (a dense image under DM_VK_SPARSE_DENSE_MB: no rebase to a start the cap moves back)
    if (vmin != im->vmin) {   // the views start elsewhere: the texture IDs that name it are written again
        if (g_rebase < 32) VLOG("sparse texture serial %llu %ux%u format %#x: sampled from level %u (was %u)", (unsigned long long)im->serial, im->d.width, im->d.height, im->d.format, vmin, im->vmin);
        im->vmin = vmin; redirty_ids(im);
    }
    // A new image (rebase): its barrier and its whole upload in the upload batch when cb is the replay's (nothing recorded before reads the new image)
    if (im->d.target != NVN_TEXTURE_TARGET_3D && (b < im->base || b >= im->base + 2)) {
        VkCommandBuffer ucb = cb && cb == vka_rp_cb() && vka_up_on() ? vka_up_begin() : VK_NULL_HANDLE;
        int made = img_rebase(im, b, ucb ? ucb : cb);
        if (made) upload_sparse(im, ucb ? ucb : cb, 1);
        if (ucb) vka_up_end();
        if (made) return;
    }
    upload_sparse(im, cb, 0);
}
// ---------- Large images (diagnostic, DM_VK_BIGIMG_MB) ----------
// For each image of at least DM_VK_BIGIMG_MB (default 64; memrun-style runs set 16): its first GPU write (vka_img_written_at: frame and site), the draws that bound it for sampling
// (id_view), and the other textures found over its storage (a texture of the same storage and shape shares the image, same_shape; one of another shape or format gets an image
// of its own, so content drawn through one is not in the other). The ctl stats add the largest ones the GPU has not written (vka_tex_big_stats). Caller holds g_tmu
static uint64_t big_min(void) { double mb = VKA_ENVF("DM_VK_BIGIMG_MB", 64.0); return mb > 0 ? (uint64_t)(mb * 1048576.0) : UINT64_MAX; }
static int ranges_meet(const uint8_t *a, uint64_t an, const uint8_t *b, uint64_t bn) { return a && b && a < b + bn && b < a + an; }
static void ovl_add(vka_img *big, uint64_t serial) { if (big->novl < 4) big->ovl[big->novl] = serial; big->novl++; }
static void big_note(vka_img *im, const tex_t *t) {   // a new image of texture t
    uint64_t mn = big_min(); static _Atomic int nl;
    if (!t->mem || mn == UINT64_MAX) return;
    for (int i = 0; i < g_nbig; i++) { vka_img *b = g_big[i];
        if (b == im || !ranges_meet(b->mem, b->L.size, t->mem, t->L.size)) continue;
        ovl_add(b, t->serial);
        if (atomic_fetch_add(&nl, 1) < 32) VLOG("large image serial %llu (%ux%u format %#x, storage %p+%#llx): texture serial %llu %ux%ux%u layers %u format %#x flags %#x target %d over its storage (%p+%#llx), an image of its own%s",
            (unsigned long long)b->serial, b->w, b->h, b->d.format, (const void *)b->mem, (unsigned long long)b->L.size, (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->L.layers,
            t->d.format, t->d.flags, t->d.target, (const void *)t->mem, (unsigned long long)t->L.size, im->m.z ? " (zero-shared)" : ""); }
    if (im->m.size < mn) return;
    for (int i = 0; i < g_nlive; i++) { vka_img *o = g_live[i];
        if (o == im || !ranges_meet(o->mem, o->L.size, t->mem, t->L.size)) continue;
        ovl_add(im, o->serial);
        if (atomic_fetch_add(&nl, 1) < 32) VLOG("large image serial %llu (%ux%u format %#x, storage %p+%#llx): made over the storage of texture serial %llu %ux%u format %#x flags %#x (%p+%#llx, %s)",
            (unsigned long long)im->serial, im->w, im->h, im->d.format, (const void *)t->mem, (unsigned long long)t->L.size, (unsigned long long)o->serial, o->w, o->h, o->d.format, o->d.flags,
            (const void *)o->mem, (unsigned long long)o->L.size, o->gpu_owned ? "GPU-written" : "not GPU-written"); }
    if (g_nbig < 64) g_big[g_nbig++] = im;
}
static void big_share(vka_img *im, const tex_t *t) {   // texture t shares im (same storage and shape)
    if (im->m.size < big_min() || t->serial == im->serial) return;
    ovl_add(im, t->serial);
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VLOG("large image serial %llu (%ux%u format %#x): texture serial %llu (format %#x) of the same storage and shape shares it", (unsigned long long)im->serial,
                                                                  im->w, im->h, im->d.format, (unsigned long long)t->serial, t->d.format);
}
void vka_tex_big_stats(char *b, size_t n) {
    uint64_t mn = big_min(); if (n) b[0] = 0;
    if (mn == UINT64_MAX || !n) return;
    pthread_mutex_lock(&g_tmu);
    vka_img *top[8]; int nt = 0, all = 0;
    for (int i = 0; i < g_nlive; i++) { vka_img *im = g_live[i];
        if (im->gpu_owned || im->mode != ST_ZERO || im->from_mem || im->m.size < mn) continue;
        all++;
        int k = nt < 8 ? nt++ : 8; if (k == 8) { if (im->m.size <= top[7]->m.size) continue; k = 7; }
        while (k > 0 && top[k - 1]->m.size < im->m.size) { top[k] = top[k - 1]; k--; }
        top[k] = im; }
    size_t l = (size_t)snprintf(b, n, "large images the GPU has not written: %d", all);
    for (int i = 0; i < nt && l < n; i++) { vka_img *im = top[i];
        l += (size_t)snprintf(b + l, n - l, "; serial %llu %ux%u format %#x %.0f MiB%s, sampled by %u draws, %d refs, %u other textures over its storage", (unsigned long long)im->serial, im->w, im->h, im->d.format,
                              im->m.size / 1048576.0, im->m.z ? " zero-shared" : "", im->nsamp, im->refs, im->novl);
        for (uint32_t k = 0; k < im->novl && k < 4 && l < n; k++) { smap_ent *e = map_get(im->ovl[k]);
            l += (size_t)snprintf(b + l, n - l, "%s%llu%s", k ? " " : " (", (unsigned long long)im->ovl[k], !e || !e->im ? "?" : e->im == im ? "=" : e->im->gpu_owned ? "W" : "-"); }
        if (im->novl && l < n) l += (size_t)snprintf(b + l, n - l, ")"); }
    pthread_mutex_unlock(&g_tmu);
}

// ---------- Zero-shared images ----------
// A large image whose content is the GPU's (ST_ZERO: render targets, copy destinations, shader images) holds zeros until the GPU first writes it, and many engines make such
// targets long before they draw into them, or never: Mario Kart World 1.8.0 keeps four 16384² R8 terrain targets (341 MiB each, flags SPARSE | COMPRESSIBLE, no sparse
// residency for 8-bit formats on the Adreno 840) and about 300 MB of other cleared images that its scene never writes. On the Switch such a texture costs only its pool
// storage. So a new image of at least DM_VK_ZSHARE_MB (default 4; NVN storage bytes) that is dense, single-sampled, not 3D, not block-compressed, not linear and not a display
// texture, made with ST_ZERO content, is created with VK_IMAGE_CREATE_ALIAS_BIT and bound at offset 0 of one zeroed allocation per identical create info (vka_imgmem.c
// vka_imem_bind_zero; Vulkan's "Memory Aliasing": images of identical create info with ALIAS_BIT bound at the same offset read the memory alike). Each image's first use clears
// it to zero behind a full barrier as before (zeros onto zeros, which also sets that image's layout and the driver's compression metadata). Before its first write (vka_tex_own:
// an attachment at render-pass begin, a clear, a copy or blit destination, a buffer-to-image copy, a shader image, a CPU re-upload) it gets memory of its own (img_own): a new
// image of the same texture, cleared to zero in the upload batch (nothing recorded before reads it), swapped in place as img_storage_upgrade does (every serial and view that
// shares it follows; the recording memo and the texture IDs that name it are made again), the old one destroyed after the submission, or once its holders let it go.
// A write that comes without it is logged [RED] (vka_img_written_at). DM_VK_ZSHARE=0 (live: images made from then on): every image has memory of its own, as before
static uint64_t g_zown;
// A depth / stencil image's first content (its zero clear at its first use, img_first_use, or with the memory of its own a zero-shared one gets, img_own) is recorded into
// the submission being recorded when no pass is open there, not into the upload batch: a clear has no staging for the batch to retire. On Turnip (Adreno 840, Mainline
// Turnip v32) a depth image first cleared in the upload batch (another command buffer, earlier on the queue) and then cleared and drawn into with LRZ by a pass right after a
// pass over another depth target lost the device (docs/reference/rendering.md "Turnip hangs in the first 3D frame of a cold run"); with the clear in the pass's own command
// buffer it did not. No valid-usage rule of ours was found broken (queue order, a full barrier at the batch's end), so this is a workaround for the driver, whose cause is
// open; it holds for every driver. DM_VK_DS_FIRST_HERE=0 (live): through the upload batch, as before
static int ds_here(const vka_img *im, VkCommandBuffer cb) { return im->f.kind >= 3 && cb && cb == vka_rp_cb() && !vka_rp_is_open() && VKA_ENV("DM_VK_DS_FIRST_HERE", 1); }
static int img_own(vka_img *im, VkCommandBuffer cb) {   // caller holds g_tmu; 1 = im has memory of its own
    if (!im->m.z) return 1;
    tex_t t = {0}; t.serial = im->serial; t.mem = (uint8_t *)im->mem; t.d = im->d; t.L = im->L;
    if (im->usage & VK_IMAGE_USAGE_STORAGE_BIT) t.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;   // (made with storage use, or upgraded to it)
    VkCommandBuffer ucb = !vka_scr_up && !ds_here(im, cb) && cb && cb == vka_rp_cb() && vka_up_on() ? vka_up_begin() : VK_NULL_HANDLE, rc = ucb ? ucb : cb;
    vka_img *n = rc ? img_create(&t, &im->f, im->base) : NULL;   // (g_zwant is 0: memory of its own)
    if (!n) { if (ucb) vka_up_end();
        static _Atomic int k; if (atomic_fetch_add(&k, 1) < 8) VRED("zero-shared image serial %llu %ux%u format %#x: no memory of its own (%.0f MiB%s): its writes go to the memory it shares", (unsigned long long)im->serial,
                                                                      im->w, im->h, im->d.format, im->m.size / 1048576.0, rc ? "" : ", no command buffer");
        return 0; }
    vka_img_barrier(rc, n->img, n->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    VkImageSubresourceRange rg = {n->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (n->f.kind >= 3) { VkClearDepthStencilValue z = {0, 0}; vk.vkCmdClearDepthStencilImage(rc, n->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg); }
    else { VkClearColorValue z = {{0}}; vk.vkCmdClearColorImage(rc, n->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg); }
    vka_barrier(rc);
    if (ucb) vka_up_end();
    n->inited = 1;
    VkImage oi = im->img; vka_imem om = im->m; void *ov = im->views;
    im->img = n->img; im->m = n->m; im->views = NULL; im->usage = n->usage; im->bytes = n->bytes; im->fl = n->fl;
    n->img = oi; n->m = om; n->views = ov; n->bytes = 0;
    if (im->holds) { n->zold = im->zold; im->zold = n; }   // (a holder may read im->img unlocked: the old image stays until it lets go, vka_tex_drop)
    else vka_after(vka_fence_last() + 1, img_destroy, n);   // (after the submission being recorded, which may hold commands that read it)
    atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release);
    unsigned nid = redirty_ids(im);
    vka_imem_zowned();
    if (g_zown++ < 16) VLOG("zero-shared image serial %llu %ux%u layers %u format %#x: memory of its own at its first write (%.1f MiB, frame %llu, %u texture IDs written again)", (unsigned long long)im->serial,
                            im->w, im->h, im->layers, im->d.format, im->bytes / 1048576.0, (unsigned long long)vka_frame(), nid);
    return 1;
}
void vka_tex_own(vka_img *im, VkCommandBuffer cb) {
    if (!im || !im->m.z) return;   // (m.z changes on the recording thread only)
    if (!vka_up_on() && cb && cb == vka_rp_cb() && vka_rp_is_open()) vka_rp_end();   // (no upload batch: the clear goes into cb, outside a pass)
    pthread_mutex_lock(&g_tmu); img_own(im, cb); pthread_mutex_unlock(&g_tmu);
}

// Adreno's low-resolution depth (LRZ) across depth buffers, after nx2android's Vulkan backend: its driver applied the LRZ of the depth buffer used before in the binning of
// later passes on other depth images and culled whole triangles (Xenoblade Chronicles 3's cloud dome, 13 Sentinels' checkerboard of stale bins there). A transfer write into
// the image a pass switches away from drops it; a one-texel read before a pass that loads its depth drops a stale one of its own. vka_draw.c rp_begin calls this before a
// pass with a depth image when DM_VK_LRZ_TOUCH=1 (experimental, live, default 0: no game here is shown to need it yet). The image switched away from is kept to this
// submission (its last fence), so the copy never meets a freed image
static void lrz_copy(VkCommandBuffer cb, vka_img *im, int write) {
    if (!im || !im->img || !(im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || im->samples > 1) return;   // (a multisampled image cannot be copied to a buffer)
    vka_span s; if (!vka_scratch(16, 16, &s)) return;
    VkBufferImageCopy c = {s.off, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1}};
    vka_barrier(cb); vk.vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, s.buf, 1, &c); vka_barrier(cb);
    if (write) { vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c); vka_barrier(cb); }   // the same texel back: unchanged
}
void vka_lrz_touch(VkCommandBuffer cb, vka_img *cur, int loads) {
    vka_img *prev = NULL;
    pthread_mutex_lock(&g_tmu);
    if (g_lrz_prev && g_lrz_prev != cur) { prev = g_lrz_prev; uint64_t f = vka_fence_last() + 1; if (prev->last_fence < f) prev->last_fence = f; }
    g_lrz_prev = cur;
    pthread_mutex_unlock(&g_tmu);
    if (prev) lrz_copy(cb, prev, 1);
    if (loads) lrz_copy(cb, cur, 0);
}

// ---------- Soft textures (vka_soft.h; profile tex_soft) ----------
// How many of the finest levels a soft texture leaves out: DM_VK_TEX_SOFT_LEVELS (live, 1 by default, 2 with RAM saver Strong, DM_VK_RAM_SAVER=2; 1 to 3), leaving at least two levels. Each level out quarters what
// is left: 1 keeps a quarter of the texture, 2 a sixteenth. For a game whose textures in use alone overrun memory (Mario Kart World on a 12 GB device: 3.9 GB of images in use)
static uint32_t soft_levels(uint32_t levels) {
    uint32_t n = (uint32_t)VKA_ENV("DM_VK_TEX_SOFT_LEVELS", VKA_ENV("DM_VK_RAM_SAVER", 0) >= 2 ? 2 : 1); if (n < 1) n = 1; if (n > 3) n = 3;
    return levels > 2 && n > levels - 2 ? levels - 2 : n;
}
static uint32_t d_levels_of(const tex_t *t) { return t->d.levels ? (uint32_t)t->d.levels : 1; }
// A large block-compressed texture from the game's files (vksoft_candidate, with content from its storage: ST_TRACK / ST_FILL) is an image from texture level 1 (img_create's
// base, the mechanism a sparse texture's left-out levels use): uploads deswizzle texture level image level + base (upload_, upload_mt), views, render targets and copies map
// texture levels through vka_img_lv / vksoft_view, and a view of level 0 starts at level 1 while a copy of level 0 is skipped. What the game sees differently: softer texels
// where level 0 would be sampled, and a size query, an explicit level of detail or a texel fetch with a level in a shader sees the image's numbering (one level lower, half
// the size), as for sparse textures. A copy out of a soft texture, or into its level 0, makes it whole first (soft_harden: a new image from level 0, uploaded from its
// storage, swapped in place as img_own does), and its storage stays whole for every texture made over it from then on. Ported from plumber-racer-2 (MIT, copyright seedds:
// nvn_mtl.m tex_soft, tex_soft_level, soft_harden). Not ported: tex_soft_release / soft_sweep, which give the guest pages only level 0 holds back to the system. On Android
// a texture's pool is placed Vulkan memory once the GPU has an address in it (vka_mem.c): one VkDeviceMemory, committed when allocated, mapped at the pool's address, so
// dropping those pages (madvise) frees nothing; releasing them would take splitting the pool's allocation (open). DM_VK_TEX_SOFT=0 / 1 overrides the profile (live: images made from then on)
static int soft_on(void) {
    // RAM saver (DM_VK_RAM_SAVER) or <=12 GiB low-RAM devices (DM_VK_LOW_RAM_SOFT, default 1) turn soft textures on when the profile allows it; DM_VK_TEX_SOFT=0 / 1 still wins.
    int low_ram_soft = DM_GAME_RAM_SAVER_SOFT && VKA_ENV("DM_VK_LOW_RAM_SOFT", 1) && vka_low_ram();
    int on = VKA_ENV("DM_VK_TEX_SOFT", DM_GAME_TEX_SOFT || low_ram_soft || (DM_GAME_RAM_SAVER_SOFT && VKA_ENV("DM_VK_RAM_SAVER", 0))) != 0;
    static _Atomic int logged; if (on && !atomic_exchange(&logged, 1)) VLOG("soft textures: large block-compressed textures from the game's files kept without their finest level (profile tex_soft / low-RAM; DM_VK_TEX_SOFT=0 turns it off)");
    return on;
}
static int soft_want(const tex_t *t, const vka_fmt *f, int mode) {   // caller holds g_tmu
    if (mode != ST_TRACK && mode != ST_FILL) return 0;
    const nvn_texdesc *d = &t->d;
    vksoft_tex c = {(uint32_t)d->width, (uint32_t)d->height, (uint32_t)d->levels, d->samples > 1 ? (uint32_t)d->samples : 1, f->bw, t->has_layout, t->mem != NULL,
                    d->target == NVN_TEXTURE_TARGET_2D || d->target == NVN_TEXTURE_TARGET_2D_ARRAY, t->pool && pool_sparse(t->pool),
                    (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) != 0};
    return f->kind < 3 && vksoft_candidate(&c) && !vksoft_has(&g_soft_hard, (uint64_t)(uintptr_t)t->mem) && soft_on();
}
static void soft_line(char *b, size_t n) {   // caller holds g_tmu
    snprintf(b, n, "soft textures: %llu now without their finest level, %.1f MiB of storage left out of their images (%llu made, %llu made whole again: the game copied from them)",
             (unsigned long long)g_soft_n, g_soft_bytes / 1048576.0, (unsigned long long)g_soft_made, (unsigned long long)g_soft_whole);
}
static void soft_note(vka_img *im, const tex_t *t) {   // a new soft image (caller holds g_tmu)
    if (!im->base) return;   // (img_create_ starts it at 0 when it could not; DM_VK_TEX_SOFT_LEVELS may start it at 2 or 3)
    im->soft = 1; im->soft_saved = vksoft_saved(nvn_tex_level_offset(&t->d, im->base ? im->base : 1), im->layers);
    g_soft_n++; g_soft_bytes += im->soft_saved; g_soft_made++;
    if (g_soft_made <= 4) VLOG("soft texture serial %llu %ux%u layers %u levels %u format %#x: an image of its levels %u-%u (%.1f MiB of storage left out)", (unsigned long long)t->serial,
                               t->d.width, t->d.height, im->layers, t->d.levels, t->d.format, im->base, t->d.levels - 1, im->soft_saved / 1048576.0);
    if (!(g_soft_made & (g_soft_made - 1)) || !(g_soft_made % 1024)) { char b[300]; soft_line(b, sizeof b); VLOG("%s", b); }   // (1, 2, 4, ... and every 1024th; the ctl stats print it too)
}
void vka_tex_soft_stats(char *b, size_t n) { pthread_mutex_lock(&g_tmu); soft_line(b, n); pthread_mutex_unlock(&g_tmu); }

// ---------- Where the image memory goes (diagnostic, the ctl stats) ----------
// The live images by content and by why the cache keeps them (vktl_evictable's reasons), and the largest ones: for a game whose images in use overrun memory (Mario Kart World,
// 3.9 GB on a 12 GB device) this says which lever helps - smaller texture assets (soft textures, compressed or resized), render targets (resolution), or images kept by a rule
static int g_psi_shrink;    // the pressure policy is pressed past its shrink mark at the last update: GPU-written images may go too (vktl_evictable)
static int g_img_pinned;    // DM_VK_IMG_LIMIT_MB is set: the pinned limit replaces the policy's rule, its working set and its guard (vktl_ws_active)
// The texture cache's switches (vka_texlimit.h): DM_VK_IMG_RESERVE_MB picks the RAM reserve's rule, DM_VK_IMG_PSI the pressure policy, and the three marks its thresholds
static vktl_cfg img_cfg(void) {
    vktl_cfg c = vktl_cfg_default();
    c.mb = VKA_ENV("DM_VK_IMG_RESERVE_MB", 0);
    c.psi = VKA_ENV("DM_VK_IMG_PSI", 1);
    c.hold = VKA_ENVF("DM_VK_IMG_PSI_HOLD", VKTL_PSI_HOLD);
    c.ease = VKA_ENVF("DM_VK_IMG_PSI_EASE", VKTL_PSI_EASE);
    c.shrink = VKA_ENVF("DM_VK_IMG_PSI_SHRINK", VKTL_PSI_SHRINK);
    c.saver = VKA_ENV("DM_VK_RAM_SAVER", vka_low_ram() ? 1 : 0);
    return vktl_cfg_check(c);   // (vktl_cfg_check: a hold mark at or under the ease mark flaps, so the defaults fill in for it)
}
enum { IK_GPU, IK_ZERO_SHARED, IK_BC, IK_RAW, IK_SPARSE, IK_CLEARED, IK_N };
static const char *const ik_name[IK_N] = {"GPU-written", "zero-shared, not yet written", "from storage, block-compressed", "from storage, uncompressed", "sparse", "cleared, never written"};
enum { IR_HELD, IR_NEW, IR_FENCE, IR_RECENT, IR_WS, IR_GPU_GRACE, IR_EVICTABLE, IR_N };
static const char *const ir_name[IR_N] = {"held", "never used", "GPU not done", "used in the last 2 frames", "in the working set", "GPU-written, kept", "evictable"};
static int img_kind(const vka_img *im) {
    if (im->gpu_owned) return IK_GPU;
    if (im->m.z) return IK_ZERO_SHARED;
    if (im->mode == ST_SPARSE || im->rs) return IK_SPARSE;
    if (im->mode == ST_TRACK || im->mode == ST_FILL) return im->f.bw > 1 ? IK_BC : IK_RAW;
    return IK_CLEARED;
}
// Whether the prune would skip this image for the working set, with the switches in force: what makes IR_WS (vktl_skip_ws, the same predicate the prune loop calls)
static int ws_kept(uint64_t cur, uint64_t last) { vktl_cfg c = img_cfg(); return vktl_skip_ws(&c, g_img_pinned > 0, cur, last); }
static int img_keep_reason(const vka_img *im, uint64_t cur, uint64_t done, int ws) {   // ws: vktl_skip_ws says this image is the working set
    if (im->holds) return IR_HELD;
    if (!im->last_frame || cur <= im->last_frame) return IR_NEW;
    if (im->last_fence && done < im->last_fence) return IR_FENCE;
    uint64_t age = cur - im->last_frame;
    if (age < VKTL_KEEP_FRAMES) return IR_RECENT;
    if (ws) return IR_WS;
    if (im->gpu_owned && !(g_psi_shrink && age >= VKTL_GPU_FRAMES)) return IR_GPU_GRACE;
    return IR_EVICTABLE;
}
void vka_tex_kind_log(void) {
    pthread_mutex_lock(&g_tmu);
    uint64_t cur = vka_frame(), done = vka_done(), kb[IK_N] = {0}, rb[IR_N] = {0}, kr[IK_N][IR_N] = {{0}}, soft_b = 0, bc_big = 0;
    int kn[IK_N] = {0}, rn[IR_N] = {0}, soft_n = 0;
    enum { TOP = 16 }; vka_img *top[TOP]; int nt = 0;
    for (int i = 0; i < g_nlive; i++) {
        vka_img *im = g_live[i]; int k = img_kind(im), r = img_keep_reason(im, cur, done, ws_kept(cur, im->last_frame));
        kb[k] += im->bytes; kn[k]++; rb[r] += im->bytes; rn[r]++; kr[k][r] += im->bytes;
        if (im->soft) { soft_n++; soft_b += im->bytes; } else if (k == IK_BC && im->bytes >= 4 * 1048576ull) bc_big += im->bytes;
        int j = nt < TOP ? nt++ : TOP; if (j == TOP) { if (im->bytes <= top[TOP - 1]->bytes) continue; j = TOP - 1; }
        while (j > 0 && top[j - 1]->bytes < im->bytes) { top[j] = top[j - 1]; j--; }
        top[j] = im;
    }
    char b[1600]; size_t l = (size_t)snprintf(b, sizeof b, "ctl: images by content, frame %llu:", (unsigned long long)cur);
    for (int k = 0; k < IK_N && l < sizeof b; k++) {
        if (!kn[k]) continue;
        l += (size_t)snprintf(b + l, sizeof b - l, " %s %.0f MiB (%d;", ik_name[k], kb[k] / 1048576.0, kn[k]);
        for (int r = 0; r < IR_N && l < sizeof b; r++) if (kr[k][r]) l += (size_t)snprintf(b + l, sizeof b - l, " %s %.0f", ir_name[r], kr[k][r] / 1048576.0);
        if (l < sizeof b) l += (size_t)snprintf(b + l, sizeof b - l, ");");
    }
    VLOG("%s", b);
    l = (size_t)snprintf(b, sizeof b, "ctl: images by why they stay:");
    for (int r = 0; r < IR_N && l < sizeof b; r++) l += (size_t)snprintf(b + l, sizeof b - l, " %s %.0f MiB (%d);", ir_name[r], rb[r] / 1048576.0, rn[r]);
    if (l < sizeof b) snprintf(b + l, sizeof b - l, " soft textures %.0f MiB (%d); block-compressed from storage, 4 MiB or more and not soft, %.0f MiB", soft_b / 1048576.0, soft_n, bc_big / 1048576.0);
    VLOG("%s", b);
    for (int i = 0; i < nt; i++) {
        vka_img *im = top[i];
        VLOG("ctl: image %d: serial %llu %ux%ux%u layers %u levels %u (from %u) format %#x vk %d samples %u, %.1f MiB, %s, %s (last used %lld frames ago), %d holds, sampled by %u draws%s%s",
             i + 1, (unsigned long long)im->serial, im->w, im->h, im->depth, im->layers, im->levels, im->base, im->d.format, (int)im->f.vk, im->samples, im->bytes / 1048576.0,
             ik_name[img_kind(im)], ir_name[img_keep_reason(im, cur, done, ws_kept(cur, im->last_frame))], im->last_frame ? (long long)(cur - im->last_frame) : -1LL, im->holds, im->nsamp,
             im->soft ? ", soft" : "", im->is_video ? ", video" : "");
    }
    pthread_mutex_unlock(&g_tmu);
}
// The image of a soft texture made again from level 0 and uploaded whole from its storage, swapped in place (every serial and view that shares it follows; the texture IDs
// that name it are written again); the old image goes after the submission being recorded, or once its holders let it go. Caller holds nvn_pool_use and g_tmu; 1 = whole
static int soft_harden(vka_img *im, VkCommandBuffer cb, const char *why) {
    if (!im->soft) return 1;
    vksoft_add(&g_soft_hard, (uint64_t)(uintptr_t)im->mem);   // (textures made over this storage from now on are whole)
    if (img_pool_dead(im)) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 4) VRED("soft texture serial %llu %ux%u format %#x: %s, but its pool was finalized: its finest level cannot be read again (that copy of it is skipped)",
                                                                                   (unsigned long long)im->serial, im->d.width, im->d.height, im->d.format, why); return 0; }
    tex_t t = {0}; t.serial = im->serial; t.mem = (uint8_t *)im->mem; t.d = im->d; t.L = im->L;
    VkCommandBuffer ucb = !vka_scr_up && cb && cb == vka_rp_cb() && vka_up_on() ? vka_up_begin() : VK_NULL_HANDLE, rc = ucb ? ucb : cb;
    vka_img *n = rc ? img_create(&t, &im->f, 0) : NULL;
    if (!n) { if (ucb) vka_up_end();
        static _Atomic int k; if (atomic_fetch_add(&k, 1) < 4) VRED("soft texture serial %llu %ux%u format %#x: %s, but no whole image was made%s: its finest level stays out (that copy of it is skipped)",
                                                                  (unsigned long long)im->serial, im->d.width, im->d.height, im->d.format, why, rc ? "" : " (no command buffer)");
        return 0; }
    if (im->gpu_owned) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 4) VRED("soft texture serial %llu: %s after the GPU wrote it: made whole from its storage, which does not hold those writes (open)", (unsigned long long)im->serial, why); }
    VkImage oi = im->img; vka_imem om = im->m; void *ov = im->views; uint64_t ob = im->bytes; uint32_t ow = im->w, oh = im->h;
    im->img = n->img; im->m = n->m; im->views = NULL; im->usage = n->usage; im->bytes = n->bytes; im->w = n->w; im->h = n->h; im->levels = n->levels; im->base = 0;
    im->cflags = n->cflags; im->nvf = n->nvf; memcpy(im->vf, n->vf, sizeof im->vf); im->fl = n->fl; im->pool_fit = n->pool_fit;   // (the new image's format list, as img_storage_upgrade takes it)
    n->img = oi; n->m = om; n->views = ov; n->bytes = 0; g_img_bytes -= ob;
    if (im->holds) { n->zold = im->zold; im->zold = n; }   // (a holder may read im->img unlocked: the old image stays until it lets go, vka_tex_drop)
    else vka_after(vka_fence_last() + 1, img_destroy, n);   // (after the submission being recorded, which may hold commands that read it)
    im->soft = 0; g_soft_n--; g_soft_bytes -= im->soft_saved; g_soft_whole++;
    atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release);
    unsigned nid = redirty_ids(im);
    vka_img_barrier(rc, im->img, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    if (im->track) upload_tracked(im, &t, rc); else upload_fill(im, &t, rc);
    VkCommandBuffer ec = vka_up_cur(rc); if (ec) vka_barrier(ec);
    if (ucb) { vka_up_point(vka_up_cur(ucb)); vka_up_end(); }
    if (g_soft_whole <= 4 || !(g_soft_whole & (g_soft_whole - 1)))
        VLOG("soft texture serial %llu %ux%u layers %u format %#x: %s: made whole (%ux%u → %ux%u, %.1f → %.1f MiB, %u texture IDs written again; %llu so far)", (unsigned long long)im->serial,
             im->d.width, im->d.height, im->layers, im->d.format, why, ow, oh, im->w, im->h, ob / 1048576.0, im->bytes / 1048576.0, nid, (unsigned long long)g_soft_whole);
    return 1;
}
void vka_tex_soft_copy(vka_img *im, int dst_level, VkCommandBuffer cb) {
    if (!im || !im->soft || dst_level > 0) return;   // (soft changes on the recording thread only; a copy into level 1 or coarser goes into the image's levels: vka_img_lv)
    if (!vka_up_on() && cb && cb == vka_rp_cb() && vka_rp_is_open()) vka_rp_end();   // (no upload batch: the upload goes into cb, outside a pass)
    nvn_pool_use(1); pthread_mutex_lock(&g_tmu);   // (the upload reads guest storage: no pool is finalized under it; taken before g_tmu, as vka_tex_prepare does)
    soft_harden(im, cb, dst_level < 0 ? "the game copies from it" : "the game copies into its finest level");
    pthread_mutex_unlock(&g_tmu); nvn_pool_use(0);
}

// The content a new image of t starts with (storage_mode), decided before the image is made (vka_tex_get: a zero-shared image is made only for ST_ZERO)
static int first_mode(const tex_t *t, const vka_fmt *f, int cpu) {
    int samples = t->d.samples > 1 ? t->d.samples : 1, vpool = t->pool && pool_sparse(t->pool);
    uint64_t seen; uint8_t *c = samples == 1 && t->mem && !vpool ? gw_content(t->mem, t->L.size, &seen) : NULL;   // the content the mode's "holds data" checks look at
    int mode = samples == 1 ? storage_mode(t, c ? c : t->mem, f, cpu, g_first_sampled) : ST_ZERO;
    free(c);
    return mode;
}
static __thread int t_up_first;   // EVOLVED: 284-fix1 M7 — set while an image takes its first content (img_first_use), so upload() names it "first" and not a re-upload
static void img_first_use_(vka_img *im, const tex_t *t, VkCommandBuffer cb, int mode);
static void img_first_use(vka_img *im, const tex_t *t, VkCommandBuffer cb, int mode) { t_up_first = 1; img_first_use_(im, t, cb, mode); t_up_first = 0; }
static void img_first_use_(vka_img *im, const tex_t *t, VkCommandBuffer cb, int mode) {
    vka_img_barrier(cb, im->img, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    im->inited = 1;
    if (mode != ST_ZERO) im->from_mem = 1;
    im->mode = (uint8_t)mode;
    if (im->rs && mode == ST_ZERO && sparse_gpu(t, &im->f)) { im->vbind = 1; sparse_bind(im, cb, 1); }   // (a GPU-written sparse texture: its tiles bound before the clear below)
    // (an upload into the upload batch may send it and go on in the next one: vka_up_cur is where it ended; NULL: none could be begun after a GPU hang)
    if (mode == ST_TRACK) { im->track = 1; im->span = nvn_dirty_span(t->mem, t->L.size); upload_tracked(im, t, cb); g_st_up[mode]++; if ((cb = vka_up_cur(cb))) vka_barrier(cb); return; }
    if (mode == ST_SPARSE) { im->vtrack = 1; upload_sparse(im, cb, 1); g_st_up[mode]++; if ((cb = vka_up_cur(cb))) vka_barrier(cb); return; }
    if (mode == ST_FILL) { upload_fill(im, t, cb); g_st_up[mode]++; if ((cb = vka_up_cur(cb))) vka_barrier(cb); return; }   // the copy before the draw or copy that reads it
    g_st_up[ST_ZERO]++;
    VkImageSubresourceRange rg = {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (im->f.kind >= 3) { VkClearDepthStencilValue z = {0, 0}; vk.vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg); }
    else if (!compressed(&im->f)) { VkClearColorValue z = {{0}}; vk.vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg); }
    else if (t->mem) { im->from_mem = 1; upload_fill(im, t, cb); cb = vka_up_cur(cb); }   // a compressed texture with no data yet: its storage (zeros) is a valid block pattern; Vulkan cannot clear it
    if (cb) vka_barrier(cb);
}

static void img_evict_locked(vka_img *im) {
    if (!im) return;
    redirty_ids(im);
    map_del_im(im);
    im->refs = 1;
    unref_locked(im);
}
// The texture cache's limit (vka_texlimit.h): measured from the device every 60 frames (15 under memory pressure), or DM_VK_IMG_LIMIT_MB. Images over it are evicted least recently
// used first, never one used in this frame or the last, and never one of the working set (the scene's own images, which evicting only makes the next frames upload again); a working
// set larger than the limit stays (logged), as uploading it again every frame costs far more than the memory
static uint64_t g_img_lim, g_lim_frame, g_prune_dry, g_img_ws;   // g_img_ws: the working set at the last limit update (vktl_in ws_bytes)
static vktl_psi g_psi;   // the pressure policy across updates (vktl_psi_update: hysteresis, so a spike does not flap the limit)
static uint64_t meminfo_kb(const char *buf, const char *key) { const char *p = strstr(buf, key); return p ? strtoull(p + strlen(key), NULL, 10) : 0; }
// /proc/pressure/memory: the share of the last 10 s that some (full: every) task stalled on memory, in percent (-1 = not known). Android's lmkd decides by these, not by MemAvailable
static void psi_read(double *some, double *full) {   // either may be NULL
    if (some) *some = -1;
    if (full) *full = -1;
    int fd = open("/proc/pressure/memory", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    char b[256]; ssize_t n = read(fd, b, sizeof b - 1); close(fd);
    if (n <= 0) return;
    b[n] = 0;
    double sv = vktl_psi_field(b, VKTL_PSI_SOME), fv = vktl_psi_field(b, VKTL_PSI_FULL);
    if (some && sv >= 0.0) *some = sv;
    if (full && fv >= 0.0) *full = fv;
}
// The bytes of the images used in the last VKTL_WS_FRAMES frames: what the scene is drawing with, which evicting only makes it upload them again (vktl_pressure_limit)
static uint64_t img_ws_bytes(uint64_t cur_frame) {   // caller holds g_tmu
    if (!cur_frame) return 0;
    uint64_t ws = 0;
    for (int i = 0; i < g_nlive; i++) {
        const vka_img *im = g_live[i];
        if (im->last_frame && cur_frame >= im->last_frame && cur_frame - im->last_frame <= VKTL_WS_FRAMES) ws += im->bytes;
    }
    return ws;
}
// The profile's low-RAM keys (vka_lowram.h): decided once, from MemTotal, which does not change. One line says whether they apply, for a profile that sets them
int vka_low_ram(void) {
    static _Atomic int on = -1;
    int r = atomic_load(&on);
    if (r >= 0) return r;
    int has = DM_GAME_LOW_RAM_PLACE_PART_MB || DM_GAME_LOW_RAM_IMG_CACHE_MAX_MB || DM_GAME_LOW_RAM_APP_POOL_MB, force = VKA_ENV("DM_VK_LOW_RAM", -1);
    uint64_t total = 0;
    if (has) {
        int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) { char buf[2048]; ssize_t n = read(fd, buf, sizeof buf - 1); close(fd); if (n > 0) { buf[n] = 0; total = meminfo_kb(buf, "MemTotal:") << 10; } }
    }
    r = vklr_applies(has, total, force);
    int exp = -1;
    if (atomic_compare_exchange_strong(&on, &exp, r) && has)
        VLOG("low-RAM profile keys %s: MemTotal %.0f MiB%s (placed parts from %d MiB, image cache at most %d MiB, reported memory total %d MiB; DM_VK_LOW_RAM=0 / 1 overrides)", r ? "apply" : "do not apply",
             total / 1048576.0, force >= 0 ? (force ? ", DM_VK_LOW_RAM=1" : ", DM_VK_LOW_RAM=0") : total && total <= VKLR_MEM_TOTAL_MAX ? ", 12 GiB or less" : ", over 12 GiB",
             DM_GAME_LOW_RAM_PLACE_PART_MB, DM_GAME_LOW_RAM_IMG_CACHE_MAX_MB, DM_GAME_LOW_RAM_APP_POOL_MB);
    return atomic_load(&on);
}
int vka_low_ram_place_part_mb(void) { return DM_GAME_LOW_RAM_PLACE_PART_MB && vka_low_ram() ? DM_GAME_LOW_RAM_PLACE_PART_MB : 0; }
// Read by hle_svc.c at the SDK's start, before the Vulkan device: vka_low_ram needs only /proc/meminfo, the switches (vka_ctl.c, getenv until the control thread sets one) and LOG
int vka_low_ram_app_pool_mb(void) { return DM_GAME_LOW_RAM_APP_POOL_MB && vka_low_ram() ? DM_GAME_LOW_RAM_APP_POOL_MB : 0; }
// The `image cache pressure` line (DM_VK_IMG_DIAG seconds, 0 = off): the numbers the eviction policy decides on, and what it has cost so far. The `ctl stats` line prints the same
// state on demand, so a run needs this only to see it over time
static void img_diag(const vktl_in *in, uint64_t lim, uint64_t imgs, const vktl_cfg *c, int pressed) {   // caller holds g_tmu
    double secs = VKA_ENVF("DM_VK_IMG_DIAG", 0.0);
    if (secs <= 0) return;
    static uint64_t next; static uint64_t last_n, last_b, last_en, last_eb;
    uint64_t now = now_ns();
    if (now < next) return;
    next = now + (uint64_t)(secs * 1e9);
    double full = -1; if (c->psi) { double some = in->psi_some10; psi_read(&some, &full); }
    VLOG("image cache pressure: limit %.0f MiB, images %.0f MiB (working set %.0f MiB in %d frames), MemAvailable %.0f MiB of %.0f MiB (reserve %.0f), PSI some avg10 %.1f %% / full %.1f %%; %s; since the last line made %llu images (%.0f MiB), evicted %llu (%.0f MiB)",
         lim / 1048576.0, imgs / 1048576.0, in->ws_bytes / 1048576.0, VKTL_WS_FRAMES, in->mem_avail / 1048576.0, in->mem_total / 1048576.0, vktl_reserve(in->mem_total, c, pressed) / 1048576.0,
         in->psi_some10 < 0 ? 0 : in->psi_some10, full < 0 ? 0 : full, !c->psi ? "pressure term off (DM_VK_IMG_PSI=0)" : pressed ? "under memory pressure: an eighth of RAM reserved, what is not the working set given back from the shrink mark" : "no memory pressure: the RAM rule",
         (unsigned long long)(g_img_made_n - last_n), (g_img_made_b - last_b) / 1048576.0, (unsigned long long)(g_img_evict_n - last_en), (g_img_evict_b - last_eb) / 1048576.0);
    last_n = g_img_made_n; last_b = g_img_made_b; last_en = g_img_evict_n; last_eb = g_img_evict_b;
}
void vka_tex_cache_stats(char *b, size_t n) {   // the `ctl stats` line's texture-cache state (vka_ctl.c): the same numbers as img_diag, plus the counters since start
    vktl_cfg c = img_cfg();
    pthread_mutex_lock(&g_tmu);
    vktl_in in = {.img_bytes = g_img_bytes + vka_imem_zbytes(), .ws_bytes = g_img_ws};
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) { char buf[2048]; ssize_t r = read(fd, buf, sizeof buf - 1); close(fd);
                   if (r > 0) { buf[r] = 0; in.mem_total = meminfo_kb(buf, "MemTotal:") << 10; in.mem_avail = meminfo_kb(buf, "MemAvailable:") << 10; } }
    double full = -1; if (c.psi) psi_read(&in.psi_some10, &full);
    int pressed = g_psi.pressed;
    snprintf(b, n, "texture cache: limit %.0f MiB, images %.0f MiB in %d (working set %.0f MiB), MemAvailable %.0f of %.0f MiB (reserve %.0f, %s), PSI some avg10 %.1f %% / full %.1f %% (%s); made %llu images (%.0f MiB), evicted %llu (%.0f MiB)",
             g_img_lim / 1048576.0, in.img_bytes / 1048576.0, g_nlive, g_img_ws / 1048576.0, in.mem_avail / 1048576.0, in.mem_total / 1048576.0,
             vktl_reserve(in.mem_total, &c, pressed) / 1048576.0, c.mb > 0 ? "DM_VK_IMG_RESERVE_MB" : !c.psi ? "an eighth: no pressure term" : pressed ? "an eighth: under pressure" : "a 32nd: no pressure",
             in.psi_some10 < 0 ? 0 : in.psi_some10, full < 0 ? 0 : full, c.psi == 0 ? "pressure term off" : pressed ? "pressed" : "the RAM rule",
             (unsigned long long)g_img_made_n, g_img_made_b / 1048576.0, (unsigned long long)g_img_evict_n, g_img_evict_b / 1048576.0);
    pthread_mutex_unlock(&g_tmu);
}
static void img_limit_update(uint64_t cur_frame) {   // caller holds g_tmu
    vktl_cfg cfg = img_cfg();
    int env = VKA_ENV("DM_VK_IMG_LIMIT_MB", 0);
    g_img_pinned = env > 0;
    if (g_img_lim && cur_frame < g_lim_frame + (g_psi.pressed ? 15 : 60)) return;
    g_lim_frame = cur_frame;
    uint64_t imgs = g_img_bytes + vka_imem_zbytes();
    vktl_in in = {.img_bytes = imgs, .psi_some10 = -1};
    if (env <= 0) {
        int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) { char buf[2048]; ssize_t n = read(fd, buf, sizeof buf - 1); close(fd);
                       if (n > 0) { buf[n] = 0; in.mem_total = meminfo_kb(buf, "MemTotal:") << 10; in.mem_avail = meminfo_kb(buf, "MemAvailable:") << 10; } }
        // Memory pressure (vktl_pressure_limit): /proc/pressure/memory, read before the limit so the reserve rule and the pressure term decide on the same state
        if (cfg.psi) psi_read(&in.psi_some10, NULL);
        uint32_t heap = V.local_type < V.memp.memoryTypeCount ? V.memp.memoryTypes[V.local_type].heapIndex : 0;
        if (heap < V.memp.memoryHeapCount) in.heap_size = V.memp.memoryHeaps[heap].size;
        static PFN_vkGetPhysicalDeviceMemoryProperties2 gmp2;
        if (V.mem_budget && !gmp2) gmp2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)vk.vkGetInstanceProcAddr(V.inst, "vkGetPhysicalDeviceMemoryProperties2");
        if (V.mem_budget && gmp2 && heap < VK_MAX_MEMORY_HEAPS) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &bp};
            gmp2(V.pd, &mp); in.heap_budget = bp.heapBudget[heap]; in.heap_usage = bp.heapUsage[heap];
        }
        in.ws_bytes = img_ws_bytes(cur_frame);
    }
    if (env > 0) g_psi.pressed = 0;   // (DM_VK_IMG_LIMIT_MB replaces the limit: pressure is not measured, so its state must not stay pressed: 15-frame updates, no margin)
    int was = g_psi.pressed, pressed = env <= 0 ? vktl_psi_update(&g_psi, &cfg, in.psi_some10, in.mem_total, in.mem_avail) : 0;
    uint64_t lim = env > 0 ? (uint64_t)env << 20 : vktl_limit(&in, &cfg, pressed), old = g_img_lim;
    // The profile's low-RAM ceiling (low_ram_img_cache_max_mb, vka_lowram.h): on top of the measured limit, which still acts below it; DM_VK_IMG_LIMIT_MB replaces both
    uint64_t measured = lim, ceil_mb = env <= 0 && DM_GAME_LOW_RAM_IMG_CACHE_MAX_MB && vka_low_ram() ? DM_GAME_LOW_RAM_IMG_CACHE_MAX_MB : 0;
    lim = vklr_ceiling(lim, ceil_mb << 20);
    // EVOLVED: 281 item 6 — DM_VK_MEM_LEVEL=1 (Low End; the Low End 30 preset and Game settings › Uso de memória): the image cache at most 2,048 MiB or a quarter of the
    // RAM, the smaller; DM_VK_IMG_LIMIT_MB still replaces it
    { uint64_t c = env <= 0 ? atomic_load(&g_mem_press) : 0; if (c && lim > c) lim = c; }   // EVOLVED: 282 item 10 (MemAvailable under 1,024 MiB: images given back)
    if (env <= 0 && VKA_ENV("DM_VK_MEM_LEVEL", 0) >= 1) { uint64_t q = in.mem_total ? in.mem_total / 4 : 0, c = 2048ull << 20; if (q && q < c) c = q; if (lim > c) lim = c; }
    // The state vktl_pressure_limit gives RAM back in, and so the one vktl_evictable may take a GPU-written image in: the policy's own shrink mark, not a literal. With the
    // pressure term off there is no such state, so the gate stays shut, as the build before this rule had it
    g_psi_shrink = env <= 0 && cfg.psi == 1 && pressed && in.psi_some10 >= cfg.shrink;
    if (pressed != was) {
        if (pressed) g_m9_psi++;   // (284 M9: PSI pressure events)
        static _Atomic int np;
        if (atomic_fetch_add(&np, 1) < 32) VLOG("image cache: memory pressure %.1f %% (some avg10): %s, limit %llu MiB, images %.0f MiB (working set %.0f MiB, MemAvailable %.0f MiB, reserve %.0f MiB)", in.psi_some10 < 0 ? 0 : in.psi_some10,
                                                 pressed ? (in.psi_some10 >= cfg.shrink ? "shrinking" : "holding") : "eased, the RAM rule again", (unsigned long long)(lim >> 20), imgs / 1048576.0,
                                                 in.ws_bytes / 1048576.0, in.mem_avail / 1048576.0, vktl_reserve(in.mem_total, &cfg, pressed) / 1048576.0);
    }
    g_img_lim = lim; g_img_ws = in.ws_bytes;
    uint64_t d = lim > old ? lim - old : old - lim;
    static _Atomic int nl;
    if ((!old || d >= 512 * VKTL_MIB) && atomic_fetch_add(&nl, 1) < 16) {
        if (env > 0) VLOG("image cache limit %llu MiB (DM_VK_IMG_LIMIT_MB; images %.0f MiB)", (unsigned long long)(lim >> 20), imgs / 1048576.0);
        else if (lim < measured) VLOG("image cache limit %llu MiB: the profile's ceiling on a low-RAM device (low_ram_img_cache_max_mb; measured %llu MiB): images %.0f MiB, MemTotal %.0f MiB, MemAvailable %.0f MiB",
                                      (unsigned long long)(lim >> 20), (unsigned long long)(measured >> 20), imgs / 1048576.0, in.mem_total / 1048576.0, in.mem_avail / 1048576.0);
        else VLOG("image cache limit %llu MiB: images %.0f MiB, MemTotal %.0f MiB, MemAvailable %.0f MiB (reserve %.0f), image heap %.0f MiB, budget %.0f MiB, usage %.0f MiB%s",
                  (unsigned long long)(lim >> 20), imgs / 1048576.0, in.mem_total / 1048576.0, in.mem_avail / 1048576.0, vktl_reserve(in.mem_total, &cfg, pressed) / 1048576.0,
                  in.heap_size / 1048576.0, in.heap_budget / 1048576.0, in.heap_usage / 1048576.0, V.mem_budget ? "" : " (no VK_EXT_memory_budget)");
    }
    img_diag(&in, lim, imgs, &cfg, pressed);
}
void vka_tex_mem_pressure(int on) {   // vka_perf.c, once a pace window: MemAvailable under 1,024 MiB or not
    if (!on) { atomic_store(&g_mem_press, 0); return; }
    { void vka_preup_pressure(void); vka_preup_pressure(); }   // (286 item 2: pre-uploads not taken yet cancelled)
    if (!atomic_load(&g_mem_press)) { uint64_t u = g_img_bytes + vka_imem_zbytes_nolock(); atomic_store(&g_mem_press, u ? u / 4 * 3 : 1); }
}
void vka_tex_mem_now(uint64_t *lim, uint64_t *used) { *lim = g_img_lim; *used = g_img_bytes + vka_imem_zbytes(); }   // EVOLVED: 281 item 6 (the "memory:" line)
// EVOLVED: 273 — DM_VK_RETIRE_DEAD_IMAGES (erickmendes22/Swap2-Native@dbdc11c, rewritten; vka_retire.h, t_android_retire): images of finalized pools let go
#include "vka_retire.h"
static uint64_t g_dead_imgs, g_dead_bytes;
// Forget an image the cache alone holds: every reference is a serial-map entry (smap_n == refs), nothing holds it, no region writes are queued, no level child sees it.
// Its slots are written again (the null view for a finalized pool), its map entries go, and the last reference frees it after its fence (unref_locked)
static int img_forget_locked(vka_img *im) {
    if (!im || im->holds || im->rw_pend || im->nkids || !im->smap_n || im->smap_n != im->refs) return 0;
    redirty_ids(im); map_del_im(im); im->refs = 1; unref_locked(im);
    return 1;
}
static void vka_tex_retire_dead_locked(void) {
    if (!VKA_ENV("DM_VK_RETIRE_DEAD_IMAGES", 1)) return;
    static uint64_t seen, checked; static int retry;
    uint64_t frame = vka_frame(), fin = nvn_pool_fin();
    if (!vkrt_due(frame, fin, seen, checked, retry)) return;
    seen = fin; checked = frame; retry = 0;
    for (int id = 1; id < g_ntreg; id++) {   // the images a live registration names (another pool's slot, an alias): pinned for this look
        const treg_ent *te = &g_treg[id];
        if (!te->t.serial || (te->t.pool && te->pgen && nvn_pool_live(te->t.pool, NULL, NULL) != te->pgen)) continue;
        smap_ent *se = map_get(te->t.serial);
        if (se && se->im) se->im->pool_frame = frame;
    }
    uint64_t done = vka_done(), bytes = 0, count = 0;
    for (int i = g_nlive - 1; i >= 0; i--) {   // (descending: a freed image's slot takes the last one, already looked at)
        if (i >= g_nlive) continue;
        vka_img *im = g_live[i];
        if (!im->pool || !im->pgen || !img_pool_dead(im)) continue;
        if (!vkrt_retire(1, im->pool_frame == frame, 1, im->gpu_owned != 0, im->holds, (int)im->rw_pend, im->nkids, im->last_fence && done < im->last_fence,
                         frame, im->last_frame, im->smap_n, (uint32_t)im->refs)) { retry = 1; continue; }
        uint64_t n = im->bytes;
        if (img_forget_locked(im)) { bytes += n; count++; } else retry = 1;
    }
    if (count) {
        g_dead_imgs += count; g_dead_bytes += bytes;
        VLOG("finalized-pool images retired (DM_VK_RETIRE_DEAD_IMAGES): %llu images, %.1f MiB released after their fences; %llu images, %.1f MiB in all",
             (unsigned long long)count, bytes / 1048576.0, (unsigned long long)g_dead_imgs, g_dead_bytes / 1048576.0);
    }
}
// EVOLVED: 273 — DM_NVN_RT_DEAD (vka_rtdead.h; seedds/nxnative, Metal there): GPU-written images another image drew over and unused for 3 s go, every 30 frames. On by default
#include "vka_rtdead.h"
static uint64_t g_rd_n, g_rd_bytes;
static int g_arb_press, g_rd_force;   // EVOLVED: 273 — §13.4: the arbiter pressed the image cache; a dead-target pass now, without the idle wait
static void vka_tex_rt_dead_locked(void) {
    static uint64_t at; uint64_t frame = vka_frame();
    if ((!VKA_ENV("DM_NVN_RT_DEAD", 1) && !g_rd_force) || !frame || (frame < at + 30 && !g_rd_force) || !g_nlive) return;
    at = frame;
    vkrd_img *v = malloc(sizeof *v * (size_t)g_nlive); uint8_t *dead = malloc((size_t)g_nlive); vka_img **ims = malloc(sizeof *ims * (size_t)g_nlive); int n = 0;
    if (v && dead && ims) {
        uint64_t done = vka_done();
        for (int i = 0; i < g_nlive; i++) { vka_img *im = g_live[i]; if (!im->mem || !im->L.size || im->par || im->nkids) continue;
            ims[n] = im; v[n++] = (vkrd_img){(uint64_t)(uintptr_t)im->mem, (uint64_t)(uintptr_t)im->mem + im->L.size, im->last_frame, im->wr_frame, im->gpu_owned != 0,
                                              im->holds || im->rw_pend || (im->last_fence && done < im->last_fence) || im->smap_n != (uint32_t)im->refs}; }
        int nd = vkrd_dead(v, n, g_rd_force ? frame + VKRD_IDLE : frame, dead); uint64_t bytes = 0, k = 0;   // (forced: no idle wait)
        for (int i = 0; i < n && nd; i++) if (dead[i]) { uint64_t b = ims[i]->bytes; if (img_forget_locked(ims[i])) { bytes += b; k++; } }
        if (k) { g_rd_n += k; g_rd_bytes += bytes;
            static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 64) VLOG("render targets drawn over and unused for 3 s, released (DM_NVN_RT_DEAD): %llu images, %.1f MiB; %llu, %.1f MiB in all",
                                                                          (unsigned long long)k, bytes / 1048576.0, (unsigned long long)g_rd_n, g_rd_bytes / 1048576.0); }
    }
    free(v); free(dead); free(ims);
}
// EVOLVED: 273 — §13.4 (vka_memarb.c): VKMA_BLOCKS presses the image cache (its pressed target, as under memory pressure, until the arbiter is calm), VKMA_DEAD_RT
// releases dead render targets now; the bytes the images took less
static void vka_tex_prune_locked(void);
uint64_t vka_tex_arbiter(int act) {   // (act 0: calm again, the cache's own target)
    pthread_mutex_lock(&g_tmu);
    uint64_t before = g_img_bytes;
    g_arb_press = (act & 2) != 0;
    if (act & 4) { g_rd_force = 1; vka_tex_rt_dead_locked(); g_rd_force = 0; }
    if (act & 2) vka_tex_prune_locked();
    uint64_t after = g_img_bytes;
    pthread_mutex_unlock(&g_tmu);
    return before > after ? before - after : 0;
}
typedef struct { vka_img *im; uint64_t last; int gpu; } prune_ent;
static int prune_cmp(const void *a, const void *b) { const prune_ent *x = a, *y = b; return vktl_order(x->gpu, x->last, y->gpu, y->last); }
static void vka_tex_prune_locked(void) {
    uint64_t cur_frame = vka_frame();
    if (!cur_frame) return;
    vktl_cfg cfg = img_cfg();
    img_limit_update(cur_frame);
    int pressed = g_psi.pressed || g_arb_press;   // (EVOLVED: 273 — §13.4: or the arbiter's)
    uint64_t limit_bytes = g_img_lim, total_bytes = g_img_bytes + vka_imem_zbytes();
    // DM_VK_PRUNE_MS=<ms> (0, the default: all at once): the most replay-thread time a frame gives to evictions. A prune takes the cache from its limit down a sixteenth,
    // about 900 images in Mario Kart World at a 2300 MiB limit, and that took 0.8-1.2 s in one frame on Turnip (Adreno 740; each race lap met one). With a budget the
    // evictions go on in the next frames (g_prune_more) until the target is reached; the cache is over its limit by what was made meanwhile
    static uint64_t prune_frame, prune_ns; static int g_prune_more;
    uint64_t budget_ns = (uint64_t)VKA_ENV("DM_VK_PRUNE_MS", 0) * 1000000ull, t_prune = 0;
    if (!budget_ns) g_prune_more = 0;
    if (!vktl_prune_due(total_bytes, limit_bytes, vktl_target(limit_bytes, g_img_ws, &cfg, pressed), g_prune_more)) { g_prune_more = 0; return; }
    if (g_prune_dry == cur_frame) return;   // (dry: this frame had nothing to evict; a miss after it finds nothing new)
    if (budget_ns) {
        if (prune_frame != cur_frame) { prune_frame = cur_frame; prune_ns = 0; }
        if (prune_ns >= budget_ns) return;
        t_prune = now_ns();
    }
    static prune_ent *c; static int ccap; int nc = 0;
    if (ccap < g_nlive) { ccap = g_nlive + 256; c = realloc(c, (size_t)ccap * sizeof *c); }
    uint64_t done_fence = vka_done(); int video = dm_movie_playing();
    // A texture a shader reads only through the pool (a bindless handle from a record in a storage buffer: Ocarina of Time's lightmaps) is never bound by a draw,
    // so its last_frame does not move: evicting it rewrote its slot (redirty_ids), write_tex made it again at the next submission, and the cache evicted and
    // remade thousands of images a second (Turnip under 1 fps, a crash in Qualcomm's driver). An image a live pool slot names is in use: it stays, and a working
    // set over the limit is kept (logged below). Only with DM_VK_EAGER_TEX=1 (default 0): without it no image is made for a slot alone, so nothing to keep
    int pool_keep = VKA_ENV("DM_VK_EAGER_TEX", 0), npool = 0;
    if (pool_keep)
        for (int id = 1; id < g_ntreg; id++) {
            const treg_ent *te = &g_treg[id];
            if (!te->t.serial || (te->t.pool && te->pgen && nvn_pool_live(te->t.pool, NULL, NULL) != te->pgen)) continue;   // (a finalized pool's slot has the null view: treg_dead)
            smap_ent *se = map_get(te->t.serial);
            if (se && se->im && se->im->pool_frame != cur_frame) { se->im->pool_frame = cur_frame; npool++; }
        }
    uint64_t gpu_kept = 0; int ngpu_kept = 0;
    // The shipped pressure policy (DM_VK_IMG_PSI=1) also keeps the working set out of the candidates: the target is never under it, but the array order is the LRU order and
    // a GPU-only image is protected for 120 frames, so the oldest candidate can be one the scene used 3 frames ago (and g_img_ws is up to 60 frames stale). With the pressure
    // term off (DM_VK_IMG_PSI=0) there is none of that: the cache is the build before this rule. A pinned limit replaces the rule, and this guard with it
    int pinned = g_img_pinned > 0;
    for (int i = 0; i < g_nlive; i++) {
        vka_img *im = g_live[i];
        if (pool_keep && im->pool_frame == cur_frame) continue;
        // EVOLVED: 272 — igawa6/peanuts-native@4eae465a: + rw_pend, an image with region writes still queued is not evicted (they hold it by pointer)
        if (im->nkids) continue;   // (a level child's parent: its children see its image)
        if (vktl_skip_ws(&cfg, pinned, cur_frame, im->last_frame)) continue;
        if (vktl_evictable(cur_frame, im->last_frame, im->holds + (int)im->rw_pend, im->gpu_owned, im->is_video && video, im->last_fence && done_fence < im->last_fence, g_psi_shrink))
            c[nc++] = (prune_ent){im, im->last_frame, im->gpu_owned != 0};
        else if (im->gpu_owned) { gpu_kept += im->bytes; ngpu_kept++; }
    }
    qsort(c, (size_t)nc, sizeof *c, prune_cmp);
    uint64_t target = vktl_target(limit_bytes, g_img_ws, &cfg, pressed), bytes_freed = 0; int pruned = 0;
    // An eviction is whole images, so one of them can cross what the target respects: refused when what would be left is under what the policy keeps. A zero-shared image
    // (im->bytes 0, its bytes the shared allocation's, counted once in total_bytes and released with the last image of its create info) is not predicted here: it is never
    // in the working set either (that exclusion ran above), and the working set is what this guard protects. The prerequisite is vktl_sub's: a lone image is the whole cache
    uint64_t last_age = 0;
    int cut = 0;
    for (int k = 0; k < nc && total_bytes > target; k++) {
        if (budget_ns && vktl_budget_spent(budget_ns, k, prune_ns + (now_ns() - t_prune))) { cut = 1; break; }
        if (vktl_guard_ws(&cfg, pinned, total_bytes, (uint64_t)c[k].im->bytes, g_img_ws)) continue;
        uint64_t before = g_img_bytes + vka_imem_zbytes();
        if (c[k].gpu) {   // (only under hard memory pressure: the image comes back empty, so say so)
            static _Atomic int ng;
            if (atomic_fetch_add(&ng, 1) < 8) VRED("image cache: GPU-written image serial %llu %ux%u format %#x evicted under memory pressure: it is made again empty when the game uses it",
                                                   (unsigned long long)c[k].im->serial, c[k].im->w, c[k].im->h, c[k].im->d.format);
        }
        img_evict_locked(c[k].im);
        uint64_t after = g_img_bytes + vka_imem_zbytes(), b = before > after ? before - after : 0;
        pruned++; bytes_freed += b; total_bytes = after; last_age = cur_frame - c[k].last;   // (skipped candidates break the array's order: not c[pruned - 1])
    }
    if (budget_ns) { prune_ns += now_ns() - t_prune; g_prune_more = cut; }
    g_img_evict_n += (uint64_t)pruned; g_img_evict_b += bytes_freed;
    if (pruned) {
        static _Atomic int n; static int was_cut;   // (a prune spread over frames is one line, its first)
        int quiet = was_cut; was_cut = cut;
        if (!quiet && atomic_fetch_add(&n, 1) < 128)
            VLOG("image cache pruned: evicted %d images unused for %llu+ frames (%.1f MiB freed, %d live remaining, %.1f MiB, limit %.0f MiB)%s",
                 pruned, (unsigned long long)last_age, bytes_freed / 1048576.0, g_nlive, total_bytes / 1048576.0, limit_bytes / 1048576.0,
                 cut ? "; the frame's budget is spent, the rest in the next frames (DM_VK_PRUNE_MS)" : "");
    }
    if (total_bytes > limit_bytes && !cut) {   // what is left is in use: kept over the limit (logged when the excess first appears and each time it grows by 256 MiB)
        g_prune_dry = cur_frame;
        static uint64_t logged; static _Atomic int n;
        if (total_bytes >= logged + 256 * VKTL_MIB && atomic_fetch_add(&n, 1) < 8) {
            logged = total_bytes;
            VLOG("image cache over its limit: %.0f MiB of images, limit %.0f MiB; the rest was used in the last %d frames, is held, is named by a texture pool slot (%d images) or is GPU-written (%d images, %.0f MiB: its content cannot be uploaded again), so it stays",
                 total_bytes / 1048576.0, limit_bytes / 1048576.0, VKTL_KEEP_FRAMES, npool, ngpu_kept, gpu_kept / 1048576.0);
        }
    }
}

// ---------- Level children ----------
// On the Switch textures over the same pool memory are one storage. A texture whose storage is levels k.. of a live image's (nvn_tex_level_of: the same format and the same
// layout level by level) is a child of that image: par's VkImage seen from level k, not an image of its own. Mario Tennis Fever draws its far shadows through a 3584x3584 depth
// texture over level 1 of its 7168x7168 shadow map and samples the map: made an image of its own, the far shadows never reached the map (a tree's shadow half drawn).
// The parent is looked for where its level k would put it (nvn_tex_parent_off, k 1-4), among the live images of that storage address. Only a parent made first, of one layer and
// one sample, not sparse, soft, zero-shared, video or a child itself; it is not evicted while it has children and neither is remade (img_storage_upgrade). Caller holds g_tmu
static vka_img *level_child(const tex_t *t, const vka_fmt *f) {
    if (!t->mem || t->d.target != NVN_TEXTURE_TARGET_2D || !VKA_ENV("DM_VK_LEVEL_SHARE", 1)) return NULL;
    uint32_t cn = t->d.levels ? t->d.levels : 1;
    for (unsigned k = 1; k <= 4; k++) {
        uint64_t off = nvn_tex_parent_off(&t->d, k);
        if (!off || off > (uintptr_t)t->mem) continue;
        const uint8_t *pm = t->mem - off; int lk; unsigned kk = 0;
        for (vka_img *p = live_first(pm, &lk); p; p = live_next(p, pm, &lk)) {
            if (p->par || p->base || p->rs || p->soft || p->m.z || p->is_video || p->pdead || img_pool_dead(p) || p->f.vk != f->vk || p->layers != 1 || p->samples != 1 ||
                k + cn > p->levels || !nvn_tex_level_of(&p->d, &t->d, off, &kk) || kk != k) continue;
            vka_img *c = calloc(1, sizeof *c);
            if (!c) return NULL;
            c->serial = t->serial; c->mem = t->mem; c->d = t->d; c->L = t->L;
            c->img = p->img; c->f = p->f; c->usage = p->usage; c->aspect = p->aspect; c->cflags = p->cflags; c->nvf = p->nvf; memcpy(c->vf, p->vf, sizeof c->vf); c->fl = p->fl;
            c->w = p->w; c->h = p->h; c->depth = p->depth; c->layers = p->layers; c->levels = p->levels; c->samples = p->samples;
            c->refs = 1; c->inited = 1; c->gpu_owned = p->gpu_owned; c->mode = p->mode; c->pool = p->pool; c->pgen = p->pgen; c->pfin = p->pfin;
            c->par = p; c->lvk = k; p->refs++; p->nkids++;
            static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16)
                VLOG("texture serial %llu %ux%u format %#x (%u levels) over level %u of serial %llu's storage (%ux%u, %u levels): that level of its image, not an image of its own (DM_VK_LEVEL_SHARE=0: its own)",
                     (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, cn, k, (unsigned long long)p->serial, p->w, p->h, p->levels);
            return c;
        }
    }
    return NULL;
}
#include "vka_resscale.inc"   // PEANUTS: resolution scale (DM_RES_SCALE)

void vka_rpx_read(const void *im);   // vka_draw.c (286 item 9a)
static int pu_on(void) { return VKA_ENV("DM_VK_TEX_PREUPLOAD", 0) != 0; }   // EVOLVED: 286 item 2 (vka_preup.inc; opt-in, pooled + batched)
#include "vka_preup.inc"   // EVOLVED: 286 item 2 — pre-uploads (the vk-preup thread)
vka_img *vka_tex_get(const tex_t *t, VkCommandBuffer cb) {
    if (!t || !t->serial || !vka_ok()) return NULL;
    if (atomic_load_explicit(&g_pu_hold, memory_order_relaxed)) { uint64_t w0 = now_ns(); pthread_mutex_lock(&g_tmu); atomic_fetch_add(&g_pu_waited_ns, now_ns() - w0); atomic_fetch_add(&g_pu_waited_n, 1); }   // (287 item 4)
    else pthread_mutex_lock(&g_tmu);
    smap_ent *e = map_get(t->serial);
    if (e) {
        vka_img *im = e->im;
        if (im) { im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); }
        uint64_t vep = im && !im->is_video && im->mem ? dm_codec_video_epoch() : 0;
        if (vep && im->vep != vep) {   // (checked again only after a video pool came or went: "Live images" above)
            uint32_t vs = 0; im->vep = vep;
            if (dm_codec_is_video_mem(im->mem, im->L.size, &vs)) {
                im->is_video = 1;
                im->d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
                if (!im->d.stride) im->d.stride = vs ? vs : 7680;
                im->track = 1;
                im->gpu_owned = 0;
                for (int id = 1; id < g_ntreg; id++) {
                    if (g_treg[id].t.serial == t->serial) {
                        g_treg[id].t.d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
                        if (!g_treg[id].t.d.stride) g_treg[id].t.d.stride = im->d.stride;
                    }
                }
                VLOG("texture serial %llu: late video pool detection, marked linear (stride %u)", (unsigned long long)im->serial, im->d.stride);
            }
        }
        pthread_mutex_unlock(&g_tmu);
        return im;
    }
    tex_t t_mod = *t;
    uint32_t vs = 0;
    if (dm_codec_is_video_mem(t->mem, t->L.size, &vs)) {
        t_mod.d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
        if (!t_mod.d.stride) t_mod.d.stride = vs ? vs : 7680;
        t = &t_mod;
    }
    vka_fmt f; vka_img *im = NULL; int throttle = 0;
    if (vka_fmt_of(t->d.format, &f)) {
        // An image whose pool was finalized (img_pool_dead) holds that pool's content. One the GPU drew is taken over by a new texture of the same storage and shape (the GPU
        // draws it again, and a large depth buffer is not made twice), but not one whose content came from the storage: the new pool's storage is the new texture's content,
        // and its pages were never protected for that image, so its tracking would not see the CPU's writes there and it kept the old pool's texels (tiles of the scene
        // before; docs/reference/nvn-objects.md "An image of a finalized pool taken over with its old content")
        int lk; for (vka_img *o = t->mem ? live_first(t->mem, &lk) : NULL; o && !im; o = live_next(o, t->mem, &lk)) if (same_shape(o, t, &f, 1) && !(o->base && sparse_gpu(t, &f)) && (!img_pool_dead(o) || o->gpu_owned)) {
            im = o; im->refs++;
            int revived = im->pdead;
            if (revived) {
                im->pdead = 0; im->track = (im->mode == ST_TRACK);
                im->serial = t->serial;
            }
            if (t->pool && (im->pool != t->pool || revived)) { uint64_t fin = nvn_pool_fin(), g = nvn_pool_live(t->pool, NULL, NULL); if (g) { im->pool = t->pool; im->pfin = fin; im->pgen = g; } } }
        if (!im) im = level_child(t, &f);   // (a texture over mip levels of a live image: that image)
        if (im && !im->par) big_share(im, t);   // (another texture object of the same storage and shape: DM_VK_BIGIMG_MB diagnostic)
        uint32_t vmin = 0, base = sparse_sampled(t, &f) ? sparse_base(t->pool, t->mem, &t->d, &t->L, &vmin) : 0;
        int mode = 0;
        int soft = 0;
        uint64_t t_new = 0; vka_img *pim = NULL;
        if (!im) {
            t_new = now_ns();
            vka_tex_prune_locked();
            mode = first_mode(t, &f, cpuw_take(t->serial, 0));
            soft = !base && soft_want(t, &f, mode);
            // 286 item 2: the image a pre-upload made and filled, when the 285 path would make this same image and upload it from the storage (vka_preup.h)
            pim = g_pu ? pu_take_locked(t, mode == ST_TRACK && !soft && !base && !g_rswant && !vka_nan_on() && cb) : NULL;
            g_zwant = mode == ST_ZERO && !(t->d.flags & NVN_TEXTURE_FLAGS_IMAGE);   // (size: vkz_candidate)
            im = pim ? pim : img_create(t, &f, soft ? soft_levels(d_levels_of(t)) : base);
            g_zwant = 0;
            if (im && soft) soft_note(im, t);   // (a soft texture: from level 1, "Soft textures" above)
        }
        if (im && !im->inited) {
            im->vmin = vmin;
            live_add(im);
            big_note(im, t);
            // Its first content through the upload batch when cb is the replay's (vka_dev.c "Upload batches"): staging that retires on the batch's own completion
            VkCommandBuffer ucb = !ds_here(im, cb) && cb && cb == vka_rp_cb() && vka_up_on() ? vka_up_begin() : VK_NULL_HANDLE;
            if (pim == im) pu_first_use(im, t, ucb ? ucb : cb);   // (286 item 2: filled by its pre-upload)
            else img_first_use(im, t, ucb ? ucb : cb, mode);
            if (ucb) { vka_up_point(vka_up_cur(ucb)); vka_up_end(); }   // (an upload of many pieces, upload_mt, checks the batch budget only here)
            throttle = ucb != VK_NULL_HANDLE;
        }
        if (t_new) { atomic_fetch_add_explicit(&g_new_ns, now_ns() - t_new, memory_order_relaxed); atomic_fetch_add_explicit(&g_new_n, 1, memory_order_relaxed); }
    }
    if (im) { im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); }
    map_put(t->serial, im);
    pthread_mutex_unlock(&g_tmu);
    if (throttle) vka_up_throttle();
    return im;
}
vka_img *vka_tex_acquire(uint64_t serial) {
    pthread_mutex_lock(&g_tmu); smap_ent *e = map_get(serial); vka_img *im = e ? e->im : NULL; if (im) { im->refs++; im->holds++; im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); } pthread_mutex_unlock(&g_tmu); return im;
}
// References to the live images (at most max), for the replayer's dumps; each dropped with vka_tex_drop. Returns how many were taken
int vka_tex_live_refs(vka_img **out, int max) {
    pthread_mutex_lock(&g_tmu); int n = 0;
    for (int i = 0; i < g_nlive && n < max; i++) { vka_img *im = g_live[i]; im->refs++; im->holds++; out[n++] = im; }
    pthread_mutex_unlock(&g_tmu); return n;
}
// (an image made by its holder, frame generation's outputs, starts with a reference and no hold: its last drop finds holds at 0)
void vka_tex_drop(vka_img *im) {
    if (!im) return;
    pthread_mutex_lock(&g_tmu);
    im_unhold_locked(im);
    unref_locked(im);
    pthread_mutex_unlock(&g_tmu);
}
vka_img *vka_tex_ref(vka_img *im) { if (im) { pthread_mutex_lock(&g_tmu); im->refs++; im->holds++; im->last_fence = vka_fence_last(); pthread_mutex_unlock(&g_tmu); } return im; }
static void rw_cancel_locked(vka_img *im);   // PEANUTS: (below, with the region writes' queue)
static void wb_cancel_locked(vka_img *im);   // (below, with the copy-back queue)
void vka_tex_drop_pool(const void *pool) {
    if (!pool) return;
    pthread_mutex_lock(&g_tmu);
    pu_cancel_pool_locked(pool);   // (286 item 2)
    int ndrop = 0;
    uint64_t bytes_dropped = 0;
    for (int i = 0; i < g_nlive; ) {
        vka_img *im = g_live[i];
        // PEANUTS: + !im->holds: an image a holder has (the present's and frame generation's rings keep the last window textures for three presents; a texel read, a
        // capture) is not given up here. The count forced below freed it at its fence while the holder still had the pointer, and the holder's vka_tex_drop then
        // ran on freed memory (or on the image that had taken it: one reference too few there, a second img_destroy later): a game that makes its window textures
        // and their pool again, as some do at a change of console mode, finalizes the pool with those holds standing. Skipped, it is an image of a finalized pool
        // like any other (img_pool_dead): it goes with its last reference, or is evicted once nothing holds it
        if (im->pool == pool && !im->holds) {
            bytes_dropped += im->m.size;
            ndrop++;
            rw_cancel_locked(im);   // PEANUTS: its queued region writes go with it: the count forced below would leave them holding a freed image
            wb_cancel_locked(im);   // a queued copy-back goes with it: the count forced below would leave the queue holding a freed image
            map_del_im(im);
            im->refs = 1;
            unref_locked(im);
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&g_tmu);
    if (ndrop) {
        VLOG("finalized pool %p: evicted %d images (%.1f MiB freed)", pool, ndrop, bytes_dropped / 1048576.0);
    }
}

static _Thread_local int t_view_strict;   // set by id_view's class reinterpretation: a format outside the image's list gives NULL (after it is learned) instead of the image's own format, whose class the shader does not read
VkImageView vka_view(vka_img *im, VkFormat fmt, VkImageViewType type, VkImageAspectFlags asp, uint32_t level, uint32_t nlevels, uint32_t layer, uint32_t nlayers, const VkComponentMapping *swz) {
    VkComponentMapping id = {0}; if (!swz) swz = &id;
    pthread_mutex_lock(&g_tmu);
    int listed = img_lists(im, fmt) || fmt == raw_unorm_twin(im->f.vk);
    if (!listed) {   // a format outside the image's format list (img_create): its own format instead; the pair is learned for the images made from now on (Learned view formats)
        int learned = 0;   // (only uncompressed colour formats of one texel size: vl_learn checks the pair)
        if (im->f.kind <= 2 && !compressed(&im->f)) { pthread_mutex_lock(&g_vlmu); learned = vl_learn(im->f.vk, fmt, im->rsc ? (uint32_t)im->d.width : im->w, im->rsc ? (uint32_t)im->d.height : im->h); /* PEANUTS: by the texture's size for a scaled image (DM_RES_SCALE) */ pthread_mutex_unlock(&g_vlmu); }
        if (learned)
            VLOG("image VkFormat %d (NVN %#x, %ux%u) asked for a view as VkFormat %d, which its format list does not have: viewed in its own format; learned (images of this format and size made from now on, and in the next runs, take it)", im->f.vk, im->d.format, im->w, im->h, fmt);
        else { static struct { VkFormat a, b; } seen[32]; static int ns; int k = 0;
            while (k < ns && !(seen[k].a == im->f.vk && seen[k].b == fmt)) k++;
            if (k == ns && ns < 32) { seen[ns].a = im->f.vk; seen[ns++].b = fmt;
                VRED("image VkFormat %d (NVN %#x, %ux%u) asked for a view as VkFormat %d, which its format list does not have: viewed in its own format%s", im->f.vk, im->d.format, im->w, im->h, fmt,
                     VKA_ENV("DM_VK_VIEW_LEARN", 1) ? " (an image made before the pair was learned, or the table is full)" : " (DM_VK_VIEW_LEARN=0)"); } }
        if (t_view_strict) { pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
        fmt = im->f.vk;
    }
    // Moved to the front when found: an image shared by many textures (one storage, many views) has a long list, and the draws ask for the same few views again and again
    for (view_ent **pv = &VIEWS(im), *v; (v = *pv); pv = &v->next)
        if (v->f == fmt && v->t == type && v->asp == asp && v->l0 == level && v->nl == nlevels && v->a0 == layer && v->na == nlayers && !memcmp(&v->swz, swz, sizeof *swz)) {
            if (pv != &VIEWS(im)) { *pv = v->next; v->next = VIEWS(im); VIEWS(im) = v; }
            pthread_mutex_unlock(&g_tmu); return v->v; }
    // A view in a format without storage use (an sRGB twin, or the image's own format when its storage use comes through a listed format: EXTENDED_USAGE, img_create)
    // leaves storage out; a view in another format that has it (R32_UINT over RGB9E5, R11G11B10 or RGBA8, bound as a shader image) keeps it (vka_fmtlist.h vkfl_view_usage)
    _Static_assert(VKFL_USAGE_STORAGE == VK_IMAGE_USAGE_STORAGE_BIT && VKFL_FEAT_STORAGE_IMAGE == VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, "vka_fmtlist.h usage bits");
    VkImageViewUsageCreateInfo vu = {VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, .usage = vkfl_view_usage(im->usage, feats(fmt))};
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .pNext = vu.usage != im->usage ? &vu : NULL, .image = im->img, .viewType = type, .format = fmt, .components = *swz, .subresourceRange = {asp, level, nlevels, layer, nlayers}};
    VkImageView view = VK_NULL_HANDLE; VkResult r = vk.vkCreateImageView(V.dev, &ci, NULL, &view);
    if (r) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("image view of serial %llu format %d type %d levels %u+%u layers %u+%u: %d", (unsigned long long)im->serial, fmt, type, level, nlevels, layer, nlayers, r); }
    else { view_ent *v = malloc(sizeof *v); *v = (view_ent){VIEWS(im), view, fmt, type, asp, level, nlevels, layer, nlayers, *swz}; VIEWS(im) = v; atomic_fetch_add_explicit(&g_view_made, 1, memory_order_relaxed); }
    pthread_mutex_unlock(&g_tmu);
    return view;
}

// Guest storage → image: every level and layer deswizzled (block-linear) or copied by rows (LINEAR, pitch d.stride) into scratch memory, then one copy per piece
static void upload_(vka_img *im, const tex_t *t, VkCommandBuffer cb, uint64_t *nbytes);
// Large block-linear uploads deswizzled on several threads (DM_VK_UPLOAD_MT, live: helper threads, default 3, 0 = on the calling thread only): a texture's pieces (each level
// and layer) are cut into runs of block rows (nvn_deswizzle_rows, at least ~64 KB each) that the helpers and the calling thread take in turn; the copies are recorded after
// all of them, in the same order as before. Only uploads of at least DM_VK_UPLOAD_MT_MIN bytes (default 256 KB): the first uploads of a level's textures came in loading
// frames, 1-93 textures a frame, all deswizzled on the replay thread one after another
typedef struct { const nvn_texdesc *d; const uint8_t *src; uint8_t *dst; size_t pitch; uint32_t lv, ly, y0, y1; _Atomic int *bad; } up_part;   // bad: its piece's flag
// A part is claimed by compare-and-swap on next while next < n: a helper that wakes late, or comes back from the last batch, can only claim a part of the batch being set up
// once it is complete (p, then next = 0, then n; n = 0 between batches)
static struct { pthread_mutex_t mu; pthread_cond_t cv, done_cv; _Atomic(up_part *) p; _Atomic uint32_t n, next, done; _Atomic int fail; uint64_t gen; int nth; } UP = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};
static pthread_mutex_t g_up_one = PTHREAD_MUTEX_INITIALIZER;   // one parallel upload at a time (another thread's upload runs on its own thread)
static void up_run(void) {   // take parts until none is left
    for (;;) {
        uint32_t i = atomic_load(&UP.next), n = atomic_load(&UP.n);
        if (i >= n) return;
        if (!atomic_compare_exchange_weak(&UP.next, &i, i + 1)) continue;
        up_part *q = &atomic_load(&UP.p)[i];
        if (nvn_deswizzle_rows(q->d, q->lv, q->ly, q->src, q->dst, q->pitch, q->y0, q->y1)) { atomic_store(&UP.fail, 1); atomic_store(q->bad, 1); }
        if (atomic_fetch_add(&UP.done, 1) + 1 == n) { pthread_mutex_lock(&UP.mu); pthread_cond_broadcast(&UP.done_cv); pthread_mutex_unlock(&UP.mu); }
    }
}
static void *up_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk-upload"); vka_fp_host("vk-upload");
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&UP.mu); while (UP.gen == seen) pthread_cond_wait(&UP.cv, &UP.mu); seen = UP.gen; pthread_mutex_unlock(&UP.mu);
        up_run();
    }
    return NULL;
}
// 1 = done in parallel (fail: a piece could not be deswizzled); 0 = not here (the caller does it piece by piece)
static int up_parallel(up_part *p, uint32_t n, int *fail) {
    int want = VKA_ENV("DM_VK_UPLOAD_MT", 3); if (want <= 0 || n < 2) return 0;
    if (want > 6) want = 6;
    if (pthread_mutex_trylock(&g_up_one)) return 0;
    while (UP.nth < want) { pthread_t th; if (pthread_create(&th, NULL, up_main, NULL)) break; pthread_detach(th); UP.nth++; }
    if (!UP.nth) { pthread_mutex_unlock(&g_up_one); return 0; }
    pthread_mutex_lock(&UP.mu);
    atomic_store(&UP.fail, 0); atomic_store(&UP.done, 0); atomic_store(&UP.p, p); atomic_store(&UP.next, 0); atomic_store(&UP.n, n); UP.gen++;
    pthread_cond_broadcast(&UP.cv);
    pthread_mutex_unlock(&UP.mu);
    up_run();   // this thread takes parts too
    pthread_mutex_lock(&UP.mu); while (atomic_load(&UP.done) < n) pthread_cond_wait(&UP.done_cv, &UP.mu); atomic_store(&UP.n, 0); pthread_mutex_unlock(&UP.mu);
    *fail = atomic_load(&UP.fail);
    pthread_mutex_unlock(&g_up_one);
    return 1;
}
// The block-linear pieces of a texture of at least DM_VK_UPLOAD_MT_MIN bytes, deswizzled in parallel into their scratch spans and copied; 0 = not taken (the serial path does it)
static int upload_mt(vka_img *im, const tex_t *t, VkCommandBuffer cb, uint64_t *nbytes) {
    const nvn_texdesc *d = &t->d; const vka_fmt *f = &im->f;
    int is3d = d->target == NVN_TEXTURE_TARGET_3D;
    if (vka_nan_on() || im->is_video || (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) || f->kind >= 3) return 0;
    uint64_t total = 0; uint32_t npieces = im->levels * im->layers;
    for (uint32_t lv = 0; lv < im->levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = is3d ? (im->depth >> lv ? im->depth >> lv : 1) : 1;
        total += (uint64_t)((w + f->bw - 1) / f->bw) * f->bpb * ((h + f->bh - 1) / f->bh) * z * im->layers;
    }
    int minb = VKA_ENV("DM_VK_UPLOAD_MT_MIN", 256 << 10);
    if (total < (uint64_t)(minb > 0 ? minb : 1) || npieces > 4096 || VKA_ENV("DM_VK_UPLOAD_MT", 3) <= 0) return 0;
    typedef struct { vka_span s; uint32_t lv, ly, w, h, z, bx, by; size_t pitch; _Atomic int bad; } piece_t;
    piece_t *pc = malloc(npieces * sizeof *pc); up_part *parts = NULL; uint32_t np = 0, cap = 0;
    if (!pc) return 0;
    uint32_t k = 0;
    for (uint32_t lv = 0; lv < im->levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = is3d ? (im->depth >> lv ? im->depth >> lv : 1) : 1;
        uint32_t bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh; size_t pitch = (size_t)bx * f->bpb, piece = pitch * by * z;
        int rows = nvn_deswizzle_block_rows(d, lv + im->base);   // (the texture's level: image level lv is texture level lv + base, a soft texture's)
        if (rows < 0 || (uint32_t)rows != by) { free(pc); free(parts); return 0; }   // (a shape the serial path reports)
        for (uint32_t ly = 0; ly < im->layers; ly++, k++) {
            piece_t *q = &pc[k]; *q = (piece_t){{0}, lv, ly, w, h, z, bx, by, pitch, 0};
            if (!vka_scratch(piece, 16, &q->s)) goto cut;   // (no scratch: as the serial path, the pieces before it are uploaded)
            // Runs of block rows of at least ~64 KB (all slices of a 3D level in each)
            uint32_t per = (uint32_t)((65536 + pitch * z - 1) / (pitch * z)); if (!per) per = 1;
            for (uint32_t y = 0; y < by; y += per) {
                if (np == cap) { cap = cap ? cap * 2 : 64; up_part *n2 = realloc(parts, cap * sizeof *parts); if (!n2) { free(pc); free(parts); return 0; } parts = n2; }
                parts[np++] = (up_part){d, t->mem, q->s.ptr, pitch, lv + im->base, ly, y, y + per < by ? y + per : by, &q->bad};
            }
        }
    }
cut:;
    int fail = 0; uint64_t td0 = now_ns();
    if (!up_parallel(parts, np, &fail)) { for (uint32_t i = 0; i < np; i++) if (nvn_deswizzle_rows(parts[i].d, parts[i].lv, parts[i].ly, parts[i].src, parts[i].dst, parts[i].pitch, parts[i].y0, parts[i].y1)) { fail = 1; *parts[i].bad = 1; } }
    free(parts); t_up_dec += now_ns() - td0;   // (284-fix1 M7: the parallel deswizzle straight into staging)
    // A piece that could not be deswizzled ends the upload there, as on the serial path: the pieces before it are copied, it and those after it are not
    if (fail) VRED_ONCE("texture serial %llu format %#x target %d: no CPU deswizzle", (unsigned long long)t->serial, d->format, d->target);
    uint64_t bytes = 0, tr0 = now_ns();
    for (uint32_t i = 0; i < k; i++) {
        piece_t *q = &pc[i];
        if (atomic_load(&q->bad)) break;
        VkBufferImageCopy c = {q->s.off, q->bx * f->bw, q->by * f->bh, {im->aspect, q->lv, q->ly, 1}, {0, 0, 0}, {q->w, q->h, q->z}};
        vk.vkCmdCopyBufferToImage(cb, q->s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        bytes += q->pitch * q->by * q->z;
    }
    free(pc); t_up_rec += now_ns() - tr0;
    *nbytes = bytes;
    return 1;
}
// EVOLVED: 284-fix1 M7 — "[m] upload:": uploads over 2 MB by (inside the recording or not) x (first content or re-upload: the CPU wrote) x (the separate upload batch,
// vka_scr_up, or the recording's own command buffer), each with its deswizzle (decode), its plain copies into staging (linear rows) and the recording of its copy
// commands timed apart; the worst with its serial. Timers kept on the uploading thread (t_up_*), filled by upload_ / upload_mt
void vka_m7_upload_line(char *b, size_t n) {
    pthread_mutex_lock(&g_m7u_mu); size_t o = 0; b[0] = 0;
    for (int r = 0; r < 2; r++) for (int e = 0; e < 2; e++) for (int k = 0; k < 2; k++) { typeof(g_m7u[0][0][0]) *c = &g_m7u[r][e][k]; if (!c->n || o >= n) continue;
        o += (size_t)snprintf(b + o, n - o, "%s%s %s %s %llu (%.1f MB, %.1f ms = decode %.1f + staging %.1f + record %.1f)", o ? "; " : "", r ? "in-recording" : "outside", e ? "re-upload" : "first", k ? "batch" : "cb",
                              (unsigned long long)c->n, c->bytes / 1048576.0, c->ns / 1e6, c->dec / 1e6, c->cpy / 1e6, c->rec / 1e6); }
    if (g_m7p_n && o < n) o += (size_t)snprintf(b + o, n - o, "%spartial re-uploads %llu (%.1f MB, %.1f ms; decode/staging/record: not split, upload_rows/parts/bands_tracked deswizzle and copy band by band)",
                                                o ? "; " : "", (unsigned long long)g_m7p_n, g_m7p_bytes / 1048576.0, g_m7p_ns / 1e6);
    g_m7p_n = g_m7p_bytes = g_m7p_ns = 0;
    if (!o) o += (size_t)snprintf(b, n, "none over 2 MB");
    if (g_m7u_worst.ns && o < n) o += (size_t)snprintf(b + o, n - o, "; worst serial %llu %.1f MB %.1f ms (%s, %s, %s)", (unsigned long long)g_m7u_worst.serial, g_m7u_worst.bytes / 1048576.0, g_m7u_worst.ns / 1e6,
                                                        g_m7u_worst.rec ? "in-recording" : "outside", g_m7u_worst.re ? "re-upload" : "first", g_m7u_worst.batch ? "batch" : "cb");
    uint64_t rn = 0, rb = 0, rns = 0; for (int k = 0; k < 2; k++) { rn += g_m7u[1][0][k].n; rb += g_m7u[1][0][k].bytes; rns += g_m7u[1][0][k].ns; }   // (286 item 2: first uploads still in the recording)
    memset(g_m7u, 0, sizeof g_m7u); memset(&g_m7u_worst, 0, sizeof g_m7u_worst); pthread_mutex_unlock(&g_m7u_mu);
    if (o + 2 < n) { o += (size_t)snprintf(b + o, n - o, "; "); if (o < n) pu_line(b + o, n - o, rn, rb, rns); }
}
static void m7_partial(uint64_t serial, uint64_t bytes, uint64_t ns) {
    if (bytes <= (2u << 20)) return; int vka_rec_tid(void); int rec = (int)gettid() == vka_rec_tid();
    pthread_mutex_lock(&g_m7u_mu); g_m7p_n++; g_m7p_bytes += bytes; g_m7p_ns += ns;
    if (ns > g_m7u_worst.ns) g_m7u_worst = (typeof(g_m7u_worst)){serial, bytes, ns, rec, 1, vka_scr_up != 0};
    pthread_mutex_unlock(&g_m7u_mu);
}
static int img_own(vka_img *im, VkCommandBuffer cb);
// EVOLVED: 285 item 9 — "[m] uploadlead:": for each first upload over 2 MB, the time from the texture's first registration by the game (its serial in vka_tex_register)
// to its first use in the recording (the upload's start), beside the decode measured in it: whether the decode could have been done before it was needed.
// The registration stands for "the game made it": the CPU's writes into its storage are not timed per texture (the write-protect faults are counted per window: item 15)
static struct { uint64_t serial, t; } g_m9r[4096]; static uint32_t g_m9_lead[512], g_m9_dec[512]; static int g_m9_n; static uint64_t g_m9_noreg; static pthread_mutex_t g_m9_mu = PTHREAD_MUTEX_INITIALIZER;
void m9_reg(uint64_t serial) { if (!serial || !VKA_DIAG) return; pthread_mutex_lock(&g_m9_mu); typeof(g_m9r[0]) *e = &g_m9r[serial % 4096]; if (e->serial != serial) { e->serial = serial; e->t = now_ns(); } pthread_mutex_unlock(&g_m9_mu); }
static void m9_upload(uint64_t serial, uint64_t t_use, uint64_t dec_ns) {
    if (!VKA_DIAG) return;
    pthread_mutex_lock(&g_m9_mu); typeof(g_m9r[0]) *e = &g_m9r[serial % 4096];
    if (e->serial == serial && e->t && t_use > e->t) { if (g_m9_n < 512) { g_m9_lead[g_m9_n] = (uint32_t)((t_use - e->t) / 1000 > 0xffffffffull ? 0xffffffffu : (t_use - e->t) / 1000); g_m9_dec[g_m9_n++] = (uint32_t)(dec_ns / 1000); } }
    else g_m9_noreg++;
    pthread_mutex_unlock(&g_m9_mu);
}
void vka_m9_uploadlead_line(char *b, size_t n) {
    pthread_mutex_lock(&g_m9_mu); int k = g_m9_n, cover = 0; uint32_t a[512]; double dsum = 0; memcpy(a, g_m9_lead, 4u * (size_t)k);
    for (int i = 0; i < k; i++) { if (g_m9_lead[i] > g_m9_dec[i]) cover++; dsum += g_m9_dec[i]; }
    for (int i = 1; i < k; i++) { uint32_t x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    snprintf(b, n, "%d first uploads over 2 MB: registered -> first use p50 %.1f p90 %.1f ms, decode mean %.2f ms; the lead longer than the decode in %.0f %%%s",
             k, k ? a[k / 2] / 1e3 : 0.0, k ? a[(k * 9) / 10 < k ? (k * 9) / 10 : k - 1] / 1e3 : 0.0, k ? dsum / k / 1e3 : 0.0, k ? 100.0 * cover / k : 0.0,
             g_m9_noreg ? " (some with no registration time kept)" : "");
    g_m9_n = 0; g_m9_noreg = 0; pthread_mutex_unlock(&g_m9_mu);
}
static void upload(vka_img *im, const tex_t *t, VkCommandBuffer cb) {   // (callers hold g_tmu)
    // PEANUTS: the storage's texels are the texture's size: a scaled image is made 1x first (vka_resscale.inc); when that cannot be done now, the upload is left out
    if (im->rsc && rs_set_locked(im, cb, 0, RS_WHY_UPLOAD, 0) <= 0) { vka_rs_st.skip++; VRED_ONCE("res scale: an upload into scaled texture serial %llu was left out (it could not be made 1x then)", (unsigned long long)im->serial); return; }
    if (im->m.z) img_own(im, cb);   // a CPU write into a zero-shared image's storage (vka_tex_prepare): memory of its own before the upload
    int m7_re = !t_up_first; t_up_dec = t_up_cpy = t_up_rec = 0;   // (284-fix1 M7: first content inside img_first_use, else a re-upload: the CPU wrote)
    uint64_t t0 = now_ns(), nb = 0; upload_(im, t, cb, &nb);
    {   uint64_t dt = now_ns() - t0;
        if (!t_up_rec) t_up_rec = dt > t_up_dec + t_up_cpy ? dt - t_up_dec - t_up_cpy : 0;   // (the serial path: the rest of the upload is its copy commands and staging spans)
        if (nb > (2u << 20)) { int vka_rec_tid(void); int rec = (int)gettid() == vka_rec_tid(), batch = vka_scr_up != 0;
            pthread_mutex_lock(&g_m7u_mu); typeof(g_m7u[0][0][0]) *c = &g_m7u[rec][m7_re][batch];
            c->n++; c->bytes += nb; c->ns += dt; c->dec += t_up_dec; c->cpy += t_up_cpy; c->rec += t_up_rec;
            if (dt > g_m7u_worst.ns) g_m7u_worst = (typeof(g_m7u_worst)){im->serial, nb, dt, rec, m7_re, batch};
            pthread_mutex_unlock(&g_m7u_mu);
            if (!m7_re) m9_upload(t->serial ? t->serial : im->serial, t0, t_up_dec); } }   // (285 item 9)
    atomic_fetch_add_explicit(&g_up_ns, now_ns() - t0, memory_order_relaxed); atomic_fetch_add_explicit(&g_up_bytes, nb, memory_order_relaxed);
    {   // EVOLVED: 283 phase 3.3 (measured): an upload over 2 ms on the recording thread, and the worst of the window (serial, MB, ms), for the uploads line
        uint64_t dt = now_ns() - t0; int vka_rec_tid(void);
        if (dt > 2000000ull && (int)gettid() == vka_rec_tid()) { g_upl_long++; if (dt > g_upl_worst_ns) { g_upl_worst_ns = dt; g_upl_worst_serial = im->serial; g_upl_worst_bytes = nb; } }
    }
}
void vka_tex_view_counts(uint64_t *made, uint64_t *conv, uint64_t *upl) { *made = atomic_load(&g_view_made); *conv = atomic_load(&g_view_conv); *upl = atomic_load(&g_upl_n); }
static void upload_(vka_img *im, const tex_t *t, VkCommandBuffer cb, uint64_t *nbytes) {
    atomic_fetch_add_explicit(&g_upl_n, 1, memory_order_relaxed);
    if (!im->vpool && upload_mt(im, t, cb, nbytes)) return;   // (a sparse pool's storage is read through its page table below, never at its address)
    const nvn_texdesc *d = &t->d; const vka_fmt *f = &im->f;
    int linear = im->is_video || (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    if (f->kind >= 3) { VRED_ONCE("depth / stencil textures are not uploaded from guest memory yet (format %#x)", d->format); return; }
    if (linear && (im->levels > 1 || im->layers > 1 || is3d)) { VRED_ONCE("linear texture with levels or layers (format %#x %ux%u): only level 0 uploaded", d->format, d->width, d->height); }
    uint64_t bytes = 0;
    // A sparse pool's texture: gathered from its page table by bands, unmapped ones as zero texels (until 2026-11-03 a copy of its whole range was made first)
    if (im->vpool) { if (!im->vbind) upload_sparse_parts(im, cb, 0, 0, 1, 0); return; }   // (a GPU-written one's content is the GPU's: sparse_bind)
    uint8_t *part = NULL; const uint8_t *src = t->mem;
    for (uint32_t lv = 0; lv < (linear ? 1 : im->levels); lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = is3d ? (im->depth >> lv ? im->depth >> lv : 1) : 1;
        uint32_t bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh;
        size_t pitch = (size_t)bx * f->bpb, piece = pitch * by * z;
        for (uint32_t ly = 0; ly < (linear ? 1 : im->layers); ly++) {
            vka_span s; if (!vka_scratch(piece, 16, &s)) { free(part); return; }
            uint64_t tq0 = now_ns();   // (284-fix1 M7: a linear texture's rows are a plain copy into staging, a block-linear one's a deswizzle; the rest of the piece is its copy command)
            if (linear) { size_t st = im->d.stride ? im->d.stride : d->stride ? d->stride : pitch; for (uint32_t y = 0; y < by; y++) memcpy(s.ptr + y * pitch, src + y * st, pitch); t_up_cpy += now_ns() - tq0; }
            else if (nvn_deswizzle(d, lv + im->base, ly, src, s.ptr, pitch)) { VRED_ONCE("texture serial %llu format %#x target %d: no CPU deswizzle", (unsigned long long)t->serial, d->format, d->target); free(part); return; }   // (image level lv is texture level lv + base: a soft texture's; a sparse pool's go above)
            if (!linear) t_up_dec += now_ns() - tq0;   // (284-fix1 M7: the deswizzle into staging)
            if (d->format >= 0x79 && d->format <= 0x94 && vka_nan_on()) {   // DM_VK_NANSCAN: all-zero blocks of ASTC textures (an all-zero ASTC block is an error block)
                uint64_t zb = 0, nb = piece / 16; for (uint64_t k = 0; k < nb; k++) if (!mem_any(s.ptr + 16 * k, 16)) zb++;
                const char *dm = getenv("DM_VK_NANSCAN_DUMP"); static _Atomic int nd;   // <format>x<w>: level 0 of such textures written to DM_TEMP (diagnostic, at most 64)
                if (dm && lv == 0 && ly == 0 && (int)strtol(dm, NULL, 16) == d->format && (uint32_t)atoi(strchr(dm, 'x') ? strchr(dm, 'x') + 1 : "0") == im->w && atomic_fetch_add(&nd, 1) < 64) {
                    char fn[512]; snprintf(fn, sizeof fn, "%s/nan-%llu-%#x-%ux%u.blk", getenv("DM_TEMP") ? getenv("DM_TEMP") : "/data/local/tmp", (unsigned long long)t->serial, d->format, w, h);
                    FILE *fo = fopen(fn, "wb"); if (fo) { fwrite(s.ptr, 1, piece, fo); fclose(fo); VLOG("NaN scan: level 0 of serial %llu written to %s", (unsigned long long)t->serial, fn); }
                }
                static _Atomic int nz; if (zb && atomic_fetch_add(&nz, 1) < 64) VLOG("NaN scan: upload of serial %llu format %#x level %u layer %u: %llu of %llu blocks all zero (storage %p)", (unsigned long long)t->serial, d->format, lv, ly, (unsigned long long)zb, (unsigned long long)nb, (const void *)t->mem);
            }
            VkBufferImageCopy c = {s.off, bx * f->bw, by * f->bh, {im->aspect, lv, ly, 1}, {0, 0, 0}, {w, h, z}};
            vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            bytes += piece;
            if (!(cb = vka_up_point(cb))) { free(part); *nbytes = bytes; return; }
        }
    }
    free(part);
    *nbytes = bytes;
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("texture serial %llu %ux%u format %#x: %llu bytes uploaded from guest memory", (unsigned long long)t->serial, im->w, im->h, d->format, (unsigned long long)bytes);
}

// The object each serial was initialized in (vka_texown.h): a Finalize of a copy of a texture object whose original lives on ends nothing
static nvn_hmap g_tex_own;   // serial -> the texture object nvnTextureInitialize ran on (g_tmu)
static int tex_obj_holds(uintptr_t obj, uint64_t serial) {   // read through the guest's mappings: the game may have freed and unmapped the object
    tex_t seen; dm_guest_read_mapped(&seen, obj, sizeof seen);
    return seen.magic == MAGIC('T', 'E', 'X', 0) && seen.serial == serial;
}
void mtl_tex_init(const tex_t *t) { if (!t || !t->serial) return; pthread_mutex_lock(&g_tmu); vto_own(&g_tex_own, t->serial, t); pthread_mutex_unlock(&g_tmu); }
void mtl_tex_release(tex_t *t) {
    pthread_mutex_lock(&g_tmu);
    if (!vto_release(&g_tex_own, t->serial, t, tex_obj_holds)) {
        static _Atomic uint64_t n; uint64_t k = atomic_fetch_add(&n, 1) + 1;
        if (k <= 4 || !(k & (k - 1))) VLOG("texture serial %llu: Finalize of a copy of its texture object, the original still holds it: its image stays (%llu so far)", (unsigned long long)t->serial, (unsigned long long)k);
        pthread_mutex_unlock(&g_tmu); return;
    }
    smap_ent *e = map_get(t->serial); vka_img *im = e ? e->im : NULL;
    if (e) map_del(t->serial);
    pu_cancel_serial_locked(t->serial);   // (286 item 2)
    cpuw_take(t->serial, 0);
    if (im) unref_locked(im);
    pthread_mutex_unlock(&g_tmu);
}
// Linear textures the GPU wrote in this submission. Metal makes a linear texture on the pool buffer, so what the GPU renders there is in guest memory for the CPU to read
// (agl reads small linear render targets back on the CPU, such as a 1x1 R16F one in Donkey Kong Bananza's level); here the image is copied back into the storage
static vka_img **g_wb; static int g_nwb, g_wbcap;
// A linear texture whose GPU writes are copied back into its storage (vka_tex_writeback): one level-free, single-sample colour texture of plain texels
static int img_wb_kind(const vka_img *im) { return (im->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) && im->mem && im->samples == 1 && im->f.kind < 3 && im->f.bw == 1; }
// Render-written mips of storage-backed 2D block-linear textures, copied back into their storage (tiled_wb_record). Packing on the GPU keeps
// the pool bytes in queue order and makes them visible to guest CPU fence waiters.
static void wb_queue_locked(vka_img *im) {
    if (im->wb_pending) return;
    if (g_nwb == g_wbcap) {
        int cap = g_wbcap ? 2 * g_wbcap : 32;
        vka_img **queue = realloc(g_wb, (size_t)cap * sizeof *queue);
        if (!queue) return;
        g_wb = queue;
        g_wbcap = cap;
    }
    im->wb_pending = 1;
    im->refs++;
    g_wb[g_nwb++] = im;
}

static void wb_cancel_locked(vka_img *im) {
    if (!im->wb_pending) return;
    for (int i = 0; i < g_nwb; i++) {
        if (g_wb[i] != im) continue;
        // Leave the other writes in recording order. Forced eviction drops this reference.
        g_wb[i] = NULL;
        break;
    }
    im->wb_pending = 0;
    im->tiled_wb_levels = 0;
}

static int tiled_wb_kind(const vka_img *im) {
    unsigned pf;
    int sparse;
    unsigned flags = im->d.flags;
    return im->track && im->mem && im->samples == 1 && im->layers == 1
        && im->d.target == NVN_TEXTURE_TARGET_2D && im->w == im->d.width && im->h == im->d.height
        && im->f.kind < 3 && im->f.bw == 1 && im->f.bh == 1
        && im->f.bpb && !(im->f.bpb & (im->f.bpb - 1))
        && !(flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET
                      | NVN_TEXTURE_FLAGS_SPARSE | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE))
        && im->pgen && nvn_pool_live(im->pool, &pf, &sparse) == im->pgen
        && !sparse && !(pf & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL));
}

static VkPipeline g_tiled_wb_pipe;
static VkPipelineLayout g_tiled_wb_layout;
static int tiled_wb_pipeline(void) {
    static int attempted;
    if (attempted) return g_tiled_wb_pipe != VK_NULL_HANDLE;
    attempted = 1;
    VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo di = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = 2, .pBindings = bindings};
    VkDescriptorSetLayout set;
    if (vk.vkCreateDescriptorSetLayout(V.dev, &di, NULL, &set)) return 0;
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 9 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &set, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    VkResult rc = vk.vkCreatePipelineLayout(V.dev, &li, NULL, &g_tiled_wb_layout);
    vk.vkDestroyDescriptorSetLayout(V.dev, set, NULL);
    if (rc) return 0;
    VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof SPV_BLOCK_LINEAR, .pCode = SPV_BLOCK_LINEAR};
    VkShaderModule module;
    rc = vk.vkCreateShaderModule(V.dev, &si, NULL, &module);
    if (rc) {
        vk.vkDestroyPipelineLayout(V.dev, g_tiled_wb_layout, NULL);
        g_tiled_wb_layout = VK_NULL_HANDLE;
        return 0;
    }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
        .layout = g_tiled_wb_layout};
    rc = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &g_tiled_wb_pipe);
    vk.vkDestroyShaderModule(V.dev, module, NULL);
    if (rc) {
        g_tiled_wb_pipe = VK_NULL_HANDLE;
        vk.vkDestroyPipelineLayout(V.dev, g_tiled_wb_layout, NULL);
        g_tiled_wb_layout = VK_NULL_HANDLE;
    }
    return rc == VK_SUCCESS;
}

static int tiled_wb_record(VkCommandBuffer cb, vka_img *im, uint32_t levels) {
    if (!tiled_wb_kind(im) || !tiled_wb_pipeline()) return 0;
    VkDeviceSize align = V.props.limits.minStorageBufferOffsetAlignment;
    VkDeviceSize dst_off;
    VkBuffer dst;
    if (!vka_addr((uintptr_t)im->mem, im->L.size, &dst, &dst_off, NULL) || dst_off % 4) {
        static _Atomic unsigned misses;
        if (atomic_fetch_add(&misses, 1) < 8)
            VLOG("block-linear texture %ux%u format %#x: no placed storage at %p", im->w, im->h, im->d.format, im->mem);
        return 0;
    }
    VkDeviceSize dst_base = dst_off / align * align;
    VkDeviceSize dst_bytes = dst_off - dst_base + im->L.size;
    if (dst_bytes > V.props.limits.maxStorageBufferRange) return 0;

    VkBufferImageCopy copies[32];
    uint32_t geometry[32][9], count = 0;
    VkDeviceSize size = 0;
    for (uint32_t lv = 0; lv < im->levels && lv < 32; lv++) {
        if (!(levels & (UINT32_C(1) << lv))) continue;
        uint32_t row, rows, slices, bpb;
        uint64_t base;
        unsigned th, td;
        if (nvn_deswizzle_geom(&im->d, lv, 0, &row, &rows, &slices, &base, &th, &td, &bpb)
            || td || slices != 1 || bpb != im->f.bpb || base % 4) return 0;
        uint32_t gobs = nvn_tex_level_gobs(&im->d, lv);
        uint64_t bytes = (uint64_t)gobs * ((rows + (8u << th) - 1) >> (3 + th)) * (512u << th);
        if (!gobs || base + bytes > im->L.size
            || (bytes / 4 + 63) / 64 > V.props.limits.maxComputeWorkGroupCount[0]) return 0;
        uint32_t pitch = (row + 3) & ~3u;
        size = (size + 15) & ~(VkDeviceSize)15;
        copies[count] = (VkBufferImageCopy){size, pitch / bpb, 0,
            {VK_IMAGE_ASPECT_COLOR_BIT, lv, 0, 1}, {0, 0, 0}, {row / bpb, rows, 1}};
        uint32_t g[] = {size / 4, (dst_off - dst_base + base) / 4, row, pitch / 4, rows,
                        gobs, th, bytes / 4, nvn_gob_switch2};
        memcpy(geometry[count++], g, sizeof g);
        size += (VkDeviceSize)pitch * rows;
    }
    vka_span staging;
    if (!count || size > V.props.limits.maxStorageBufferRange
        || !vka_scratch(size, align > 16 ? align : 16, &staging)) return 0;
    for (uint32_t i = 0; i < count; i++) copies[i].bufferOffset += staging.off;

    vka_barrier(cb);
    vk.vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, staging.buf, count, copies);
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &barrier, 0, NULL, 0, NULL);
    VkDescriptorBufferInfo buffers[2] = {{staging.buf, staging.off, size}, {dst, dst_base, dst_bytes}};
    VkWriteDescriptorSet writes[2];
    for (uint32_t i = 0; i < 2; i++)
        writes[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[i]};
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_tiled_wb_pipe);
    vk.vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_tiled_wb_layout, 0, 2, writes);
    for (uint32_t i = 0; i < count; i++) {
        vk.vkCmdPushConstants(cb, g_tiled_wb_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof geometry[i], geometry[i]);
        vk.vkCmdDispatch(cb, (geometry[i][7] + 63) / 64, 1, 1);
    }
    static _Atomic unsigned logs;
    unsigned n = atomic_fetch_add(&logs, 1);
    if (n < 16 || !(n & 255))
        VLOG("block-linear write-back #%u serial %llu %ux%u format %#x mips %#x at %p",
             n + 1, (unsigned long long)im->serial, im->w, im->h, im->d.format, levels, im->mem);
    return 1;
}

void vka_img_written_at(vka_img *im, int color_level, const char *file, int line) {
    if (!im) return;
    if (im->par) {
        vka_img_written_at(im->par, color_level >= 0 ? color_level + (int)im->lvk : -1, file, line);
        color_level = -1;   // the Vulkan subresource belongs to the parent
    }
    if (im->is_video) return;
    pthread_mutex_lock(&g_tmu);
    // A zero-shared image must have memory of its own before any write (vka_tex_own at the write's site): this one did not, so every image sharing its memory sees the write
    if (im->m.z) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("zero-shared image serial %llu %ux%u format %#x written at %s:%d without memory of its own (a write path without vka_tex_own): the images that share its memory see the write",
                                                                            (unsigned long long)im->serial, im->w, im->h, im->d.format, file, line); }
    if (!im->gpu_owned && im->m.size >= big_min()) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 64)   // large images: the first GPU write (DM_VK_BIGIMG_MB)
        VLOG("large image serial %llu %ux%u layers %u format %#x (%.1f MiB): first GPU write at frame %llu (%s:%d), sampled by %u draws before, %u other textures over its storage", (unsigned long long)im->serial,
             im->w, im->h, im->layers, im->d.format, im->m.size / 1048576.0, (unsigned long long)vka_frame(), file, line, im->nsamp, im->novl); }
    im->gpu_owned = 1;
    { uint64_t f = vka_frame(); if (im->wr_frame != f) { im->wr_prev = im->wr_frame; im->wr_frame = f; } }   // (vka_draw.c pass_redrawn)
    im->last_fence = vka_fence_last();
    if (img_wb_kind(im)) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32)   // which GPU writes a copied-back linear texture takes (the copy-back covers the whole image)
        VLOG("linear texture serial %llu %ux%u format %#x: GPU write at frame %llu (%s:%d)%s", (unsigned long long)im->serial, im->w, im->h, im->d.format,
             (unsigned long long)vka_frame(), file, line, im->wb_pending ? ", a copy-back already queued" : ""); }
    if (img_wb_kind(im)) wb_queue_locked(im);   // a linear copy-back, or below the render-written mips of a block-linear texture
    else if (color_level >= 0 && color_level < 32 && V.push_desc
             && VKA_ENV("DM_VK_TILED_WB", 0) && tiled_wb_kind(im)) {   // off by default until the compute pass's GPU cost per submission is measured (DM_VK_TILED_WB=1 on)
        wb_queue_locked(im);
        if (im->wb_pending) im->tiled_wb_levels |= UINT32_C(1) << color_level;
    }
    pthread_mutex_unlock(&g_tmu);
}
void vka_tex_writeback(VkCommandBuffer cb) {
    pthread_mutex_lock(&g_tmu);
    int any = 0;
    for (int i = 0; i < g_nwb; i++) {
        vka_img *im = g_wb[i];
        if (!im) continue;   // cancelled (wb_cancel_locked); block-linear mips are packed by tiled_wb_record
        im->wb_pending = 0;
        if (im->tiled_wb_levels) {
            if (tiled_wb_record(cb, im, im->tiled_wb_levels)) any = 0;   // its compute pass wrote guest storage: a later linear copy-back takes its own barrier
            else VRED_ONCE("block-linear texture serial %llu %ux%u format %#x: rendered mips %#x not written back into its storage: the CPU reads what it held",
                           (unsigned long long)im->serial, im->w, im->h, im->d.format, im->tiled_wb_levels);
            im->tiled_wb_levels = 0;
            unref_locked(im);
            continue;
        }
        uint32_t bpb = im->f.bpb, h = im->h; size_t row = im->d.stride ? im->d.stride : (size_t)im->w * bpb;
        VkBuffer b; VkDeviceSize o;
        if ((im->pgen && nvn_pool_live(im->pool, NULL, NULL) != im->pgen) || row % bpb || !vka_addr((uint64_t)(uintptr_t)im->mem, (uint64_t)row * (h - 1) + (uint64_t)im->w * bpb, &b, &o, NULL) || o % (bpb % 4 ? 4 * bpb : bpb)) {
            VRED_ONCE("linear texture serial %llu (format %#x, row %zu) cannot be copied back into its storage: the CPU reads what it held", (unsigned long long)im->serial, im->d.format, row); unref_locked(im); continue; }
        if (!any) { vka_barrier(cb); any = 1; }
        VkBufferImageCopy c = {o, (uint32_t)(row / bpb), h, {im->aspect, 0, 0, 1}, {0, 0, 0}, {im->w, h, 1}};
        vk.vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
        im->wb_fence = vka_fence_last();   // (the submission this copy is recorded in, as vka_img_written's last_fence: vka_wbfollow.h)
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("linear texture serial %llu %ux%u format %#x: the GPU's content copied back into its storage", (unsigned long long)im->serial, im->w, h, im->d.format);
        unref_locked(im);
    }
    g_nwb = 0;
    pthread_mutex_unlock(&g_tmu);
}
int mtl_tex_gpu_owned(uint64_t serial) {   // hle_nvn.c nvn_ft_poll: the GPU has written the image (render target, copy or clear destination)
    pthread_mutex_lock(&g_tmu); smap_ent *e = map_get(serial); int r = e && e->im && (e->im->gpu_owned || (e->im->par && e->im->par->gpu_owned)); pthread_mutex_unlock(&g_tmu); return r;
}
unsigned mtl_cpu_tex_count(void) {   // live images whose content follows their storage
    pthread_mutex_lock(&g_tmu); unsigned n = 0; for (int i = 0; i < g_nlive; i++) n += g_live[i]->track && !g_live[i]->gpu_owned; pthread_mutex_unlock(&g_tmu); return n;
}
void mtl_pkg_stats(uint64_t *uploads, uint64_t *reuploads) { if (uploads) *uploads = g_st_up[ST_TRACK] + g_st_up[ST_FILL] + g_st_up[ST_SPARSE]; if (reuploads) *reuploads = g_reup; }
// The CPU wrote the texture's storage: uploaded at its first use, or again at the next submission unless the GPU has written it since (then the GPU's content wins)
static uint64_t *g_redo; static int g_nredo, g_redocap;
static void redo_add_locked(vka_img *im) {   // (g_tmu held) its guest storage holds a write the next prepare must read again
    if (im && im->par) im = im->par;   // (a level child's storage is its parent's: the parent is uploaded)
    if (!im || im->gpu_owned || im->cpu_dirty) return;
    im->cpu_dirty = 1;
    if (g_nredo == g_redocap) { g_redocap = g_redocap ? g_redocap * 2 : 64; g_redo = realloc(g_redo, (size_t)g_redocap * sizeof *g_redo); }
    g_redo[g_nredo++] = im->serial;
}
void mtl_tex_cpu_written(const tex_t *t) {
    pthread_mutex_lock(&g_tmu);
    smap_ent *e = map_get(t->serial);
    if (!e) cpuw_take(t->serial, 1);
    else redo_add_locked(e->im);
    pthread_mutex_unlock(&g_tmu);
}

typedef struct {
    vka_img *im;
    uint32_t level, layer;
    int32_t x, y, z;
    uint32_t w, h;
    uint8_t *data;
    size_t size;
    int copied;   // the drain recorded its copy (two copies over the same texels need a barrier between them)
} tex_region_write_t;
// Whether a region copy already recorded in this prepare writes texels this one also writes: the copies must then be separated by a barrier, since a write-after-write hazard
// between two transfer commands has no order of its own (a tile baked twice in one frame must keep the game's order)
static int reg_write_overlap(const tex_region_write_t *a, const tex_region_write_t *b) {
    if (!a->copied || a->im != b->im || a->level != b->level || a->layer != b->layer) return 0;
    return a->x < b->x + (int32_t)b->w && b->x < a->x + (int32_t)a->w && a->y < b->y + (int32_t)b->h && b->y < a->y + (int32_t)a->h;
}
static tex_region_write_t *g_reg_writes;
static int g_nreg_writes, g_reg_writes_cap;
// EVOLVED: 272 — igawa6/peanuts-native@4eae465a
// PEANUTS: the region writes queued for im are dropped (caller holds g_tmu), for a caller that gives the image up whatever its references (vka_tex_drop_pool): their
// entries stay in the queue with no image, which the drain skips; their references go with the image's forced count
static void rw_cancel_locked(vka_img *im) {
    if (!im->rw_pend) return;
    for (int i = 0; i < g_nreg_writes; i++) if (g_reg_writes[i].im == im) { free(g_reg_writes[i].data); g_reg_writes[i].data = NULL; g_reg_writes[i].im = NULL; g_reg_writes[i].copied = 0; }
    im->rw_pend = 0;
}

void mtl_tex_write_region(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, const uint8_t *src, size_t row, size_t img) {
    if (!t || !r || !src) return;
    pthread_mutex_lock(&g_tmu);
    smap_ent *e = map_get(t->serial);
    vka_img *im = e ? e->im : NULL;
    if (!im) {
        cpuw_take(t->serial, 1);
        pthread_mutex_unlock(&g_tmu);
        return;
    }
    if (im->gpu_owned || img_pool_dead(im)) {
        pthread_mutex_unlock(&g_tmu);
        return;
    }
    // A texture the game updates through WriteTexels gets its content from those writes (the region copies below, or a whole re-upload): it stops following its pages. Tracking
    // it write-protected the pool memory around it, which is shared with command memory, and a large atlas faulted tens of thousands of times (Splatoon Raiders: 57,000 faults,
    // texture prepare 65-79 ms; untracked 5,900 and 1 ms). Its protected pages fault once each and are not protected again. A game that also fills the texture with plain CPU
    // stores is not followed from here on: if one exists, this is where it shows (the texture stays as WriteTexels left it)
    if (im->track || im->mode == ST_TRACK) { im->track = 0; im->mode = ST_FILL; }
    im->wt = 1;
    const vka_fmt *f = &im->f;
    int nz = r->depth ? r->depth : 1;
    // The raw guest bytes are only the image's texels when no conversion lies between them (depth/stencil, video, a mapped format: the whole-image upload handles those),
    // and only valid Vulkan usage inside the image: otherwise the storage holds the write and the next prepare reads all of it
    uint32_t lw = im->w >> level ? im->w >> level : 1, lh = im->h >> level ? im->h >> level : 1;
    // (an image from a finer texture level, a soft or sparse texture's: im->base, its levels are not the texture's; the whole re-upload maps them)
    if (f->kind >= 3 || im->m.z || im->is_video || im->base || im->rsc /* PEANUTS: a scaled image (DM_RES_SCALE): the region is the texture's pixels; the whole upload makes it 1x first */ || level >= im->levels || layer0 + (unsigned)r->zoffset + (unsigned)nz > im->layers ||
        r->xoffset < 0 || r->yoffset < 0 || r->width <= 0 || r->height <= 0 ||
        (uint64_t)r->xoffset + (uint64_t)r->width > lw || (uint64_t)r->yoffset + (uint64_t)r->height > lh) {
        redo_add_locked(im);
        pthread_mutex_unlock(&g_tmu);
        return;
    }
    uint32_t bx = (r->width + f->bw - 1) / f->bw;
    uint32_t by = (r->height + f->bh - 1) / f->bh;
    size_t row_bytes = (size_t)bx * f->bpb;
    size_t slice_bytes = row_bytes * by;
    size_t src_row = row ? row : row_bytes;
    size_t src_img = img ? img : src_row * by;
    if (!slice_bytes) {
        pthread_mutex_unlock(&g_tmu);
        return;
    }
    for (int z = 0; z < nz; z++) {
        uint8_t *data = malloc(slice_bytes);
        if (!data) {
            // the storage holds the write; the next prepare re-reads all of it. Slices queued before this one stay queued: they are copied first and the re-upload follows
            // in the same order, so the image ends with the storage's content either way
            redo_add_locked(im);
            break;
        }
        for (uint32_t y = 0; y < by; y++) {
            memcpy(data + (size_t)y * row_bytes,
                   src + (size_t)z * src_img + (size_t)y * src_row,
                   row_bytes);
        }
        if (g_nreg_writes == g_reg_writes_cap) {
            g_reg_writes_cap = g_reg_writes_cap ? g_reg_writes_cap * 2 : 32;
            g_reg_writes = realloc(g_reg_writes, (size_t)g_reg_writes_cap * sizeof *g_reg_writes);
        }
        g_reg_writes[g_nreg_writes++] = (tex_region_write_t){
            .im = im,
            .level = level,
            .layer = layer0 + (unsigned)(r->zoffset + z),
            .x = r->xoffset,
            .y = r->yoffset,
            .z = 0,
            .w = (uint32_t)r->width,
            .h = (uint32_t)r->height,
            .data = data,
            .size = slice_bytes,
        };
        im->refs++;
        im->rw_pend++;   // PEANUTS: (not evicted while it waits: vka_tex_prune_locked)
    }
    pthread_mutex_unlock(&g_tmu);
}

// ---------- Descriptor tables ----------
// One update-after-bind set: binding 0 the texture pool (sampled images, up to 2^20), 1 the sampler pool (up to 4096), 2 images (storage). A registration writes its slot at the next
// submission. Nothing draws yet, so no command buffer holds the set while it is written
static samp_par *g_sreg; static int g_nsreg;
static int *g_sdirty; static int g_nsd, g_sdcap;
static uint8_t *g_sdflag;
static VkDescriptorSetLayout g_dsl; static VkDescriptorPool g_dpool; static VkDescriptorSet g_set;
static uint32_t g_ntex_slots, g_nsamp_slots, g_nimg_slots;
typedef struct { samp_par p; VkSampler s; } samp_ent; static samp_ent *g_samp; static int g_nsamp;
static VkSampler *g_sres; static int g_nsres;   // the sampler of each registered ID, found once per registration (sampler_of searches every distinct sampler)
static VkImageView g_null_view;

// ---------- Texture pool reads (DM_VK_POOL_FB) ----------
// A shader whose texture handle the translator could not trace to a slot reads the pool (set 1 binding 0) at an ID the host never sees: agl / gsys lit materials read their
// lightmaps from handles in material records in a storage buffer. A pool slot names only an image already made (write_tex), and no draw binds those textures, so they were
// never made (Ocarina of Time's black walls in Link's house); making an image for every registered texture instead (DM_VK_EAGER_TEX=1) made 6,000 images, 3-4.5 GiB, and
// Android's low-memory killer closed the game (issue #97). Here the GPU reports the IDs it reads: every module made carries vka_spv_pool_fb's code (vka_shader.c hook), which
// sets bit id of a 2^20-bit bitmap (set VKA_POOL_FB_SET binding VKA_POOL_FB_BINDING, a set of its own) before each pool read. Each submission with a draw or dispatch that reads the pool ends with the
// bitmap's first ceil(registered IDs / 8) bytes copied into a host-visible ring slot and then, behind a barrier, the bitmap cleared (vka_tex_pfb_commit); the next vka_tex_prepare after that
// submission's fence takes the slot (pfb_consume_locked). An ID read whose slot holds the null view is written again at this submission with its image made (PFB_WANT:
// write_tex makes it, as a draw's first use would); an ID read whose slot names its image stamps that image used (last_frame, last_fence), so the image cache's LRU prune
// treats pool reads as uses. An image no longer read goes as any other; its slot gets the null view, and a later read makes it again (one frame of the null view). A
// texture first read through the pool reads 0 for the frame that reports it. Memory: the bitmap 128 KiB and the ring 8 x 128 KiB of host-visible memory, a byte per ID.
// The bitmap has a set of its own, bound with the pool's set in one call: in the pool's set (as binding 3 after its 2^20 sampled images, 2^12 samplers and 2^16 storage
// images) Qualcomm's driver never wrote it (0x8034a02c: no bit in 3,602 readbacks; the probe pfbbisect: not written beside 2^20 sampled images, written beside 2^19 or
// fewer, and written in another set), while Turnip did.
// DM_VK_POOL_FB (restart): 1 (default) on, 0 off (the pool's reads name only images made otherwise, as 0.2.2-0.2.7); DM_VK_POOL_FB_EARLY=0: no pixel module gets early
// depth tests (each one that reads the pool then runs its tests after shading). Needs fragmentStoresAndAtomics and update-after-bind storage buffers beyond set 0's
// (a vertex-pipeline module also vertexPipelineStoresAndAtomics, else it reports nothing). Idea and bitmap layout after Anka Native's texture-use feedback (MIT, copyright 2026
// seedds and 2026 EddizEge), which needs a library built with it; here no library change
enum { PFB_BYTES = 1 << 17, PFB_RING = 8, PFB_WANT = 1, PFB_NULL = 2, PFB_MADE = 4 };
static _Atomic int g_pfb = -1;   // -1 not decided; 0 off; 1 on (the bitmap and the ring made)
static vka_span g_pfb_map, g_pfb_ring;
static VkDescriptorSetLayout g_pfb_dsl; static VkDescriptorPool g_pfb_dpool; static VkDescriptorSet g_pfb_set;   // the bitmap's set (made in bindless_init)
static struct { uint64_t fence; uint32_t n; int busy; } g_pfb_r[PFB_RING];   // (under g_tmu)
static _Atomic int g_pfb_any;   // the submission being recorded has a draw or dispatch that reads the pool
static uint8_t *g_pfb_st;   // (under g_tmu) per texture ID: PFB_WANT, PFB_NULL (its slot was last written with the null view)
static uint64_t g_pfb_nrb, g_pfb_skip, g_pfb_hits, g_pfb_wants, g_pfb_made, g_pfb_made_b, g_pfb_again, g_pfb_logged;   // (under g_tmu)
static int pfb_avail(void) {
    int v = atomic_load(&g_pfb);
    if (v >= 0) return v;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if ((v = atomic_load(&g_pfb)) >= 0) { pthread_mutex_unlock(&mu); return v; }
    v = VKA_ENV("DM_VK_POOL_FB", 1) != 0 && V.dev && V.uab;
    if (v && !V.fstores) { VRED("texture pool reads: the device has no fragmentStoresAndAtomics: pool reads are not reported (a texture read only through the pool is not made)"); v = 0; }
    if (v) {
        VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p12}; vk.vkGetPhysicalDeviceProperties2(V.pd, &p2);
        if (p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers <= DMSH_VK_STAGE_BINDINGS || p12.maxDescriptorSetUpdateAfterBindStorageBuffers <= DMSH_VK_STAGE_BINDINGS) {
            VRED("texture pool reads: %u / %u update-after-bind storage buffers a stage / a layout leave no room beside set 0's: pool reads are not reported",
                 p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers, p12.maxDescriptorSetUpdateAfterBindStorageBuffers); v = 0; }
        else if (V.props.limits.maxBoundDescriptorSets <= VKA_POOL_FB_SET) { VRED("texture pool reads: %u descriptor sets a pipeline: no room for the bitmap's set; pool reads are not reported", V.props.limits.maxBoundDescriptorSets); v = 0; }
    }
    if (v) {
        VkDeviceSize al = V.sb_align > 256 ? V.sb_align : 256;
        uint8_t *st = calloc(1u << 20, 1);
        if (!st || !vka_static(PFB_BYTES, al, &g_pfb_map) || !vka_static((VkDeviceSize)PFB_BYTES * PFB_RING, al, &g_pfb_ring)) { free(st); VRED("texture pool reads: no memory for the bitmap: not reported"); v = 0; }
        else {
            memset(g_pfb_map.ptr, 0, PFB_BYTES); memset(g_pfb_ring.ptr, 0, (size_t)PFB_BYTES * PFB_RING); g_pfb_st = st;
            // The bitmap's set (set VKA_POOL_FB_SET of every pipeline layout), written once: made here, at device init, before any module or pipeline layout
            VkDescriptorSetLayoutBinding fb = {VKA_POOL_FB_BINDING, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL};
            VkDescriptorSetLayoutCreateInfo fli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &fb};
            VkDescriptorPoolSize fps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
            VkDescriptorPoolCreateInfo fpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &fps};
            VkDescriptorSetAllocateInfo fai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorSetCount = 1, .pSetLayouts = &g_pfb_dsl};
            VkResult r;
            if ((r = vk.vkCreateDescriptorSetLayout(V.dev, &fli, NULL, &g_pfb_dsl)) || (r = vk.vkCreateDescriptorPool(V.dev, &fpi, NULL, &g_pfb_dpool)) ||
                ((fai.descriptorPool = g_pfb_dpool), (r = vk.vkAllocateDescriptorSets(V.dev, &fai, &g_pfb_set)))) {
                VRED("texture pool reads: the bitmap's descriptor set: %d; pool reads are not reported", r); g_pfb_set = VK_NULL_HANDLE; v = 0;
            } else {
                VkDescriptorBufferInfo bi = {g_pfb_map.buf, g_pfb_map.off, PFB_BYTES};
                VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_pfb_set, .dstBinding = VKA_POOL_FB_BINDING, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
                vk.vkUpdateDescriptorSets(V.dev, 1, &w, 0, NULL);
            }
        }
        if (v) VLOG("texture pool reads: the GPU reports the texture IDs shaders read through the pool (a bitmap in descriptor set %d); their images are made when read and kept while read (DM_VK_POOL_FB=0 off)", VKA_POOL_FB_SET);
    }
    atomic_store(&g_pfb, v);
    pthread_mutex_unlock(&mu);
    return v;
}
unsigned vka_tex_pfb_flags(void) {
    if (!pfb_avail()) return 0;
    return (V.vstores ? VKA_PFB_VTX_STORES : 0u) | (VKA_ENV("DM_VK_POOL_FB_EARLY", 1) ? VKA_PFB_EARLY : 0u);
}
void vka_tex_pfb_draw(void) { if (atomic_load_explicit(&g_pfb, memory_order_relaxed) > 0) atomic_store_explicit(&g_pfb_any, 1, memory_order_relaxed); }
void vka_tex_pfb_commit(VkCommandBuffer cb, uint64_t fence) {
    if (!cb || atomic_load(&g_pfb) <= 0 || !atomic_exchange(&g_pfb_any, 0)) return;
    pthread_mutex_lock(&g_tmu);
    uint32_t n = (uint32_t)(((uint64_t)g_ntreg + 31) / 32 * 4), k = PFB_RING; if (n > PFB_BYTES) n = PFB_BYTES;
    for (uint32_t i = 0; i < PFB_RING && k == PFB_RING; i++) if (!g_pfb_r[i].busy) k = i;
    if (!n || k == PFB_RING) { g_pfb_skip++; atomic_store(&g_pfb_any, 1); pthread_mutex_unlock(&g_tmu); return; }   // (every slot waiting: the bits stay for the next submission's copy)
    g_pfb_r[k].fence = fence; g_pfb_r[k].n = n; g_pfb_r[k].busy = 1;
    pthread_mutex_unlock(&g_tmu);
    VkMemoryBarrier b0 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b0, 0, NULL, 0, NULL);
    VkBufferCopy c = {g_pfb_map.off, g_pfb_ring.off + (VkDeviceSize)k * PFB_BYTES, n}; vk.vkCmdCopyBuffer(cb, g_pfb_map.buf, g_pfb_ring.buf, 1, &c);
    // The fill writes what the copy reads (a write-after-read hazard): without this barrier Vulkan lets the two transfers run in any order (a spec fix; Qualcomm's driver
    // reading no IDs has another cause, docs/reference/rendering.md "Texture pool reads report nothing on Qualcomm's driver")
    VkMemoryBarrier bm = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &bm, 0, NULL, 0, NULL);
    vk.vkCmdFillBuffer(cb, g_pfb_map.buf, g_pfb_map.off, PFB_BYTES, 0);
    VkMemoryBarrier b1 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b1, 0, NULL, 0, NULL);
}
static void dirty(int **list, int *n, int *cap, uint8_t **flag, int nslots, int id);
// Texture ID id was read through the pool (caller holds g_tmu)
static void pfb_hit(int id, uint64_t frame, uint64_t fence) {
    if (id <= 0 || id >= g_ntreg || (uint32_t)id >= g_ntex_slots) return;
    const treg_ent *e = &g_treg[id];
    if (!e->t.serial || e->img || (e->t.pool && e->pgen && nvn_pool_live(e->t.pool, NULL, NULL) != e->pgen)) return;   // (a storage image's ID is another table; a finalized pool's: null)
    g_pfb_hits++;
    smap_ent *se = map_get(e->t.serial); vka_img *im = se ? se->im : NULL;
    if (im) { if (im->last_frame < frame) im->last_frame = frame; if (im->last_fence < fence) im->last_fence = fence; }
    if (im && !(g_pfb_st[id] & PFB_NULL)) return;   // (its slot names its image)
    if (!(g_pfb_st[id] & PFB_WANT)) { g_pfb_st[id] |= PFB_WANT; g_pfb_wants++; }
    dirty(&g_tdirty, &g_ntd, &g_tdcap, &g_tdflag, 1 << 20, id);
}
// DM_VK_POOL_EAGER=1 (experimental, live, default 0). A texture read only through the pool reads black from the submission whose shader set its bit until the prepare that
// finds that submission's fence done: however many submissions the CPU recorded past it before the GPU caught up, up to the readback ring's depth (PFB_RING) on a loading
// spike. With it on, the prepare waits (at most the hang time) for the oldest readback still out instead of only taking those already done, so the image is made about one
// submission after its first pool read. Off by default: the wait stalls the recording thread, on frames that are already long, and it has not been measured on a device
// (after nx2android's Vulkan backend)
// EVOLVED: 282 item 6 — measured: the time each consume takes (the scan of the readbacks done), the time it waits (DM_VK_POOL_EAGER only) and on which thread; logged
// every 300 frames ("texture pool reads: N readbacks, waited W ms a frame (thread T), put off P"). The 281 log's "every slot waiting" is the label of the put-off count
// (a copy skipped because each ring slot still waits for its fence: the bits stay for the next submission), not a wait: no thread blocks on a readback unless
// DM_VK_POOL_EAGER=1. DM_VK_TEXPOOL_ASYNC=1 (live, default 1) keeps it so even then: the wait is made only for a submission whose IDs were never read (the first
// readback of the run), and every other one takes the results already in, from the ring; the waits avoided are counted
static uint64_t g_pfb_wait_ns, g_pfb_scan_ns, g_pfb_avoid, g_pfb_any_read; static int g_pfb_tid;
static void pfb_consume_locked(void) {
    if (atomic_load(&g_pfb) <= 0) return;
    uint64_t t0 = now_ns(); g_pfb_tid = (int)gettid();
    int eager = VKA_ENV("DM_VK_POOL_EAGER", 0) != 0;
    if (eager && VKA_ENV("DM_VK_TEXPOOL_ASYNC", 1) && g_pfb_any_read) { eager = 0; g_pfb_avoid++; }
    if (eager) {
        uint64_t oldest = UINT64_MAX;
        for (int k = 0; k < PFB_RING; k++) if (g_pfb_r[k].busy && g_pfb_r[k].fence < oldest) oldest = g_pfb_r[k].fence;
        if (oldest != UINT64_MAX && oldest > vka_done() && oldest <= vka_fence_queued()) {   // (only a submission already queued)
            uint64_t w0 = now_ns(); pthread_mutex_unlock(&g_tmu); vka_wait_done(oldest, vka_hang_ns()); pthread_mutex_lock(&g_tmu); g_pfb_wait_ns += now_ns() - w0; }
    }
    uint64_t done = vka_done(), frame = vka_frame(), fence = vka_fence_last();
    for (int k = 0; k < PFB_RING; k++) {
        if (!g_pfb_r[k].busy || g_pfb_r[k].fence > done) continue;
        const uint32_t *wd = (const uint32_t *)(g_pfb_ring.ptr + (size_t)k * PFB_BYTES);
        for (uint32_t i = 0, nw = g_pfb_r[k].n / 4; i < nw; i++)
            for (uint32_t x = wd[i]; x; x &= x - 1) pfb_hit((int)(i * 32 + (uint32_t)__builtin_ctz(x)), frame, fence);
        g_pfb_r[k].busy = 0; g_pfb_nrb++; g_pfb_any_read = 1;
    }
    g_pfb_scan_ns += now_ns() - t0;
    if (g_pfb_nrb >= g_pfb_logged + 1800 || (g_pfb_nrb && !g_pfb_logged)) {
        g_pfb_logged = g_pfb_nrb;
        VLOG("texture pool reads: %llu readbacks (%llu put off, every slot waiting), %llu IDs read in them, %llu slots made for a read (%llu images made, %.1f MiB, %llu of them for an ID made before: evicted and read again)",
             (unsigned long long)g_pfb_nrb, (unsigned long long)g_pfb_skip, (unsigned long long)g_pfb_hits, (unsigned long long)g_pfb_wants, (unsigned long long)g_pfb_made, g_pfb_made_b / 1048576.0, (unsigned long long)g_pfb_again);
    }
}

void vka_tex_pfb_line(double frames) {   // every 300 frames (vka_exec.c), always
    static uint64_t n0, w0, s0, p0, a0; double f = frames > 0 ? frames : 1;
    pthread_mutex_lock(&g_tmu); uint64_t n = g_pfb_nrb, w = g_pfb_wait_ns, sc = g_pfb_scan_ns, p = g_pfb_skip, av = g_pfb_avoid; int tid = g_pfb_tid; pthread_mutex_unlock(&g_tmu);
    int vka_rec_tid(void);
    VLOG("texture pool reads: %llu readbacks, waited %.3f ms a frame (thread %s %d; scanning %.3f ms a frame), put off %llu, waits avoided %llu (DM_VK_TEXPOOL_ASYNC=%d)%s", (unsigned long long)(n - n0), (w - w0) / 1e6 / f,
         tid && tid == vka_rec_tid() ? "vk-replay" : "other", tid, (sc - s0) / 1e6 / f, (unsigned long long)(p - p0), (unsigned long long)(av - a0), (int)VKA_ENV("DM_VK_TEXPOOL_ASYNC", 1),
         atomic_load(&g_pfb) > 0 ? "" : " (pool reads off on this device)");
    n0 = n; w0 = w; s0 = sc; p0 = p; a0 = av;
}
static void bindless_init(void) {
    static int done; if (done) return; done = 1;
    if (!V.uab) { VRED("no update-after-bind descriptor indexing: the texture and sampler pools have no tables"); return; }
    VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p12}; vk.vkGetPhysicalDeviceProperties2(V.pd, &p2);
#define MIN(a, b) ((a) < (b) ? (a) : (b))
    // Every pipeline layout holds this set beside set 0, whose combined image samplers and storage images count against the same limits: RESERVE of each is left to set 0
    // (a stage's set-0 range is DMSH_VK_STAGE_BINDINGS bindings; 5 graphics stages)
    enum { RESERVE = 5 * DMSH_VK_STAGE_BINDINGS };
#define HEAD(lim) ((lim) > 2 * RESERVE ? (lim) - RESERVE : (lim) / 2)
    g_ntex_slots = MIN(1u << 20, HEAD(MIN(p12.maxDescriptorSetUpdateAfterBindSampledImages, p12.maxPerStageDescriptorUpdateAfterBindSampledImages)));
    g_nsamp_slots = MIN(4096u, HEAD(MIN(p12.maxDescriptorSetUpdateAfterBindSamplers, p12.maxPerStageDescriptorUpdateAfterBindSamplers)));
    g_nimg_slots = MIN(1u << 16, HEAD(MIN(p12.maxDescriptorSetUpdateAfterBindStorageImages, p12.maxPerStageDescriptorUpdateAfterBindStorageImages)));
#undef HEAD
#undef MIN
    VkDescriptorSetLayoutBinding b[4] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_ntex_slots, VK_SHADER_STAGE_ALL, NULL}, {1, VK_DESCRIPTOR_TYPE_SAMPLER, g_nsamp_slots, VK_SHADER_STAGE_ALL, NULL},
                                         {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, g_nimg_slots, VK_SHADER_STAGE_ALL, NULL}};
    VkDescriptorBindingFlags bf = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, bfs[4] = {bf, bf, bf, 0};
    VkDescriptorPoolSize ps[4] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_ntex_slots}, {VK_DESCRIPTOR_TYPE_SAMPLER, g_nsamp_slots}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, g_nimg_slots}};
    uint32_t nb = g_nimg_slots ? 3 : 2;
    int pfb = pfb_avail();   // (the pool reads' bitmap has a set of its own, made with it: "Texture pool reads")
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfi = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .bindingCount = nb, .pBindingFlags = bfs};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bfi, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, .bindingCount = nb, .pBindings = b};
    VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, .maxSets = 1, .poolSizeCount = nb, .pPoolSizes = ps};
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorSetCount = 1, .pSetLayouts = &g_dsl};
    VkResult r;
    if ((r = vk.vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_dsl)) || (r = vk.vkCreateDescriptorPool(V.dev, &pi, NULL, &g_dpool)) || ((ai.descriptorPool = g_dpool), (r = vk.vkAllocateDescriptorSets(V.dev, &ai, &g_set)))) {
        VRED("bindless set (%u textures, %u samplers, %u images): %d", g_ntex_slots, g_nsamp_slots, g_nimg_slots, r); g_set = VK_NULL_HANDLE; return; }
    VLOG("bindless tables: %u textures, %u samplers, %u images (update after bind)%s", g_ntex_slots, g_nsamp_slots, g_nimg_slots, pfb ? "; the pool reads' bitmap in a set of its own" : "");
}
VkDescriptorSet vka_bindless_set(void) { return g_set; }
VkDescriptorSetLayout vka_bindless_layout(void) { return g_dsl; }
VkDescriptorSetLayout vka_pfb_layout(void) { return atomic_load(&g_pfb) > 0 ? g_pfb_dsl : VK_NULL_HANDLE; }
VkDescriptorSet vka_pfb_set(void) { return atomic_load(&g_pfb) > 0 ? g_pfb_set : VK_NULL_HANDLE; }

static void dirty(int **list, int *n, int *cap, uint8_t **flag, int nslots, int id) {
    if (!*flag) *flag = calloc((size_t)nslots, 1);
    if ((*flag)[id]) return;
    (*flag)[id] = 1;
    if (*n == *cap) { *cap = *cap ? *cap * 2 : 256; *list = realloc(*list, (size_t)*cap * sizeof **list); }
    (*list)[(*n)++] = id;
}
static void treg(int id, const tex_t *t, const view_t *v, int img) {
    if (id < 0 || id >= (1 << 20)) return;
    pthread_mutex_lock(&g_tmu);
    if (id >= g_ntreg) { int n = g_ntreg ? g_ntreg : 1024; while (n <= id) n *= 2; g_treg = realloc(g_treg, (size_t)n * sizeof *g_treg); memset(g_treg + g_ntreg, 0, (size_t)(n - g_ntreg) * sizeof *g_treg); g_ntreg = n; }
    treg_ent *e = &g_treg[id]; e->t = *t; e->has_v = v != NULL; if (v) e->v = *v; e->img = (uint8_t)img; e->pgen = nvn_pool_live(t->pool, NULL, NULL);
    { void m9_reg(uint64_t serial); m9_reg(t->serial); }   // (285 item 9: when the texture was first registered)
    if (!img) pu_queue_locked(t);   // (286 item 2: a pre-upload of its content)
    dirty(&g_tdirty, &g_ntd, &g_tdcap, &g_tdflag, 1 << 20, id);
    if (!g_tver) g_tver = calloc(1 << 20, sizeof *g_tver);
    if (g_tver) atomic_fetch_add_explicit(&g_tver[id], 1, memory_order_release);
    if (!g_tisbuf) g_tisbuf = calloc(1 << 20, 1);
    if (g_tisbuf) atomic_store_explicit(&g_tisbuf[id], (v && v->set_target ? v->target : t->d.target) == NVN_TEXTURE_TARGET_BUFFER, memory_order_release);
    pthread_mutex_unlock(&g_tmu);
}
int vka_tex_id_is_buffer(int id) {   // (no lock: the draw path asks it for every texture binding)
    return id > 0 && id < (1 << 20) && g_tisbuf && atomic_load_explicit(&g_tisbuf[id], memory_order_acquire);
}
void mtl_reg_tex(int id, const tex_t *t, const view_t *v) { treg(id, t, v, 0); }
void mtl_reg_image(int id, const tex_t *t, const view_t *v) { treg(id, t, v, 1); }
void mtl_reg_samp(int id, const samp_par *p) {
    if (id < 0 || id >= 4096 * 4) return;
    pthread_mutex_lock(&g_tmu);
    if (id >= g_nsreg) { int n = g_nsreg ? g_nsreg : 256; while (n <= id) n *= 2; g_sreg = realloc(g_sreg, (size_t)n * sizeof *g_sreg); memset(g_sreg + g_nsreg, 0, (size_t)(n - g_nsreg) * sizeof *g_sreg); g_nsreg = n; }
    if (id < g_nsres) g_sres[id] = VK_NULL_HANDLE;
    g_sreg[id] = *p; dirty(&g_sdirty, &g_nsd, &g_sdcap, &g_sdflag, 4096 * 4, id);
    if (!g_sver) g_sver = calloc(4096 * 4, sizeof *g_sver);
    if (g_sver) atomic_fetch_add_explicit(&g_sver[id], 1, memory_order_release);
    pthread_mutex_unlock(&g_tmu);
}
void mtl_set_tex_pool_n(int n) { (void)n; }

static VkSamplerAddressMode wrap(int w) {
    switch (w) {
    case NVN_WRAP_MODE_REPEAT: return VK_SAMPLER_ADDRESS_MODE_REPEAT; case NVN_WRAP_MODE_MIRRORED_REPEAT: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case NVN_WRAP_MODE_CLAMP_TO_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case NVN_WRAP_MODE_MIRROR_CLAMP: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_EDGE: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}
static VkSampler sampler_of(const samp_par *p) {
    for (int i = 0; i < g_nsamp; i++) if (!memcmp(&g_samp[i].p, p, sizeof *p)) return g_samp[i].s;
    if (g_nsamp >= (int)g_nsamp_slots) { VRED_ONCE("more than %u distinct samplers", g_nsamp_slots); return VK_NULL_HANDLE; }
    int mip = p->minf >= NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST;
    float aniso = p->aniso > 1 ? (p->aniso < V.props.limits.maxSamplerAnisotropy ? p->aniso : V.props.limits.maxSamplerAnisotropy) : 1;
    float bias = p->lod_bias, bl = V.props.limits.maxSamplerLodBias; if (bias > bl) bias = bl; if (bias < -bl) bias = -bl;
    int white = p->border[0] > 0.5f && p->border[3] > 0.5f, opaque = p->border[3] > 0.5f;
    VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = p->magf == NVN_MAG_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = p->minf == NVN_MIN_FILTER_LINEAR || p->minf == NVN_MIN_FILTER_LINEAR_MIPMAP_NEAREST || p->minf == NVN_MIN_FILTER_LINEAR_MIPMAP_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = p->minf == NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR || p->minf == NVN_MIN_FILTER_LINEAR_MIPMAP_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = wrap(p->ws), .addressModeV = wrap(p->wt), .addressModeW = wrap(p->wr), .mipLodBias = bias,
        .anisotropyEnable = aniso > 1, .maxAnisotropy = aniso, .compareEnable = p->cmp_mode == NVN_COMPARE_MODE_COMPARE_R_TO_TEXTURE,
        .compareOp = p->cmp_func >= 1 && p->cmp_func <= 8 ? (VkCompareOp)(p->cmp_func - 1) : VK_COMPARE_OP_NEVER,
        .minLod = p->lod_min, .maxLod = mip ? p->lod_max : (p->lod_min < 0.25f ? 0.25f : p->lod_min),
        .borderColor = white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : opaque ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK};
    // Reduction: a filtered sample takes the min or max of the texels it covers instead of their weighted average (NVN 1 min, 2 max: Vulkan's own numbers).
    // samplerFilterMinmax guarantees it for the depth formats and R32_SFLOAT among others (Vulkan 1.2, "Required Format Support"), the formats depth pyramids use
    VkSamplerReductionModeCreateInfo red = {VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO, .reductionMode = (VkSamplerReductionMode)p->reduction};
    if (p->reduction == 1 || p->reduction == 2) {
        if (V.minmax) ci.pNext = &red;
        else VRED_ONCE("sampler reduction mode %d not applied: the device has no samplerFilterMinmax", p->reduction);
    } else if (p->reduction) VRED_ONCE("sampler reduction mode %d not applied: not an NVN reduction mode", p->reduction);
    VkSampler s = VK_NULL_HANDLE;
    if (vk.vkCreateSampler(V.dev, &ci, NULL, &s)) return VK_NULL_HANDLE;
    g_samp = realloc(g_samp, (size_t)(g_nsamp + 1) * sizeof *g_samp); g_samp[g_nsamp++] = (samp_ent){*p, s};
    return s;
}
static VkComponentSwizzle swz1(int n) { return n >= 0 && n <= 5 ? (VkComponentSwizzle)(n + 1) : VK_COMPONENT_SWIZZLE_IDENTITY; }   // NVN ZERO ONE R G B A = Vulkan's minus 1

// The view a registered texture ID stands for: its view_t (levels, layers, format, target, swizzle, depth-stencil mode) over the texture's image. vt: the view type, or -1 for
// the registration's own target; storage: a storage image view (no sRGB decode, no swizzle)
// The attachments of the open render pass (vka_draw.c rp_begin): a sampled view of the same image whose levels start below an attached level and include it is cut to the
// levels below (nvn_mtl.m fb_prepare, "Mip-chain pass sampling the level it renders" in docs/reference/rendering.md). DKB fills its environment cube's mip chain level by level,
// each drawn from the one above through a view of the whole chain; sampling the attached level is a feedback loop Vulkan leaves undefined (on Adreno: NaN texels, which bloom
// spread into white blotches and black speckles over the whole level)
static vka_img *g_fb_im[9]; static uint32_t g_fb_lv[9]; static int g_nfb;
void vka_tex_feedback(vka_img *const *ims, const uint32_t *levels, int n) { g_nfb = n > 9 ? 9 : n; for (int i = 0; i < g_nfb; i++) { g_fb_im[i] = ims[i]; g_fb_lv[i] = levels[i]; } }
static VkImageView view_of(const treg_ent *e, vka_img *im, int vt_want, int storage, VkFormat ovr) {
    vka_fmt f; const view_t *v = e->has_v ? &e->v : NULL;
    if (!vka_fmt_of(v && v->set_format ? v->format : e->t.d.format, &f)) f = im->f;
    uint32_t tl = im->base + im->levels - im->lvk, l0 = v && v->set_levels ? v->base_level : 0, nl = v && v->set_levels && v->nlevels ? v->nlevels : tl > l0 ? tl - l0 : 1;
    if (im->vtrack && !storage && l0 < im->vmin) { uint32_t cut = im->vmin - l0; nl = nl > cut ? nl - cut : 1; l0 = im->vmin; }   // a sparse texture: from its wholly mapped levels
    vksoft_view(im->base, &l0, &nl);   // texture levels → the image's (a sparse texture's left-out levels, a soft texture's level 0)
    l0 += im->lvk;   // (a level child: from its parent's level lvk)
    uint32_t a0 = v && v->set_layers ? v->min_layer : 0, na = v && v->set_layers && v->nlayers ? v->nlayers : im->layers - a0;
    if (im->d.target == NVN_TEXTURE_TARGET_3D) { a0 = 0; na = 1; }   // a 3D texture's view range names slices (a render target view's), which a 3D view does not take
    if (l0 >= im->levels || a0 >= im->layers) return VK_NULL_HANDLE;
    if (l0 + nl > im->levels) nl = im->levels - l0;
    if (a0 + na > im->layers) na = im->layers - a0;
    if (vt_want >= 0 && !storage) for (int i = 0; i < g_nfb; i++) if (g_fb_im[i] == im && g_fb_lv[i] > l0 && g_fb_lv[i] < l0 + nl) {
        static _Atomic int n; if (!atomic_exchange(&n, 1)) VLOG("a pass samples the texture it renders (serial %llu level %u) through levels %u+%u: sampled through the levels below it", (unsigned long long)im->serial, g_fb_lv[i], l0, nl);
        nl = g_fb_lv[i] - l0; }
    int tgt = v && v->set_target ? v->target : e->t.d.target;
    VkComponentMapping m = {0};
    if (storage) nl = 1;
    else if (v && v->set_swizzle) m = (VkComponentMapping){swz1(v->swz[0]), swz1(v->swz[1]), swz1(v->swz[2]), swz1(v->swz[3])};
    else if (e->t.set_swz) m = (VkComponentMapping){swz1(e->t.swz & 7), swz1(e->t.swz >> 3 & 7), swz1(e->t.swz >> 6 & 7), swz1(e->t.swz >> 9 & 7)};
    else { int fmt = v && v->set_format ? v->format : e->t.d.format; if (fmt == 0x37 || fmt == 0x6D || fmt == 0x6E || fmt == 0x6F || fmt == 0x70 || (fmt >= 0x71 && fmt <= 0x78) || fmt == 0x99 || fmt == 0x9B) m.a = VK_COMPONENT_SWIZZLE_ONE; }
    VkImageViewType vt = vt_want >= 0 ? (VkImageViewType)vt_want : view_type(tgt, na);
    // What the image's type lets the view be (img_create: 3D for a 3D target, 1D for the 1D targets, cube-compatible for square 2D images of whole cubes)
    int img3d = im->d.target == NVN_TEXTURE_TARGET_3D;
    if ((vt == VK_IMAGE_VIEW_TYPE_3D) != img3d || vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_1D_ARRAY) return VK_NULL_HANDLE;   // no 1D images (img_create)
    if (vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
        if (im->w != im->h || im->layers < 6 || im->layers % 6 || im->samples > 1 || na < 6) return VK_NULL_HANDLE;
        if (vt == VK_IMAGE_VIEW_TYPE_CUBE) na = 6; else na -= na % 6;
    } else if (vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_2D) na = 1;
    else if (vt == VK_IMAGE_VIEW_TYPE_3D) { a0 = 0; na = 1; }
    VkImageAspectFlags asp = im->aspect == VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : e->t.stencil || (v && v->set_dsmode && v->dsmode) ? VK_IMAGE_ASPECT_STENCIL_BIT : im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
    return vka_view(im, ovr ? ovr : e->img || storage ? f.vk : f.view, vt, asp, l0, nl, a0, na, storage ? NULL : &m);
}

// DM_VK_IMG_UPGRADE=0: no image intent from a binding: made and kept without storage use, the binding reads as unbound (as before); live
// need: the view format the binding asks for (UNDEFINED: the image's own); storage use through it counts (img_create: EXTENDED_USAGE)
static int storage_able(const vka_img *im, VkFormat need) {
    return !im->no_storage && !im->rs && VKA_ENV("DM_VK_IMG_UPGRADE", 1) && im->aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
           ((feats(im->f.vk) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) || (need && (feats(need) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)));
}
// A texture made without NVN's IMAGE flag and then bound to a shader image slot (nvn_mtl.m image_prepare: the binding is the image intent; some engines register a texture with
// RegisterTexture and use its handle in an image slot). Its image was made without storage use (img_create), so the shader's writes went nowhere and what read the texture
// afterwards saw what was there before: DKB's opening area drew purple (a compute pass writing a 1536x864 R11G11B10 target). The image is remade with storage use, its content
// copied, and swapped in place, so every serial and view that shares it follows; the old image goes once the submissions that may use it complete. Not while a thread outside
// recording holds it (the present reads img unlocked): that binding stays unbound and the next one tries again. Caller holds g_tmu; no render pass open in cb
// need: a view format the binding asks for (a texture view in another format of the same texel size, bound as a shader image): an image whose format list lacks it is remade
// the same way, once the pair is learned (img_view_learn), so the view sees the image's bits in that format instead of reading as unbound
static int img_storage_upgrade(vka_img *im, VkCommandBuffer cb, VkFormat need) {
    int listed = !need || img_lists(im, need);
    if ((im->usage & VK_IMAGE_USAGE_STORAGE_BIT) && listed) return 1;
    // PEANUTS: a scaled render target bound as a shader image: the shader writes it in the texture's pixels, so it is made 1x first (vka_resscale.inc; its caller, id_view, holds
    // it once). Not inside an open pass (vka_tex_id_storage_pending ends it for a scaled image), and when it cannot be done now the binding reads as unbound this once
    if (im->rsc && (!cb || (cb == vka_rp_cb() && vka_rp_is_open()) || rs_set_locked(im, cb, 0, RS_WHY_STORAGE, 1) <= 0)) { vka_rs_st.skip++; return 0; }
    if (im->par || im->nkids) { VRED_ONCE("texture serial %llu: a level child or its parent bound as a shader image needs remaking with storage use, which they do not take (vka_tex.c level_child): the binding reads as unbound", (unsigned long long)im->serial); return 0; }
    if (!cb || !storage_able(im, need) || im->holds > 1) return 0;
    tex_t t = {0}; t.serial = im->serial; t.mem = im->mem; t.d = im->d; t.d.flags |= NVN_TEXTURE_FLAGS_IMAGE; t.L = im->L;
    vka_img *n = img_create(&t, &im->f, im->base);
    if (!n) return 0;
    if (need && !img_lists(n, need)) {   // the pair is not in the table (full, or DM_VK_VIEW_LEARN=0): the image stays as it is
        g_img_bytes -= n->bytes; img_destroy(n); return 0; }
    if (!(n->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {   // the format's image limits refuse storage at this shape
        VRED("texture serial %llu %ux%u VkFormat %d: bound as a shader image, but the driver has no storage use for it at this shape: its writes go nowhere", (unsigned long long)im->serial, im->w, im->h, im->f.vk);
        g_img_bytes -= n->bytes; img_destroy(n); im->no_storage = 1; return 0; }
    vka_img_barrier(cb, n->img, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy c[16]; uint32_t nc = 0;
    for (uint32_t lv = 0; lv < im->levels && nc < 16; lv++) {
        VkImageSubresourceLayers sr = {im->aspect, lv, 0, im->layers};
        c[nc++] = (VkImageCopy){sr, {0, 0, 0}, sr, {0, 0, 0}, {im->w >> lv ? im->w >> lv : 1, im->h >> lv ? im->h >> lv : 1, im->depth >> lv ? im->depth >> lv : 1}};
    }
    vk.vkCmdCopyImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, n->img, VK_IMAGE_LAYOUT_GENERAL, nc, c);
    vka_barrier(cb);
    VkImage oi = im->img; vka_imem od = im->m; void *ov = im->views; uint64_t ob = im->bytes;
    im->img = n->img; im->m = n->m; im->views = NULL; im->usage = n->usage; im->cflags = n->cflags; im->nvf = n->nvf; memcpy(im->vf, n->vf, sizeof im->vf); im->bytes = n->bytes; im->fl = n->fl;   // (the new image's list whole: its learned formats too, need among them)
    n->img = oi; n->m = od; n->views = ov; n->bytes = ob; g_img_bytes -= ob;
    if (im->holds) { n->zold = im->zold; im->zold = n; }
    else vka_after(vka_fence_last() + 1, img_destroy, n);
    // Views made of the old image are gone with it: the recording memo (g_tgen) and the registered pool slots that name the image are made again
    atomic_fetch_add_explicit(&g_tgen, 1, memory_order_release);
    int named = 0;
    for (int id = 1; id < g_ntreg; id++) { smap_ent *e = g_treg[id].t.serial ? map_get(g_treg[id].t.serial) : NULL; if (e && e->im == im) { dirty(&g_tdirty, &g_ntd, &g_tdcap, &g_tdflag, 1 << 20, id); named++; } }
    static _Atomic int k; if (atomic_fetch_add(&k, 1) < 16)
        VLOG("texture serial %llu %ux%u format %#x (VkFormat %d) flags %#x: bound as a shader image %s, remade with storage use%s (content copied, %d texture IDs rewritten)",
             (unsigned long long)im->serial, im->w, im->h, im->d.format, im->f.vk, im->d.flags, listed ? "without the image flag" : "through a view in another format", listed ? "" : " and that format in its list", named);
    return 1;
}

// A shader-image binding's view format need, when it is another uncompressed format of im's texel size that im's format list lacks: the pair is learned for every size of
// image-intent textures (vl_formats), and need is returned for the caller to remake im with it (img_storage_upgrade). UNDEFINED: none needed, or the pair cannot be listed
static VkFormat img_view_learn_fmt(VkFormat need, vka_img *im) {
    if (!need || need == im->f.vk || im->f.kind > 2 || compressed(&im->f)) return VK_FORMAT_UNDEFINED;
    pthread_mutex_lock(&g_tmu); int listed = img_lists(im, need); pthread_mutex_unlock(&g_tmu);
    if (listed) return VK_FORMAT_UNDEFINED;
    pthread_mutex_lock(&g_vlmu);
    int ok = vl_pair_ok(im->f.vk, need);
    if (ok && vl_learn(im->f.vk, need, 0, 0))
        VLOG("image VkFormat %d (NVN %#x, %ux%u) bound as a shader image through a view as VkFormat %d: learned for image-intent textures of that format at every size", im->f.vk, im->d.format, im->w, im->h, need);
    pthread_mutex_unlock(&g_vlmu);
    return ok ? need : VK_FORMAT_UNDEFINED;
}
static vka_fmt view_fmt(const treg_ent *e, const vka_img *im) {   // the format texture e is viewed in: its texture view's, else its own
    vka_fmt f; const view_t *v = e->has_v ? &e->v : NULL;
    if (!vka_fmt_of(v && v->set_format ? v->format : e->t.d.format, &f)) f = im->f;
    return f;
}
static VkFormat img_view_learn(const treg_ent *e, vka_img *im) { return img_view_learn_fmt(view_fmt(e, im).vk, im); }

// A texture whose pool was finalized since it was registered (or is another pool now, initialized at the same address) is not made or read: the game may have unmapped its
// storage and the pool object (Mario Kart World on the phone, m22 / m23). Its ID gets the null view: sampling a texture of a finalized pool is undefined in NVN, and an ID
// registered again is dirty again. pgen 0: its pool was not live at the registration (registered before the pool's Initialize, or after its Finalize): not dead by this
// test, but storage_mode makes it zero texels while the pool is not live. The caller holds nvn_pool_use from this check until the image is made and uploaded
static int treg_dead(int id, const treg_ent *e) {
    int dead = e->t.pool && e->pgen && nvn_pool_live(e->t.pool, NULL, NULL) != e->pgen;
    if (dead) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("texture ID %d (serial %llu, storage %p): its pool %p was finalized after the registration: null view", id, (unsigned long long)e->t.serial, (void *)e->t.mem, (const void *)e->t.pool); }
    return dead;
}
static void write_tex(int id, VkCommandBuffer cb, VkWriteDescriptorSet *w, VkDescriptorImageInfo *ii, uint64_t *serial) {   // caller holds g_tmu; it is let go while the image is made. serial: the image's (0: the null view)
    treg_ent ent = g_treg[id], *e = &ent;
    if (e->img && VKA_ENV("DM_VK_IMG_UPGRADE", 1)) e->t.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;   // an image registration is image intent (nvn_mtl.m image_prepare), with or without the texture's IMAGE flag
    // DM_VK_EAGER_TEX=1: the slot's image is made here (and uploaded) when it is not made yet. A texture a shader reads only through the pool (a bindless handle from a
    // record in a storage buffer, as agl / gsys lit materials read their lightmaps) has no other first use, and a slot written while its image is not made stays the null
    // view (reads 0) until something rewrites it (Ocarina of Time's lightmaps: black walls in Link's house). Default 0, only an image already made is named: making one for
    // every registered texture made an image of every texture the game holds in its pools, kept while the pool lives (vka_tex_prune_locked), on top of the pools themselves:
    // Ocarina of Time 6,000 images and 3.1-3.6 GiB of them in Link's house instead of 1,400 and 1.6 GiB, up to 4.5 GiB on a roam, and Android's low-memory killer closed it
    // (docs/reference/rendering.md "Textures read only through the pool were never made", issue #97). Open: make such a texture at its first read through the pool
    // A slot the GPU read through the pool while it held the null view (PFB_WANT, "Texture pool reads") is made here as a first use: the image the read asked for
    int want = g_pfb_st && (g_pfb_st[id] & PFB_WANT), eager = want || VKA_ENV("DM_VK_EAGER_TEX", 0);
    if (want) g_pfb_st[id] &= (uint8_t)~PFB_WANT;
    vka_img *im = NULL;
    if (eager) {
        pthread_mutex_unlock(&g_tmu);
        nvn_pool_use(1);
        g_first_sampled = !e->img;   // (a texture ID in the sampled table: a first use here is a sample, nvn2_sampled_content)
        im = treg_dead(id, e) ? NULL : vka_tex_get(&e->t, cb);
        g_first_sampled = 0;
        nvn_pool_use(0);
        if (im) { pthread_mutex_lock(&g_tmu); im->holds++; pthread_mutex_unlock(&g_tmu); }
    } else {
        smap_ent *se = e->t.serial ? map_get(e->t.serial) : NULL;
        im = se ? se->im : NULL;
        if (im) im->holds++;
        pthread_mutex_unlock(&g_tmu);
    }
    // (img_storage_upgrade runs without nvn_pool_use: it copies image to image and never reads the storage)
    if (im && e->img && im->m.z) { pthread_mutex_lock(&g_tmu); img_own(im, cb); pthread_mutex_unlock(&g_tmu); }   // (shaders write it: memory of its own first)
    if (im && e->img && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT)) { pthread_mutex_lock(&g_tmu); img_storage_upgrade(im, cb, VK_FORMAT_UNDEFINED); pthread_mutex_unlock(&g_tmu); }
    if (im && e->img) { VkFormat need = img_view_learn(e, im); if (need) { pthread_mutex_lock(&g_tmu); img_storage_upgrade(im, cb, need); pthread_mutex_unlock(&g_tmu); } }
    VkImageView view = (im && !treg_dead(id, e)) ? view_of(e, im, -1, 0, VK_FORMAT_UNDEFINED) : VK_NULL_HANDLE;
    if (!view) view = g_null_view;
    *serial = view != g_null_view && im ? im->serial : 0;
    pthread_mutex_lock(&g_tmu);
    if (g_pfb_st && !e->img) {   // (whether the slot holds the null view: a pool read of it asks for its image, pfb_hit)
        if (view == g_null_view) g_pfb_st[id] |= PFB_NULL; else g_pfb_st[id] &= (uint8_t)~PFB_NULL;
        if (want && im) { g_pfb_made++; g_pfb_made_b += im->bytes; if (g_pfb_st[id] & PFB_MADE) g_pfb_again++; g_pfb_st[id] |= PFB_MADE; }   // (again: an ID whose image a read made before, evicted since)
    }
    im_unhold_locked(im);
    if (im && e->img) { pthread_mutex_unlock(&g_tmu); vka_img_written(im); pthread_mutex_lock(&g_tmu); }   // an image registration: shaders write it (vka_tex_id_view)
    *ii = (VkDescriptorImageInfo){VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    *w = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_set, .dstBinding = e->img ? 2 : 0, .dstArrayElement = (uint32_t)id, .descriptorCount = 1,
                                .descriptorType = e->img ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ii};
}

// ---------- What each slot of the pool tables holds ----------
// The pool tables (set 1: the sampled table, binding 0, and the image table, binding 2) are one update-after-bind set that every command buffer in flight reads.
// UPDATE_UNUSED_WHILE_PENDING lets a slot be written while command buffers are pending only when none of them uses it; a shader that reads texture ID i through the pool
// (a bindless handle from memory: GPU-driven materials) uses slot i, and the host cannot know which IDs a pending part reads. Until 2026-11-10 every direct binding of a
// texture (id_view, at each draw or dispatch that named it) wrote its slot with the view in that binding's shape and class: a compute pass that binds a texture as a
// storage image in another format, or a shader that samples it as another type, wrote another view into the slot than a draw before it, and back again at the next
// binding of the first kind, while the parts recorded before were already on the GPU reading that slot. With GPU waits on, Mario Kart World 1.8.0's frames alternate
// between queue 1's render parts and queue 6's compute parts up to six times, each handed to the queue as soon as it is recorded (the GPU idles, so it runs each part
// while the next one, of the other queue, is recorded and rewrites the slots the running one reads). Now a slot holds one view: the texture's own (its registration's
// type, format and range: what write_tex writes at a submission's start), written only when it changes (a first image, an image made again); a binding's own view goes
// only into that draw's descriptors. g_sv: the view each slot was last written with and its image's serial (under g_tmu; a view handle may be reused once its image is
// gone, a serial never is). DM_VK_POOL_SLOT_BIND=1 (live) writes the binding's view as before
static vkps g_sv[3];   // bindings 0 (sampled) and 2 (images) (vka_poolslot.h)
static uint64_t g_slot_bindw;   // slots written with a binding's own view (DM_VK_POOL_SLOT_BIND=1)
void vka_tex_slot_counts(uint64_t *writes, uint64_t *changes) { pthread_mutex_lock(&g_tmu); *writes = g_sv[0].writes + g_sv[2].writes; *changes = g_sv[0].changes + g_sv[2].changes; pthread_mutex_unlock(&g_tmu); }
// Slot id of binding b will hold v: 1 = write it (another view than it holds, or not known yet), 0 = it holds v already. why: 1 a binding, 2 a submission's start
#include "vka_slotmemo.h"   // EVOLVED: 287 item 7
static sm_tab g_slm; static _Atomic uint64_t g_sm_skip, g_sm_full, g_sm_ns[2];
static int slot_put_locked(int b, int id, VkImageView v, uint64_t serial, int why) {
    if (id > 0) sm_clear(&g_slm, (uint32_t)id);   // (287 item 7: any write of the slot, by any path, ends the memo's entry)
    if (b < 0 || b > 2 || id <= 0 || !v) return v != VK_NULL_HANDLE;
    const void *old = NULL;
    if (!vkps_put(&g_sv[b], (uint32_t)id, (const void *)v, serial, &old)) return 0;
    if (old) vka_qtrace(QT_SLOT, (uint64_t)why, 0, (uint64_t)(uintptr_t)old, (uint32_t)b, (uint32_t)id, 0, 0, (const volatile void *)v);
    return 1;
}
// ---------- Per-draw lookups (vka_draw.c) ----------
// A shader's binding names the shape it samples (dim: SPIR-V Dim, array, multisample, sampled type): the view is made in that shape when the image allows it, else none
static int dim_view_type(uint8_t dim) {
    int a = (dim & DMSH_VK_DIM_ARRAY) != 0;
    switch (dim & DMSH_VK_DIM_MASK) {
    case 0: return a ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    case 1: return a ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    case 2: return VK_IMAGE_VIEW_TYPE_3D;
    case 3: return a ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    default: return -1;
    }
}
static VkImageView id_view(int id, VkCommandBuffer cb, uint8_t dim, int storage, vka_img **imo, VkFormat force);
VkImageView vka_tex_id_view(int id, VkCommandBuffer cb, uint8_t dim, int storage, VkImageLayout *layout) {
    if (layout) *layout = VK_IMAGE_LAYOUT_GENERAL;
    return id_view(id, cb, dim, storage, NULL, VK_FORMAT_UNDEFINED);
}
static int in_fb(const vka_img *im) { for (int i = 0; i < g_nfb; i++) if (g_fb_im[i] == im) return 1; return 0; }   // (a view of a pass's own target is cut to its other levels: view_of)
// Texture ID id stands for an image the open pass draws into (any level): 1 = colour attachment, 2 = depth / stencil attachment, 0 = neither. A draw sampling it after a
// game barrier inside the pass (or sampling depth after SetRenderTargets continued the pass) needs the pass ended first (vka_draw.c). An ID whose image is not made yet is
// not one (the pass's attachments were made when it opened; make_images ends the pass for a new one anyway)
int vka_tex_id_in_pass(int id) {
    if (!g_nfb || id <= 0) return 0;
    pthread_mutex_lock(&g_tmu);
    int r = 0;
    if (id < g_ntreg && g_treg[id].t.serial) { smap_ent *e = map_get(g_treg[id].t.serial); if (e && e->im && in_fb(e->im)) r = e->im->f.kind >= 3 ? 2 : 1; }
    pthread_mutex_unlock(&g_tmu);
    return r;
}
// The plane a texture ID of a depth / stencil image reads, as view_of picks its view's aspect: VKDS_STENCIL for a stencil-mode texture or view or an image without depth,
// else VKDS_DEPTH; VKDS_BOTH when not known (vka_draw.c's pass feedback rule, vka_dsplanes.h)
int vka_tex_id_ds_planes(int id) {
    int r = VKDS_BOTH;
    pthread_mutex_lock(&g_tmu);
    if (id > 0 && id < g_ntreg && g_treg[id].t.serial) {
        const treg_ent *e = &g_treg[id]; smap_ent *s = map_get(e->t.serial);
        if (s && s->im && s->im->aspect != VK_IMAGE_ASPECT_COLOR_BIT)
            r = e->t.stencil || (e->has_v && e->v.set_dsmode && e->v.dsmode) || !(s->im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VKDS_STENCIL : VKDS_DEPTH;
    }
    pthread_mutex_unlock(&g_tmu);
    return r;
}
#include "vka_vmemo.h"
static vm_tab g_vm; static struct { int id; uint32_t ver; VkSampler s; } g_sm[512];
static inline int vm_ways(void) { return vm_ways_clamp((int)VKA_ENV("DM_VK_TEX_MEMO_WAYS", VM_WAYS)); }
static inline vm_ent *vm_get(int id, uint8_t dim) {
    if (!g_tver) return NULL;
    uint32_t ver = atomic_load_explicit(&g_tver[id], memory_order_acquire);
    uint32_t gen = atomic_load_explicit(&g_tgen, memory_order_acquire);
    vm_ent *m = vm_lookup(&g_vm, id, dim, ver, gen, vm_ways());
    return m && !in_fb((vka_img *)m->im) ? m : NULL;
}
int vka_tex_id_in_pass_rec(int id, uint8_t dim) {
    if (!g_nfb || id <= 0) return 0;
    if (id < (1 << 20) && VKA_ENV("DM_VK_TEX_MEMO", 1) && g_tver) {
        uint32_t ver = atomic_load_explicit(&g_tver[id], memory_order_acquire);
        uint32_t gen = atomic_load_explicit(&g_tgen, memory_order_acquire);
        vm_ent *m = vm_lookup(&g_vm, id, dim, ver, gen, vm_ways());
        if (m && m->im) { vka_img *im = (vka_img *)m->im; return in_fb(im) ? (im->f.kind >= 3 ? 2 : 1) : 0; }
    }
    return vka_tex_id_in_pass(id);
}
// vka_tex_id_view for the recording thread (one thread at a time: the replay worker, or the submitting thread inline), with the memo; storage images take the full path
// EVOLVED: 281 item 2 — shader images (storage) had no memo: every dispatch took id_view's whole path for each (two registry locks, vka_tex_get's lookup and its
// dirty-page and upload checks, the format learning, the storage upgrade, view_of, the pool slot), which the 280 log showed as 4.4 ms of descriptors for the 7 images
// of 9e6b00b050e30801. The memo below keeps (ID, shape, storage flags) -> (image, view) while the ID's registration (g_tver) and the registry (g_tgen) stay the same and
// the image is not an attachment of the open pass, once the image has its storage use and memory of its own; a hit still marks the image GPU-written as id_view does
// (vka_img_written: its storage is no longer its content) and its use. The image's views live with the image (vka_view's list), so a view is never made twice;
// a freed image raises g_tgen (the registry's generation), which empties every entry. DM_VK_TEX_MEMO_STORAGE=0 (live): the full path, as before
#include "vka_vsmemo.h"
static vsm_tab g_vsm; static _Atomic uint64_t g_vsm_hit, g_vsm_miss;
void vka_tex_storage_memo_counts(uint64_t *hit, uint64_t *miss) { *hit = atomic_load(&g_vsm_hit); *miss = atomic_load(&g_vsm_miss); }
// EVOLVED: 283 phase 3.2 / 284 item 1.3 — why each miss missed: empty (the key was never kept), evicted (kept once, pushed out of its set since), dropped (its last resolve
// could not be kept), or, with the key's entry there, the first field that differs: registration, texture serial, image object, VkImage (remade), zero-shared image,
// attachment of the open pass, no storage use yet. 283's "none" mixed the first three
enum { VSMW_EMPTY, VSMW_EVICTED, VSMW_DROPPED, VSMW_VER, VSMW_SERIAL, VSMW_OBJ, VSMW_IMG, VSMW_ZERO, VSMW_FB, VSMW_USAGE, VSMW_N };
static _Atomic uint64_t g_vsm_why[VSMW_N];
void vka_tex_storage_memo_why(uint64_t *w, int n) { for (int i = 0; i < n && i < VSMW_N; i++) w[i] = atomic_load(&g_vsm_why[i]); }
static uint8_t g_vsm_setseen[VSM_SETS / 8]; static uint64_t g_vsm_keys_n;   // EVOLVED: 285 item 7 — sets looked up this window, lookups
void vka_tex_storage_memo_sets(int *sets_win, int *sets_used, int *entries, uint64_t *evictions, uint64_t *puts) {   // vka_draw.c, the slow dispatch line (once a window)
    pthread_mutex_lock(&g_tmu); int n = 0; for (int i = 0; i < VSM_SETS / 8; i++) n += __builtin_popcount(g_vsm_setseen[i]); memset(g_vsm_setseen, 0, sizeof g_vsm_setseen);
    *sets_win = n; vsm_stats(&g_vsm, entries, sets_used); *evictions = g_vsm.evictions; *puts = g_vsm.puts; pthread_mutex_unlock(&g_tmu);
}
static VkImageView storage_view_rec(int id, VkCommandBuffer cb, uint8_t dim, int storage) {
    uint32_t ver = g_tver ? atomic_load_explicit(&g_tver[id], memory_order_acquire) : 0;
    pthread_mutex_lock(&g_tmu);
    vsm_ent *m = vsm_find(&g_vsm, id, dim, storage);
    { uint32_t si = vsm_hash(id, dim, storage) % VSM_SETS; g_vsm_setseen[si >> 3] |= (uint8_t)(1u << (si & 7)); g_vsm_keys_n++; }   // (285 item 7)
    uint64_t ser = id < g_ntreg ? g_treg[id].t.serial : 0; smap_ent *se = ser ? map_get(ser) : NULL; vka_img *live = se ? se->im : NULL;
    int hit = live && vsm_hit(m, ver, ser, live, (uint64_t)(uintptr_t)live->img) && !live->m.z && !in_fb(live) && (live->usage & VK_IMAGE_USAGE_STORAGE_BIT);
    if (hit) {
        vsm_touch(&g_vsm, m); VkImageView v = (VkImageView)(uintptr_t)m->v;
        if (wbf_view_writes(storage) && !live->is_video) { live->holds++; pthread_mutex_unlock(&g_tmu); vka_img_written(live); pthread_mutex_lock(&g_tmu); im_unhold_locked(live); }   // (held while unlocked, as id_view)
        live->last_frame = vka_frame(); live->last_fence = vka_fence_last();
        pthread_mutex_unlock(&g_tmu);
        atomic_fetch_add_explicit(&g_vsm_hit, 1, memory_order_relaxed);
        return v;
    }
    {   int k = vsm_miss_kind(&g_vsm, m, id, dim, storage);
        int w = k == VSM_MISS_EMPTY ? VSMW_EMPTY : k == VSM_MISS_EVICTED ? VSMW_EVICTED : k == VSM_MISS_DROPPED ? VSMW_DROPPED : m->ver != ver ? VSMW_VER : m->serial != ser ? VSMW_SERIAL
              : !live || m->im != live ? VSMW_OBJ : m->img != (uint64_t)(uintptr_t)live->img ? VSMW_IMG : live->m.z ? VSMW_ZERO : in_fb(live) ? VSMW_FB : VSMW_USAGE;
        atomic_fetch_add_explicit(&g_vsm_why[w], 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&g_tmu);
    atomic_fetch_add_explicit(&g_vsm_miss, 1, memory_order_relaxed);
    vka_img *im = NULL; VkImageView v = id_view(id, cb, dim, storage, &im, VK_FORMAT_UNDEFINED);
    if (im) { im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); }
    // (284 item 1.3: kept whenever there is a view and an image; the texture serial stays required, because the hit is validated by it (0: an ID not registered);
    // the registration table (g_tver) is not: without it the version reads 0 at put and at lookup alike)
    pthread_mutex_lock(&g_tmu);
    if (v && im && ser) vsm_put(&g_vsm, id, dim, storage, ver, ser, (uint64_t)(uintptr_t)im->img, im, (uint64_t)(uintptr_t)v);
    else vsm_drop(&g_vsm, id, dim, storage);
    pthread_mutex_unlock(&g_tmu);
    return v;
}
// EVOLVED: 286 item 5 — DM_VK_STORAGE_VIEW_MEMO=2 (the default; 1 = the 285 memo by texture ID, 0 = none): the memo by image (vka_vsmemo2.h). What a hit skips and what it
// does not: skipped, the texture's image lookup and first-use path (vka_tex_get), the view format and class checks, the storage upgrade and the view list search (id_view);
// done, as on 285's hits: the serial -> image lookup and its validation (same object, same VkImage, no zero-shared memory, not an attachment of the open pass, storage
// use), the registration's pool check (treg_dead), the GPU-write mark (vka_img_written) and the use stamps; and, which 285 never needed (its key was the ID), the pool
// table's slot of a texture ID the view was not bound under yet: the shaders that read the pools by ID read that slot (slot_refresh_rec: the texture's own view, as id_view)
#include "vka_vsmemo2.h"
static vs2_tab g_vs2; static uint64_t g_vs2_n[2], g_vs2_ns[2], g_vs2_slot;   // (under g_tmu) [hit, miss] lookups and their time; slots written on a hit
static void slot_refresh_rec(int id, const treg_ent *e0, vka_img *im, VkImageView vw);
static void vs2_key_of(const treg_ent *e, const vka_img *live, uint8_t dim, int storage, vs2_key *k) {
    *k = (vs2_key){(uint64_t)(uintptr_t)live, live ? (uint64_t)(uintptr_t)live->img : 0, e->t.serial, 0, 0, dim, storage};
    vs2_hash(&e->t.d, sizeof e->t.d, &k->h1, &k->h2); vs2_hash(&e->t.mem, sizeof e->t.mem, &k->h1, &k->h2); vs2_hash(&e->t.L.size, sizeof e->t.L.size, &k->h1, &k->h2);
    vs2_hash(&e->t.swz, sizeof e->t.swz, &k->h1, &k->h2);
    uint32_t fl[3] = {(uint32_t)e->img, (uint32_t)e->has_v, (uint32_t)e->t.set_swz}; vs2_hash(fl, sizeof fl, &k->h1, &k->h2); if (e->has_v) vs2_hash(&e->v, sizeof e->v, &k->h1, &k->h2);
}
static VkImageView storage_view_rec2(int id, VkCommandBuffer cb, uint8_t dim, int storage) {
    uint64_t t0 = now_ns();
    pthread_mutex_lock(&g_tmu);
    vs2_ent *m = NULL; vka_img *live = NULL; treg_ent e; vs2_key k;
    if (id < g_ntreg && g_treg[id].t.serial) {
        e = g_treg[id]; smap_ent *se = map_get(e.t.serial); live = se ? se->im : NULL;
        if (live) { vs2_key_of(&e, live, dim, storage, &k); m = vs2_find(&g_vs2, &k); }
    }
    if (m && !live->m.z && !in_fb(live) && (live->usage & VK_IMAGE_USAGE_STORAGE_BIT) && !treg_dead(id, &e)) {
        VkImageView v = (VkImageView)(uintptr_t)m->v; int slot = m->id != id; m->id = id;
        live->holds++;
        live->last_frame = vka_frame(); live->last_fence = vka_fence_last();
        pthread_mutex_unlock(&g_tmu);
        if (wbf_view_writes(storage) && !live->is_video) vka_img_written(live);
        if (slot) {   // 287 item 7 — DM_VK_SLOT_MEMO (live; default 1): this ID's slot already holds this key's view: nothing to do (vka_slotmemo.h)
            uint64_t sk = k.h1 ^ (k.h2 * 31) ^ k.im ^ (k.serial << 1), s0 = now_ns(); int memo = VKA_ENV("DM_VK_SLOT_MEMO", 1) != 0;
            if (memo && sm_hit(&g_slm, (uint32_t)id, sk)) { atomic_fetch_add(&g_sm_skip, 1); atomic_fetch_add(&g_sm_ns[0], now_ns() - s0); slot = 0; }
            else { slot_refresh_rec(id, &e, live, v); if (memo) sm_put(&g_slm, (uint32_t)id, sk); atomic_fetch_add(&g_sm_full, 1); atomic_fetch_add(&g_sm_ns[1], now_ns() - s0); }
        }
        pthread_mutex_lock(&g_tmu); im_unhold_locked(live); g_vs2_n[0]++; g_vs2_ns[0] += now_ns() - t0; if (slot) g_vs2_slot++; pthread_mutex_unlock(&g_tmu);
        atomic_fetch_add_explicit(&g_vsm_hit, 1, memory_order_relaxed);
        return v;
    }
    pthread_mutex_unlock(&g_tmu);
    atomic_fetch_add_explicit(&g_vsm_miss, 1, memory_order_relaxed);
    vka_img *im = NULL; VkImageView v = id_view(id, cb, dim, storage, &im, VK_FORMAT_UNDEFINED);   // (the 285 path: it writes the slot itself)
    if (im) { im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); }
    pthread_mutex_lock(&g_tmu);
    if (v && im && id < g_ntreg && g_treg[id].t.serial) { e = g_treg[id]; smap_ent *se = map_get(e.t.serial); if (se && se->im == im) { vs2_key_of(&e, im, dim, storage, &k); vs2_put(&g_vs2, &k, (uint64_t)(uintptr_t)v, id); } }
    g_vs2_n[1]++; g_vs2_ns[1] += now_ns() - t0;
    pthread_mutex_unlock(&g_tmu);
    return v;
}
void vka_tex_vs2_line(char *b, size_t n) {   // vka_draw.c, once a window (and starts the next)
    pthread_mutex_lock(&g_tmu); uint64_t h = g_vs2_n[0], mi = g_vs2_n[1], hn = g_vs2_ns[0], mn = g_vs2_ns[1], sl = g_vs2_slot, ev = g_vs2.evictions, pu = g_vs2.puts;
    int used = 0, sets = 0; for (int s = 0; s < VS2_SETS; s++) { int u = 0; for (int w = 0; w < VS2_WAYS; w++) u += g_vs2.e[s * VS2_WAYS + w].valid; used += u; sets += u > 0; }
    memset(g_vs2_n, 0, sizeof g_vs2_n); memset(g_vs2_ns, 0, sizeof g_vs2_ns); g_vs2_slot = 0; g_vs2.evictions = 0; g_vs2.puts = 0; pthread_mutex_unlock(&g_tmu);
    uint64_t ssk = atomic_exchange(&g_sm_skip, 0), sfu = atomic_exchange(&g_sm_full, 0), sn0 = atomic_exchange(&g_sm_ns[0], 0), sn1 = atomic_exchange(&g_sm_ns[1], 0);
    size_t o = (size_t)snprintf(b, n, "slot memo (DM_VK_SLOT_MEMO=%d): slot writes avoided %llu (%.2f us each), refreshed %llu (%.2f us each); ", (int)VKA_ENV("DM_VK_SLOT_MEMO", 1),
                                (unsigned long long)ssk, ssk ? sn0 / 1e3 / ssk : 0.0, (unsigned long long)sfu, sfu ? sn1 / 1e3 / sfu : 0.0); b += o < n ? o : n; n -= o < n ? o : n;   // (287 item 7)
    snprintf(b, n, "storage view memo by image (DM_VK_STORAGE_VIEW_MEMO=2): hit %.1f %% (%llu of %llu), %.2f us a hit, %.2f us a miss; pool slots written on a hit (a new texture ID) %llu; "
             "evictions %llu, puts %llu; entries %d of %d in %d sets of %d", h + mi ? 100.0 * h / (double)(h + mi) : 0.0, (unsigned long long)h, (unsigned long long)(h + mi), h ? hn / 1e3 / h : 0.0, mi ? mn / 1e3 / mi : 0.0,
             (unsigned long long)sl, (unsigned long long)ev, (unsigned long long)pu, used, VS2_WAYS * VS2_SETS, sets, VS2_SETS);
}
static inline void vm_stamp_hit(vm_ent *m) {
    vka_img *im = (vka_img *)m->im;
    if (!im) return;
    uint64_t f = vka_frame(), fn = vka_fence_last();
    if (m->stamp_frame != f || m->stamp_fence != fn) {
        im->last_frame = f; im->last_fence = fn;
        m->stamp_frame = f; m->stamp_fence = fn;
    }
    if (vka_rpx_active()) vka_rpx_read(im);
}
VkImageView vka_tex_id_view_rec(int id, VkCommandBuffer cb, uint8_t dim, int storage, VkImageLayout *layout) {
    if (layout) *layout = VK_IMAGE_LAYOUT_GENERAL;
    if (storage && (storage & VKA_VIEW_STORAGE) && id > 0 && id < (1 << 20) && VKA_ENV("DM_VK_TEX_MEMO", 1)) {
        int svm = (int)VKA_ENV("DM_VK_STORAGE_VIEW_MEMO", 2);
        if (svm == 2) return storage_view_rec2(id, cb, dim, storage);   // (286 item 5)
        if (svm) return storage_view_rec(id, cb, dim, storage);   // (283: the key renamed from DM_VK_TEX_MEMO_STORAGE)
    }
    if (storage || id <= 0 || id >= (1 << 20) || !VKA_ENV("DM_VK_TEX_MEMO", 1)) return id_view(id, cb, dim, storage, NULL, VK_FORMAT_UNDEFINED);
    vm_ent *m = vm_get(id, dim);
    if (m) {
        vm_stamp_hit(m);
        return (VkImageView)(uintptr_t)m->v;
    }
    uint32_t gen = atomic_load_explicit(&g_tgen, memory_order_acquire), ver = g_tver ? atomic_load_explicit(&g_tver[id], memory_order_acquire) : 0;
    vka_img *im = NULL; VkImageView v = id_view(id, cb, dim, 0, &im, VK_FORMAT_UNDEFINED);
    if (im) { im->last_frame = vka_frame(); im->last_fence = vka_fence_last(); if (vka_rpx_active()) vka_rpx_read(im); }   // (286 item 9a)
    if (v && im && g_tver && !in_fb(im)) vm_store(&g_vm, id, dim, ver, gen, im, (uint64_t)(uintptr_t)v, vm_ways());
    return v;
}
int vka_tex_id_probe_rec(int id, uint8_t dim, VkImageView *out_view) {
    if (id <= 0 || id >= (1 << 20) || !VKA_ENV("DM_VK_TEX_MEMO", 1) || vka_tex_id_is_buffer(id)) return 0;
    vm_ent *m = vm_get(id, dim);
    if (!m || !m->v) return 0;
    vm_stamp_hit(m);
    if (out_view) *out_view = (VkImageView)(uintptr_t)m->v;
    return 1;
}
int vka_tex_id_pending_rec(int id, uint8_t dim) {   // 0 at once when the memo holds the ID (its image was made)
    if (id > 0 && id < (1 << 20) && VKA_ENV("DM_VK_TEX_MEMO", 1) && vm_get(id, dim)) return 0;
    return vka_tex_id_pending(id);
}
VkSampler vka_samp_id_rec(int id) {
    if (id <= 0 || id >= 4096 * 4 || !g_sver || !VKA_ENV("DM_VK_TEX_MEMO", 1)) return vka_samp_id(id);
    uint32_t ver = atomic_load_explicit(&g_sver[id], memory_order_acquire);
    typeof(g_sm[0]) *m = &g_sm[id & 511];
    if (m->id == id && m->ver == ver && m->s) return m->s;
    VkSampler sp = vka_samp_id(id);
    m->id = id; m->ver = ver; m->s = sp;
    return sp;
}
// The format of the same texel size and channel layout in numeric class cls (0 float / unorm, 1 uint, 2 sint) for a view that reads a texture as another class, else UNDEFINED
static VkFormat class_twin(VkFormat v, int cls) {
    static const struct { VkFormat f[3]; } t[] = {
        {{VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT}}, {{VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT}},
        {{VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT}},
        {{VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT}}, {{VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT}},
        {{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT}},
        {{VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT}}, {{VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT}},
        {{VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT}},
    };
    for (size_t i = 0; i < sizeof t / sizeof *t; i++) for (int c = 0; c < 3; c++) if (t[i].f[c] == v) return t[i].f[cls];
    if (v == VK_FORMAT_R16_UNORM || v == VK_FORMAT_R16_SNORM) return cls == 1 ? VK_FORMAT_R16_UINT : cls == 2 ? VK_FORMAT_R16_SINT : VK_FORMAT_UNDEFINED;
    if (v == VK_FORMAT_R16G16_UNORM || v == VK_FORMAT_R16G16_SNORM) return cls == 1 ? VK_FORMAT_R16G16_UINT : cls == 2 ? VK_FORMAT_R16G16_SINT : VK_FORMAT_UNDEFINED;
    return VK_FORMAT_UNDEFINED;
}
// The Vulkan format texture ID id is viewed in (its texture view's, else its own), UNDEFINED for none. Not its image's: textures of one memory and shape share an image made in
// the first one's format, so an image's own format can be another texture's (Ocarina of Time's RGB9E5 upscaler input lives in a B10G11R11 image; vka_draw.c NDSR)
VkFormat vka_tex_id_vkfmt(int id) {
    pthread_mutex_lock(&g_tmu);
    VkFormat r = VK_FORMAT_UNDEFINED;
    if (id > 0 && id < g_ntreg && g_treg[id].t.serial) {
        const treg_ent *e = &g_treg[id]; vka_fmt f;
        if (vka_fmt_of(e->has_v && e->v.set_format ? e->v.format : e->t.d.format, &f)) r = f.vk;
    }
    pthread_mutex_unlock(&g_tmu);
    return r;
}
// The numeric class of the format texture ID id is viewed in (its texture view's, else its own): 1 uint, 2 sint, 0 float / normalized / depth / none. A compute shader's float
// storage image bound to an integer one is retyped (vka_draw.c img_masks, vka_shader_img_module) instead of reading it through a float view of the same size (class_twin)
int vka_tex_id_class(int id) {
    pthread_mutex_lock(&g_tmu);
    int r = 0;
    if (id > 0 && id < g_ntreg && g_treg[id].t.serial) {
        const treg_ent *e = &g_treg[id]; vka_fmt f;
        if (vka_fmt_of(e->has_v && e->v.set_format ? e->v.format : e->t.d.format, &f)) r = f.kind == 1 ? 1 : f.kind == 2 ? 2 : 0;
    }
    pthread_mutex_unlock(&g_tmu);
    return r;
}
// vka_tex_id_class for the recording thread: a memo by ID, valid while the ID was not registered again (its version: the class is its registration's format); the draws ask it for each texture they bind (vka_draw.c tex_masks, img_retype)
int vka_tex_id_class_rec(int id) {
    static struct { int id; uint32_t ver; int cls; } m[2048];
    if (id <= 0 || id >= (1 << 20) || !g_tver) return vka_tex_id_class(id);
    uint32_t ver = atomic_load_explicit(&g_tver[id], memory_order_acquire);
    typeof(m[0]) *e = &m[(unsigned)id & 2047];
    if (e->id == id && e->ver == ver) return e->cls;
    int c = vka_tex_id_class(id);
    e->id = id; e->ver = ver; e->cls = c;
    return c;
}
// The replay's own storage view of texture ID id's image as R32_UINT, its texels' 32-bit words (a 4-byte colour format without storage use of its own: B10G11R11 on
// Qualcomm's driver), for a host pass that packs the texels itself (vka_draw.c ndsr_fsr). The image's format list learns R32_UINT (remade once, as for a game's own R32_UINT
// view); the bindless table is not written. VK_NULL_HANDLE when the format is not of 4-byte texels or the view cannot be made
VkImageView vka_tex_id_view_bits(int id, VkCommandBuffer cb, VkImageLayout *layout) {
    if (layout) *layout = VK_IMAGE_LAYOUT_GENERAL;
    return id_view(id, cb, 1, 1, NULL, VK_FORMAT_R32_UINT);   // (dim 1: 2D)
}
// EVOLVED: 273 — §13.3 (the idea of Longshot's volume reads, written for this cache): a shader that samples a 3D texture as a 2D array (Ocarina's fog volume, texture IDs
// 850 / 881 / 882: "has no view of shape 0x9"). Vulkan allows a 2D or 2D-array view of a 3D image only as an attachment (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, which
// 3D render targets already get), and VK_EXT_image_2d_view_of_3d samples a 2D view of one slice, never an array; so the array is a shadow: a 2D-array image of the
// volume's slices as layers, filled by vkCmdCopyImage (3D slices to array layers, Vulkan 1.1) at each submission's start when the volume was written or uploaded since
// (vka_tex_prepare, outside any pass). The first submission that binds it reads it zeroed. vka_arr3d.h decides it (dm/gfx/tests t_arr3d). DM_VK_3D_AS_ARRAY=0: unbound
#include "vka_arr3d.h"
static struct { uint64_t src; tex_t t; uint64_t wr, stamp; int fresh; } g_a3[VKA3_MAX]; static int g_na3; static uint64_t g_a3_copies;
static vka_img *arr3d_shadow(vka_img *src, VkCommandBuffer cb, int *slot) {   // caller holds no lock
    pthread_mutex_lock(&g_tmu);
    int k = vka3_find(&g_a3[0].src, sizeof g_a3[0], g_na3, src->serial);
    if (k < 0) {
        if (g_na3 == VKA3_MAX) { pthread_mutex_unlock(&g_tmu); VRED_ONCE("3D textures read as 2D arrays: more than %d volumes", VKA3_MAX); return NULL; }
        k = g_na3++; tex_t *t = &g_a3[k].t; memset(t, 0, sizeof *t);
        t->d = src->d; t->d.target = NVN_TEXTURE_TARGET_2D_ARRAY; t->d.depth = src->depth; t->d.levels = 1; t->d.flags &= ~(uint32_t)(NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET);
        nvn_tex_layout(&t->d, &t->L); t->serial = nvn_new_serial(); g_a3[k].src = src->serial; g_a3[k].fresh = 1;
        static int cap; if (!cap++) VLOG("3D textures read as 2D arrays: a 2D-array shadow of the volume's slices, copied at each submission's start when the volume changed; "
                                          "a 2D_ARRAY_COMPATIBLE view of a 3D image is for attachments only, VK_EXT_image_2d_view_of_3d (%s here) takes no array (DM_VK_3D_AS_ARRAY)", V.view2d3d ? "present" : "absent");
        VLOG("3D texture serial %llu %ux%ux%u format %#x read as a 2D array: shadow serial %llu", (unsigned long long)src->serial, src->w, src->h, src->depth, src->d.format, (unsigned long long)t->serial);
    }
    tex_t t = g_a3[k].t; *slot = k;
    pthread_mutex_unlock(&g_tmu);
    return vka_tex_get(&t, cb);
}
static void arr3d_refresh(VkCommandBuffer cb) {   // vka_tex_prepare: outside any pass; caller holds g_tmu
    for (int k = 0; k < g_na3; k++) {
        smap_ent *se = map_get(g_a3[k].src), *de = map_get(g_a3[k].t.serial); vka_img *src = se ? se->im : NULL, *dst = de ? de->im : NULL;
        if (!src || !dst || !vka3_stale(g_a3[k].fresh, g_a3[k].wr, g_a3[k].stamp, src->wr_frame, src->stamp)) continue;
        if (src->w != dst->w || src->h != dst->h || src->depth != dst->layers || src->f.vk != dst->f.vk) continue;
        vka_barrier(cb);
        VkImageCopy c = {{src->aspect, 0, 0, 1}, {0, 0, 0}, {dst->aspect, 0, 0, dst->layers}, {0, 0, 0}, {src->w, src->h, src->depth}};
        vk.vkCmdCopyImage(cb, src->img, VK_IMAGE_LAYOUT_GENERAL, dst->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        vka_barrier(cb);
        dst->gpu_owned = 1; g_a3[k].wr = src->wr_frame; g_a3[k].stamp = src->stamp; g_a3[k].fresh = 0; g_a3_copies++;
        src->last_frame = dst->last_frame = vka_frame(); src->last_fence = dst->last_fence = vka_fence_last() + 1;
    }
}
static VkImageView id_view(int id, VkCommandBuffer cb, uint8_t dim, int storage, vka_img **imo, VkFormat force) {
    int writes = wbf_view_writes(storage); storage &= VKA_VIEW_STORAGE;   // (VKA_VIEW_RO: a shader image the shader only reads)
    pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
    treg_ent e = g_treg[id], e0 = e;   // (e0: the registration as it is, for the slot's own view)
    if (storage && VKA_ENV("DM_VK_IMG_UPGRADE", 1)) e.t.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;   // bound to an image slot: image intent (img_storage_upgrade)
    pthread_mutex_unlock(&g_tmu);
    nvn_pool_use(1); g_first_sampled = !storage; vka_img *im = treg_dead(id, &e) ? NULL : vka_tex_get(&e.t, cb); g_first_sampled = 0; nvn_pool_use(0);
    if (!im) return VK_NULL_HANDLE;
    pthread_mutex_lock(&g_tmu); im->holds++; pthread_mutex_unlock(&g_tmu);
    int vt = dim_view_type(dim);
    if (vt < 0) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
    if (((dim & DMSH_VK_DIM_MS) != 0) != (im->samples > 1)) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
    // The sampled type must be the view format's class (float / sint / uint): another class is undefined in Vulkan. The view's, not the image's: a texture view may name
    // another format of the same texel size (Ocarina of Time binds RGBA8, R11G11B10 and RGB9E5 targets as r32ui shader images). Judged by the image's format, an RGBA8
    // target's r32ui binding was given an RGBA8_UINT view (no atomics, not the shader's declared format) and an RGB9E5 one nothing
    vka_fmt vf = view_fmt(&e, im);
    int want = dim & DMSH_VK_DIM_SINT ? 2 : dim & DMSH_VK_DIM_UINT ? 1 : 0, have = vf.kind == 1 ? 1 : vf.kind == 2 ? 2 : 0;
    VkFormat ovr = VK_FORMAT_UNDEFINED;
    if (force) {   // (vka_tex_id_view_bits: a colour format of 4-byte texels)
        if (vf.bw != 1 || vf.bh != 1 || vf.bpb != 4 || im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
        ovr = force;
    } else if (want != have && !(vf.kind >= 3 && want == 0)) {
        // Another class (a compute pass reading a UINT texture as float, or the reverse: Ocarina of Time's UI pass, R16G16_UINT): a view in the same-size format of the shader's
        // class when the image's format list takes it (learned on first use: vka_view, then the next images of this format and size are made with it). Not the bits' own class
        // otherwise: that reads as unbound
        ovr = class_twin(vf.vk, want); atomic_fetch_add_explicit(&g_view_conv, 1, memory_order_relaxed);
        if (!ovr || vf.kind > 2) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
    }
    VkFormat need = storage ? img_view_learn_fmt(ovr ? ovr : vf.vk, im) : VK_FORMAT_UNDEFINED;   // (a storage view in a format the image's list lacks: learned, the image remade below)
    if (storage && im->m.z) { pthread_mutex_lock(&g_tmu); img_own(im, cb); pthread_mutex_unlock(&g_tmu); }   // (a shader image: memory of its own before the draw writes it; vka_tex_id_storage_pending ended the pass)
    if (!storage && im->m.size >= big_min()) { pthread_mutex_lock(&g_tmu); im->nsamp++; pthread_mutex_unlock(&g_tmu); }   // (DM_VK_BIGIMG_MB: bound for sampling)
    if (storage && (!(im->usage & VK_IMAGE_USAGE_STORAGE_BIT) || need)) { pthread_mutex_lock(&g_tmu); int ok = img_storage_upgrade(im, cb, need); pthread_mutex_unlock(&g_tmu); if (!ok && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT)) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; } }
    // Bound as a shader image the shader writes (the binding's DMSH_VK_BF_RW, or a host pass's output): the GPU writes it (nvn_mtl.m mtl_tex_gpu_owned: ShaderWrite usage), so
    // its storage is no longer its content. Without this a CPU write near a tracked image's pages re-uploaded stale storage over what a compute pass wrote (DKB's 1x1 R16F
    // texture, re-uploaded in the level). A shader image only read is not a write (vka_wbfollow.h wbf_view_writes: Mario Tennis Fever's glyph cache)
    if (writes && !im->is_video) vka_img_written(im);
    if (!storage && !(im->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) { pthread_mutex_lock(&g_tmu); im_unhold_locked(im); pthread_mutex_unlock(&g_tmu); return VK_NULL_HANDLE; }
    if (imo) *imo = im;
    // Strict (unbound rather than the image's own format) for a class reinterpretation, and for a shader image in another format than the image's: the shader declares
    // its image format, and the image's own bits in another one are not what it reads or writes
    VkImageView vw; t_view_strict = ovr != VK_FORMAT_UNDEFINED || (storage && vf.vk != im->f.vk); vw = view_of(&e, im, vt, storage, ovr); t_view_strict = 0;
    if (!vw && vka3_wants(VKA_ENV("DM_VK_3D_AS_ARRAY", 1), storage, im->d.target == NVN_TEXTURE_TARGET_3D, vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY, im->samples, im->aspect == VK_IMAGE_ASPECT_COLOR_BIT)) {   // EVOLVED: 273 — §13.3
        int k = -1; vka_img *sh = arr3d_shadow(im, cb, &k);
        if (sh) { treg_ent e2 = e; e2.t = g_a3[k].t; e2.t.set_swz = e.t.set_swz; e2.t.swz = e.t.swz; e2.has_v = 0; vw = view_of(&e2, sh, vt, 0, ovr); if (vw) { sh->last_frame = vka_frame(); sh->last_fence = vka_fence_last(); } }
    }
    // The pool table's slot: the texture's own view ("What each slot of the pool tables holds"), written only when it changes
    VkImageView sv = VK_NULL_HANDLE; int bind_view = VKA_ENV("DM_VK_POOL_SLOT_BIND", 0) != 0;
    if (g_set && vw && !force && id > 0 && id < (int)(e0.img ? g_nimg_slots : g_ntex_slots)) sv = bind_view ? vw : treg_dead(id, &e0) ? VK_NULL_HANDLE : view_of(&e0, im, -1, 0, VK_FORMAT_UNDEFINED);
    pthread_mutex_lock(&g_tmu);
    int put = sv && slot_put_locked(e0.img ? 2 : 0, id, sv, im->serial, 1);
    if (put && !e0.img && g_pfb_st && sv != g_null_view) g_pfb_st[id] &= (uint8_t)~PFB_NULL;
    if (bind_view && sv) g_slot_bindw++;
    im_unhold_locked(im);
    pthread_mutex_unlock(&g_tmu);
    if (put) {
        VkDescriptorImageInfo di = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_set, .dstBinding = e0.img ? 2 : 0, .dstArrayElement = (uint32_t)id, .descriptorCount = 1,
                                   .descriptorType = e0.img ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &di};
        vk.vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
    }
    return vw;
}
// 286 item 5: the pool table's slot of texture ID id, as id_view writes it after making the view (its last part, the same calls)
static void slot_refresh_rec(int id, const treg_ent *e0, vka_img *im, VkImageView vw) {
    VkImageView sv = VK_NULL_HANDLE; int bind_view = VKA_ENV("DM_VK_POOL_SLOT_BIND", 0) != 0;
    if (g_set && vw && id > 0 && id < (int)(e0->img ? g_nimg_slots : g_ntex_slots)) sv = bind_view ? vw : treg_dead(id, e0) ? VK_NULL_HANDLE : view_of(e0, im, -1, 0, VK_FORMAT_UNDEFINED);
    pthread_mutex_lock(&g_tmu);
    int put = sv && slot_put_locked(e0->img ? 2 : 0, id, sv, im->serial, 1);
    if (put && !e0->img && g_pfb_st && sv != g_null_view) g_pfb_st[id] &= (uint8_t)~PFB_NULL;
    if (bind_view && sv) g_slot_bindw++;
    pthread_mutex_unlock(&g_tmu);
    if (put) {
        VkDescriptorImageInfo di = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_set, .dstBinding = e0->img ? 2 : 0, .dstArrayElement = (uint32_t)id, .descriptorCount = 1,
                                   .descriptorType = e0->img ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &di};
        vk.vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
    }
}
vka_img *vka_tex_id_img(int id, VkCommandBuffer cb) {   // the image of texture ID id (DM_VK_NANSCAN), NULL = none
    pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { pthread_mutex_unlock(&g_tmu); return NULL; }
    treg_ent e = g_treg[id];
    pthread_mutex_unlock(&g_tmu);
    nvn_pool_use(1); vka_img *im = treg_dead(id, &e) ? NULL : vka_tex_get(&e.t, cb); nvn_pool_use(0);
    return im;
}
// DM_VK_NANSCAN_DUMP: level 0 of texture ID id as its storage holds it now (deswizzled), written to DM_TEMP as nan-now-<serial>.blk
void vka_tex_id_dump(int id) {
    pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { pthread_mutex_unlock(&g_tmu); return; }
    treg_ent e = g_treg[id];
    pthread_mutex_unlock(&g_tmu);
    vka_fmt f; if (!e.t.mem || !vka_fmt_of(e.t.d.format, &f)) return;
    uint32_t bx = (e.t.d.width + f.bw - 1) / f.bw, by = (e.t.d.height + f.bh - 1) / f.bh; size_t pitch = (size_t)bx * f.bpb, n = pitch * by;
    uint8_t *buf = malloc(n); if (!buf) return;
    nvn_pool_use(1); int bad = treg_dead(id, &e) || (e.t.pool && !nvn_pool_live(e.t.pool, NULL, NULL)) || nvn_deswizzle(&e.t.d, 0, 0, e.t.mem, buf, pitch); nvn_pool_use(0);   // (a finalized pool's storage is not read)
    if (!bad) {
        char fn[512]; snprintf(fn, sizeof fn, "%s/nan-now-%llu.blk", getenv("DM_TEMP") ? getenv("DM_TEMP") : "/data/local/tmp", (unsigned long long)e.t.serial);
        FILE *fo = fopen(fn, "wb"); if (fo) { fwrite(buf, 1, n, fo); fclose(fo); VLOG("NaN scan: texture ID %d serial %llu storage %p (pool flags %#x, layout %d): level 0 as it is now written to %s", id, (unsigned long long)e.t.serial, (void *)e.t.mem, pool_flags(e.t.pool), e.t.has_layout, fn); }
    }
    free(buf);
}
// DM_VK_NANSCAN: texture ID id's storage now against its last upload: changed with the tracker's knowledge (re-uploaded at the next submission) or without it (a missed write)
void vka_tex_id_check(int id) {
    nvn_pool_use(1); pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { pthread_mutex_unlock(&g_tmu); nvn_pool_use(0); return; }
    smap_ent *e = map_get(g_treg[id].t.serial); vka_img *im = e ? e->im : NULL;
    if (im && im->track && !im->gpu_owned && im->mem && im->hash && !img_pool_dead(im)) {
        uint64_t h = mem_hash(im->mem, im->L.size); int dirty = nvn_dirty_since_span(im->span, im->mem, im->L.size, im->stamp);
        static _Atomic int n; if (h != im->hash && atomic_fetch_add(&n, 1) < 32) { char why[600]; nvn_dirty_debug(im->span, im->mem, im->L.size, im->stamp, why, sizeof why);
            {   // the mapping's protection as the kernel has it (diagnostic)
                FILE *f = fopen("/proc/self/maps", "re"); char ln[512]; uintptr_t a = (uintptr_t)im->mem;
                while (f && fgets(ln, sizeof ln, f)) { unsigned long lo, hi; if (sscanf(ln, "%lx-%lx", &lo, &hi) == 2 && a >= lo && a < hi) { size_t k = strlen(why); ln[strcspn(ln, "\n")] = 0; snprintf(why + k, sizeof why - k, "; maps: %s", ln); break; } }
                if (f) fclose(f);
            }
            VLOG("NaN scan: texture ID %d serial %llu storage %p+%#llx changed since its upload; the dirty tracker %s: %s", id, (unsigned long long)im->serial, (const void *)im->mem, (unsigned long long)im->L.size, dirty ? "knows (re-upload pending)" : "MISSED it", why); }
    }
    pthread_mutex_unlock(&g_tmu); nvn_pool_use(0);
}
// What texture ID id is, for a report: its texture, the registration's view and the image (or why there is none)
void vka_tex_id_desc(int id, char *b, size_t n) {
    pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { snprintf(b, n, "not registered"); pthread_mutex_unlock(&g_tmu); return; }
    treg_ent e = g_treg[id]; smap_ent *m = map_get(e.t.serial); vka_img *im = m ? m->im : NULL;
    pthread_mutex_unlock(&g_tmu);
    const view_t *v = e.has_v ? &e.v : NULL;
    snprintf(b, n, "serial %llu target %d format %#x %ux%ux%u levels %u flags %#x%s; view target %d layers %u+%u format %#x; image %s %ux%ux%u layers %u usage %#x",
             (unsigned long long)e.t.serial, e.t.d.target, e.t.d.format, e.t.d.width, e.t.d.height, e.t.d.depth, e.t.d.levels, e.t.d.flags, e.img ? " (image slot)" : "",
             v && v->set_target ? v->target : -1, v && v->set_layers ? v->min_layer : 0, v && v->set_layers ? v->nlayers : 0, v && v->set_format ? v->format : 0,
             im ? "made" : m ? "refused" : "not made", im ? im->w : 0, im ? im->h : 0, im ? im->depth : 0, im ? im->layers : 0, im ? im->usage : 0);
}
// DM_VK_TEX_PEEK (vka_draw.c): a texture ID and what it stands for, with the guest storage and the image, to tell which textures share an image
void vka_tex_id_peek(int id, char *b, size_t n) {
    pthread_mutex_lock(&g_tmu);
    if (id <= 0 || id >= g_ntreg || !g_treg[id].t.serial) { snprintf(b, n, "not registered"); pthread_mutex_unlock(&g_tmu); return; }
    treg_ent e = g_treg[id]; smap_ent *m = map_get(e.t.serial); vka_img *im = m ? m->im : NULL;
    uint64_t ims = im ? im->serial : 0; const void *imm = im ? im->mem : NULL; uint32_t iw = im ? im->w : 0, ih = im ? im->h : 0, il = im ? im->layers : 0, iv = im ? im->levels : 0; int fv = im ? (int)im->f.vk : 0;
    pthread_mutex_unlock(&g_tmu);
    const view_t *v = e.has_v ? &e.v : NULL;
    snprintf(b, n, "serial %llu target %d format %#x %ux%ux%u levels %u mem %p; view target %d levels %u+%u layers %u+%u; image %s serial %llu mem %p %ux%u layers %u levels %u vk %d",
             (unsigned long long)e.t.serial, e.t.d.target, e.t.d.format, e.t.d.width, e.t.d.height, e.t.d.depth, e.t.d.levels, (void *)e.t.mem,
             v && v->set_target ? v->target : -1, v && v->set_levels ? v->base_level : 0, v && v->set_levels ? v->nlevels : 0, v && v->set_layers ? v->min_layer : 0, v && v->set_layers ? v->nlayers : 0,
             im ? "made" : m ? "refused" : "not made", (unsigned long long)ims, imm, iw, ih, il, iv, fv);
}
int vka_tex_id_target(int id) {
    pthread_mutex_lock(&g_tmu);
    int t = id > 0 && id < g_ntreg && g_treg[id].t.serial ? (g_treg[id].has_v && g_treg[id].v.set_target ? g_treg[id].v.target : g_treg[id].t.d.target) : -1;
    pthread_mutex_unlock(&g_tmu);
    return t;
}
// 1 when texture ID id's image (or registration) can form a Vulkan cube / cube-array view (square, 6+ layers a multiple of 6, 1 sample, view layers >= 6); 0 otherwise
int vka_tex_id_can_cube(int id) {
    pthread_mutex_lock(&g_tmu);
    int ok = 1;
    if (id > 0 && id < g_ntreg && g_treg[id].t.serial) {
        const treg_ent *e = &g_treg[id]; smap_ent *m = map_get(e->t.serial); const vka_img *im = m ? m->im : NULL;
        uint32_t w = im ? im->w : e->t.d.width, h = im ? im->h : e->t.d.height;
        uint32_t layers = im ? im->layers : (e->t.d.target == NVN_TEXTURE_TARGET_CUBEMAP ? 6 : e->t.d.target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY || e->t.d.target == NVN_TEXTURE_TARGET_2D_ARRAY ? e->t.d.depth : 1);
        uint32_t samples = im ? im->samples : e->t.d.samples;
        uint32_t a0 = e->has_v && e->v.set_layers ? e->v.min_layer : 0;
        uint32_t na = e->has_v && e->v.set_layers && e->v.nlayers ? e->v.nlayers : (layers > a0 ? layers - a0 : 0);
        if (im && im->d.target == NVN_TEXTURE_TARGET_3D) na = 1;
        ok = w == h && layers >= 6 && !(layers % 6) && samples <= 1 && na >= 6;
    }
    pthread_mutex_unlock(&g_tmu);
    return ok;
}
// A buffer texture (NVN_TEXTURE_TARGET_BUFFER, as the texture or its view names it) of texture ID id: its storage's guest address, its element count and its NVN format (the
// view's when it sets one). 0 = not a live buffer texture (vka_tbuf.c, which binds them: images are not made of them, img_create_)
int vka_tex_id_buffer(int id, uint64_t *addr, uint32_t *elems, int *format) {
    pthread_mutex_lock(&g_tmu);
    int r = 0;
    if (id > 0 && id < g_ntreg && g_treg[id].t.serial) {
        const treg_ent *e = &g_treg[id];
        int target = e->has_v && e->v.set_target ? e->v.target : e->t.d.target;
        if (target == NVN_TEXTURE_TARGET_BUFFER && e->t.mem && !treg_dead(id, e)) {
            *addr = (uint64_t)(uintptr_t)e->t.mem; *elems = e->t.d.width; *format = e->has_v && e->v.set_format ? e->v.format : e->t.d.format; r = 1;
        }
    }
    pthread_mutex_unlock(&g_tmu);
    return r;
}
int vka_tex_id_storage_pending(int id) {
    pthread_mutex_lock(&g_tmu);
    smap_ent *e = id > 0 && id < g_ntreg && g_treg[id].t.serial ? map_get(g_treg[id].t.serial) : NULL;
    int r = e && e->im && ((!(e->im->usage & VK_IMAGE_USAGE_STORAGE_BIT) && storage_able(e->im, VK_FORMAT_UNDEFINED) && !e->im->holds) || e->im->m.z || e->im->rsc);   // (a zero-shared image gets memory of its own: outside the pass too)   // PEANUTS: rsc (a scaled image is made 1x for the binding: outside the pass too)
    pthread_mutex_unlock(&g_tmu);
    return r;
}
int vka_tex_id_pending(int id) {
    pthread_mutex_lock(&g_tmu);
    int r = id > 0 && id < g_ntreg && g_treg[id].t.serial && (g_treg[id].t.d.target != NVN_TEXTURE_TARGET_BUFFER || !VKA_ENV("DM_VK_TBUF", 1)) && !map_get(g_treg[id].t.serial);   // (a buffer texture never gets an image here: vka_tbuf.c)
    pthread_mutex_unlock(&g_tmu);
    return r;
}
VkSampler vka_samp_id(int id) {
    pthread_mutex_lock(&g_tmu);
    VkSampler s = VK_NULL_HANDLE;
    if (id > 0 && id < g_nsreg) {
        if (id >= g_nsres) { int n = g_nsreg; g_sres = realloc(g_sres, (size_t)n * sizeof *g_sres); memset(g_sres + g_nsres, 0, (size_t)(n - g_nsres) * sizeof *g_sres); g_nsres = n; }
        if (!(s = g_sres[id])) s = g_sres[id] = sampler_of(&g_sreg[id]);
    }
    pthread_mutex_unlock(&g_tmu);
    return s;
}
VkSampler vka_samp_default(void) {
    static VkSampler s;
    if (!s) { VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.25f};
              vk.vkCreateSampler(V.dev, &ci, NULL, &s); }
    return s;
}

void vka_tex_prepare(VkCommandBuffer cb) {
    bindless_init();
    nvn_pool_use(1);   // the re-uploads below read guest storage: no pool is finalized (and unmapped) under them. Taken before g_tmu, as write_tex does
    pthread_mutex_lock(&g_tmu);
    pfb_consume_locked();   // the texture IDs read through the pool in submissions done: their images stamped used, null slots written again with their images ("Texture pool reads")
    vka_tex_retire_dead_locked();   // EVOLVED: 273 (DM_VK_RETIRE_DEAD_IMAGES)
    vka_tex_rt_dead_locked();   // EVOLVED: 273 (DM_NVN_RT_DEAD)
    vka_tex_prune_locked();   // (the limit measured again every 60 frames; nothing to do under it)
    int n_up = 0;
    for (int i = 0; i < g_nredo; i++) {   // CPU writes to textures that already have an image (WriteTexels): from now on they follow their storage
        smap_ent *e = map_get(g_redo[i]); vka_img *im = e ? e->im : NULL;
        if (!im || !im->cpu_dirty) continue;
        im->cpu_dirty = 0;
        if (im->gpu_owned || img_pool_dead(im)) continue;
        tex_t t = {0}; t.serial = im->serial; t.d = im->d; t.L = im->L; t.mem = (uint8_t *)im->mem;
        nvn_tex_layout(&t.d, &t.L);
        if (im->vtrack) { sparse_refresh(im, cb); g_reup++; n_up++; continue; }
        if (!im->wt && !im->track && (im->span = nvn_dirty_span(t.mem, t.L.size))) im->track = 1;
        if (im->track) upload_tracked(im, &t, cb); else upload_fill(im, &t, cb);
        g_reup++; n_up++;
    }
    g_nredo = 0;
    int any_rw = 0;
    if (n_up && g_nreg_writes) vka_barrier(cb);   // the whole-image uploads above before the region copies below, which may write the same texels
    for (int i = 0; i < g_nreg_writes; i++) {
        tex_region_write_t *w = &g_reg_writes[i];
        vka_img *im = w->im;
        if (!im) continue;                    // PEANUTS: its image went with its pool before the copy (rw_cancel_locked)
        if (im->rw_pend) im->rw_pend--;       // PEANUTS: (the entry's own reference is let go below)
        if (!im->gpu_owned && !img_pool_dead(im) && !im->rsc) {   // PEANUTS: rsc (a region in the texture's pixels: never into a scaled image, which the GPU owns anyway)
            vka_span s;
            if (vka_scratch(w->size, 16, &s)) {
                for (int j = 0; j < i; j++) if (reg_write_overlap(&g_reg_writes[j], w)) { vka_barrier(cb); break; }
                memcpy(s.ptr, w->data, w->size);
                VkBufferImageCopy c = {
                    .bufferOffset = s.off,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource = {
                        .aspectMask = im->aspect,
                        .mipLevel = w->level,
                        .baseArrayLayer = w->layer,
                        .layerCount = 1,
                    },
                    .imageOffset = {w->x, w->y, w->z},
                    .imageExtent = {w->w, w->h, 1},
                };
                vk.vkCmdCopyBufferToImage(cb, s.buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                w->copied = 1;
                any_rw = 1;
                atomic_fetch_add_explicit(&g_up_bytes, w->size, memory_order_relaxed);
                g_reup++;
                static int n_rw_log;
                if (n_rw_log++ < 16) VLOG("region write serial %llu: %ux%u at [%d,%d] level %u layer %u (%zu bytes copied to image)",
                                         (unsigned long long)im->serial, w->w, w->h, w->x, w->y, w->level, w->layer, w->size);
            } else redo_add_locked(im);   // no staging: the storage holds the write, read it again at the next prepare
        }
        free(w->data);
        unref_locked(im);
    }
    g_nreg_writes = 0;
    if (any_rw) vka_barrier(cb);
    // GPU writes whose submission is done: the images over them that did not get their bytes are uploaded again (see gw_t above)
    gml_poll();
    if (vka_nan_on()) watch_scan(cb);
    static uint64_t nprep, kinds[4], ntake; nprep++;
    if (vka_nan_on()) { for (int i = 0; i < g_ngw; i++) if (g_gw[i].fence && g_gw[i].fence <= vka_done()) kinds[g_gw[i].kind]++;
        if (nprep % 600 == 0) VLOG("NaN scan: GPU writes into guest memory done so far: %llu copies, %llu fills, %llu inline updates, %llu stores / texture → buffer copies (%llu pages from raw global memory logs, %llu logs full, %llu without a log); textures re-uploaded after them %llu", (unsigned long long)kinds[0], (unsigned long long)kinds[1], (unsigned long long)kinds[2], (unsigned long long)kinds[3], (unsigned long long)g_gml_pages, (unsigned long long)g_gml_full, (unsigned long long)g_gml_none, (unsigned long long)g_gw_late); }
    (void)ntake;
    if (g_ngw) {
        // The images whose content comes from their storage, by start address, searched for each done write (hundreds a frame, thousands of images). The live images with
        // storage are kept sorted by address while none joins or leaves (g_live_gen; an image's storage address never changes): each submission with a done write sorted
        // all of them again (DM_VK_GW_SORT_KEEP, live, default 1; 0: filtered and sorted at each, as before). Which of them take part (from_mem, gpu_owned, vpool, a dead
        // pool can change) is checked at each use, and the scan's reach (maxsz) is the largest of those that take part, as before; images at one address keep an order qsort
        // does not promise either way
        static vka_img **by; static int bycap, nall; static uint64_t by_gen = ~0ull; int nby = 0; uint64_t maxsz = 0, done = vka_done(); int k = 0, any = 0;
        int keep = VKA_ENV("DM_VK_GW_SORT_KEEP", 1) != 0;
        #define GW_TAKES(im) ((im)->from_mem && !(im)->gpu_owned && (im)->mem && !(im)->vpool && !img_pool_dead(im))
        for (int i = 0; i < g_ngw && !any; i++) any = g_gw[i].fence && g_gw[i].fence <= done;
        if (any) {
            if (bycap < g_nlive) { bycap = g_nlive + 256; by = realloc(by, (size_t)bycap * sizeof *by); by_gen = ~0ull; }
            if (keep) {
                if (by_gen != g_live_gen) { nall = 0; for (int j = 0; j < g_nlive; j++) if (g_live[j]->mem) by[nall++] = g_live[j]; qsort(by, (size_t)nall, sizeof *by, img_by_mem); by_gen = g_live_gen; }
                nby = nall; for (int j = 0; j < nby; j++) if (GW_TAKES(by[j]) && by[j]->L.size > maxsz) maxsz = by[j]->L.size;
            } else {
                by_gen = ~0ull;
                for (int j = 0; j < g_nlive; j++) { vka_img *im = g_live[j]; if (GW_TAKES(im)) { by[nby++] = im; if (im->L.size > maxsz) maxsz = im->L.size; } }
                qsort(by, (size_t)nby, sizeof *by, img_by_mem);
            }
        }
        for (int i = 0; i < g_ngw; i++) {
            gw_t *w = &g_gw[i];
            if (!w->fence || w->fence > done) { g_gw[k++] = *w; continue; }
            int lo = 0, hi = nby;   // the first image starting at or after the write's end
            while (lo < hi) { int m = (lo + hi) / 2; if ((uint64_t)(uintptr_t)by[m]->mem < w->hi) lo = m + 1; else hi = m; }
            for (int j = lo - 1; j >= 0 && (uint64_t)(uintptr_t)by[j]->mem + maxsz > w->lo; j--) {
                vka_img *im = by[j]; uint64_t a = (uint64_t)(uintptr_t)im->mem;
                if (w->lo >= a + im->L.size || im->gw_seen >= w->seq || im->gpu_owned) continue;
                if (keep && !GW_TAKES(im)) continue;
                tex_t t = {0}; t.serial = im->serial; t.d = im->d; t.L = im->L; t.mem = (uint8_t *)im->mem;
                if (im->track) upload_tracked(im, &t, cb); else upload_fill(im, &t, cb);
                g_gw_late++; if (g_gw_late <= 8 || !(g_gw_late & (g_gw_late - 1))) VLOG("textures re-uploaded after a GPU write into their storage: %llu (uploads that applied pending GPU writes: %llu; pages raw global memory stores wrote: %llu)", (unsigned long long)g_gw_late, (unsigned long long)g_gw_over, (unsigned long long)g_gml_pages);
                if (g_gw_late <= 8) VLOG("texture serial %llu %ux%u format %#x: a GPU write into its storage (%s %#llx+%#llx) is done, re-uploaded", (unsigned long long)im->serial, im->w, im->h, im->d.format,
                                          w->kind == GW_COPY ? "copy" : w->kind == GW_FILL ? "fill" : w->kind == GW_UPDATE ? "inline update" : "store", (unsigned long long)w->lo, (unsigned long long)(w->hi - w->lo));
            }
            free(w->data);
        }
        #undef GW_TAKES
        g_ngw = k;
    }
    // Tracked images whose pages the CPU wrote since their last upload (a write to a protected page moves the dirty clock, so nothing is scanned while it stands still)
    // Sparse pools' textures also when a mapping request came since (the page table's generation moved)
    // Video pictures: the scan below runs when a picture was written into a video pool or a pool came or went since the last one (before 2026-11-10 every live image
    // was asked dm_codec_is_video_mem, a lock and 64 slots, at every submission to find that out, and again in the scan: "Live images" above); an image is asked again
    // only after a pool came or went (vka_img.vep). The counts are read before the scan, so a picture written during it moves them for the next submission
    static uint64_t seen, vseen, vw_seen, ve_seen; uint64_t now = nvn_dirty_now(), vnow = nvn_sparse_gen(), vw = dm_codec_video_writes(), ve = dm_codec_video_epoch();
    int vid_new = vw != vw_seen || ve != ve_seen;
    static int g_wbf_wait; static uint64_t g_wbf_up, g_wbf_waits; int g_wbf_on = VKA_ENV("DM_VK_WB_FOLLOW", 1) != 0; uint64_t done = vka_done();   // g_wbf_wait: a GPU-written linear texture waited for its copy-back in the last scan
    int full_scan = now != seen || vnow != vseen || vid_new;   // (else the scan runs only for the images that waited for a copy-back: vka_wbfollow.h wbf_visit)
    if (full_scan || g_wbf_wait) {
        seen = now; vseen = vnow; vw_seen = vw; ve_seen = ve; g_wbf_wait = 0;
        for (int i = 0; i < g_nlive; i++) {
            vka_img *im = g_live[i];
            if (!wbf_visit(full_scan, im->wbf_waiting)) continue;
            im->wbf_waiting = 0;   // (set again below while it still waits)
            if (img_pool_dead(im)) continue;
            if (!im->is_video && im->mem && im->vep != ve) {
                uint32_t vs = 0; im->vep = ve;
                if (dm_codec_is_video_mem(im->mem, im->L.size, &vs)) {
                    im->is_video = 1;
                    im->d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
                    if (!im->d.stride) im->d.stride = vs;
                    im->track = 1;
                    im->gpu_owned = 0;
                    for (int id = 1; id < g_ntreg; id++) {
                        if (g_treg[id].t.serial == im->serial) {
                            g_treg[id].t.d.flags |= NVN_TEXTURE_FLAGS_LINEAR;
                            if (!g_treg[id].t.d.stride) g_treg[id].t.d.stride = vs;
                        }
                    }
                    VLOG("texture serial %llu: late video pool detection in prepare, marked linear (stride %u)", (unsigned long long)im->serial, vs);
                }
            }
            if (im->is_video && im->mem) {
                uint64_t vg = dm_codec_video_gen(im->mem);
                if (vg != im->vgen) {
                    im->vgen = vg;
                    tex_t t = {0}; t.serial = im->serial; t.d = im->d; t.L = im->L; t.mem = (uint8_t *)im->mem;
                    upload(im, &t, cb);
                    g_reup++;
                    continue;
                }
            }
            if (im->vbind && im->mem) { if (nvn_sparse_since(im->vpool, (uint64_t)(uintptr_t)im->mem, im->L.size, im->vgen, im->stamp)) sparse_bind(im, cb, 0); continue; }   // (GPU-written: binds only)
            if (im->vtrack && !im->gpu_owned && im->mem) {
                if (!nvn_sparse_since(im->vpool, (uint64_t)(uintptr_t)im->mem, im->L.size, im->vgen, im->stamp)) continue;
                sparse_refresh(im, cb);
                if (g_reup++ < 8) VLOG("sparse texture serial %llu %ux%u format %#x: its mappings or pages changed, re-uploaded", (unsigned long long)im->serial, im->w, im->h, im->d.format);
                continue;
            }
            if (!im->track || !im->mem) continue;
            // A GPU-written image's content is the GPU's, except a linear one's once its copy-back has run: then the CPU's later writes to the storage are uploaded (vka_wbfollow.h:
            // Mario Tennis Fever clears its 8192x2048 R8 glyph cache on the GPU and rasterizes glyphs into it on the CPU; skipped, every text box was blank). While the copy-back
            // is queued or on the GPU the image waits, and the scan runs again at the next prepare even if the CPU writes nothing more (g_wbf_wait)
            if (!wbf_follows(im->gpu_owned, img_wb_kind(im) && g_wbf_on, im->wb_pending, im->wb_fence, done)) {
                if (g_wbf_on && im->gpu_owned && img_wb_kind(im) && (im->wb_pending || done < im->wb_fence)) { g_wbf_wait = 1; im->wbf_waiting = 1; g_wbf_waits++; }
                continue;
            }
            int wbf = im->gpu_owned;   // (counted below once its pages were found written: DM_VK_WB_FOLLOW's line)
            uint64_t size = im->L.size;
            if (!im->span) im->span = nvn_dirty_span(im->mem, size);
            if (!nvn_dirty_since_span(im->span, im->mem, size, im->stamp)) continue;
            if (img_edges_clean(im)) continue;
            size_t lo, hi;
            if (!nvn_dirty_bounds_since(im->span, im->mem, size, im->stamp, &lo, &hi)) continue;
            tex_t t = {0}; t.serial = im->serial; t.d = im->d; t.L = im->L; t.mem = (uint8_t *)im->mem;
            if (wbf) { uint64_t k = ++g_wbf_up; if (k <= 4 || !(k & (k - 1))) VLOG("texture serial %llu %ux%u format %#x: the CPU wrote it after its copy-back, its written part uploaded (%llu so far; %llu scans waited for a copy-back; DM_VK_WB_FOLLOW=0 turns this off)",
                                                                         (unsigned long long)im->serial, im->w, im->h, im->d.format, (unsigned long long)k, (unsigned long long)g_wbf_waits); }
            int rows = VKA_ENV("DM_VK_ROWS", 1);
            {   // EVOLVED: 284-fix1 M7 — the partial re-uploads (rows, levels and layers, bands) do not go through upload(): timed whole here, their split not taken
                uint64_t pt0 = now_ns(), pb0 = atomic_load(&g_up_bytes); int done = (rows && upload_rows_tracked(im, &t, cb, lo, hi)) ? 1 : upload_parts_tracked(im, &t, cb) ? 2 : upload_bands_tracked(im, &t, cb, lo, hi, im->stamp) ? 3 : 0;
                if (done) { uint64_t pb = atomic_load(&g_up_bytes) - pb0; if (!pb) pb = done == 1 ? (uint64_t)(hi - lo) : im->bytes;   // (rows and parts do not count their bytes: the storage range, or the image's size)
                    m7_partial(im->serial, pb, now_ns() - pt0);
                    if (done == 2 && g_reup++ < 8) VLOG("texture serial %llu %ux%u format %#x: the levels and layers that changed re-uploaded", (unsigned long long)im->serial, im->w, im->h, im->d.format);
                    if (done == 3 && g_reup++ < 8) VLOG("texture serial %llu %ux%u format %#x: the bands of its storage that changed re-uploaded", (unsigned long long)im->serial, im->w, im->h, im->d.format);
                    continue; } }
            upload_tracked(im, &t, cb);
            if (g_reup++ < 8) VLOG("texture serial %llu %ux%u format %#x flags %#x target %d: its storage changed, re-uploaded", (unsigned long long)im->serial, im->w, im->h, im->d.format, im->d.flags, im->d.target);
        }
    }
    arr3d_refresh(cb);   // EVOLVED: 273 — §13.3: 2D-array shadows of 3D volumes written since
    nvn_pool_use(0);   // (write_tex takes it again for each ID, after letting g_tmu go: never twice on one thread)
    if (!g_set) { g_ntd = g_nsd = 0; if (g_tdflag) memset(g_tdflag, 0, 1 << 20); if (g_sdflag) memset(g_sdflag, 0, 4096 * 4); pthread_mutex_unlock(&g_tmu); return; }
    enum { BATCH = 64 }; VkWriteDescriptorSet w[BATCH]; VkDescriptorImageInfo ii[BATCH]; int nw = 0;
    for (int k = 0; k < g_ntd; k++) {
        int id = g_tdirty[k]; g_tdflag[id] = 0;
        if (id >= (int)(g_treg[id].img ? g_nimg_slots : g_ntex_slots)) { VRED_ONCE("texture ID %d beyond the table", id); continue; }
        uint64_t ser = 0; write_tex(id, cb, &w[nw], &ii[nw], &ser);
        if (w[nw].pImageInfo->imageView && slot_put_locked((int)w[nw].dstBinding, id, w[nw].pImageInfo->imageView, ser, 2)) nw++;   // (a slot that holds that view already: not written again)
        if (nw == BATCH) { vk.vkUpdateDescriptorSets(V.dev, (uint32_t)nw, w, 0, NULL); nw = 0; }
    }
    g_ntd = 0;
    for (int k = 0; k < g_nsd; k++) {
        int id = g_sdirty[k]; g_sdflag[id] = 0;
        if (id >= (int)g_nsamp_slots) { VRED_ONCE("sampler ID %d beyond the table (%u)", id, g_nsamp_slots); continue; }
        VkSampler s = sampler_of(&g_sreg[id]); if (!s) continue;
        ii[nw] = (VkDescriptorImageInfo){s, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        w[nw] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_set, .dstBinding = 1, .dstArrayElement = (uint32_t)id, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &ii[nw]};
        if (++nw == BATCH) { vk.vkUpdateDescriptorSets(V.dev, (uint32_t)nw, w, 0, NULL); nw = 0; }
    }
    g_nsd = 0;
    if (nw) vk.vkUpdateDescriptorSets(V.dev, (uint32_t)nw, w, 0, NULL);
    pthread_mutex_unlock(&g_tmu);
}

// ---------- The frame capture (vka_capture.c, DM_NVN_CAPTURE) and its replayer (vka_replay.c) ----------
// Read under the texture lock: a registry entry (0 = none registered at id; *n = the table's size), a sampler entry, whether the CPU wrote a serial before its image existed,
// and an image a texture would share at its first use (same storage and shape: vka_tex_get), with a reference the caller drops (vka_tex_drop)
int vka_cap_treg(int id, tex_t *t, view_t *v, uint8_t *has_v, uint8_t *img, int *n) {
    pthread_mutex_lock(&g_tmu);
    if (n) *n = g_ntreg;
    int ok = id >= 0 && id < g_ntreg && g_treg[id].t.serial;
    if (ok) { *t = g_treg[id].t; *v = g_treg[id].v; *has_v = g_treg[id].has_v; *img = g_treg[id].img; }
    pthread_mutex_unlock(&g_tmu);
    return ok;
}
int vka_cap_sreg(int id, samp_par *p, int *n) {
    static const samp_par zero;
    pthread_mutex_lock(&g_tmu);
    if (n) *n = g_nsreg;
    int ok = id >= 0 && id < g_nsreg && memcmp(&g_sreg[id], &zero, sizeof zero);
    if (ok) *p = g_sreg[id];
    pthread_mutex_unlock(&g_tmu);
    return ok;
}
int vka_cap_cpuw(uint64_t serial) {
    pthread_mutex_lock(&g_tmu);
    int r = vksm_get(&g_cpuw, serial) != NULL;
    pthread_mutex_unlock(&g_tmu);
    return r;
}
vka_img *vka_cap_shared(const tex_t *t) {
    vka_fmt f; vka_img *im = NULL;
    if (!t || !t->mem || !vka_fmt_of(t->d.format, &f)) return NULL;
    pthread_mutex_lock(&g_tmu);
    for (int i = 0; i < g_nlive && !im; i++) if (same_shape(g_live[i], t, &f, 0)) { im = g_live[i]; im->refs++; }
    pthread_mutex_unlock(&g_tmu);
    return im;
}
// ---------- CPU texel reads (nvnTextureReadTexels; the Mac's is mtl_read_texels in nvn_mtl.m) ----------
// The game reads a texture's texels into its own memory. Two sources:
// - the GPU never wrote it: its guest storage holds the content, read (and de-swizzled) there;
// - the GPU wrote it (render target, copy destination, shader image): copied back from its Vulkan image.
// Android used to leave the destination unwritten: Pokémon Pokopia's sky was black (it reads back a GPU-written 30x16 texture). DM_VK_READTEXELS=0: the old behaviour
static pthread_mutex_t g_rtmu = PTHREAD_MUTEX_INITIALIZER;
static VkCommandPool g_rtpool; static VkCommandBuffer g_rtcb; static VkFence g_rtfe; static VkBuffer g_rtbuf; static VkDeviceMemory g_rtmem; static void *g_rtmap; static VkDeviceSize g_rtsize;
static int rt_buf(VkDeviceSize n) {   // the host-visible buffer the GPU copies into, grown to n bytes (under g_rtmu)
    if (g_rtsize >= n) return 1;
    if (g_rtbuf) { vk.vkDestroyBuffer(V.dev, g_rtbuf, NULL); vk.vkFreeMemory(V.dev, g_rtmem, NULL); g_rtbuf = VK_NULL_HANDLE; g_rtmem = VK_NULL_HANDLE; g_rtsize = 0; }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &g_rtbuf)) { g_rtbuf = VK_NULL_HANDLE; return 0; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, g_rtbuf, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (t == UINT32_MAX) t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &g_rtmem) || vk.vkBindBufferMemory(V.dev, g_rtbuf, g_rtmem, 0) || vk.vkMapMemory(V.dev, g_rtmem, 0, VK_WHOLE_SIZE, 0, &g_rtmap)) {
        if (g_rtmem) vk.vkFreeMemory(V.dev, g_rtmem, NULL);
        vk.vkDestroyBuffer(V.dev, g_rtbuf, NULL); g_rtbuf = VK_NULL_HANDLE; g_rtmem = VK_NULL_HANDLE; return 0;
    }
    g_rtsize = n; return 1;
}
// Copies region r of the image's level / layers into dst: one copy submitted once the queue is idle (so the GPU's writes are done), then waited for. 0 = not done
static int rt_gpu(vka_img *im, unsigned level, unsigned layer0, const NVNcopyRegion *r, uint8_t *dst, size_t row, size_t img, size_t wb, size_t hb, int nz) {
    uint32_t lv = level;
    if (!vka_img_lv(im, &lv) || im->samples > 1 || (im->aspect & ~(VkImageAspectFlags)VK_IMAGE_ASPECT_COLOR_BIT)) return 0;
    int bw, bh, gbpb = nvn_fmt_bpb(im->d.format, &bw, &bh);
    if (gbpb != im->f.bpb || bw != im->f.bw || bh != im->f.bh) return 0;   // the image is not in the guest's bytes (a substituted format)
    int is3d = im->d.target == NVN_TEXTURE_TARGET_3D;
    VkDeviceSize n = (VkDeviceSize)wb * hb * nz;
    pthread_mutex_lock(&g_rtmu);
    int ok = 0;
    if (!g_rtpool) { VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf};
                     if (vk.vkCreateCommandPool(V.dev, &pi, NULL, &g_rtpool)) g_rtpool = VK_NULL_HANDLE; }
    if (g_rtpool && !g_rtcb) { VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_rtpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
                               if (vk.vkAllocateCommandBuffers(V.dev, &ai, &g_rtcb)) g_rtcb = VK_NULL_HANDLE; }
    if (!g_rtfe) { VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; if (vk.vkCreateFence(V.dev, &fi, NULL, &g_rtfe)) g_rtfe = VK_NULL_HANDLE; }
    VkCommandBuffer cb = g_rtcb; VkFence fe = g_rtfe;
    if (cb && fe && rt_buf(n) && vka_queue_idle()) {
        if (!vk.vkResetCommandBuffer(cb, 0) && !vk.vkResetFences(V.dev, 1, &fe)) {
            VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            vk.vkBeginCommandBuffer(cb, &bi);
            VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
            vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            VkBufferImageCopy c[64]; int nc = 0;
            for (int z = 0; z < nz && nc < 64; z++) {
                uint32_t sl = is3d ? 0 : layer0 + (uint32_t)r->zoffset + (uint32_t)z;
                if (!is3d && sl >= im->layers) break;
                c[nc++] = (VkBufferImageCopy){(VkDeviceSize)z * wb * hb, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, lv, sl, 1},
                                              {r->xoffset, r->yoffset, is3d ? r->zoffset + z : 0}, {(uint32_t)r->width, (uint32_t)(r->height > 0 ? r->height : 1), 1}};
            }
            // PEANUTS begin: a scaled image (vka_resscale.inc: one level, one layer) is read through a 1x scratch image: the region blitted to the texture's size, then
            // copied as before. Its size, scale and handle are read under vka_rs_mu, which a change of scale on the recording thread only tries to take
            int rs_lock = vka_rs_on(); VkImage rsrc = VK_NULL_HANDLE;
            if (rs_lock) pthread_mutex_lock(&vka_rs_mu);
            if (im->rsc) {
                int32_t sx = r->xoffset, sy = r->yoffset, sw = r->width, sh = r->height > 0 ? r->height : 1, rw = sw, rh = sh;
                VkImage si = nc == 1 && nz == 1 && vka_rs_rect(im, &sx, &sy, &sw, &sh) ? rs_rt_scratch(im->f.vk, (uint32_t)rw, (uint32_t)rh) : VK_NULL_HANDLE;
                if (si) {
                    VkImageSubresourceLayers l0 = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    VkImageBlit bl = {l0, {{sx, sy, 0}, {sx + sw, sy + sh, 1}}, l0, {{0, 0, 0}, {rw, rh, 1}}};
                    vka_img_barrier(cb, si, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    vk.vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, si, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, feats(im->f.vk) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                    VkMemoryBarrier sb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
                    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
                    c[0].imageSubresource = l0; c[0].imageOffset = (VkOffset3D){0, 0, 0};
                    rsrc = si;
                } else nc = 0;   // (no scratch image, or nothing of the region inside: the read falls back to the storage, as any GPU read that fails)
            }
            if (nc) vk.vkCmdCopyImageToBuffer(cb, rsrc ? rsrc : im->img, VK_IMAGE_LAYOUT_GENERAL, g_rtbuf, (uint32_t)nc, c);
            if (rs_lock) pthread_mutex_unlock(&vka_rs_mu);
            // PEANUTS end
            VkMemoryBarrier hb_ = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
            vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb_, 0, NULL, 0, NULL);
            vk.vkEndCommandBuffer(cb);
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            pthread_mutex_lock(&V.qmu); void vka_submit_flush_locked(void); vka_submit_flush_locked(); VkResult sr = vk.vkQueueSubmit(V.q, 1, &si, fe); pthread_mutex_unlock(&V.qmu);
            if (nc == nz && !sr && !vk.vkWaitForFences(V.dev, 1, &fe, VK_TRUE, vka_hang_ns())) {
                for (int z = 0; z < nz; z++) for (size_t y = 0; y < hb; y++) memcpy(dst + z * img + y * row, (uint8_t *)g_rtmap + ((size_t)z * hb + y) * wb, wb);
                ok = 1;
            }
        }
    }
    pthread_mutex_unlock(&g_rtmu);
    return ok;
}
// (hle_nvn.c read_texels: the game has waited for the GPU, as NVN requires; row and img are dst's pitches)
void mtl_read_texels(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, uint8_t *dst, size_t row, size_t img) {
    if (!t || !r || !dst || !VKA_ENV("DM_VK_READTEXELS", 1)) return;
    int bw, bh, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    int nz = r->depth > 0 ? r->depth : 1, is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
    if (!bpb || r->width <= 0) return;
    size_t wb = (size_t)((r->width + bw - 1) / bw) * bpb, hb = (size_t)((r->height > 0 ? r->height : 1) + bh - 1) / bh, x0 = (size_t)(r->xoffset / bw) * bpb, y0 = (size_t)r->yoffset / bh;
    vka_img *im = vka_ok() ? vka_tex_acquire(t->serial) : NULL;
    int gpu = im && im->gpu_owned, done = 0; const char *how = "storage";
    if (gpu) { done = rt_gpu(im, level, layer0, r, dst, row, img, wb, hb, nz); how = done ? "image (GPU-written)" : "storage (the GPU-written image could not be copied back)"; }
    if (!done && t->mem) {   // from guest storage
        const uint8_t *mem = t->mem; uint8_t *part = NULL;
        if (t->pool && pool_sparse(t->pool)) {   // through the page table, unmapped pages as 0 (the range itself may be inaccessible)
            if ((part = malloc(t->L.size ? t->L.size : 1))) { nvn_sparse_copy(t->pool, part, (uint64_t)(uintptr_t)t->mem, t->L.size); mem = part; }
        }
        uint32_t lw = t->d.width >> level ? t->d.width >> level : 1, lh = t->d.height >> level ? t->d.height >> level : 1, lz = is3d ? (t->d.depth >> level ? t->d.depth >> level : 1) : 1;
        size_t lp = (size_t)((lw + bw - 1) / bw) * bpb, lr = (lh + bh - 1) / bh;
        if (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) {   // rows at the texture's pitch (level 0, as the uploads take it)
            size_t pitch = t->d.stride ? t->d.stride : lp;
            if (level == 0 && !is3d) {
                for (int z = 0; z < nz; z++) { uint64_t lo = (uint64_t)(layer0 + r->zoffset + z) * t->L.layer_size;
                    for (size_t y = 0; y < hb; y++) { uint64_t so = lo + (y0 + y) * pitch + x0; if (so + wb <= t->L.size) memcpy(dst + z * img + y * row, mem + so, wb); else memset(dst + z * img + y * row, 0, wb); } }
                done = 1;
            }
        } else if (mem) {   // block-linear: the whole level de-swizzled, then the region's rows copied
            uint8_t *lin = malloc(lp * lr * lz); done = lin != NULL;
            for (int z = 0; z < nz && lin; z++) {
                unsigned layer = is3d ? 0 : layer0 + (unsigned)r->zoffset + (unsigned)z;
                if ((is3d && z == 0) || !is3d) if (nvn_deswizzle(&t->d, level, layer, mem, lin, lp)) { done = 0; break; }
                const uint8_t *src = lin + (is3d ? (size_t)(r->zoffset + z) * lp * lr : 0);
                for (size_t y = 0; y < hb && y0 + y < lr; y++) memcpy(dst + z * img + y * row, src + (y0 + y) * lp + x0, wb);
            }
            free(lin);
        }
        free(part);
    }
    if (!done) memset(dst, 0, img * (size_t)(nz - 1) + row * (hb - 1) + wb);   // zeros rather than whatever dst held
    static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 8)
        VLOG("%sReadTexels: texture serial %llu %ux%ux%u target %d format %#x flags %#x level %u layer %u, region %d,%d,%d %dx%dx%d: read from its %s%s", done ? "" : "[RED] ",
             (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->d.target, t->d.format, t->d.flags, level, layer0, r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth,
             done ? how : "nothing readable", done ? "" : ": zeros");
    if (im) vka_tex_drop(im);
}
#endif
