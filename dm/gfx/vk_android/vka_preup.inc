// EVOLVED: 286 item 2 — Pre-uploads (vka_preup.h has the rules and the reasons). Included at the end of vka_tex.c: it uses its statics (map_get, img_create_,
// img_destroy, gw_content, soft_want, the dirty tracker calls) under g_tmu, as vka_tex_get does.
// DM_VK_TEX_PREUPLOAD=0|1 (live; default 1): 1 queues registered textures for the vk-preup thread (a middle core, normal priority), at most 256 MiB of staging and
// images not yet taken in flight; 0 queues none (jobs queued already finish or are cancelled at their first use: the 285 path).
// Only what the 285 path uploads from the storage the same way: a 2D, 2D array or cube texture of one sample, not linear, not a display or shader-image texture, not
// sparse, not depth or stencil, whose storage is tracked by the dirty tracker in whole protection blocks and mapped, with no GPU-written content waiting for it (gw_content)
#include "vka_preup_pool.h"
typedef struct pu_job { struct pu_job *next; pu_key k; tex_t t; vka_fmt f; vka_img *im; uint64_t val, t_q, ns; VkBuffer sb; VkDeviceMemory sm; VkCommandBuffer cb; int cancel; } pu_job;
static pu_job *g_pu;   // every job, newest first (under g_tmu)
static uint64_t g_pu_bytes;   // bytes of the jobs not yet freed or taken (under g_tmu)
static pthread_cond_t g_pucv = PTHREAD_COND_INITIALIZER; static int g_pu_thread;
static VkSemaphore g_pusem; static VkCommandPool g_pucp; static uint64_t g_pu_next;   // (the thread's own)
static VkCommandBuffer g_pu_cbs[64]; static int g_pu_ncb;   // command buffers whose job is done (under g_tmu)
static struct { uint64_t queued, done, used, changed, late, notfit, refused, failed, bytes, ns, used_b, why[PU_R_N], lock_ns, batches, pool_hits, pool_misses; } g_pus;
static pup_pool g_pup;
static struct { VkBuffer buf; VkDeviceMemory mem; void *ptr; } g_pup_vk[PUP_SLOTS];   // owned exclusively by vk-preup thread
static _Atomic int g_pup_purge;
static _Atomic int g_pu_hold; static _Atomic uint64_t g_pu_waited_ns, g_pu_waited_n;   // (287 item 4: the thread holds g_tmu; the recording's waits for it then, vka_tex_get)   // (under g_tmu; the window's)
enum { PU_BUDGET = 256u << 20 };
static pu_job *pu_find_locked(uint64_t serial) { for (pu_job *j = g_pu; j; j = j->next) if (j->k.serial == serial && j->k.state != PU_DEAD) return j; return NULL; }
static uint64_t pu_desc_hash(const tex_t *t) { return pu_hash(&t->d, sizeof t->d) ^ (pu_hash(&t->L, sizeof t->L) * 31u); }
static void *pu_main(void *arg);
static void pu_queue_locked(const tex_t *t) {   // treg (g_tmu held): the game registered t
    if (!pu_on() || !t || !t->serial || !t->mem || !vka_ok()) return;
    const nvn_texdesc *d = &t->d;
    if (d->flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_DISPLAY)) return;
    if (d->samples > 1 || !(d->target == NVN_TEXTURE_TARGET_2D || d->target == NVN_TEXTURE_TARGET_2D_ARRAY || d->target == NVN_TEXTURE_TARGET_CUBEMAP || d->target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY)) return;
    if (map_get(t->serial) || pu_find_locked(t->serial)) return;   // (an image already, or queued)
    if (t->L.size < (256u << 10)) return;
    if (!pu_admit(t->L.size, g_pu_bytes, PU_BUDGET)) { g_pus.refused++; return; }
    vka_fmt f; if (!vka_fmt_of(d->format, &f) || f.kind >= 3) return;
    pu_job *j = calloc(1, sizeof *j); if (!j) return;
    j->t = *t; j->f = f; j->t_q = now_ns();
    j->k = (pu_key){PU_QUEUED, t->serial, (uint64_t)(uintptr_t)t->mem, t->L.size, pu_desc_hash(t), nvn_pool_live(t->pool, NULL, NULL), 0};
    j->next = g_pu; g_pu = j; g_pu_bytes += t->L.size; g_pus.queued++;
    if (!g_pu_thread) { pthread_t th; if (!pthread_create(&th, NULL, pu_main, NULL)) { pthread_detach(th); g_pu_thread = 1; } }
    pthread_cond_signal(&g_pucv);
}
// Jobs the GPU is done with (the timeline semaphore at their value): their staging and command buffer freed; cancelled ones' images destroyed; taken or cancelled ones
// gone (caller holds g_tmu; never a job the thread is filling, PU_BUSY)
uint64_t vka_tex_preup_bytes(void) { pthread_mutex_lock(&g_tmu); uint64_t b = g_pu_bytes; pthread_mutex_unlock(&g_tmu); return b; }   // (287 item 8: the memory line)
static void pu_reap_locked(void) {
    uint64_t done = 0; if (g_pusem) vk.vkGetSemaphoreCounterValue(V.dev, g_pusem, &done);
    for (pu_job **pp = &g_pu, *j; (j = *pp);) {
        if (j->k.state == PU_BUSY || (j->val && j->val > done)) { pp = &j->next; continue; }
        if (j->sb) { vk.vkDestroyBuffer(V.dev, j->sb, NULL); j->sb = VK_NULL_HANDLE; }
        if (j->sm) { vk.vkFreeMemory(V.dev, j->sm, NULL); j->sm = VK_NULL_HANDLE; }
        if (j->cb) { if (g_pu_ncb < 64) g_pu_cbs[g_pu_ncb++] = j->cb; j->cb = VK_NULL_HANDLE; }   // (kept for the next job: the table has no vkFreeCommandBuffers; at most 64, the rest stay with the pool)
        if (j->k.state == PU_DEAD) {
            if (j->im) { g_img_bytes -= j->im->bytes; img_destroy(j->im); j->im = NULL; }
            if (g_pu_bytes >= j->k.size) g_pu_bytes -= j->k.size; else g_pu_bytes = 0;
            *pp = j->next; free(j); continue;
        }
        pp = &j->next;
    }
}
static void pu_kill_locked(pu_job *j) { if (j->k.state == PU_BUSY) j->cancel = 1; else j->k.state = PU_DEAD; }
static void pu_cancel_pool_locked(const void *pool) { for (pu_job *j = g_pu; j; j = j->next) if (j->t.pool == pool && j->k.state != PU_DEAD) pu_kill_locked(j); }   // (vka_tex_drop_pool)
static void pu_cancel_serial_locked(uint64_t serial) { for (pu_job *j = g_pu; j; j = j->next) if (j->k.serial == serial && j->k.state != PU_DEAD) pu_kill_locked(j); }   // (mtl_tex_release)
static void pu_cancel_all_locked(void) { for (pu_job *j = g_pu; j; j = j->next) if (j->k.state != PU_DEAD) pu_kill_locked(j); }   // (memory pressure)
// vka_tex_get, the first use (g_tmu held): the pre-made image when pu_decide says so (its first use then is pu_first_use), else NULL (the 285 path; the job cancelled)
static vka_img *pu_take_locked(const tex_t *t, int fits) {
    pu_job *j = g_pu ? pu_find_locked(t->serial) : NULL;
    if (!j) return NULL;
    int written = j->k.state == PU_READY && t->mem ? nvn_dirty_since(t->mem, t->L.size, j->k.stamp) : 0;
    int r = pu_decide(&j->k, (uint64_t)(uintptr_t)t->mem, t->L.size, pu_desc_hash(t), nvn_pool_live(t->pool, NULL, NULL), fits, written);
    if (r == PU_USE) { uint64_t seen; uint8_t *c = gw_content(t->mem, t->L.size, &seen); if (c) { free(c); r = PU_CHANGED; } }   // (GPU-written content for the range since: the 285 path reads it)
    if (r == PU_NONE) return NULL;
    if (r != PU_USE) { if (r == PU_LATE) g_pus.late++; else if (r == PU_CHANGED) g_pus.changed++; else g_pus.notfit++; pu_kill_locked(j); return NULL; }
    vka_img *im = j->im; j->im = NULL; j->k.state = PU_DEAD; g_pus.used++; g_pus.used_b += t->L.size;
    g_pu_bytes = g_pu_bytes >= j->k.size ? g_pu_bytes - j->k.size : 0; j->k.size = 0;   // (the image is the cache's now; the staging goes at the reap)
    im->stamp = j->k.stamp; im->serial = t->serial; im->pfin = nvn_pool_fin(); im->last_frame = vka_frame(); im->last_fence = vka_fence_last();
    return im;
}
// The adopted image's first use: the state img_first_use (ST_TRACK) leaves, with the stamp taken before the pre-upload read the storage, and the barrier after the upload
static void pu_first_use(vka_img *im, const tex_t *t, VkCommandBuffer cb) {
    im->inited = 1; im->from_mem = 1; im->mode = ST_TRACK; im->track = 1; im->span = nvn_dirty_span(t->mem, t->L.size);
    img_edges_take(im); g_st_up[ST_TRACK]++;
    // The pre-upload submission already ended with TRANSFER_WRITE -> ALL_COMMANDS (MEMORY_READ|MEMORY_WRITE) on V.q in submission order before this draw submission.
    // DM_VK_PREUP_DEDUP_BAR=0 restores the extra barrier on cb for A/B verification.
    if (cb && !VKA_ENV("DM_VK_PREUP_DEDUP_BAR", 1)) vka_barrier(cb);
}
void vka_preup_pressure(void) { atomic_store_explicit(&g_pup_purge, 1, memory_order_relaxed); pthread_mutex_lock(&g_tmu); pu_cancel_all_locked(); pu_reap_locked(); pthread_cond_signal(&g_pucv); pthread_mutex_unlock(&g_tmu); }
static void pup_vk_free_slot(int idx) {
    if (g_pup_vk[idx].ptr && g_pup_vk[idx].mem) { vk.vkUnmapMemory(V.dev, g_pup_vk[idx].mem); g_pup_vk[idx].ptr = NULL; }
    if (g_pup_vk[idx].buf) { vk.vkDestroyBuffer(V.dev, g_pup_vk[idx].buf, NULL); g_pup_vk[idx].buf = VK_NULL_HANDLE; }
    if (g_pup_vk[idx].mem) { vk.vkFreeMemory(V.dev, g_pup_vk[idx].mem, NULL); g_pup_vk[idx].mem = VK_NULL_HANDLE; }
    pup_drop(&g_pup, idx);
}
static void pup_vk_purge_idle(uint64_t done) {
    pup_reclaim(&g_pup, done);
    for (int i = 0; i < PUP_SLOTS; i++) if (!g_pup.s[i].in_use && g_pup.s[i].size) pup_vk_free_slot(i);
}
// Acquires a persistently-mapped pooled staging buffer when DM_VK_PREUP_POOL=1; returns slot index >= 0 on success or -1 to fall back to one-off allocation.
static int pup_vk_acquire(uint64_t need, uint64_t done, VkBuffer *out_buf, void **out_ptr) {
    if (!VKA_ENV("DM_VK_PREUP_POOL", 1)) return -1;
    int idx = pup_acquire(&g_pup, need, done);
    if (idx >= 0) { *out_buf = g_pup_vk[idx].buf; *out_ptr = g_pup_vk[idx].ptr; return idx; }
    idx = pup_alloc_slot(&g_pup, done);
    if (idx < 0) return -1;
    if (g_pup.s[idx].size) pup_vk_free_slot(idx);
    uint64_t alloc_sz = (need + (64u << 10) - 1u) & ~((uint64_t)(64u << 10) - 1u);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = alloc_sz, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void *ptr = NULL; VkMemoryRequirements mr = {0};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &buf)) return -1;
    vk.vkGetBufferMemoryRequirements(V.dev, buf, &mr);
    uint32_t mt = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt};
    if (mt == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &mem) || vk.vkBindBufferMemory(V.dev, buf, mem, 0)
        || vk.vkMapMemory(V.dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) || !ptr) {
        if (buf) vk.vkDestroyBuffer(V.dev, buf, NULL);
        if (mem) vk.vkFreeMemory(V.dev, mem, NULL);
        return -1;
    }
    g_pup_vk[idx].buf = buf; g_pup_vk[idx].mem = mem; g_pup_vk[idx].ptr = ptr;
    pup_bind(&g_pup, idx, alloc_sz);
    *out_buf = buf; *out_ptr = ptr;
    return idx;
}
typedef struct { pu_job *j; VkBufferImageCopy *rg; int nr, slot; VkBuffer buf; uint64_t total, t0; } pu_prep;
// Prepares one job: checks + image creation + write-protect under g_tmu, then deswizzles into pooled (or one-off) staging outside the lock.
static int pu_prepare_one(pu_job *j, uint64_t done, pu_prep *out) {
    memset(out, 0, sizeof *out); out->j = j; out->slot = -1; out->t0 = now_ns();
    tex_t *t = &j->t; int why = PU_R_OK; uint32_t vs = 0;
    nvn_pool_use(1);   // (the storage is read: no pool is finalized under it; before g_tmu, as vka_tex_prepare)
    pthread_mutex_lock(&g_tmu); atomic_store(&g_pu_hold, 1); uint64_t tl = now_ns();
    uint64_t seen; uint8_t *gwc = NULL;
    pu_facts fa = {j->cancel, map_get(t->serial) != NULL, dm_guest_unmapped((uintptr_t)t->mem, t->L.size), pool_sparse(t->pool) || sparse_sampled(t, &j->f) || res_candidate(t, &j->f, 0),
                   soft_want(t, &j->f, ST_TRACK), g_rswant, nvn_dirty_tracked(t->mem, t->L.size), nvn_pool_live(t->pool, NULL, NULL) == j->k.pgen, dm_codec_is_video_mem(t->mem, t->L.size, &vs), 0};
    why = pu_check(&fa);
    if (!why) { gwc = gw_content(t->mem, t->L.size, &seen); if (gwc) { free(gwc); why = PU_R_GW; } }
    if (!why) { j->im = img_create_(t, &j->f, 0, 0, NULL, NULL); if (!(j->im && !j->im->base && !j->im->vpool && j->im->levels && j->im->img)) why = PU_R_IMAGE; }
    if (!why) { j->k.stamp = nvn_dirty_now(); nvn_dirty_protect(t->mem, t->L.size); }   // (stamp, protect, then read: upload_tracked; the range as it is, not block-aligned: 287)
    g_pus.lock_ns += now_ns() - tl; atomic_store(&g_pu_hold, 0);
    pthread_mutex_unlock(&g_tmu);
    if (why) { nvn_pool_use(0); return why; }
    vka_img *im = j->im; const nvn_texdesc *d = &t->d; const vka_fmt *f = &j->f;
    VkBufferImageCopy *rg = calloc((size_t)im->levels * im->layers, sizeof *rg); uint64_t total = 0; int nr = 0;
    for (uint32_t lv = 0; lv < im->levels && rg; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, bx = (w + f->bw - 1) / f->bw, by = (h + f->bh - 1) / f->bh;
        for (uint32_t ly = 0; ly < im->layers; ly++) { rg[nr++] = (VkBufferImageCopy){total, bx * f->bw, by * f->bh, {im->aspect, lv, ly, 1}, {0, 0, 0}, {w, h, 1}}; total += ((uint64_t)bx * f->bpb * by + 15) & ~15ull; }
    }
    VkBuffer buf = VK_NULL_HANDLE; void *p = NULL; int slot = -1; int ok = rg && total;
    if (!ok) why = PU_R_ALLOC;
    if (ok) {
        slot = pup_vk_acquire(total, done, &buf, &p);
        if (slot < 0) {
            VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = total ? total : 16, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
            VkMemoryRequirements mr = {0};
            ok = !vk.vkCreateBuffer(V.dev, &bi, NULL, &j->sb);
            if (ok) { vk.vkGetBufferMemoryRequirements(V.dev, j->sb, &mr);
                uint32_t mt = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
                VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt};
                ok = mt != UINT32_MAX && !vk.vkAllocateMemory(V.dev, &ai, NULL, &j->sm) && !vk.vkBindBufferMemory(V.dev, j->sb, j->sm, 0) && !vk.vkMapMemory(V.dev, j->sm, 0, VK_WHOLE_SIZE, 0, &p) && p; }
            if (ok) buf = j->sb; else why = PU_R_ALLOC;
        }
    }
    for (int i = 0; ok && i < nr; i++) {
        uint32_t lv = rg[i].imageSubresource.mipLevel, ly = rg[i].imageSubresource.baseArrayLayer, w = rg[i].imageExtent.width;
        size_t pitch = (size_t)((w + f->bw - 1) / f->bw) * f->bpb;
        if (nvn_deswizzle(d, lv, ly, t->mem, (uint8_t *)p + rg[i].bufferOffset, pitch)) { ok = 0; why = PU_R_DECODE; }
    }
    nvn_pool_use(0);
    if (slot < 0 && p) vk.vkUnmapMemory(V.dev, j->sm);
    if (!ok) {
        free(rg);
        if (slot >= 0) pup_cancel(&g_pup, slot);
        return why ? why : PU_R_RECORD;
    }
    out->rg = rg; out->nr = nr; out->slot = slot; out->buf = buf; out->total = total;
    return PU_R_OK;
}
// Records and submits a batch of prepared pre-upload jobs in a single command buffer and single vkQueueSubmit.
static void pu_submit_batch(pu_prep *pr, int np) {
    if (np <= 0) return;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_pucp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    pthread_mutex_lock(&g_tmu); if (g_pu_ncb) cb = g_pu_cbs[--g_pu_ncb]; pthread_mutex_unlock(&g_tmu);
    int ok = (cb ? !vk.vkResetCommandBuffer(cb, 0) : !vk.vkAllocateCommandBuffers(V.dev, &ca, &cb)) && !vk.vkBeginCommandBuffer(cb, &cbi);
    int why = ok ? PU_R_OK : PU_R_RECORD;
    if (ok) {
        for (int i = 0; i < np; i++) {
            vka_img *im = pr[i].j->im;
            vka_img_barrier(cb, im->img, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vk.vkCmdCopyBufferToImage(cb, pr[i].buf, im->img, VK_IMAGE_LAYOUT_GENERAL, (uint32_t)pr[i].nr, pr[i].rg);
        }
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        ok = !vk.vkEndCommandBuffer(cb);
        if (!ok) why = PU_R_RECORD;
    }
    for (int i = 0; i < np; i++) free(pr[i].rg);
    uint64_t val = 0;
    if (ok) {
        val = ++g_pu_next;
        VkTimelineSemaphoreSubmitInfo ts = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &val};
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ts, .commandBufferCount = 1, .pCommandBuffers = &cb, .signalSemaphoreCount = 1, .pSignalSemaphores = &g_pusem};
        pthread_mutex_lock(&V.qmu); void vka_submit_flush_locked(void); vka_submit_flush_locked(); ok = !vka_hung() && !vk.vkQueueSubmit(V.q, 1, &si, VK_NULL_HANDLE); pthread_mutex_unlock(&V.qmu);
        if (!ok) { g_pu_next--; why = PU_R_SUBMIT; }
    }
    if (ok) {
        pr[0].j->cb = cb;   // first job recycles cb once val completes
        for (int i = 0; i < np; i++) { pr[i].j->val = val; if (pr[i].slot >= 0) pup_submit(&g_pup, pr[i].slot, val); }
    } else {
        if (cb) { pthread_mutex_lock(&g_tmu); if (g_pu_ncb < 64) g_pu_cbs[g_pu_ncb++] = cb; pthread_mutex_unlock(&g_tmu); }
        for (int i = 0; i < np; i++) if (pr[i].slot >= 0) pup_cancel(&g_pup, pr[i].slot);
    }
    uint64_t now = now_ns();
    pthread_mutex_lock(&g_tmu);
    if (ok) g_pus.batches++;
    g_pus.pool_hits = g_pup.hits; g_pus.pool_misses = g_pup.misses;
    for (int i = 0; i < np; i++) {
        pu_job *j = pr[i].j; j->ns = now - pr[i].t0;
        if (ok) { g_pus.done++; g_pus.bytes += pr[i].total; g_pus.ns += j->ns; j->k.state = j->cancel ? PU_DEAD : PU_READY; }
        else { g_pus.why[why]++; if (j->k.state == PU_BUSY) { j->k.state = PU_DEAD; if (!j->cancel) g_pus.failed++; } }
    }
    pthread_mutex_unlock(&g_tmu);
}
static void *pu_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-preup"); vka_fp_host("vk-preup");
    { int vka_cpu_mid(void); int m = vka_cpu_mid(); if (m >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(m, &s); sched_setaffinity(0, sizeof s, &s); } }   // (a middle core, normal priority)
    pup_init(&g_pup);
    VkSemaphoreTypeCreateInfo st = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
    VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &st};
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf};
    VkSemaphore sem = VK_NULL_HANDLE; VkCommandPool cp = VK_NULL_HANDLE;
    int ok = !vk.vkCreateSemaphore(V.dev, &sci, NULL, &sem) && !vk.vkCreateCommandPool(V.dev, &pci, NULL, &cp);
    pthread_mutex_lock(&g_tmu); g_pusem = sem; g_pucp = cp; pthread_mutex_unlock(&g_tmu);
    VLOG("pre-uploads (DM_VK_TEX_PREUPLOAD): vk-preup thread %s (timeline semaphore, staging pool %d, batch %d; at most %u MiB in flight)",
         ok ? "started" : "failed: every texture takes the 285 path", (int)VKA_ENV("DM_VK_PREUP_POOL", 1), (int)VKA_ENV("DM_VK_PREUP_BATCH", 8), PU_BUDGET >> 20);
    for (;;) {
        uint64_t done = 0; if (ok && sem) vk.vkGetSemaphoreCounterValue(V.dev, sem, &done);
        if (atomic_exchange_explicit(&g_pup_purge, 0, memory_order_relaxed)) pup_vk_purge_idle(done);
        int bmax = (int)VKA_ENV("DM_VK_PREUP_BATCH", 8); if (bmax < 1) bmax = 1; if (bmax > PUP_MAX_BATCH) bmax = PUP_MAX_BATCH;
        pu_job *batch[PUP_MAX_BATCH]; int nb = 0;
        pthread_mutex_lock(&g_tmu);
        pu_reap_locked();
        // Pop up to bmax oldest queued jobs (list is newest-first)
        while (nb < bmax) {
            pu_job *j = NULL;
            for (pu_job *x = g_pu; x; x = x->next) if (x->k.state == PU_QUEUED && !x->cancel) j = x;
            if (!j) break;
            if (!ok) { j->k.state = PU_DEAD; continue; }
            j->k.state = PU_BUSY;
            batch[nb++] = j;
        }
        if (!nb) { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 50000000; if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&g_pucv, &g_tmu, &ts); pthread_mutex_unlock(&g_tmu); continue; }
        pthread_mutex_unlock(&g_tmu);
        pu_prep pr[PUP_MAX_BATCH]; int np = 0;
        for (int i = 0; i < nb; i++) {
            int why = pu_prepare_one(batch[i], done, &pr[np]);
            if (why) { pthread_mutex_lock(&g_tmu); g_pus.why[why]++; if (batch[i]->k.state == PU_BUSY) { batch[i]->k.state = PU_DEAD; if (!batch[i]->cancel) g_pus.failed++; } pthread_mutex_unlock(&g_tmu); }
            else np++;
        }
        if (np) pu_submit_batch(pr, np);
    }
    return NULL;
}
// The "[m] upload:" line's part (vka_m7_upload_line; one window, cleared): rec_n / rec_b / rec_ns: the first uploads still made in the recording (over 2 MB)
static void pu_line(char *b, size_t n, uint64_t rec_n, uint64_t rec_b, uint64_t rec_ns) {
    pthread_mutex_lock(&g_tmu); typeof(g_pus) s = g_pus; memset(&g_pus, 0, sizeof g_pus); uint64_t fl = g_pu_bytes; int nj = 0; for (pu_job *j = g_pu; j; j = j->next) nj++; pthread_mutex_unlock(&g_tmu);
    size_t o = (size_t)snprintf(b, n, "pre-uploads (DM_VK_TEX_PREUPLOAD=%d): queued %llu, done %llu (%.1f MB, %.1f ms on vk-preup), used %llu (%.1f MB), discarded (changed) %llu, late (not ready) %llu, not fit %llu, "
             "refused (256 MB in flight) %llu, failed %llu; in flight %d (%.1f MB); still in the recording: first uploads %llu (%.1f MB, %.1f ms)", pu_on(), (unsigned long long)s.queued,
             (unsigned long long)s.done, s.bytes / 1048576.0, s.ns / 1e6, (unsigned long long)s.used, s.used_b / 1048576.0, (unsigned long long)s.changed, (unsigned long long)s.late,
             (unsigned long long)s.notfit, (unsigned long long)s.refused, (unsigned long long)s.failed, nj, fl / 1048576.0, (unsigned long long)rec_n, rec_b / 1048576.0, rec_ns / 1e6);
    if (o < n) o += (size_t)snprintf(b + o, n - o, "; not made, by reason:");   // (287 item 4)
    for (int r = 1; r < PU_R_N && o < n; r++) o += (size_t)snprintf(b + o, n - o, " %s %llu%s", pu_r_name[r], (unsigned long long)s.why[r], r + 1 < PU_R_N ? "," : "");
    uint64_t wn = atomic_exchange(&g_pu_waited_ns, 0), wc = atomic_exchange(&g_pu_waited_n, 0);
    if (o < n) snprintf(b + o, n - o, "; batches %llu, pool hits/misses %llu/%llu; vk-preup held the texture lock %.2f ms, the recording waited for it %.2f ms (%llu times)",
                        (unsigned long long)s.batches, (unsigned long long)s.pool_hits, (unsigned long long)s.pool_misses, s.lock_ns / 1e6, wn / 1e6, (unsigned long long)wc);
}
