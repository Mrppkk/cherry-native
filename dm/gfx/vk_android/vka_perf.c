// CPU scheduling for the replay on Android: what Apple's time-constraint policy does for nvn_mtl.m's present thread (hle_nvn.c set_time_constraint_comp), here an ADPF
// performance hint session (APerformanceHint_*, Android 13): the threads that carry a frame (the game's submitting and presenting threads, the replay's present and completion
// threads) are in one session whose target is the present period, and each frame reports how long the submitting thread worked on it (its CPU time between two presents).
// The system then keeps the clocks those threads need, and moves them to faster cores, instead of ramping down between frames and back up late (the frame-to-frame swings on the
// SM8850 phone). The replay's own threads also run at THREAD_PRIORITY_URGENT_DISPLAY (nice -8). DM_VK_ADPF=0 turns the session off.
// The entry points are looked up at run time: libandroid has them from API 33, setThreads from 34.
// From API 35 the report also carries the frame's GPU time (APerformanceHint_reportActualWorkDuration2, AWorkDuration_setActualGpuDurationNanos): the GPU's governor sees
// the frame's GPU work against the target instead of only its busy percentage (on the SM8850 phone the same replayed frame took 35 ms of GPU time right after a busy
// stretch and 94-98 ms after 2.6 s of idle GPU: its clock follows load). DM_VK_ADPF_GPU=0 (live) reports CPU time only
#if defined(__ANDROID__)
#include "vka_procread.h"   // EVOLVED: 288 part A
#include "vka_diag.h"   // EVOLVED: 288 part F
int vka_diag_level;   // (set at the device's start: vka_dev.c)
#include "vka.h"
#include "vka_pace.h"
#include <dlfcn.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <stdio.h>
#include <unistd.h>
#include <dirent.h>
#include <string.h>
#include <pthread.h>
#include <malloc.h>
uint64_t vka_frame(void); double mtl_gpu_ms(uint64_t f);

typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;
static struct {
    APerformanceHintManager *(*get)(void);
    APerformanceHintSession *(*create)(APerformanceHintManager *, const int32_t *, size_t, int64_t);
    int (*target)(APerformanceHintSession *, int64_t);
    int (*report)(APerformanceHintSession *, int64_t);
    int (*threads)(APerformanceHintSession *, const int32_t *, size_t);
    void (*close)(APerformanceHintSession *);
    void *(*wd_create)(void); void (*wd_release)(void *); void (*wd_start)(void *, int64_t); void (*wd_total)(void *, int64_t); void (*wd_cpu)(void *, int64_t);
    void (*wd_gpu)(void *, int64_t); int (*report2)(APerformanceHintSession *, void *);
    // API 36: a session made from a creation config, marked as part of the graphics pipeline (the frame's work, CPU and GPU, rather than any thread's); the feature query
    void *(*cfg_create)(void); void (*cfg_release)(void *); void (*cfg_tids)(void *, const int32_t *, size_t); void (*cfg_target)(void *, int64_t); void (*cfg_pipeline)(void *, _Bool);
    int (*create_cfg)(APerformanceHintManager *, void *, APerformanceHintSession **); _Bool (*feature)(int);
} H;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static void busy_frame(double period_s); static void busy_line(double frames);   // EVOLVED: 282 item 1 (below)
static APerformanceHintSession *g_s; static int g_state;   // 0 not tried, 1 usable, -1 not available / off
enum { MAXT = 16 };
static int32_t g_tid[MAXT]; static int g_nt, g_dirty;
// EVOLVED: 282 item 4 â€” the graphics pipeline session: what it was made with (or why not), for the "adpf:" line
static int g_pipe, g_pipe_err, g_pipe_threads, g_pipe_refused; static char g_pipe_why[160];
static int g_pipe_off;   // 297 Z1: the graphics-pipeline session was closed for the run (its reports did not cover the whole frame)
static int64_t g_target = 16666667;

static int avail(void) {
    if (g_state) return g_state > 0;
    g_state = -1;
    const char *e = getenv("DM_VK_ADPF"); if (e && !atoi(e)) { VLOG("DM_VK_ADPF=0: no performance hint session"); return 0; }
    void *h = dlopen("libandroid.so", RTLD_NOW);
    if (!h) return 0;
    H.get = dlsym(h, "APerformanceHint_getManager"); H.create = dlsym(h, "APerformanceHint_createSession"); H.target = dlsym(h, "APerformanceHint_updateTargetWorkDuration");
    H.report = dlsym(h, "APerformanceHint_reportActualWorkDuration"); H.threads = dlsym(h, "APerformanceHint_setThreads"); H.close = dlsym(h, "APerformanceHint_closeSession");
    H.wd_create = dlsym(h, "AWorkDuration_create"); H.wd_release = dlsym(h, "AWorkDuration_release"); H.wd_start = dlsym(h, "AWorkDuration_setWorkPeriodStartTimestampNanos");
    H.wd_total = dlsym(h, "AWorkDuration_setActualTotalDurationNanos"); H.wd_cpu = dlsym(h, "AWorkDuration_setActualCpuDurationNanos");
    H.wd_gpu = dlsym(h, "AWorkDuration_setActualGpuDurationNanos"); H.report2 = dlsym(h, "APerformanceHint_reportActualWorkDuration2");
    if (!H.get || !H.create || !H.target || !H.report || !H.get()) { VRED("no ADPF performance hint manager: the frame's threads run on the default governor"); return 0; }
    H.cfg_create = dlsym(h, "ASessionCreationConfig_create"); H.cfg_release = dlsym(h, "ASessionCreationConfig_release"); H.cfg_tids = dlsym(h, "ASessionCreationConfig_setTids");
    H.cfg_target = dlsym(h, "ASessionCreationConfig_setTargetWorkDurationNanos"); H.cfg_pipeline = dlsym(h, "ASessionCreationConfig_setGraphicsPipeline");
    H.create_cfg = dlsym(h, "APerformanceHint_createSessionUsingConfig"); H.feature = dlsym(h, "APerformanceHint_isFeatureSupported");
    if (H.feature) {   // APerformanceHintFeature in the NDK's order: sessions, power efficiency, surface binding, graphics pipeline, auto CPU, auto GPU
        static const char *const nm[] = {"sessions", "power efficiency", "surface binding", "graphics pipeline", "auto CPU", "auto GPU"};
        char b[160]; size_t o = 0; for (int i = 0; i < 6 && o < sizeof b; i++) o += (size_t)snprintf(b + o, sizeof b - o, "%s%s %d", i ? "," : "", nm[i], (int)H.feature(i));
        VLOG("ADPF features: %s; report with GPU time %s", b, H.report2 && H.wd_gpu ? "yes" : "no");
    }
    g_state = 1;
    return 1;
}
// EVOLVED: 283 phase 1.1 â€” one owner for each thread across every ADPF session (adpf_owner): a thread is never in two sessions at once. The per-thread session
// (vk-replay, vk-enc: below) takes its threads first; the main session is made of the threads it does not own. 282's graphics pipeline session failed with error 16
// (EBUSY) and fell back to a plain one: the suspicion is a thread already in another session (282 tried each thread alone in a session of its own, made while the
// main session still held it). Each session made is logged once: kind, tids, target, result. Called with g_mu held
enum { OWN_NONE = 0, OWN_MAIN = 1, OWN_THREAD = 2 };
static int32_t g_own_tid[2 * MAXT]; static uint8_t g_own_who[2 * MAXT]; static int g_own_n;
static int adpf_owner(int32_t tid) { for (int i = 0; i < g_own_n; i++) if (g_own_tid[i] == tid) return g_own_who[i]; return OWN_NONE; }
static int adpf_owner_take(int32_t tid, int who) {   // 1: tid is who's now (it had no owner, or already was who's)
    int o = adpf_owner(tid); if (o == who) return 1; if (o != OWN_NONE) return 0;
    if (g_own_n < 2 * MAXT) { g_own_tid[g_own_n] = tid; g_own_who[g_own_n++] = (uint8_t)who; } return 1;
}
static void adpf_owner_drop(int who) { int k = 0; for (int i = 0; i < g_own_n; i++) if (g_own_who[i] != who) { g_own_tid[k] = g_own_tid[i]; g_own_who[k++] = g_own_who[i]; } g_own_n = k; }
// EVOLVED: 285 item 16 â€” every refusal of a graphics pipeline session (APerformanceHint_createSessionUsingConfig's error), with all the threads or one alone: its code
// (an errno: 16 EBUSY, 32 EPIPE, 22 EINVAL, 95 EOPNOTSUPP ...), the threads, their TIDs and when (seconds since the first). "[m] adpfrefuse:" once a window, and the run's
// codes so far
static struct { int code, n, alone; int32_t tid[8]; double at; } g_rf[16]; static int g_rfn; static uint64_t g_rf_codes[8][2]; static uint64_t g_rf_t0;   // codes: {code, count}
uint64_t now_ns(void);
static void adpf_refusal(int code, const int32_t *t, int n, int alone) {
    uint64_t now = now_ns(); if (!g_rf_t0) g_rf_t0 = now;
    if (g_rfn < 16) { typeof(g_rf[0]) *e = &g_rf[g_rfn++]; e->code = code; e->n = n; e->alone = alone; e->at = (now - g_rf_t0) / 1e9; for (int i = 0; i < n && i < 8; i++) e->tid[i] = t[i]; }
    for (int i = 0; i < 8; i++) { if (g_rf_codes[i][1] && (int)g_rf_codes[i][0] == code) { g_rf_codes[i][1]++; break; } if (!g_rf_codes[i][1]) { g_rf_codes[i][0] = (uint64_t)(uint32_t)code; g_rf_codes[i][1] = 1; break; } }
}
static const char *errno_name(int c) { return c == 16 ? "EBUSY" : c == 32 ? "EPIPE" : c == 22 ? "EINVAL" : c == 95 ? "EOPNOTSUPP" : c == 1 ? "EPERM" : c == 12 ? "ENOMEM" : c == 13 ? "EACCES" : "?"; }
void vka_m16_adpf_line(char *b, size_t n) {
    size_t o = (size_t)snprintf(b, n, "refusal codes this run:");
    int any = 0; for (int i = 0; i < 8 && o < n; i++) if (g_rf_codes[i][1]) { any = 1; o += (size_t)snprintf(b + o, n - o, " %d %s x%llu", (int)g_rf_codes[i][0], errno_name((int)g_rf_codes[i][0]), (unsigned long long)g_rf_codes[i][1]); }
    if (!any && o < n) o += (size_t)snprintf(b + o, n - o, " none");
    for (int i = 0; i < g_rfn && o < n; i++) { o += (size_t)snprintf(b + o, n - o, "; %s %d at %.1f s: %d threads (", g_rf[i].alone ? "alone" : "all", g_rf[i].code, g_rf[i].at, g_rf[i].n);
        for (int k = 0; k < g_rf[i].n && k < 8 && o < n; k++) o += (size_t)snprintf(b + o, n - o, "%s%d", k ? "," : "", g_rf[i].tid[k]); if (o < n) o += (size_t)snprintf(b + o, n - o, ")"); }
    g_rfn = 0;
}
static void adpf_log_session(const char *kind, const int32_t *t, int n, int64_t target, const char *result) {
    char tl[128]; size_t o = 0; tl[0] = 0; for (int i = 0; i < n && o < sizeof tl; i++) o += (size_t)snprintf(tl + o, sizeof tl - o, "%s%d", i ? "," : "", t[i]);
    VLOG("adpf session: %s; tids %s; target %.2f ms; %s", kind, n ? tl : "none", target / 1e6, result);
}
static void session_update(void) {   // g_mu held
    if (!g_dirty || !g_nt) return;
    g_dirty = 0;
    {   // (283 phase 1.1: only the threads no other session owns)
        int k = 0; for (int i = 0; i < g_nt; i++) if (adpf_owner(g_tid[i]) != OWN_THREAD) g_tid[k++] = g_tid[i]; g_nt = k;
        adpf_owner_drop(OWN_MAIN); for (int i = 0; i < g_nt; i++) adpf_owner_take(g_tid[i], OWN_MAIN);
        if (!g_nt) return;
    }
    if (g_s && H.threads && !H.threads(g_s, g_tid, (size_t)g_nt)) return;
    if (g_s && H.close) H.close(g_s);
    g_s = NULL; int pipe = 0;
    // DM_VK_ADPF_PIPELINE=0 (restart with the session; default 1): a plain session. With 1 (API 36) the session is made as part of the graphics pipeline, whose reported
    // GPU time is the platform's input for the GPU's clock as well; a session the platform refuses as one (it limits graphics pipeline threads) is made plainly
    // EVOLVED: 282 item 4 â€” refused with all the threads (281: "[RED] ADPF graphics pipeline session of N threads not made"): the error and the tids are logged, then each
    // thread is tried alone (a session of one, closed at once) and the session is made again of those the system takes; the refused ones stay in a plain session's
    // place only when no thread is taken. The platform limits graphics pipeline threads (the API 36 config): a thread it refuses is usually one it does not count as
    // the app's frame work, or one past its limit
    if (H.cfg_create && H.cfg_tids && H.cfg_target && H.cfg_pipeline && H.create_cfg && VKA_ENV("DM_VK_ADPF_PIPELINE", 1) && !g_pipe_off) {
        int32_t ok[MAXT]; int nok = 0, r0 = 0;
        for (int pass = 0; pass < 2 && !g_s; pass++) {
            const int32_t *t = pass ? ok : g_tid; int n = pass ? nok : g_nt; if (!n) break;
            void *c = H.cfg_create(); if (!c) break;
            H.cfg_tids(c, t, (size_t)n); H.cfg_target(c, g_target); H.cfg_pipeline(c, 1);
            int r = H.create_cfg(H.get(), c, &g_s); if (H.cfg_release) H.cfg_release(c);
            if (!r && g_s) { pipe = 1; g_pipe_threads = n; g_pipe_refused = g_nt - n; break; }
            g_s = NULL;
            if (!pass) {
                r0 = r; char tl[96]; size_t o = 0; tl[0] = 0; for (int i = 0; i < g_nt && o < sizeof tl; i++) o += (size_t)snprintf(tl + o, sizeof tl - o, "%s%d", i ? "," : "", g_tid[i]);
                VLOG("ADPF graphics pipeline session of %d threads refused (%d; tids %s): each tried alone", g_nt, r, tl); adpf_refusal(r, g_tid, g_nt, 0);
                for (int i = 0; i < g_nt; i++) {
                    void *c1 = H.cfg_create(); APerformanceHintSession *s1 = NULL; if (!c1) break;
                    H.cfg_tids(c1, &g_tid[i], 1); H.cfg_target(c1, g_target); H.cfg_pipeline(c1, 1);
                    int r1 = H.create_cfg(H.get(), c1, &s1); if (H.cfg_release) H.cfg_release(c1);
                    if (!r1 && s1) { ok[nok++] = g_tid[i]; if (H.close) H.close(s1); }
                    else { VLOG("ADPF graphics pipeline: thread %d refused alone (%d)", g_tid[i], r1); adpf_refusal(r1, &g_tid[i], 1, 1); }
                }
            }
        }
        g_pipe = pipe; g_pipe_err = r0;
        if (!pipe) snprintf(g_pipe_why, sizeof g_pipe_why, "error %d with every thread and with each alone", r0);
        else if (g_pipe_refused) snprintf(g_pipe_why, sizeof g_pipe_why, "error %d with all %d: made of the %d taken alone", r0, g_nt, g_pipe_threads);
        else g_pipe_why[0] = 0;
    } else snprintf(g_pipe_why, sizeof g_pipe_why, "%s", g_pipe_off ? "closed: its reports did not cover the whole frame" : VKA_ENV("DM_VK_ADPF_PIPELINE", 1) ? "the platform has no session config (API 36)" : "DM_VK_ADPF_PIPELINE=0");
    if (!g_s) g_s = H.create(H.get(), g_tid, (size_t)g_nt, g_target);
    if (!g_s) { static int n; if (n++ < 2) VRED("ADPF session of %d threads not made", g_nt); }
    else VLOG("ADPF session%s: %d threads, target %.2f ms", pipe ? " (graphics pipeline)" : "", g_nt, g_target / 1e6);
    adpf_log_session(pipe ? "main, graphics pipeline" : "main, plain", g_tid, g_nt, g_target, g_s ? "made" : "not made");
}
// The calling thread takes part in frames: into the session (once)
void vka_perf_thread(int nice) {
    static __thread int in;
    if (in) return;
    in = 1;
    if (nice) setpriority(PRIO_PROCESS, 0, nice);
    if (!avail()) return;
    int32_t t = (int32_t)gettid();
    pthread_mutex_lock(&g_mu);
    if (adpf_owner(t) == OWN_THREAD) { pthread_mutex_unlock(&g_mu); return; }   // (283: the per-thread session's own)
    int k = 0; while (k < g_nt && g_tid[k] != t) k++;
    if (k == g_nt && g_nt < MAXT) { g_tid[g_nt++] = t; g_dirty = 1; }
    session_update();
    pthread_mutex_unlock(&g_mu);
}
// EVOLVED: 284 item 1.5 â€” DM_VK_ADPF_GAME_THREAD=1 (restart for a thread already seen; default 1): each game thread that submits NVN commands joins the main session
// once (its own CPU work: the guest's recording, then its wait in nvnSyncWait), never the per-thread one (adpf_owner keeps vk-replay and vk-enc there). A session that
// refuses it is made again without it, with one line
static __thread int t_is_game;   // (284-fix1: the threads that submit NVN commands, for the M7 / M4 attribution)
int vka_perf_is_game_thread(void) { return t_is_game; }
// EVOLVED: 286 item 6 â€” DM_GAME_THREAD_BIG=0|1 (read when the first game thread submits; default 1): that thread goes on the fastest cluster, apart from vk-replay
// (vka_bigcore.h bc_pick: vk-replay on the cluster's first core, the game thread on its others; with one fast core the game thread takes the next cluster), by
// sched_setaffinity only (as DM_VK_FAST_CORES; no uclamp, no root). Logged once with the final placement. 0: the 285 placement (the scheduler's)
#include "vka_bigcore.h"
static int cpu_maxf(int c); int vka_rec_tid(void), vka_enc_tid(void);
static int g_bc_replay = -1; static uint32_t g_bc_mask;
// EVOLVED: 287 item 5 â€” 286 pinned the first thread that submitted (hle_nvn.c, once) and vk-replay only if it already existed ("not started yet"). Now every submission
// counts by thread (vka_perf_submit_note, 16 slots, atomics); at each window's end (vka_m_submitters_line) the busiest thread is pinned to the fast cores, a pinned one is
// replaced only when another submitted over twice as much for 2 windows in a row (bc_choose; the one left gets every core back), and vk-replay is pinned to its fast
// core at the first window its thread exists. Each affinity is read back with sched_getaffinity and logged. [m] clock samples the pinned thread
enum { BC_N = 16 };
static _Atomic int g_bc_tid[BC_N]; static _Atomic uint64_t g_bc_cnt[BC_N]; static _Atomic int g_bc_pinned; static int g_bc_streak, g_bc_rpin;
void vka_perf_submit_note(void) {   // hle_nvn.c, every submission of a game thread
    int me = (int)gettid();
    for (int i = 0; i < BC_N; i++) { int v = atomic_load_explicit(&g_bc_tid[i], memory_order_relaxed);
        if (v == me) { atomic_fetch_add_explicit(&g_bc_cnt[i], 1, memory_order_relaxed); return; }
        if (!v) { int z = 0; if (atomic_compare_exchange_strong(&g_bc_tid[i], &z, me) || atomic_load(&g_bc_tid[i]) == me) { atomic_fetch_add_explicit(&g_bc_cnt[i], 1, memory_order_relaxed); return; } } }
}
static uint32_t aff_read(int tid) { cpu_set_t s; CPU_ZERO(&s); if (sched_getaffinity(tid, sizeof s, &s)) return 0; uint32_t m = 0; for (int c = 0; c < 32; c++) if (CPU_ISSET(c, &s)) m |= 1u << c; return m; }
static int aff_set_mask(int tid, uint32_t m) { cpu_set_t s; CPU_ZERO(&s); for (int c = 0; c < 32; c++) if (m >> c & 1) CPU_SET(c, &s); return !sched_setaffinity(tid, sizeof s, &s); }
static void game_thread_big(void) { }   // (287: the placement is made per window, vka_m_submitters_line)
void vka_m_submitters_line(char *b, size_t n) {
    int tid[BC_N]; uint64_t c[BC_N], tot = 0;
    for (int i = 0; i < BC_N; i++) { tid[i] = atomic_load(&g_bc_tid[i]); c[i] = atomic_exchange(&g_bc_cnt[i], 0); tot += c[i]; }
    int o3[3] = {-1, -1, -1}; for (int i = 0; i < BC_N; i++) if (tid[i] && c[i]) for (int k = 0; k < 3; k++) if (o3[k] < 0 || c[i] > c[o3[k]]) { for (int m = 2; m > k; m--) o3[m] = o3[m - 1]; o3[k] = i; break; }
    static int mf[32], nmf = -1, multi_fast = 0; static uint32_t g; static int r = -1;
    if (nmf < 0) { nmf = 0; for (int k = 0; k < 32; k++) { mf[k] = cpu_maxf(k); if (mf[k] > 0) nmf = k + 1; } bc_pick(mf, nmf, &g, &r); multi_fast = bc_has_multi_fast(mf, nmf); g_bc_mask = g; g_bc_replay = r; }
    int on = VKA_ENV("DM_GAME_THREAD_BIG", multi_fast), cur = atomic_load(&g_bc_pinned); uint64_t cur_n = 0; for (int i = 0; i < BC_N; i++) if (tid[i] == cur) cur_n = c[i];
    char act[220] = "";
    if (on && o3[0] >= 0) {
        int want = bc_choose(cur, tid[o3[0]], c[o3[0]], cur_n, &g_bc_streak);
        if (g && want != cur) {
            if (cur) aff_set_mask(cur, 0xffffffffu);   // (the thread left: every core again)
            int ok = aff_set_mask(want, g); atomic_store(&g_bc_pinned, want);
            snprintf(act, sizeof act, "; pinned thread %d to cpus %#x (%s, read back %#x)%s", want, g, ok ? "set" : "refused", aff_read(want), cur ? " in place of the last one" : "");
            VLOG("game thread placement (DM_GAME_THREAD_BIG=1): thread %d, %llu submissions of %llu this window, on cpus %#x (%s; sched_getaffinity %#x)", want, (unsigned long long)c[o3[0]], (unsigned long long)tot, g, ok ? "set" : "refused", aff_read(want));
        } else if (!g) snprintf(act, sizeof act, "; one cluster or no frequencies known: nothing pinned");
        int rt = vka_rec_tid();
        if (g && r >= 0 && rt > 0 && !g_bc_rpin) { int ok = aff_set_mask(rt, 1u << r); g_bc_rpin = 1;
            VLOG("game thread placement: vk-replay %d on cpu %d (%s; sched_getaffinity %#x), apart from the game thread's cpus %#x", rt, r, ok ? "set" : "refused", aff_read(rt), g); }
    }
    size_t o = (size_t)snprintf(b, n, "%llu submissions this window;", (unsigned long long)tot);
    for (int k = 0; k < 3 && o < n; k++) if (o3[k] >= 0) o += (size_t)snprintf(b + o, n - o, " thread %d %llu (%.0f %%)%s;", tid[o3[k]], (unsigned long long)c[o3[k]], tot ? 100.0 * c[o3[k]] / tot : 0.0, tid[o3[k]] == atomic_load(&g_bc_pinned) ? " pinned" : "");
    if (o < n) snprintf(b + o, n - o, " DM_GAME_THREAD_BIG=%d, pinned %d (cpus %#x), vk-replay %s%s", on, atomic_load(&g_bc_pinned), g_bc_mask, g_bc_rpin ? "pinned" : "not pinned yet", act);
}
void vka_perf_game_thread(void) {
    t_is_game = 1;
    game_thread_big();   // (286 item 6)
    if (!VKA_ENV("DM_VK_ADPF_GAME_THREAD", 1) || !avail()) return;
    int32_t t = (int32_t)gettid();
    pthread_mutex_lock(&g_mu); int own = adpf_owner(t), had = g_nt; pthread_mutex_unlock(&g_mu);
    if (own == OWN_THREAD) return;
    vka_perf_thread(0);
    pthread_mutex_lock(&g_mu);
    int in = 0; for (int i = 0; i < g_nt; i++) if (g_tid[i] == t) in = 1;
    if (in && !g_s) {   // (the session was not made with it: again without it)
        int k = 0; for (int i = 0; i < g_nt; i++) if (g_tid[i] != t) g_tid[k++] = g_tid[i]; g_nt = k; g_dirty = 1; session_update();
        VLOG("adpf: game thread %d refused by the main session: the session goes on without it", t);
    } else if (in) VLOG("adpf: game thread %d joined the main session (%d threads, %d before)", t, g_nt, had);
    pthread_mutex_unlock(&g_mu);
}
// Once per frame, on the thread that presents (mtl_present): the present period the game asked for, and this thread's CPU time since its last present as the work done
// DM_VK_ADPF_SPAN=p (live; default 0 = off): the reports with GPU time say how long the frame's work took, not how long the frame was shown. Without it the total
// duration of each report is the wall time between two presents, which is the present period itself: every report reads "exactly on target" whatever the work took
// (DKB's 20 ms of recording at 30 fps, or 36 ms at a 2 GHz cap that put it at 20 fps), so the session can neither see slack to give back nor a frame it is about to
// miss. With p > 0 the report is the newest frame whose GPU work is done: its start the replay's start of recording its first submission, its total that start to
// the GPU end of its last submission (vka_exec.c, the same span as the adaptive GPU clock floor; the game's frame-rate controller measures about the same), CPU the
// replay thread's time, GPU its busy time; the target p % of the period, at most 33.3 ms (so a game the controller dropped to 20 fps still aims at 30: with the 50 ms
// period as target the session would lower the clocks until the frame took 50 ms and keep it there). Each frame is reported once. Not phone-checked (STUTTER-TEST.md)
// Since 2026-11-05 the period is the game's shortest (vka_dev.c vka_floor_period_ns: 16.7 ms unless the game asked for less, or DM_VK_GPU_FLOOR_PERIOD), not the current
// one capped at 33.3 ms: at 30 fps a frame the controller could only take back to 60 fps once it fits in a vsync. Unset (-1), DM_VK_ADPF_SPAN is 100 when this session
// is the GPU clock floor (vka_floor_adpf) and 0 otherwise: with the queue hint or KGSL the reports go against the present period with the frame's GPU time. With
// DM_VK_ADPF_SPAN_ANY=1 (live, default 0; Game settings > Keep GPU clock up) it is 100 whenever any GPU clock floor is on (vka_floor_on: VK_QCOM_queue_perf_hint,
// the KGSL constraint or this session), and 0 with DM_VK_GPU_FLOOR=0 either way (vkpace_span_pct, vka_pace.h). PR 472 made that the default on 2026-11-18; since 2026-11-21 it
// is opt-in again, because it keeps the GPU clock higher in menus and idle scenes for every game (572 -> 986 MHz in a menu on the Odin 3): more heat and power. On a host-DCVS Adreno (830, System Driver v800.72)
// the system caps the GPU from userspace (kgsl-3d0 max_pwrlevel: level 5, 734 MHz, a few seconds after launch, with or without this session) and moves that cap with these
// reports: 0.3 ms of GPU time against 16.7 ms in a menu walked it down to 389-525 MHz in 5 of 6 runs, and when the game's frames began there it took 39 ms of GPU time, the
// controller went to 20 fps, and 39 against the new 50 ms target read as on target, so the cap never rose (OoT, 1 run of 6 stuck at 734 MHz for good). The floor itself
// held: KGSL's "highest" is the cap. Against the shortest period the same frame reads 2-3 times over target (docs/reference/frame-rate.md "The GPU stays at a low clock
// after a menu: the system's cap, moved by the ADPF reports")
static int64_t g_adpf_work;   // the last total reported to ADPF (ns), for the "adpf:" line (279: as 276 reports it)
double vka_rec_ms_now(void);
// EVOLVED: 280 item 2 â€” the report is again the 278 path with DM_VK_ADPF_WORK=0: DM_VK_ADPF_SPAN_ANY defaults to 0, so with the KGSL / queue-hint floor the session gets the
// interval between presents (it may exceed the target; that is what keeps the CPU clocks: 4320 / 3532 MHz, 47.7-48.4 fps in Kokiri's centre). 279 defaulted it to 1 on
// OoT, which made the report the newest frame's span (recording start to GPU end) against the shortest period: 11.13 ms against 16.67, and the CPU dropped to 2841 / 2400.
// It is 1 again only with DM_VK_GPU_FLOOR_MODE=1 (Sempre ligado, 279's behaviour) on OoT
static int span_pct(void) { int vka_floor_on(void), vka_floor_adpf(void), vka_floor_mode_set(void);
    // 297 Z2: the player's value is read with a fixed sentinel and the default decided at each call (VKA_ENV caches the default it computed at its first call)
    int any = VKA_ENV("DM_VK_ADPF_SPAN_ANY", -1); if (any < 0) any = ZELDA_OR_OPT("FLOOR_AUTO") && vka_floor_mode_set() == 1 ? 1 : 0;   /* DEF-A A8: follows DM_OPT_FLOOR_AUTO */
    return vkpace_span_pct(VKA_ENV("DM_VK_ADPF_SPAN", -1), any, vka_floor_on(), vka_floor_adpf()); }
static int64_t g_adpf_span;   // 280: the newest frame's span (recording start to GPU end), for the "adpf:" line
static int64_t g_adpf_cpu, g_adpf_gpu;   // 282 item 4: the CPU and GPU parts of the last report
static int64_t span_target(double period_s, int pct) { (void)period_s; int64_t vka_floor_period_ns(void); return vka_floor_period_ns() * pct / 100; }
uint64_t vka_floor_span_of(uint64_t f); uint64_t vka_frame_start_ns(uint64_t f); uint64_t now_ns(void);
static void pace_tick(double period_s);
// EVOLVED: 280 item 8 â€” GPU MHz sampled every 15 frames (kgsl gpuclk / devfreq cur_freq) for the "gpu floor:" line's p50
static unsigned g_gmhz[64]; static int g_gmhz_n;
static void gpu_mhz_sample(void) {
    static unsigned k; if (k++ % 15) return;
    static const char *const pp[2] = {"/sys/class/kgsl/kgsl-3d0/gpuclk", "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq"};
    for (int i = 0; i < 2; i++) { FILE *f = fopen(pp[i], "re"); if (!f) continue; unsigned long v = 0; int ok = fscanf(f, "%lu", &v) == 1; fclose(f);
        if (ok && v) { if (g_gmhz_n < 64) g_gmhz[g_gmhz_n++] = (unsigned)(v / 1000000); return; } }
}
static unsigned gpu_mhz_p50(void) {
    int n = g_gmhz_n; if (!n) return 0; unsigned a[64]; memcpy(a, g_gmhz, sizeof(unsigned) * n);
    for (int i = 1; i < n; i++) { unsigned x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    g_gmhz_n = 0; return a[n / 2];
}
// EVOLVED: 280 item 10 â€” DM_OOT_AUTO_DISTANCE=1 (live; default 0; Ocarina of Time): over the cap's period 30 frames in a row lowers DM_OOT_DRAW_DISTANCE a step of
// 300 / 150 / 120 / 100 / 80 (never below 80); 20 % of the period left 120 frames in a row raises it a step, up to the distance the player chose. It is set the way the live
// option sets it (setenv: the host reads it at each camera update), so the fog at the cut follows. The player's choice is the value found in the environment that this
// did not write
static const int k_ad_steps[] = {80, 100, 120, 150, 300};
static int g_ad_cur, g_ad_chosen, g_ad_down, g_ad_up;
static void auto_distance(void) {
    if (strcmp(DM_GAME_ID, "0400486024DEC000")) return;
    static int64_t wl; struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); int64_t w = (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec, dt = wl ? w - wl : 0; wl = w;
    const char *e = getenv("DM_OOT_DRAW_DISTANCE"); int v = e && *e ? atoi(e) : 0;
    if (v != g_ad_cur) { g_ad_chosen = v; g_ad_cur = v; }   // the player (or the preset) changed it
    if (!VKA_ENV("DM_OOT_AUTO_DISTANCE", 0) || g_ad_chosen < 80 || !dt) return;
    int dm_fps_cap_get(void); int cap = dm_fps_cap_get(); if (cap <= 0) cap = 30;
    int64_t per = 1000000000ll / cap; static int over, room;
    if (dt > per + per / 20) { over++; room = 0; } else if (dt < per * 8 / 10 + per / 20 && dt > per / 2) { room++; over = 0; } else { over = 0; room = 0; }
    int to = g_ad_cur;
    if (over >= 30) { over = 0; for (int i = 4; i >= 0; i--) if (k_ad_steps[i] < g_ad_cur) { to = k_ad_steps[i]; break; } }
    else if (room >= 120) { room = 0; for (int i = 0; i < 5; i++) if (k_ad_steps[i] > g_ad_cur) { to = k_ad_steps[i] > g_ad_chosen ? g_ad_chosen : k_ad_steps[i]; break; } }
    if (to != g_ad_cur && to >= 80) { char b[16]; snprintf(b, sizeof b, "%d", to); setenv("DM_OOT_DRAW_DISTANCE", b, 1); if (to < g_ad_cur) g_ad_down++; else g_ad_up++; g_ad_cur = to; }
}
void vka_perf_frame(double period_s) {
    pace_tick(period_s);
    gpu_mhz_sample(); auto_distance();
    busy_frame(period_s);   // EVOLVED: 282 item 1
    if (period_s > 0.004 && period_s < 0.2) {   // the shortest period the game asked for (vka_dev.c vka_floor_period_ns)
        extern _Atomic int64_t vka_period_min_ns; int64_t p = (int64_t)(period_s * 1e9), m = atomic_load_explicit(&vka_period_min_ns, memory_order_relaxed);
        if (!m || p < m) atomic_store_explicit(&vka_period_min_ns, p, memory_order_relaxed);
    }
    if (!avail()) return;
    vka_perf_thread(0);
    static __thread int64_t last; struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    int64_t c = (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec, work = last ? c - last : 0; last = c;
    static __thread int64_t wlast; clock_gettime(CLOCK_MONOTONIC, &ts); int64_t w = (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec, w0 = wlast; wlast = w;
    int64_t gpu = 0;   // the newest frame whose GPU time is in (it comes in a few frames late)
    int64_t s_start = 0, s_total = 0;   // DM_VK_ADPF_SPAN: that frame's start (CLOCK_MONOTONIC) and its span
    int with_gpu = H.report2 && H.wd_create && H.wd_gpu && VKA_ENV("DM_VK_ADPF_GPU", 1), pct = with_gpu ? span_pct() : 0;   // (the span goes in the reports with GPU time only)
    if (with_gpu) {
        static __thread uint64_t reported; uint64_t f = vka_frame();
        for (uint64_t k = 2; k < 14 && k < f; k++) {
            uint64_t g = f - k; double gm = mtl_gpu_ms(g); if (!(gm > 0)) continue;
            if (!pct) { gpu = (int64_t)(gm * 1e6); uint64_t sp0 = vka_floor_span_of(g); if (sp0) g_adpf_span = (int64_t)sp0; break; }
            if (g <= reported) break;   // reported already: nothing newer is in
            uint64_t sp = vka_floor_span_of(g), st = vka_frame_start_ns(g), now = now_ns();
            if (!sp || !st || st > now || now - st > 2000000000ull) continue;
            gpu = (int64_t)(gm * 1e6); s_total = (int64_t)sp; s_start = w - (int64_t)(now - st); reported = g;
            break;
        }
    }
    int64_t tgt = pct ? span_target(period_s, pct) : period_s > 0.004 && period_s < 0.2 ? (int64_t)(period_s * 1e9) : 16666667;
    if (!pct) { int dm_fps_cap_get(void); int cap = dm_fps_cap_get(); if (cap > 0) { int64_t c = 1000000000ll / cap; if (tgt < c) tgt = c; } }
    // EVOLVED: 279 item 5 â€” DM_VK_ADPF_WORK (277 / 278) left: reporting the frame's own work kept the CPU at 2649 / 2227 MHz (43-44 fps in Kokiri's centre); the 276 report
    // (the span, else the interval, else the CPU work) keeps it at 4320 / 3532 MHz (47.7-48.4 fps). What is reported, for the log line:
    g_adpf_work = s_total > 0 ? s_total : w0 && w > w0 ? w - w0 : work;
    // BUILD-A item 3: never report less than the frame's real time. The interval between these calls (w - w0) came out 23.8 ms against a 33.0 ms span on the 12 Pro
    // (RELATORIO_TOOMUCH §1.3): the system read slack that was not there and lowered the prime core's clock (1267-2880 MHz, recording 20-21 ms instead of 15-16)
    if (!pct && g_adpf_span > g_adpf_work) g_adpf_work = g_adpf_span;
    if (s_total > 0) g_adpf_span = s_total;
    pthread_mutex_lock(&g_mu);
    // 297 Z1: a graphics-pipeline session stays only while its reports cover the whole frame (recording start to GPU end): a total shorter than the frame's GPU busy
    // time or its recording is one thread's span (the 12 Pro's Fidelity reported 1.59-1.97 ms against 33.33, and the prime core fell to 921 MHz). It is closed for
    // the run, with one line, and the session is made again as a plain one
    { int64_t tot = pct ? s_total : g_adpf_work, rc = (int64_t)(vka_rec_ms_now() * 1e6);
      if (g_s && g_pipe && !g_pipe_off && gpu > 0 && tot > 0 && (tot < gpu || (rc > 0 && tot < rc))) {
          g_pipe_off = 1; VLOG("adpf: graphics-pipeline session closed: report %.2f ms is not the whole frame (GPU %.2f ms, recording %.2f ms)", tot / 1e6, gpu / 1e6, rc / 1e6);
          if (H.close) H.close(g_s); g_s = NULL; g_pipe = 0; g_pipe_threads = 0; g_pipe_refused = 0; g_target = tgt; g_dirty = 1; } }
    session_update();
    if (g_s && tgt != g_target) { g_target = tgt; H.target(g_s, tgt); VLOG("ADPF target %.2f ms", tgt / 1e6); }
    if (g_s && pct) {
        if (gpu > 0 && s_total > 0 && s_start > 0) {
            static void *wd; if (!wd) wd = H.wd_create();
            // (282 item 4: CPU is the replay's recording time of the frame, GPU its busy time; the total stays the 280 span)
            int64_t rc = (int64_t)(vka_rec_ms_now() * 1e6); g_adpf_cpu = rc > 0 ? rc : work; g_adpf_gpu = gpu;
            if (wd) { H.wd_start(wd, s_start); H.wd_total(wd, s_total); H.wd_cpu(wd, g_adpf_cpu > 0 ? g_adpf_cpu : 0); H.wd_gpu(wd, gpu);
                      int r = H.report2(g_s, wd); static int nl; if (r && nl++ < 3) VRED("ADPF report of the frame's span: %d", r); else if (!r && !nl++) VLOG("ADPF: frames report their span (%.2f ms, GPU %.2f ms) against %.2f ms (DM_VK_ADPF_SPAN=%d)", s_total / 1e6, gpu / 1e6, tgt / 1e6, pct); }
        }
    } else if (g_s && gpu > 0 && w0 && w > w0) {
        static void *wd; if (!wd) wd = H.wd_create();
        if (wd) { H.wd_start(wd, w0); H.wd_total(wd, g_adpf_work > w - w0 ? g_adpf_work : w - w0);   /* BUILD-A item 3 */ { int64_t rc = (int64_t)(vka_rec_ms_now() * 1e6); g_adpf_cpu = rc > 0 ? rc : work; g_adpf_gpu = gpu; } H.wd_cpu(wd, g_adpf_cpu > 0 ? g_adpf_cpu : 0); H.wd_gpu(wd, gpu);   /* 282 item 4 */
                  int r = H.report2(g_s, wd); static int nl; if (r && nl++ < 3) VRED("ADPF report with GPU time: %d", r); else if (!r && !nl++) VLOG("ADPF: frames report their GPU time (%.2f ms)", gpu / 1e6); }
    } else if (g_s && work > 0) H.report(g_s, g_adpf_span > work ? g_adpf_span : work);   // BUILD-A item 3: never below the span
    pthread_mutex_unlock(&g_mu);
}
// ---------- The pace line (vka_pace.h) ----------
// DM_VK_PACE_LOG=<ms> (live; default 5000, 0 off): every that many ms, on the replay thread at a present, one line with what decides a dynamic interval's frame rate:
//   [vk] pace up to frame F (5.0 s): interval 2 60 %, 3 40 %; 24.1 fps; GPU busy p50/p90 31.2/40.3 ms, recording start to GPU end p50/p90 48.0/60.1 ms; replay recording
//   32.0 ms a frame (its CPU 21.0), 21000 draws; GPU clock floor KGSL 100 % (0); ADPF span against 16.7 ms; window 30 fps, panel 30.00 Hz; thermal 3, headroom nan; CPU MHz 2745/3628 3129/4608; GPU MHz 680/680
// The game's controller (DKB main+0x204a18) steps up only once its measure of a frame (start to GPU end, about the span here) fits the faster interval, so the line tells
// a frame that cannot fit (the span, the recording or the GPU time over the period of the next faster interval) from one held by the clocks: the floor, ADPF, the thermal
// status (AThermal_getCurrentThermalStatus: 0 none, 1 light, 2 moderate, 3 severe, 4 critical) and the CPU and GPU clocks (cpufreq policies, KGSL: now / cap). The window's rate and the
// panel's refresh show whether the panel runs below the game's rate (vka_present.c frame_rate, DM_VK_FRAME_RATE_HOLD)
void vka_worker_waits(uint64_t *room_ns, uint64_t *sub_ns); uint64_t vka_worker_sub_cpu(void); void mtl_stats(uint64_t *passes, uint64_t *draws);
const char *vka_floor_state(int *pct, int *res); void vka_present_rates(int *fps, double *hz);
static int pace_thermal(float *headroom) {   // the thermal status (-1: not available) and the headroom (NaN when the platform has none)
    static int looked; static void *mgr; static int (*st)(void *); static float (*hr)(void *, int);
    if (!looked) { looked = 1; void *h = dlopen("libandroid.so", RTLD_NOW); void *(*acq)(void) = h ? (void *(*)(void))dlsym(h, "AThermal_acquireManager") : NULL;
                   if (acq) { mgr = acq(); st = (int (*)(void *))dlsym(h, "AThermal_getCurrentThermalStatus"); hr = (float (*)(void *, int))dlsym(h, "AThermal_getThermalHeadroom"); } }
    *headroom = mgr && hr ? hr(mgr, 0) : __builtin_nanf("");
    return mgr && st ? st(mgr) : -1;
}
static void pace_cpu(char *b, size_t n) {   // "now/cap" MHz of each cpufreq policy
    size_t o = 0; b[0] = 0;
    for (int k = 0; k < 16 && o < n; k++) {
        char p[96]; unsigned long cur = 0, max = 0; FILE *f;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpufreq/policy%d/scaling_cur_freq", k); if (!(f = fopen(p, "r"))) continue; if (fscanf(f, "%lu", &cur) != 1) cur = 0; fclose(f);
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpufreq/policy%d/scaling_max_freq", k); if ((f = fopen(p, "r"))) { if (fscanf(f, "%lu", &max) != 1) max = 0; fclose(f); }
        int w = snprintf(b + o, n - o, "%s%lu/%lu", o ? " " : "", cur / 1000, max / 1000); if (w < 0) break; o += (size_t)w;
    }
    if (!b[0]) snprintf(b, n, "not readable");
}
// "now/cap" MHz of the GPU (KGSL: gpuclk and max_gpuclk in Hz, the cap lowered by thermal limits; else devfreq's cur_freq / max_freq), "not readable" where neither is.
// With the CPU's it tells a frame held by a clock cap (Forgejo #224, #248, #264: CPU caps of 1.7-2.0 GHz on a Galaxy S25 with Qualcomm's driver while the GPU clock floor
// asked for its highest clock) from one that is not
static void pace_gpu(char *b, size_t n) {
    static const char *const pp[2][2] = {{"/sys/class/kgsl/kgsl-3d0/gpuclk", "/sys/class/kgsl/kgsl-3d0/max_gpuclk"}, {"/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq", "/sys/class/kgsl/kgsl-3d0/devfreq/max_freq"}};
    for (int k = 0; k < 2; k++) {
        unsigned long cur = 0, max = 0; FILE *f;
        if (!(f = fopen(pp[k][0], "re"))) continue;
        int ok = fscanf(f, "%lu", &cur) == 1; fclose(f);
        if (!ok || !cur) continue;
        if ((f = fopen(pp[k][1], "re"))) { if (fscanf(f, "%lu", &max) != 1) max = 0; fclose(f); }
        snprintf(b, n, "%lu/%lu", cur / 1000000, max / 1000000); return;
    }
    snprintf(b, n, "not readable");
}
// The second pace line: where the recording's time goes. Its parts a frame: the draws (the timed sample's mean per draw, vka_draw.c, times the draws), the texture work at each
// submission's start (vka_tex_prepare), the rest of the start, the commit; the remainder is the walk of the other records (passes, clears, copies, barriers, state). The
// start is split (vka_exec_begin_parts) into the wait for a command buffer slot's fence (the GPU's work, not the replay thread's), the segment joins with their queue-idle
// wait (vka_mem_join_stats) and the rest: a replay that waits for the GPU there would otherwise read as CPU work at the start. Then
// the replay thread's and the encoder's scheduling: time on a core, time runnable but waiting for one (another thread had it), and their switches (voluntary: blocked
// on a lock, a futex or a fence; involuntary: preempted); then the encoder's time by kind of call and the draw path by phase
void vka_draw_pace(char *b, size_t n, double *draw_us); void vka_enc_pace(char *b, size_t n, double frames); void vka_exec_phases(uint64_t *begin, uint64_t *prep, uint64_t *commit); void vka_exec_commit_parts(uint64_t *enc, uint64_t *up, uint64_t *sub); void vka_exec_begin_parts(uint64_t *slot, uint64_t *join); void vka_mem_join_stats(uint64_t *idle_ns); void vka_submit_stats(uint64_t *lock_ns, uint64_t *call_ns, uint64_t *n); void vka_qhold_stats(uint64_t *v);
int vka_rec_tid(void); int vka_enc_tid(void);
static int pace_thr(int tid, vkpace_thr *o) {
    if (tid <= 0) return 0;
    char p[64], b[2048]; FILE *f; int ok = 0;
    snprintf(p, sizeof p, "/proc/self/task/%d/schedstat", tid);
    if ((f = fopen(p, "re"))) { size_t k = fread(b, 1, sizeof b - 1, f); b[k] = 0; fclose(f); ok = vkpace_schedstat(b, o); }
    snprintf(p, sizeof p, "/proc/self/task/%d/status", tid);
    if (ok && (f = fopen(p, "re"))) { size_t k = fread(b, 1, sizeof b - 1, f); b[k] = 0; fclose(f); if (!vkpace_status(b, o)) o->vol = o->invol = 0; }
    return ok;
}
// EVOLVED: 275 item 8 â€” frame times (ms between replayed frames): the pace window's (ft_window, then emptied) and a ring of the last ones with their time (vka_frame_window: the
// overlay's worst frame and p95 over the last second)
enum { FT_W = 2048, FT_R = 256 };
static float g_ft_w[FT_W]; static int g_ft_wn;
static struct { float ms; uint64_t at; } g_ft_r[FT_R]; static unsigned g_ft_ri; static pthread_mutex_t g_ft_mu = PTHREAD_MUTEX_INITIALIZER;
static void ft_note(double ms, uint64_t at) {
    pthread_mutex_lock(&g_ft_mu);
    if (g_ft_wn < FT_W) g_ft_w[g_ft_wn++] = (float)ms;
    g_ft_r[g_ft_ri++ % FT_R].ms = (float)ms; g_ft_r[(g_ft_ri - 1) % FT_R].at = at;
    pthread_mutex_unlock(&g_ft_mu);
}
static int ft_cmp(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static double ft_pct(const float *s, int n, int p) { if (!n) return 0; int i = (int)((double)p / 100.0 * (n - 1) + 0.5); return s[i < n ? i : n - 1]; }
static void ft_window(double *p50, double *p95, double *p99, double *worst, int *n, int *o33, int *o22, int *o16) {
    static float s[FT_W];
    pthread_mutex_lock(&g_ft_mu); int k = g_ft_wn; memcpy(s, g_ft_w, sizeof(float) * (size_t)k); g_ft_wn = 0; pthread_mutex_unlock(&g_ft_mu);
    qsort(s, (size_t)k, sizeof *s, ft_cmp);
    *n = k; *p50 = ft_pct(s, k, 50); *p95 = ft_pct(s, k, 95); *p99 = ft_pct(s, k, 99); *worst = k ? s[k - 1] : 0; *o33 = *o22 = *o16 = 0;
    for (int i = 0; i < k; i++) { if (s[i] > 33.3f) (*o33)++; if (s[i] > 22.2f) (*o22)++; if (s[i] > 16.7f) (*o16)++; }
}
void vka_frame_p50(double *p50) {   // EVOLVED: 276 item 7 â€” the last second's median frame time
    float s[FT_R]; int k = 0; uint64_t now = now_ns();
    pthread_mutex_lock(&g_ft_mu);
    for (int i = 0; i < FT_R; i++) if (g_ft_r[i].at && now - g_ft_r[i].at <= 1000000000ull) s[k++] = g_ft_r[i].ms;
    pthread_mutex_unlock(&g_ft_mu);
    qsort(s, (size_t)k, sizeof *s, ft_cmp); *p50 = ft_pct(s, k, 50);
}
static double g_rec_ms_now;   // the last pace window's recording ms a frame (vka_rec_ms_now)
double vka_rec_ms_now(void) { return g_rec_ms_now; }
void vka_frame_window(double *worst, double *p95) {   // the last second's frame times (vka_fps.c overlay)
    float s[FT_R]; int k = 0; uint64_t now = now_ns();
    pthread_mutex_lock(&g_ft_mu);
    for (int i = 0; i < FT_R; i++) if (g_ft_r[i].at && now - g_ft_r[i].at <= 1000000000ull) s[k++] = g_ft_r[i].ms;
    pthread_mutex_unlock(&g_ft_mu);
    qsort(s, (size_t)k, sizeof *s, ft_cmp);
    *worst = k ? s[k - 1] : 0; *p95 = ft_pct(s, k, 95);
}
// EVOLVED: 277 item 9 â€” DM_VK_FAST_CORES (live, default 0): vk-replay pinned to the prime core and vk-enc to the fastest core of the middle cluster, by each CPU's
// cpuinfo_max_freq; 0 gives each thread back the affinity it had. The game's threads keep the cores their NPDM names. One line every pace window
static int cpu_maxf(int c) { char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c); FILE *f = fopen(p, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }
static int thread_cpu(int tid) {   // the CPU a thread last ran on (/proc/self/task/<tid>/stat, field 39)
    char p[64], b[1024]; snprintf(p, sizeof p, "/proc/self/task/%d/stat", tid); FILE *f = fopen(p, "r"); if (!f) return -1;
    size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0; char *s = strrchr(b, ')'); if (!s) return -1;
    int field = 2; for (char *q = s + 1; *q; q++) if (*q == ' ' && ++field == 39) return atoi(q + 1);
    return -1;
}
#include <sched.h>
#include <sys/syscall.h>
#include <errno.h>
// EVOLVED: 282 items 1 and 3 â€” the 281 uclamp.min (refused with EPERM on the phone) and its ADPF session of vk-replay / vk-enc are gone. In their place the busy wait
// (vka_busywait.h): DM_VK_BUSY_WAIT=0|1|2 (live; default 1 on Ocarina of Time, 0 on the others): 0 off (281), 1 automatic, 2 always. While it is on, vk-replay and vk-enc
// spin instead of sleeping where they wait for the GPU (a command buffer slot's fence, a submission fence, the flow waits between queues, the present ticket), up to
// 50 ms a wait. Decided once a frame here (on the presenting thread) from the GPU p50 of the last 60 frames against the cap's period and the replay core's clock.
// Log every pace window: "busy wait: mode M (active A % of frames); spun X ms a frame (slot S, fence F, flow W, present P); fell back to sleep after 50 ms Y times;
// replay core MHz p50 C min D"
#include "vka_busywait.h"
static _Atomic int g_bw_active; static _Atomic uint64_t g_bw_ns[VKBW_NSITE], g_bw_fell; static uint64_t g_bw_frames, g_bw_on_frames;
static vkbw_auto g_bw_auto; static unsigned g_cl_mhz[64]; static int g_cl_n; static unsigned g_cl_last;
// (283 phase 1.2: unset, Fidelity 30 spins always (2), the other presets of Ocarina of Time automatically (1))
// DEF-A A8: DM_OPT_BUSY_WAIT=1 gives another game the automatic mode (1); the Fidelity 30 spin (2) is the Zelda preset's own
static int bw_mode_env(void) { return VKA_ENV("DM_VK_BUSY_WAIT", !ZELDA_OR_OPT("BUSY_WAIT") ? 0 : 1); }   // BUILD-A item 4: fid30 automatic too (was 2: 4.9 ms a frame spun, 14.8 % of a core, no gain; RELATORIO_TOOMUCH §1.4)
// BUILD-A item 4: unset, the busy wait is off while the system accepted a graphics-pipeline ADPF session (it then follows the reported time: spinning only heats the core)
static int bw_mode(void) { const char *e = getenv("DM_VK_BUSY_WAIT"); if (!(e && *e) && g_s && g_pipe && !g_pipe_refused) return 0; return bw_mode_env(); }
// vka_dev.c / vka_exec.c / vka_worker.c / vka_present.c: whether the calling thread spins now (it is vk-replay or vk-enc and the mode is on)
int vka_bw_on(void) {
    if (!atomic_load_explicit(&g_bw_active, memory_order_relaxed)) return 0;
    int t = (int)gettid(); return t == vka_rec_tid() || t == vka_enc_tid();
}
void vka_bw_note(int site, uint64_t ns, int fell) { if (site >= 0 && site < VKBW_NSITE) atomic_fetch_add_explicit(&g_bw_ns[site], ns, memory_order_relaxed); if (fell) atomic_fetch_add_explicit(&g_bw_fell, 1, memory_order_relaxed); }
// EVOLVED: 283 phase 1.2 â€” the per-thread ADPF session of vk-replay and vk-enc (281's, restored): target half the cap's period, the replay's recording time a frame
// reported. DM_VK_THREAD_ADPF=0|1|-1 (live; default -1: the preset's: on for Low End 30 and Performance 60, off for Fidelity 30, off without a preset). Made once a run,
// the first time the policy is on; a later change of preset only turns its reports on or off (off: idle, its threads stay its own). Phase 1.3: an error making or
// updating it turns it off for the run, logged once
static uint32_t g_ts_v[512]; static int g_ts_nv;   // (284 item 1.4: the window's reported values, us)
#include "vka_tadpf.h"
static uint64_t g_ts_src[TADPF_SRC_N], g_ts_err; static int g_ts_lasterr;   // (285 item 1: reports by source, failed reports this window)
static APerformanceHintSession *g_tsess; static int g_ts_dead, g_ts_on; static int64_t g_ts_target, g_ts_rep_sum; static uint64_t g_ts_rep_n;
static const char *preset_now(void) { const char *p = getenv("DM_VK_PRESET"); return p && *p ? p : "none"; }
static int g_fid_low, g_fid_off; static uint64_t g_fid_prev; static double g_bw_gp50;   // (289 C: the Fidelity guard's count, off for the run, the last start, the window's GPU p50)
static int tadpf_fid(void) { return !strcmp(preset_now(), "fid30") && VKA_ENV("DM_VK_FID30_ADPF", 0) && !g_fid_off; }   // BUILD-A item 3: off by default (it reported 23.8 ms of a 33.0 ms span)   // (289 C: Fidelity's period mode)
static int tadpf_policy(void) {
    int v = VKA_ENV("DM_VK_THREAD_ADPF", VKA_IS_ZELDA() ? 0 : -1); if (v >= 0) return v != 0;   // 297 Z1: off by default on Zelda
    const char *p = preset_now(); return !strcmp(p, "low30") || !strcmp(p, "perf60") || tadpf_fid();
}
static void tadpf_frame(void) {
    int on = tadpf_policy() && !g_ts_dead; g_ts_on = on && g_tsess;
    if (!on || !avail()) return;
    int rt = vka_rec_tid(), et = vka_enc_tid(); if (rt <= 0) return;
    int dm_fps_cap_get(void); int cap = dm_fps_cap_get(); if (cap <= 0) cap = 30; int fid = tadpf_fid(); int64_t tg = fid ? 1000000000ll / cap : 1000000000ll / cap / 2;
    pthread_mutex_lock(&g_mu);
    if (!g_tsess) {
        int32_t t[2]; int n = 0;
        if (adpf_owner_take(rt, OWN_THREAD)) t[n++] = rt; else if (adpf_owner(rt) == OWN_MAIN) { adpf_owner_drop(OWN_MAIN); adpf_owner_take(rt, OWN_THREAD); t[n++] = rt; }
        if (et > 0 && (adpf_owner(et) == OWN_MAIN || adpf_owner(et) == OWN_NONE)) { if (adpf_owner(et) == OWN_MAIN) adpf_owner_drop(OWN_MAIN); adpf_owner_take(et, OWN_THREAD); t[n++] = et; }
        g_dirty = 1;   // (the main session made again without them first: a thread in two sessions is what the platform refuses)
        if (g_s && H.close) { H.close(g_s); g_s = NULL; }
        session_update();
        g_tsess = n ? H.create(H.get(), t, (size_t)n, tg) : NULL; g_ts_target = tg;
        adpf_log_session("per-thread (vk-replay, vk-enc)", t, n, tg, g_tsess ? "made" : "not made: off for this run");
        if (!g_tsess) { g_ts_dead = 1; adpf_owner_drop(OWN_THREAD); g_dirty = 1; session_update(); pthread_mutex_unlock(&g_mu); return; }
    }
    if (tg != g_ts_target) { g_ts_target = tg; int r = H.target(g_tsess, tg); if (r) { g_ts_dead = 1; VLOG("adpf per-thread session: updating the target returned %d: off for this run", r); } }
    // (285 item 1: a report at every present, never none: this frame's recording when the worker published a new one, else the window's (283), else the target.
    // A failed report is counted and shown, and the session keeps reporting)
    uint64_t vka_worker_frame_rec_ns(uint64_t *seq); static uint64_t seq0; uint64_t sq = 0, fr = vka_worker_frame_rec_ns(&sq);
    int64_t pw = fid ? tadpf_period(&g_fid_prev, now_ns(), tg) : 0;   // (289 C: Fidelity reports the whole frame, start to start)
    if (!g_ts_dead) { int src = TADPF_SRC_PERIOD; int64_t w = pw > 0 ? pw : tadpf_pick(fr, sq, &seq0, vka_rec_ms_now(), tg, &src); if (g_adpf_span > w) w = g_adpf_span;   /* BUILD-A item 3 */ int r = H.report(g_tsess, w);
        if (r) { g_ts_err++; g_ts_lasterr = r; }
        else { g_ts_src[src]++; g_ts_rep_sum += w; g_ts_rep_n++; if (g_ts_nv < 512) g_ts_v[g_ts_nv++] = (uint32_t)(w / 1000); } }
    g_ts_on = !g_ts_dead;
    pthread_mutex_unlock(&g_mu);
}
// ---------- EVOLVED: 284 Part 2 â€” window measurements ("[m] â€¦" lines, once a pace window; cheap counters only) ----------
// M10: the core clock of vk-replay (sampled by the worker on the thread itself, after a submission's recording: the core it runs on, not where it slept) and of the game
// thread that submits (sampled as it submits)
static unsigned g_m10[2][256]; static int g_m10_n[2]; static pthread_mutex_t g_m10_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned g_m10c[2][256]; static int g_m10c_n[2];   // (286 item 6: the core each sample ran on)
void vka_m10_sample(int who) {
    if (who == 1) { int p = atomic_load_explicit(&g_bc_pinned, memory_order_relaxed); if (p && p != (int)gettid()) return; }   // (287 item 5: the pinned thread's)
    int c = sched_getcpu(); if (c < 0) return;
    pthread_mutex_lock(&g_m10_mu); if (g_m10c_n[who] < 256) g_m10c[who][g_m10c_n[who]++] = (unsigned)c; pthread_mutex_unlock(&g_m10_mu);
    char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", c);
    FILE *f = fopen(p, "re"); unsigned long khz = 0; if (f) { if (fscanf(f, "%lu", &khz) != 1) khz = 0; fclose(f); }
    if (!khz) return;
    pthread_mutex_lock(&g_m10_mu); if (g_m10_n[who] < 256) g_m10[who][g_m10_n[who]++] = (unsigned)(khz / 1000); pthread_mutex_unlock(&g_m10_mu);
}
static void u32sort(uint32_t *a, int n) { for (int i = 1; i < n; i++) { uint32_t x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; } }
static double u32p(const uint32_t *a, int n, int pct) { return n ? (double)a[(n * pct) / 100 < n ? (n * pct) / 100 : n - 1] : 0.0; }
static void m_lines(double nf) {
    if (!VKA_DIAG) {   // 288 part F: level 0 prints the two lines the present already has the data for, and nothing else of the [m] set
        char b[700]; void vka_m_latency_line(char *b, size_t n), vka_m_frames_line(char *b, size_t n);
        vka_m_latency_line(b, sizeof b); VLOG("[m] latency: %s", b); vka_m_frames_line(b, sizeof b); VLOG("[m] frames: %s", b); return; }
    double f = nf > 0 ? nf : 1;
    {   void vka_m7_pool_line(char *b, size_t n), vka_m7_upload_line(char *b, size_t n); char b[1500];   // EVOLVED: 284-fix1 M7 (286: 1,500 for the DM_VK_POOL_FAST part)
        vka_m7_pool_line(b, sizeof b); VLOG("[m] pool: %s", b);
        vka_m7_upload_line(b, sizeof b); VLOG("[m] upload: %s", b); }
    {   void vka_cal_window(void); vka_cal_window(); }   // (284-fix1 M2: the GPU clock's offset, once a window; 288 part F: only at level 1, m_lines returns before at 0)
    {   void vka_m1_take(uint64_t *n, uint64_t *end, uint64_t *over2, uint64_t *nogpu, uint32_t *after, uint32_t *parts, int *na, uint32_t *gpu_us, int *ng);   // EVOLVED: 284-fix1 M1
        uint64_t n = 0, end = 0, o2 = 0, ng0 = 0; static uint32_t a[512], p[512], g[512]; int na = 0, ng = 0; vka_m1_take(&n, &end, &o2, &ng0, a, p, &na, g, &ng);
        double ma = 0, mp = 0, mg = 0; for (int i = 0; i < na; i++) { ma += a[i]; mp += p[i]; } for (int i = 0; i < ng; i++) mg += g[i];
        u32sort(a, na); u32sort(p, na); u32sort(g, ng);
        VLOG("[m] fencesync (OP_FENCE_SYNC records): %.2f a frame, %.0f %% at the end of their submission; parts after mean %.2f p90 %.0f; records after mean %.0f p90 %.0f; GPU ms after mean %.3f p90 %.3f, over 2 ms %llu (%llu without GPU timestamps)",
             n / f, n ? 100.0 * end / n : 0.0, na ? mp / na : 0.0, u32p(p, na, 90), na ? ma / na : 0.0, u32p(a, na, 90), ng ? mg / ng / 1e3 : 0.0, u32p(g, ng, 90) / 1e3, (unsigned long long)o2, (unsigned long long)ng0);
        void vka_m1w_line(char *b, size_t n, double frames); char wb[900]; vka_m1w_line(wb, sizeof wb, f); VLOG("[m] fencesync: %s", wb); }   // EVOLVED: 285 item 5 (the game's waits)
    {   int vka_m2_take(uint32_t s[4][512], uint32_t *wake, int *nw, uint64_t *neg); int vka_cal_info(double *dev_us);   // EVOLVED: 284-fix1 M2
        static uint32_t s[4][512], w[512]; int nw = 0; uint64_t neg = 0; int n = vka_m2_take(s, w, &nw, &neg); double m[4] = {0}, mw = 0;
        for (int k = 0; k < 4; k++) { for (int i = 0; i < n; i++) m[k] += s[k][i]; u32sort(s[k], n); } for (int i = 0; i < nw; i++) mw += w[i]; u32sort(w, nw);
        double dev = 0; int cm = vka_cal_info(&dev);
        { void vka_cal_errs(uint64_t *neg, uint64_t *far, uint64_t *rej, const char **dom); uint64_t cn = 0, cf = 0, cr = 0; const char *dom = "";   // (285 item 3)
          vka_cal_errs(&cn, &cf, &cr, &dom); VLOG("[m] gpuclock: host domain %s; conversions checked against the completions: %llu negative (over 1 ms), %llu over 1 s; calibrated pair rejected %llu times this run%s",
                                                   dom, (unsigned long long)cn, (unsigned long long)cf, (unsigned long long)cr, cr >= 3 ? " (the completions' offset from now on)" : ""); }
        extern _Atomic uint64_t nvn_m_sync_ns, nvn_m_sync_n, nvn_m_finish_ns, nvn_m_finish_n; static uint64_t s0, sn0, fi0, fn0;
        uint64_t sy = atomic_load(&nvn_m_sync_ns), sn = atomic_load(&nvn_m_sync_n), fi = atomic_load(&nvn_m_finish_ns), fn = atomic_load(&nvn_m_finish_n);
        VLOG("[m] signal: GPU end -> wait return mean %.3f p90 %.3f ms; -> post_run end mean %.3f p90 %.3f; -> g_done mean %.3f p90 %.3f; total mean %.3f p90 %.3f (%d submissions); g_done -> game woken mean %.3f p90 %.3f (%d); "
             "calibration %s, deviation %.1f us, %llu negative; game SyncWait %.2f ms a frame (%.1f waits), QueueFinish %.2f ms a frame (%.1f)",
             n ? m[0] / n / 1e3 : 0.0, u32p(s[0], n, 90) / 1e3, n ? m[1] / n / 1e3 : 0.0, u32p(s[1], n, 90) / 1e3, n ? m[2] / n / 1e3 : 0.0, u32p(s[2], n, 90) / 1e3, n ? m[3] / n / 1e3 : 0.0, u32p(s[3], n, 90) / 1e3, n,
             nw ? mw / nw / 1e3 : 0.0, u32p(w, nw, 90) / 1e3, nw, cm == 1 ? "calibrated timestamps" : cm == 2 ? "fence fallback (smallest completion deviation)" : "none yet", dev, (unsigned long long)neg,
             (sy - s0) / 1e6 / f, (sn - sn0) / f, (fi - fi0) / 1e6 / f, (fn - fn0) / f);
        s0 = sy; sn0 = sn; fi0 = fi; fn0 = fn; }
    {   void vka_m3_take(uint64_t *fence_ns, uint64_t *sub_ns, uint64_t *n, uint64_t *behind); uint64_t fw, sb, n, bh; vka_m3_take(&fw, &sb, &n, &bh);
        extern _Atomic uint64_t nvn_m_acq_ns, nvn_m_acq_sleep_ns, nvn_m_acq_pq_ns, nvn_m_acq_n; extern _Atomic int nvn_m_wintex; static uint64_t a0, sl0, pq0, an0;
        uint64_t a = atomic_load(&nvn_m_acq_ns), sl = atomic_load(&nvn_m_acq_sleep_ns), pq = atomic_load(&nvn_m_acq_pq_ns), an = atomic_load(&nvn_m_acq_n), ad = an - an0;
        VLOG("[m] present: acquire %.2f ms each (sleep_until %.2f, present_wait %.2f; %llu acquires); vk-present fence wait %.2f ms, submit %.2f ms each (%llu presents); behind the game up to %llu; window textures %d (means)",
             ad ? (a - a0) / 1e6 / ad : 0.0, ad ? (sl - sl0) / 1e6 / ad : 0.0, ad ? (pq - pq0) / 1e6 / ad : 0.0, (unsigned long long)ad, n ? fw / 1e6 / n : 0.0, n ? sb / 1e6 / n : 0.0, (unsigned long long)n, (unsigned long long)bh, atomic_load(&nvn_m_wintex));
        a0 = a; sl0 = sl; pq0 = pq; an0 = an; }
    {   void vka_m4_take(char *b, size_t n), vka_m3_disp_take(char *b, size_t n); char b[700];   // EVOLVED: 284-fix1 M4, M3
        vka_m4_take(b, sizeof b); VLOG("[m] fstep: %s", b); vka_m3_disp_take(b, sizeof b); VLOG("[m] vsync: %s", b);
        void vka_m_latency_line(char *b, size_t n), vka_m_frames_line(char *b, size_t n);   // (288 part B)
        vka_m_latency_line(b, sizeof b); VLOG("[m] latency: %s", b); vka_m_frames_line(b, sizeof b); VLOG("[m] frames: %s", b);
        void vka_m_maps_line(char *b, size_t n); vka_m_maps_line(b, sizeof b); VLOG("[m] maps: %s", b);   // (287 item 2)
        vka_m_submitters_line(b, sizeof b); VLOG("[m] submitters: %s", b);
        vka_pso_cov_line(b, sizeof b); VLOG("[m] psocov: %s", b); }   // prewarm coverage & adaptive history
    {   // EVOLVED: 285 section C â€” the new diagnostics, one line each a window (barriertime before vka_m6_take clears the sites' counts)
        char b[1400];
        void vka_m12_barriertime(char *b, size_t nb, double frames); vka_m12_barriertime(b, sizeof b, f); VLOG("[m] barriertime: %s", b);
        {   extern uint64_t vka_memu_bar_n[2], vka_memu_n_batches; static uint64_t m0[2], nb0; uint64_t mb[2]; for (int i = 0; i < 2; i++) { mb[i] = vka_memu_bar_n[i] - m0[i]; m0[i] = vka_memu_bar_n[i]; }
            uint64_t bt = vka_memu_n_batches - nb0; nb0 = vka_memu_n_batches;
            VLOG("[m] memubarrier: vka_memu_draw.inc:103 (the batch's last: mesh output to the draws) %.2f a frame (global; srcStage COMPUTE_SHADER|TRANSFER, dstStage ALL_COMMANDS; srcAccess SHADER_WRITE|TRANSFER_WRITE, "
                 "dstAccess MEMORY_READ|MEMORY_WRITE); vka_memu_draw.inc:161 (the batch's setup: full barrier, global, ALL_COMMANDS -> ALL_COMMANDS, MEMORY_WRITE -> MEMORY_READ|MEMORY_WRITE) %.2f a frame; "
                 "between steps (vka_memu_draw.inc:102: global, COMPUTE_SHADER -> COMPUTE_SHADER|DRAW_INDIRECT, SHADER_WRITE -> SHADER_READ|SHADER_WRITE|INDIRECT_COMMAND_READ) %.2f a frame",
                 mb[1] / f, bt / f, mb[0] / f); }
        void vka_m8_poolneed_line(char *b, size_t n); vka_m8_poolneed_line(b, sizeof b); VLOG("[m] poolneed: %s", b);
        void vka_m9_uploadlead_line(char *b, size_t n); vka_m9_uploadlead_line(b, sizeof b); VLOG("[m] uploadlead: %s", b);
        void vka_m10_occlusion_line(char *b, size_t n, double frames); vka_m10_occlusion_line(b, sizeof b, f); VLOG("[m] occlusion: %s", b);
        void vka_m13_segjoin_line(char *b, size_t n); vka_m13_segjoin_line(b, sizeof b); VLOG("[m] segjoin: %s", b);
        void vka_m14_presentq_line(char *b, size_t n); vka_m14_presentq_line(b, sizeof b); VLOG("[m] presentq: %s", b);
        {   void nvn_dirty_wp_take(uint64_t *n, uint64_t *ns, uint64_t *fworst, int *tid, uint64_t *tn); uint64_t wn, wns, ww, tn[8]; int tid[8]; nvn_dirty_wp_take(&wn, &wns, &ww, tid, tn);
            size_t o = (size_t)snprintf(b, sizeof b, "%llu write faults on tracked texture storage, %.2f ms in the handler, worst frame %llu; by thread:", (unsigned long long)wn, wns / 1e6, (unsigned long long)ww);
            int rt = vka_rec_tid(), et = vka_enc_tid();
            for (int i = 0; i < 8 && o < sizeof b; i++) if (tid[i] && tn[i]) o += (size_t)snprintf(b + o, sizeof b - o, " %d%s %llu", tid[i], tid[i] == rt ? " (vk-replay)" : tid[i] == et ? " (vk-enc)" : "", (unsigned long long)tn[i]);
            {   void nvn_dirty_wp_take2(uint64_t *pages, uint64_t *avoided, int *on); uint64_t pg = 0, av = 0; int on = 0; nvn_dirty_wp_take2(&pg, &av, &on);   // (286 item 7)
                if (o < sizeof b) o += (size_t)snprintf(b + o, sizeof b - o, "; pages released %llu (%.1f a fault), faults avoided (est., against the 285 run of 1 MiB each way) %llu (DM_TEX_WP_RUN=%d: a fault releases %s)",
                                                         (unsigned long long)pg, wn ? (double)pg / wn : 0.0, (unsigned long long)av, on, on ? "its texture's whole protection" : "the 285 run"); }
            VLOG("[m] wpfault: %s", b); }
        void vka_m16_adpf_line(char *b, size_t n); vka_m16_adpf_line(b, sizeof b); VLOG("[m] adpfrefuse: %s", b);
        void vka_m_repass_line(char *b, size_t n); vka_m_repass_line(b, sizeof b); VLOG("[m] repass: %s", b); }   // (286 item 9a)
    {   void vka_m6_take(char *b, size_t nb, double frames); char b[400]; vka_m6_take(b, sizeof b, f);
        VLOG("[m] barriers: full barriers %s (by site, top 6; their GPU time is in the profiled frame's report)", b); }
    {   void vka_tex_mem_now(uint64_t *lim, uint64_t *used); uint64_t vka_tex_psi_events(void); uint64_t il = 0, iu = 0; vka_tex_mem_now(&il, &iu);
        long rss = 0, avl = 0; char ln[256]; FILE *fp = fopen("/proc/self/status", "re");
        if (fp) { while (fgets(ln, sizeof ln, fp)) if (!strncmp(ln, "VmRSS:", 6)) { rss = atol(ln + 6); break; } fclose(fp); }
        if ((fp = fopen("/proc/meminfo", "re"))) { while (fgets(ln, sizeof ln, fp)) if (!strncmp(ln, "MemAvailable:", 13)) { avl = atol(ln + 13); break; } fclose(fp); }
        static uint64_t ps0; uint64_t ps = vka_tex_psi_events();
        VLOG("[m] memory: RSS %ld MiB; image cache limit %llu MiB, used %llu MiB; MemAvailable %ld MiB; PSI pressure events %llu this window (the limit's formula: the \"image cache limit\" line at start)",
             rss / 1024, (unsigned long long)(il >> 20), (unsigned long long)(iu >> 20), avl / 1024, (unsigned long long)(ps - ps0)); ps0 = ps; }
    {   uint32_t a[2][256], cc[2][256]; int n[2], nc[2]; pthread_mutex_lock(&g_m10_mu); for (int w = 0; w < 2; w++) { n[w] = g_m10_n[w]; memcpy(a[w], g_m10[w], 4u * (size_t)n[w]); g_m10_n[w] = 0;
            nc[w] = g_m10c_n[w]; memcpy(cc[w], g_m10c[w], 4u * (size_t)nc[w]); g_m10c_n[w] = 0; } pthread_mutex_unlock(&g_m10_mu);
        u32sort(a[0], n[0]); u32sort(a[1], n[1]); u32sort(cc[0], nc[0]); u32sort(cc[1], nc[1]);
        VLOG("[m] clock: vk-replay while recording p50 %.0f min %.0f MHz (%d samples, cpu p50 %.0f); game thread %d while submitting p50 %.0f min %.0f MHz (%d, cpu p50 %.0f; DM_GAME_THREAD_BIG=%d, cpus %#x)",
             u32p(a[0], n[0], 50), n[0] ? (double)a[0][0] : 0.0, n[0], nc[0] ? u32p(cc[0], nc[0], 50) : -1.0, atomic_load(&g_bc_pinned), u32p(a[1], n[1], 50), n[1] ? (double)a[1][0] : 0.0, n[1], nc[1] ? u32p(cc[1], nc[1], 50) : -1.0,
             (int)VKA_ENV("DM_GAME_THREAD_BIG", 0), g_bc_mask); }
    {   void dm_fs_window(uint64_t *bytes, uint64_t *read_ns, uint64_t *z_ns, uint64_t *big, uint64_t *big_ns, int *big_tid); uint64_t by, rn, zn, bg, bn; int bt;
        dm_fs_window(&by, &rn, &zn, &bg, &bn, &bt);
        VLOG("[m] fs: %.1f MB read, pread %.1f ms, zstd %.1f ms; largest %.1f MB in %.1f ms (thread %d%s)", by / 1048576.0, rn / 1e6, zn / 1e6, bg / 1048576.0, bn / 1e6, bt,
             bt && bt == vka_rec_tid() ? ", vk-replay" : ""); }
}
static void busy_frame(double period_s) {
    { void nvn_dirty_wp_frame(void); nvn_dirty_wp_frame(); }   // (285 item 15: the frame's burst of write faults)
    tadpf_frame();   // EVOLVED: 283 phase 1.2
    int rt = vka_rec_tid();
    static unsigned k; if (rt > 0 && !(k++ % 15)) {   // the replay core's clock
        int c = thread_cpu(rt); char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", c);
        FILE *f = c >= 0 ? fopen(p, "re") : NULL; unsigned long khz = 0; if (f) { if (fscanf(f, "%lu", &khz) != 1) khz = 0; fclose(f); }
        if (khz) { g_cl_last = (unsigned)(khz / 1000); if (g_cl_n < 64) g_cl_mhz[g_cl_n++] = g_cl_last; }
    }
    int m = bw_mode(), on = 0;
    double g[60]; int n = 0; uint64_t f = vka_frame(); double newest = 0; uint64_t newest_f = 0;
    for (uint64_t i = 2; i < 62 && i < f; i++) { double x = mtl_gpu_ms(f - i); if (x > 0) { if (!newest_f) { newest = x; newest_f = f - i; } g[n++] = x; } }
    for (int i = 1; i < n; i++) { double x = g[i]; int j = i - 1; while (j >= 0 && g[j] > x) { g[j + 1] = g[j]; j--; } g[j + 1] = x; }
    double p50 = n ? g[n / 2] : 0; g_bw_gp50 = p50;
    if (m == 2) on = 1;
    else if (m == 1) {
        int dm_fps_cap_get(void); int cap = dm_fps_cap_get(); double per = cap > 0 ? 1000.0 / cap : period_s > 0 ? period_s * 1e3 : 33.333;
        on = n ? vkbw_auto_step(&g_bw_auto, p50, per, g_cl_last, period_s * 1e3 > per + 0.5) : 0;
    }
    // EVOLVED: 282 item 11 / 283 phase 2.2 â€” DM_VK_GPUPROF_SPIKE=1 (live; default 1 on Ocarina of Time): a gameplay GPU spike gets one profile (the panel's button's path,
    // the next frame, vka_gprof.c, which logs the time of each pass and dispatch with its pipeline key). 282 fired on a loading frame (frame 1150, 231 ms). A frame is
    // not a spike when: a scene change or loading came within 60 frames (a new pipeline made, or over 4 MB of texture uploads in a frame), the frame itself uploaded
    // over 4 MB, the window's GPU mean is under 2 ms, or it is within the first 600 frames of gameplay. It fires above the window's p99 and 1.4 times its p50; at most
    // 3 a session, at least 10 s apart
    {   static uint64_t last_f, last_t, load_f, up0, pso0, gp0; static int shots; uint64_t now = now_ns();
        // (284 item 1.6: a scene change is a pipeline the recording waited for (vka_pso_waits: the frame path's waits for a pipeline being made), not one made in the
        // background, or over 16 MB of uploads in a frame; the game gives no scene-change signal the host sees)
        uint64_t mtl_upload_bytes(void); void vka_pso_waits(uint64_t *save_ns, uint64_t *pw_wait_ns); uint64_t sv = 0, pw = 0; vka_pso_waits(&sv, &pw);
        uint64_t up = mtl_upload_bytes(), pm = pw, upf = up - up0; up0 = up;
        if (upf > (16ull << 20) || pm > pso0 + 1000000ull) load_f = f; pso0 = pm;
        if (!gp0 && n >= 30) gp0 = f;   // (gameplay counted from the first full window)
        double mean = 0; for (int i = 0; i < n; i++) mean += g[i]; mean = n ? mean / n : 0;
        double p99 = n ? g[(n * 99) / 100 < n ? (n * 99) / 100 : n - 1] : 0;
        int spike = newest_f != last_f && newest > 20.0 && newest > 1.4 * p50 && newest >= p99;
        const char *why = !spike ? NULL : f < load_f + 60 ? "a scene change or loading within 60 frames" : upf > (16ull << 20) ? "over 16 MB of uploads in the frame"
                        : mean < 2.0 ? "the window's GPU mean under 2 ms" : !gp0 || f < gp0 + 600 ? "the first 600 frames of gameplay" : NULL;
        if (spike && VKA_ENV("DM_VK_GPUPROF_SPIKE", ZELDA_OR_OPT("GPUPROF_SPIKE"))   /* DEF-A A8: DM_OPT_GPUPROF_SPIKE */) {
            if (why) { static int nskip; if (nskip++ < 8) VLOG("gpu prof spike: frame %llu GPU %.1f ms (p50 %.1f) not captured: %s", (unsigned long long)newest_f, newest, p50, why); }
            else if (shots < diag_spike_max(vka_diag_level, getenv("DM_VK_GPUPROF_SPIKE") != NULL) && (!last_t || now - last_t >= 10000000000ull)) {   // (288 part F: level 1, unlimited at 2)
                void vka_gpuprof_request(void); vka_gpuprof_request(); shots++; last_t = now;
                VLOG("gpu prof spike: frame %llu GPU %.1f ms (p50 %.1f, p99 %.1f); capture %d of 3 this session", (unsigned long long)newest_f, newest, p50, p99, shots);
            }
        }
        last_f = newest_f;
    }
    atomic_store_explicit(&g_bw_active, on, memory_order_relaxed);
    g_bw_frames++; if (on) g_bw_on_frames++;
}
static void busy_line(double frames) {
    unsigned a[64]; int n = g_cl_n; memcpy(a, g_cl_mhz, sizeof(unsigned) * (size_t)n); g_cl_n = 0;
    for (int i = 1; i < n; i++) { unsigned x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    static uint64_t s0[VKBW_NSITE], f0; uint64_t s[VKBW_NSITE], t = 0; for (int i = 0; i < VKBW_NSITE; i++) { s[i] = atomic_load(&g_bw_ns[i]) - s0[i]; s0[i] += s[i]; t += s[i]; }
    uint64_t fell = atomic_load(&g_bw_fell) - f0; f0 += fell; double nf = frames > 0 ? frames : 1;
    int m = bw_mode();
    // EVOLVED: 287 item 8 â€” the spin as a share of one core over the window, and the hottest thermal zone at the window's start (the last end) and end
    static uint64_t bw_t0; static int bw_c0 = -1000; uint64_t bw_now = now_ns(); double win_ms = bw_t0 ? (bw_now - bw_t0) / 1e6 : 0; bw_t0 = bw_now;
    int temp = -1000; if (VKA_DIAG) for (int z = 0; z < 64; z++) { char p[80]; snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/temp", z); FILE *f = fopen(p, "re"); if (!f) { if (z > 8) break; continue; } long v; if (fscanf(f, "%ld", &v) == 1 && v / 1000 > temp && v < 200000) temp = (int)(v / 1000); fclose(f); }
    VLOG("busy wait: mode %d%s (active %.0f %% of frames); spun %.2f ms a frame (slot %.2f, fence %.2f, flow %.2f, present %.2f), %.1f %% of one core over the window; fell back to sleep after 50 ms %llu times; replay core MHz p50 %u min %u; hottest thermal zone %d C at the start, %d C at the end",
         m, m == 0 ? " (off: DM_VK_BUSY_WAIT=0)" : m == 1 ? " (automatic)" : " (always)", g_bw_frames ? 100.0 * g_bw_on_frames / g_bw_frames : 0.0, t / 1e6 / nf, s[0] / 1e6 / nf, s[1] / 1e6 / nf, s[2] / 1e6 / nf, s[3] / 1e6 / nf,
         win_ms > 0 ? 100.0 * (t / 1e6) / win_ms : 0.0, (unsigned long long)fell, n ? a[n / 2] : 0, n ? a[0] : 0, bw_c0 > -1000 ? bw_c0 : temp, temp);
    bw_c0 = temp;
    g_bw_frames = g_bw_on_frames = 0;
    // EVOLVED: 283 phase 1.3 â€” the per-thread session in the same window line
    {   uint32_t a[512]; int n = g_ts_nv; memcpy(a, g_ts_v, sizeof(uint32_t) * (size_t)n); g_ts_nv = 0;
        for (int i = 1; i < n; i++) { uint32_t x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
        if (!strcmp(preset_now(), "fid30") && VKA_ENV("DM_VK_FID30_ADPF", 1) && !g_fid_off && g_ts_on && tadpf_fid_guard(&g_fid_low, g_cl_last, vka_rec_ms_now(), g_bw_gp50)) {   // (289 C)
            g_fid_off = 1; VLOG("[RED] tadpf: Fidelity 30 per-thread session off for this run: replay core at %u MHz (under 3 GHz) in 2 gameplay windows in a row with the session on (recording %.1f ms, GPU p50 %.1f ms)", g_cl_last, vka_rec_ms_now(), g_bw_gp50); }
        VLOG("tadpf=%s (preset %s, DM_VK_THREAD_ADPF=%d%s); source %s; target %.2f ms; reports by source: frame %llu, window %llu, target %llu, period %llu; send errors %llu (last %d); reported: mean %.2f, p90 %.2f, min %.2f ms (%d reports); replay core MHz now %u", g_ts_on ? "on" : "off", preset_now(),
             (int)VKA_ENV("DM_VK_THREAD_ADPF", VKA_IS_ZELDA() ? 0 : -1), g_ts_dead ? ", failed this run" : !g_tsess ? ", not made" : "",
             tadpf_fid() ? "Fidelity 30: the whole frame period, start to start (DM_VK_FID30_ADPF=1)" : g_fid_off ? "off by the Fidelity clock guard" : "recording time (288)", g_ts_target / 1e6,
             (unsigned long long)g_ts_src[0], (unsigned long long)g_ts_src[1], (unsigned long long)g_ts_src[2], (unsigned long long)g_ts_src[3],
             (unsigned long long)g_ts_err, g_ts_lasterr, g_ts_rep_n ? g_ts_rep_sum / 1e6 / (double)g_ts_rep_n : 0.0,
             n ? a[(n * 9) / 10 < n ? (n * 9) / 10 : n - 1] / 1e3 : 0.0, n ? a[0] / 1e3 : 0.0, (int)g_ts_rep_n, g_cl_last); }
    g_ts_rep_sum = 0; g_ts_rep_n = 0; memset(g_ts_src, 0, sizeof g_ts_src); g_ts_err = 0;
}
// EVOLVED: 286 â€” the middle cluster's last core (as fast_cores picks it: the second-highest cpuinfo_max_freq), for the vk-preup thread (vka_preup.inc); -1 not known
int vka_cpu_mid(void) {
    static int mid = -2;
    if (mid == -2) { int bf = -1, mf = -1, prime = -1; mid = -1;
        for (int c = 0; c < 16; c++) { int v = cpu_maxf(c); if (v > bf) { bf = v; prime = c; } }
        for (int c = 0; c < 16; c++) { int v = cpu_maxf(c); if (c != prime && v < bf && v > mf) mf = v; }
        for (int c = 15; c >= 0 && mf > 0; c--) if (cpu_maxf(c) == mf) { mid = c; break; } }
    return mid;
}
static uint32_t g_bg_mask;
static void bg_mask_init(void) {
    int mf[32], nmf = 0;
    for (int c = 0; c < 32; c++) { mf[c] = cpu_maxf(c); if (mf[c] > 0) nmf = c + 1; }
    g_bg_mask = bc_bg_mask(mf, nmf);
    if (g_bg_mask) VLOG("compiler bg cores (DM_VK_COMPILER_BG_CORES=1): background compilers pinned to non-prime cpus %#x", g_bg_mask);
}
void vka_cpu_pin_bg(void) {
    if (!VKA_ENV("DM_VK_COMPILER_BG_CORES", 1)) return;
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, bg_mask_init);
    if (g_bg_mask) aff_set_mask(0, g_bg_mask);
}
static void fast_cores(int rt, int et, double rms, double rw, double ems, double ew) {
    static int prime = -2, mid = -1, on_was; static cpu_set_t r_old, e_old; static int r_saved, e_saved, r_tid, e_tid;
    if (prime == -2) {
        int best = -1, bf = -1, mf = -1; prime = -1;
        for (int c = 0; c < 16; c++) { int v = cpu_maxf(c); if (v > bf) { bf = v; best = c; } }
        prime = best;
        for (int c = 0; c < 16; c++) { int v = cpu_maxf(c); if (c != prime && v < bf && v > mf) { mf = v; mid = c; } }
        for (int c = 15; c >= 0; c--) { int v = cpu_maxf(c); if (c != prime && v == mf) { mid = c; break; } }   // (the cluster's last core: the one its scheduler leaves for big work)
    }
    int on = VKA_ENV("DM_VK_FAST_CORES", 0) != 0 && prime >= 0;
    if (on) {
        if (rt > 0 && rt != r_tid) { r_saved = !sched_getaffinity(rt, sizeof r_old, &r_old); r_tid = rt; }
        if (et > 0 && et != e_tid) { e_saved = !sched_getaffinity(et, sizeof e_old, &e_old); e_tid = et; }
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(prime, &s); if (rt > 0) sched_setaffinity(rt, sizeof s, &s);
        if (mid >= 0 && et > 0) { CPU_ZERO(&s); CPU_SET(mid, &s); sched_setaffinity(et, sizeof s, &s); }
    } else if (on_was) {
        if (r_saved && r_tid > 0) sched_setaffinity(r_tid, sizeof r_old, &r_old);
        if (e_saved && e_tid > 0) sched_setaffinity(e_tid, sizeof e_old, &e_old);
        r_tid = e_tid = 0;
    }
    on_was = on;
    VLOG("fast cores: %s; vk-replay on cpu %d (%.1f ms a frame, waited for a core %.1f), vk-enc on cpu %d (%.1f ms a frame, waited for a core %.1f); prime cpu %d, middle cpu %d (DM_VK_FAST_CORES)",
         on ? "on" : "off", rt > 0 ? thread_cpu(rt) : -1, rms, rw, et > 0 ? thread_cpu(et) : -1, ems, ew, prime, mid);
}
static void pace_cost(uint64_t f, double nf, uint64_t draws, double rec_ms) {
    static int rtid, etid; static vkpace_thr r0, e0; static uint64_t b0, p0, c0, ce0, cu0, cs0, ql0, qc0, qn0, qh0[4], sl0, jn0, ji0;
    uint64_t bg, pr, cm, ce, cu, cs, ql, qc, qn, qh[4], sl, jn, ji; vka_qhold_stats(qh); vka_exec_phases(&bg, &pr, &cm); vka_exec_commit_parts(&ce, &cu, &cs); vka_submit_stats(&ql, &qc, &qn);
    vka_exec_begin_parts(&sl, &jn); vka_mem_join_stats(&ji);
    int rt = vka_rec_tid(), et = vka_enc_tid(); vkpace_thr r1 = {0}, e1 = {0};
    int rok = pace_thr(rt, &r1), eok = pace_thr(et, &e1);
    int rfirst = rt != rtid, efirst = et != etid;   // (a new thread: its counters from the next window)
    vkpace_thr rd = vkpace_thr_delta(&r0, &r1), ed = vkpace_thr_delta(&e0, &e1);
    char dp[700], ep[400]; double dus = 0; vka_draw_pace(dp, sizeof dp, &dus); vka_enc_pace(ep, sizeof ep, nf);
    { void vka_draw_cache_line(double draw_us); vka_draw_cache_line(dus); }   // EVOLVED: 280 item 9
    double dms = nf ? dus * (double)draws / nf / 1e3 : 0, pms = nf ? (pr - p0) / 1e6 / nf : 0, bms = nf ? (bg - b0) / 1e6 / nf - pms : 0, cms = nf ? (cm - c0) / 1e6 / nf : 0;
    double sms = nf ? (sl - sl0) / 1e6 / nf : 0, jms = nf ? (jn - jn0) / 1e6 / nf : 0, ims = nf ? (ji - ji0) / 1e6 / nf : 0;
    char rs[160], es[160];
    if (rok && !rfirst && nf) snprintf(rs, sizeof rs, "on a core %.1f ms, waited for a core %.1f ms, %.0f blocked / %.0f preempted switches", rd.run_ns / 1e6 / nf, rd.wait_ns / 1e6 / nf, rd.vol / nf, rd.invol / nf);
    else snprintf(rs, sizeof rs, "%s", rok ? "from the next line" : "not readable");
    if (eok && !efirst && nf) snprintf(es, sizeof es, "on a core %.1f ms, waited for a core %.1f ms, %.0f blocked / %.0f preempted switches", ed.run_ns / 1e6 / nf, ed.wait_ns / 1e6 / nf, ed.vol / nf, ed.invol / nf);
    else snprintf(es, sizeof es, "%s", eok ? "from the next line" : et ? "not readable" : "off");
    if (nf) VLOG("pace cost up to frame %llu, a frame: recording %.1f ms = draws %.1f + texture prepare %.1f + submission start %.1f (waiting for a command buffer slot's GPU work %.1f, segment joins %.1f (queue idle %.1f), the rest %.1f) + commit %.1f (encoder drain %.1f, uploads %.1f, queue submit %.1f) + other records %.1f; all queue submits %.1f a frame: their lock %.1f ms, the driver %.1f ms; the lock held by the present %.1f ms (its submit %.1f, vkQueuePresentKHR %.1f) and the GPU clock floor %.1f; replay thread %s; encoder %s; "
                 "encoder calls ms (count): %s; %s", (unsigned long long)f, rec_ms, dms, pms, bms, sms, jms, ims, bms - sms - jms, cms, (ce - ce0) / 1e6 / nf, (cu - cu0) / 1e6 / nf, (cs - cs0) / 1e6 / nf,
                 rec_ms - dms - pms - bms - cms, (qn - qn0) / nf, (ql - ql0) / 1e6 / nf, (qc - qc0) / 1e6 / nf,
                 (qh[0] - qh0[0] + qh[1] - qh0[1]) / 1e6 / nf, (qh[0] - qh0[0]) / 1e6 / nf, (qh[1] - qh0[1]) / 1e6 / nf, (qh[2] - qh0[2]) / 1e6 / nf, rs, es, ep[0] ? ep : "none", dp[0] ? dp : "no draws timed");
    { void vka_rec_profile(char *b, size_t n, double frames); char rp[600]; vka_rec_profile(rp, sizeof rp, nf); if (nf) VLOG("pace cost up to frame %llu: %s", (unsigned long long)f, rp); }   // EVOLVED: 273 â€” Â§7.2
    fast_cores(rt, et, rok && !rfirst && nf ? rd.run_ns / 1e6 / nf : -1, rok && !rfirst && nf ? rd.wait_ns / 1e6 / nf : -1, eok && !efirst && nf ? ed.run_ns / 1e6 / nf : -1, eok && !efirst && nf ? ed.wait_ns / 1e6 / nf : -1);   // EVOLVED: 277 item 9
    rtid = rt; etid = et; if (rok) r0 = r1; if (eok) e0 = e1; b0 = bg; p0 = pr; c0 = cm; sl0 = sl; jn0 = jn; ji0 = ji; ce0 = ce; cu0 = cu; cs0 = cs; ql0 = ql; qc0 = qc; qn0 = qn; for (int i = 0; i < 4; i++) qh0[i] = qh[i];
}
// EVOLVED: 271 â€” "mesh compute; driver Qualcomm Technologies Inc. Adreno Vulkan Driver 0x80320040; hold 2 vsyncs; GPU p50/p95 18.2/22.0 ms (300 frames); thermal 1":
// the mesh route in effect (vka_dev.c), the driver as reported, the frame step's hold (hle_nvn.c; 0 = not decided, - = not in this host), the GPU busy time's median and
// 95th percentile over the last pace window (DM_VK_PACE_LOG; "none" before the first one or with it off) and the thermal status (-1 not available)
const char *vka_measure_driver(void); const char *vka_mesh_route(void); int nvn_fstep_hold_now(void) __attribute__((weak));
static _Atomic uint32_t g_meas_gpu50, g_meas_gpu95, g_meas_n;   // Âµs, Âµs, samples
static void measure_line(char *b, size_t n, int thermal) {
    char hold[24], gpu[64]; uint32_t k = atomic_load(&g_meas_n);
    if (nvn_fstep_hold_now) snprintf(hold, sizeof hold, "%d vsyncs", nvn_fstep_hold_now()); else snprintf(hold, sizeof hold, "-");
    if (k) snprintf(gpu, sizeof gpu, "%.1f/%.1f ms (%u frames)", atomic_load(&g_meas_gpu50) / 1000.0, atomic_load(&g_meas_gpu95) / 1000.0, k); else snprintf(gpu, sizeof gpu, "none");
    char gmhz[48], cmhz[160]; pace_gpu(gmhz, sizeof gmhz); pace_cpu(cmhz, sizeof cmhz);   // EVOLVED: 273 â€” the clocks now / their cap (the overlay's thermal reading)
    // EVOLVED: 275 item 8 â€” the last second's worst frame and p95 (vka_frame_window), the occlusion queries a frame (vka_exec.c)
    double vka_oq_per_frame(void); double fw = 0, fp = 0, f50 = 0; vka_frame_window(&fw, &fp); vka_frame_p50(&f50);
    int vka_oq_mode_now(void);   // EVOLVED: 277 item 1 â€” the queries counted a frame and the mode
    char oq[80]; snprintf(oq, sizeof oq, "%.0f/frame (mode %d)", vka_oq_per_frame(), vka_oq_mode_now());
    // EVOLVED: 276 item 7 â€” one overlay block: the frame p50/worst, GPU p50/p95, recording ms, OQ, thermal, clocks, RAM, mesh route and driver (MeasureText orders them)
    double vka_rec_ms_now(void); long rss = 0; { FILE *sf = fopen("/proc/self/statm", "r"); long a = 0, r = 0; if (sf) { if (fscanf(sf, "%ld %ld", &a, &r) == 2) rss = r * (sysconf(_SC_PAGESIZE) / 1024) / 1024; fclose(sf); } }
    snprintf(b, n, "mesh %s; driver %s; hold %s; GPU p50/p95 %s; frame p50/worst %.1f/%.1f ms; frame worst/p95 %.1f/%.1f ms; recording %.1f ms; occlusion %s; thermal %d; GPU MHz %s; CPU MHz %s; RAM %ld MB",
             vka_mesh_route(), vka_measure_driver(), hold, gpu, f50, fw, fw, fp, vka_rec_ms_now(), oq, thermal, gmhz, cmhz, rss);
}
static double g_gpu_p90;
double vka_gpu_p90_ms(void) { return g_gpu_p90; }
static void pace_tick(double period_s) {
    static vkpace P; static uint64_t sampled;
    int ms = VKA_ENV("DM_VK_PACE_LOG", 5000); if (ms <= 0) return;
    uint64_t now = now_ns(), f = vka_frame(), draws = 0, rec = 0, cpu = vka_worker_sub_cpu(); mtl_stats(NULL, &draws); vka_worker_waits(NULL, &rec);
    if (!P.t0) { vkpace_reset(&P, now, f, draws, rec, cpu); sampled = f > 10 ? f - 10 : 0; return; }   // (sampled <= f - 10 from here on: the catch-up below cannot wrap)
    vkpace_frame(&P, period_s);
    {   // EVOLVED: 275 item 8 â€” frame times: the window's for the log, the last second's for the overlay (vka_frame_window)
        static uint64_t last_ns, last_f;
        if (last_ns && f != last_f) { double ms_ = (now - last_ns) / 1e6 / (double)(f - last_f); for (uint64_t g = last_f; g < f && g - last_f < 8; g++) ft_note(ms_, now); }
        if (f != last_f) { last_ns = now; last_f = f; }
    }
    if (f > 10 + 64 && f - 10 - sampled > 64) sampled = f - 10 - 64;   // (the rings keep 64 frames)
    for (uint64_t g = sampled + 1; f > 10 && g <= f - 10; g++) { double sp = vka_floor_span_of(g) / 1e6; vkpace_gpu(&P, mtl_gpu_ms(g), sp); }   // GPU times come in a few frames late
    if (f > 10 && f - 10 > sampled) sampled = f - 10;
    if (now - P.t0 < (uint64_t)ms * 1000000ull) return;
    double s = (now - P.t0) / 1e9, nf = f > P.f0 ? (double)(f - P.f0) : 0;
    char itv[96], cpus[160], gpus[48]; vkpace_intervals(&P, itv, sizeof itv); pace_cpu(cpus, sizeof cpus); pace_gpu(gpus, sizeof gpus);
    int fl = -1, flr = 0; const char *fk = vka_floor_state(&fl, &flr); int wfps = 0; double hz = 0; vka_present_rates(&wfps, &hz);
    float head; int th = pace_thermal(&head);
    int pct = H.report2 && H.wd_create && H.wd_gpu && VKA_ENV("DM_VK_ADPF_GPU", 1) ? span_pct() : 0;
    pthread_mutex_lock(&g_mu); int have = g_state > 0 && g_s; int64_t tg = g_target; pthread_mutex_unlock(&g_mu);   // (other threads join the session under g_mu)
    char adpf[64]; if (!have) snprintf(adpf, sizeof adpf, "no session"); else if (pct) snprintf(adpf, sizeof adpf, "span against %.1f ms", tg / 1e6); else snprintf(adpf, sizeof adpf, "present period against %.1f ms", tg / 1e6);
    char flb[48]; if (fl < 0) snprintf(flb, sizeof flb, "%s", fk); else snprintf(flb, sizeof flb, "%s %d %% (%d)", fk, fl, flr);
    VLOG("pace up to frame %llu (%.1f s): interval %s; %.1f fps; GPU busy p50/p90 %.1f/%.1f ms, recording start to GPU end p50/p90 %.1f/%.1f ms; replay recording %.1f ms a frame (its CPU %.1f), %.0f draws; "
         "GPU clock floor %s; ADPF %s; window %d fps, panel %.2f Hz; thermal %d, headroom %.2f; CPU MHz %s; GPU MHz %s",
         (unsigned long long)f, s, itv, nf / s, vkpace_pct(P.gpu_us, P.ng, 50), vkpace_pct(P.gpu_us, P.ng, 90), vkpace_pct(P.span_us, P.ns, 50), vkpace_pct(P.span_us, P.ns, 90),
         nf ? (rec - P.rec0) / 1e6 / nf : 0.0, nf ? (cpu - P.cpu0) / 1e6 / nf : 0.0, nf ? (draws - P.draws0) / nf : 0.0, flb, adpf, wfps, hz, th, (double)head, cpus, gpus);
    pace_cost(f, nf, draws - P.draws0, nf ? (rec - P.rec0) / 1e6 / nf : 0.0);
    g_gpu_p90 = vkpace_pct(P.gpu_us, P.ng, 90);   // BUILD-A item 1: the 30 caps' reserve (vka_pacing_gate) reads the last window's GPU p90
    g_rec_ms_now = nf ? (rec - P.rec0) / 1e6 / nf : 0.0;   // (276: the overlay's CPU recording ms)
    {   // EVOLVED: 277 item 2 â€” frames in flight, the overlap of recording and GPU, the frame step's absorbed and held frames (hle_nvn.c), every pace window
        void nvn_fif_counts(uint64_t *, uint64_t *, int *) __attribute__((weak)); void nvn_fif_held_why(uint64_t *, uint64_t *, uint64_t *) __attribute__((weak));
        static uint64_t a0, h0, g0, r0, p0; uint64_t a = 0, h = 0, hg = 0, hr = 0, hp = 0; int cap = 0;
        if (nvn_fif_counts) nvn_fif_counts(&a, &h, &cap);
        if (nvn_fif_held_why) nvn_fif_held_why(&hg, &hr, &hp);
        // (278 item 3: "held 3 vsyncs" is a frame held longer than the cap's vsyncs â€” 3 at the 30 cap, 2 at the 60 â€” split by why)
        VLOG("frames in flight: %d (cap %d); overlap: recording start to GPU end p50 %.1f ms, recording %.1f, GPU %.1f; late frames absorbed %llu; held 3 vsyncs %llu (late GPU %llu, late recording %llu, pacer %llu)",
             vka_frames_in_flight(), cap, vkpace_pct(P.span_us, P.ns, 50), g_rec_ms_now, vkpace_pct(P.gpu_us, P.ng, 50), (unsigned long long)(a - a0), (unsigned long long)(h - h0),
             (unsigned long long)(hg - g0), (unsigned long long)(hr - r0), (unsigned long long)(hp - p0));
        a0 = a; h0 = h; g0 = hg; r0 = hr; p0 = hp;
        // EVOLVED: 277 item 8 â€” the ADPF target, the work reported, the CPU clock caps (prime and middle clusters: pace_cpu's "now/cap" pairs, the last two)
        char cc[160]; pace_cpu(cc, sizeof cc); char *last = strrchr(cc, ' '), mid[40] = "-";
        if (last) { *last = 0; char *pm = strrchr(cc, ' '); snprintf(mid, sizeof mid, "%s", pm ? pm + 1 : cc); *last = ' '; }
        VLOG("adpf: target %.2f ms, reported %.2f ms (span %.2f; cpu %.2f, gpu %.2f); session %s (threads %d, refused %d%s%s); CPU caps prime %s mid %s%s", g_target / 1e6, g_adpf_work / 1e6, g_adpf_span / 1e6,
             g_adpf_cpu / 1e6, g_adpf_gpu / 1e6, !g_s ? "none" : g_pipe ? "graphics-pipeline" : "plain", g_pipe ? g_pipe_threads : g_nt, g_pipe ? g_pipe_refused : 0, g_pipe_why[0] ? ": " : "", g_pipe_why,
             last ? last + 1 : cc, mid, g_s ? "" : " (no ADPF session)");
        // EVOLVED: 280 items 8 and 10
        int vka_floor_mode_set(void), vka_floor_by_cap(void), vka_floor_on(void), dm_fps_cap_get(void);
        static const char *const fmn[3] = {"auto", "always on", "always off"}; int fm = vka_floor_mode_set(); if (fm < 0 || fm > 2) fm = 1;
        VLOG("gpu floor: mode %s (cap %d): floor %s; GPU MHz p50 %u", fmn[fm], dm_fps_cap_get(), vka_floor_on() ? "on" : vka_floor_by_cap() ? "off (DM_VK_GPU_FLOOR=0 or no floor path)" : "off", gpu_mhz_p50());
        if (strcmp(DM_GAME_ID, "0400486024DEC000")) VLOG("auto distance: off (Ocarina of Time only)");
        else if (!VKA_ENV("DM_OOT_AUTO_DISTANCE", 0)) VLOG("auto distance: off (DM_OOT_AUTO_DISTANCE=0), current %d", g_ad_cur);
        else VLOG("auto distance: on, current %d (chosen %d), steps down %d up %d this window%s", g_ad_cur, g_ad_chosen, g_ad_down, g_ad_up, g_ad_chosen < 80 ? " (no draw distance chosen: nothing to step)" : "");
        g_ad_down = g_ad_up = 0;
        busy_line(nf);   // EVOLVED: 282 item 1
        m_lines(nf);   // EVOLVED: 284 Part 2
        {   // EVOLVED: 281 item 6 / 282 item 10 â€” the RSS (smaps_rollup) split by the host's own counters, and the release under pressure
            void vka_tex_mem_now(uint64_t *lim, uint64_t *used); uint64_t vka_static_bytes(void), vka_scratch_bytes(uint32_t *), vka_mem_placed_bytes(uint64_t *), vka_pso_cache_bytes(void);
            uint64_t il = 0, iu = 0; vka_tex_mem_now(&il, &iu);
            // (288 part A: the RSS from /proc/self/statm, the mm counters: no walk of the mappings; smaps_rollup only as vka_procread.h allows)
            long rss = 0, avl = 0; char ln[256]; FILE *f = fopen("/proc/self/statm", "re");
            if (f) { long a = 0, r = 0; if (fscanf(f, "%ld %ld", &a, &r) == 2) rss = r * (sysconf(_SC_PAGESIZE) / 1024); fclose(f); }
            if (!rss && (f = fopen("/proc/self/status", "re"))) { while (fgets(ln, sizeof ln, f)) if (!strncmp(ln, "VmRSS:", 6)) { rss = atol(ln + 6); break; } fclose(f); }
            if ((f = fopen("/proc/meminfo", "re"))) { while (fgets(ln, sizeof ln, f)) if (!strncmp(ln, "MemAvailable:", 13)) { avl = atol(ln + 13); break; } fclose(f); }
            struct mallinfo mi = mallinfo();
            double R = rss / 1024.0, G = vka_mem_placed_bytes(NULL) / 1048576.0, A = vka_static_bytes() / 1048576.0, S = vka_scratch_bytes(NULL) / 1048576.0, I = iu / 1048576.0,
                   P = vka_pso_cache_bytes() / 1048576.0, B = 0, N = (double)(size_t)mi.uordblks / 1048576.0, O = R - G - A - S - I - P - B - N;
            int lv = VKA_ENV("DM_VK_MEM_LEVEL", 0);
            {   // EVOLVED: 287 item 8 â€” the whole RSS: the 286 parts plus the pool reserve and the pre-uploads, and /proc/self/smaps_rollup's split of what is left (anonymous,
                // file-backed, shared: the Vulkan driver's maps are shared / device memory) with the rest shown as not identified. Read once a pace window, on this thread
                uint64_t vka_mem_reserve_bytes(void), vka_tex_preup_bytes(void); double Rv = vka_mem_reserve_bytes() / 1048576.0, Pu = vka_tex_preup_bytes() / 1048576.0;
                static long an = 0, fi = 0, sh = 0; static int split_first; static uint64_t split_last; FILE *fr = NULL;
                if (pr_split_due(VKA_ENV("DM_VK_MEM_DIAG", 0), split_first, now_ns(), split_last)) { split_first = 1; split_last = now_ns(); an = fi = sh = 0; fr = fopen("/proc/self/smaps_rollup", "re"); }   // (288 part A: once, then DM_VK_MEM_DIAG=1 at most every 60 s)
                if (fr) { while (fgets(ln, sizeof ln, fr)) { if (!strncmp(ln, "Pss_Anon:", 9)) an = atol(ln + 9); else if (!strncmp(ln, "Pss_File:", 9)) fi = atol(ln + 9); else if (!strncmp(ln, "Pss_Shmem:", 10)) sh = atol(ln + 10); } fclose(fr); }
                double U = R - G - A - S - I - P - B - N - Rv - Pu;
                if (VKA_DIAG) VLOG("memory: level %s; RSS %.0f MiB = guest (placed pools) %.0f + arenas %.0f + staging %.0f + images %.0f + pipelines %.0f + vk buffers %.0f + native heap %.0f + pool reserve %.0f + pre-uploads %.0f + not identified %.0f "
                     "(smaps_rollup: anonymous %.0f, file %.0f, shared / driver maps %.0f MiB; the guest's unplaced RAM is anonymous); MemAvailable %ld MiB (image cache limit %llu MiB)",
                     lv >= 1 ? "Low End" : "Normal", R, G, A, S, I, P, B, N, Rv, Pu, U, an / 1024.0, fi / 1024.0, sh / 1024.0, avl / 1024, (unsigned long long)(il >> 20)); (void)O; }
            // (guest: the game's RAM placed as Vulkan memory; arenas: the static blocks; staging: the per-submission scratch, uploads included; images: the image cache;
            // pipelines: the pipeline cache's last saved size; vk buffers: counted in guest and arenas, none of their own; other: the rest of the RSS, the driver's own maps among it)
            if (avl && avl / 1024 < 1024) {   // under 1,024 MiB available: recreatable caches given back
                void vka_tex_mem_pressure(int on); vka_tex_mem_pressure(1);
                void vka_mem_reuse_trim(void); vka_mem_reuse_trim();
                void vka_mem_reserve_drain(void); vka_mem_reserve_drain();   // (287 item 6a)   // (286 item 1a: kept pool memory freed)
                long before = rss; mallopt(M_PURGE, 0);
                if ((f = fopen("/proc/self/status", "re"))) { while (fgets(ln, sizeof ln, f)) if (!strncmp(ln, "VmRSS:", 6)) { rss = atol(ln + 6); break; } fclose(f); }
                VLOG("memory: pressure, released %ld MiB (native heap purged; the image cache held at three quarters of its use until MemAvailable is back over 1,024 MiB)", before > rss ? (before - rss) / 1024 : 0);
            } else { void vka_tex_mem_pressure(int on); vka_tex_mem_pressure(0); }
        }
    }
    {   // EVOLVED: 275 items 2 and 8 â€” parts per frame (DM_VK_CHUNK / DM_VK_CHUNK_PASS 200) and the window's frame times
        uint64_t vka_parts_cut(void); static uint64_t pc0, qn0; uint64_t pc = vka_parts_cut(), ql, qc, qn; vka_submit_stats(&ql, &qc, &qn);
        if (nf) VLOG("pace parts up to frame %llu: parts per frame: %.1f (%.1f cut by the draw count)", (unsigned long long)f, (qn - qn0) / nf, (pc - pc0) / nf);
        pc0 = pc; qn0 = qn;
        double p50, p95, p99, worst; int n, o33, o22, o16; ft_window(&p50, &p95, &p99, &worst, &n, &o33, &o22, &o16);
        if (n) VLOG("frame times up to frame %llu: p50 %.1f ms, p95 %.1f, p99 %.1f, worst %.1f; %d of %d frames over 33.3 ms, %d over 22.2 ms, %d over 16.7 ms", (unsigned long long)f, p50, p95, p99, worst, o33, n, o22, o16);
    }
    {   // EVOLVED: 271 â€” the measurement line: what an A/B on the phone has to state with each frame-time sample (docs/evolved/271-report.md "Measuring")
        double g50 = vkpace_pct(P.gpu_us, P.ng, 50), g95 = vkpace_pct(P.gpu_us, P.ng, 95);
        atomic_store(&g_meas_gpu50, (uint32_t)(g50 * 1000)); atomic_store(&g_meas_gpu95, (uint32_t)(g95 * 1000)); atomic_store(&g_meas_n, (uint32_t)P.ng);
        char m[640]; measure_line(m, sizeof m, th);
        VLOG("pace route up to frame %llu: %s", (unsigned long long)f, m);
        { void vka_vrs_pipe_line(char *b, size_t n); char vb[200]; vka_vrs_pipe_line(vb, sizeof vb); if (vb[0]) VLOG("%s", vb); }   // EVOLVED: 273 (VRS coverage)
    }
    { void vka_kgsl_perf(uint64_t, double); vka_kgsl_perf(f, nf); }   // DM_VK_KGSL_PERF: the GPU's performance counters a frame over the same window (vka_dev.c)
    vkpace_reset(&P, now, f, draws, rec, cpu);
}
// EVOLVED: 273 â€” what the game really drew, for the launcher's measured labels and its requested-against-measured check (Native.displayStatus):
// "crop <w>x<h> scene <w>x<h> out <w>x<h> rs_denied <0|1>": the window crop the game set (hle_nvn.c), the upscaler's input and output (the scene and the window, vka_draw.c),
// whether the upscaler's stand-in took a scaled input back to 1x (DM_RES_SCALE above 1.0x refused). 0x0 before the game has set or drawn them
extern _Atomic int vka_ndsr_in_w, vka_ndsr_in_h, vka_ndsr_out_w, vka_ndsr_out_h, vka_ndsr_rs_denied;
void nvn_window_crop(int *w, int *h) __attribute__((weak));
__attribute__((visibility("default"))) int nxhost_display_status(char *b, int n) {
    if (!b || n <= 0) return 0;
    int cw = 0, ch = 0; if (nvn_window_crop) nvn_window_crop(&cw, &ch);
    snprintf(b, (size_t)n, "crop %dx%d scene %dx%d out %dx%d rs_denied %d", cw, ch, atomic_load(&vka_ndsr_in_w), atomic_load(&vka_ndsr_in_h),
             atomic_load(&vka_ndsr_out_w), atomic_load(&vka_ndsr_out_h), atomic_load(&vka_ndsr_rs_denied));
    return 1;
}
// The measurement status for the launcher's overlay (nxhost_measure_status, vk_android.h): the same fields as the "pace route" line, the GPU percentiles from its last window
__attribute__((visibility("default"))) int nxhost_measure_status(char *b, int n) {   // (exported: the host builds with hidden visibility; vk_android.h declares it)
    if (!b || n <= 0) return 0;
    float head; measure_line(b, (size_t)n, pace_thermal(&head));
    return 1;
}
// hle_nvn.c's time-constraint request for its acquire / present thread (Apple's THREAD_TIME_CONSTRAINT_POLICY): that thread joins the session, at display priority
void dm_perf_time_constraint(uint64_t period_ns, uint64_t comp_ns) {
    (void)comp_ns;
    vka_perf_thread(-8);
    if (!avail()) return;
    int dm_fps_cap_get(void); int cap = dm_fps_cap_get();
    if (cap > 0) { uint64_t c = (uint64_t)(1000000000ll / cap); if (period_ns < c) period_ns = c; }
    pthread_mutex_lock(&g_mu);
    if (!(H.report2 && span_pct()) && period_ns >= 4000000 && period_ns <= 200000000 && (int64_t)period_ns != g_target) { g_target = (int64_t)period_ns; if (g_s) H.target(g_s, g_target); }   // (with DM_VK_ADPF_SPAN vka_perf_frame sets it)
    pthread_mutex_unlock(&g_mu);
}
// ---------- The [longframe] line's attribution on the Vulkan replay (hle_nvn.c lf_attr's hooks) ----------
// mtl_frame_extra, at the end of each game frame on the game's presenting thread: what the replay side spent or waited since the last frame. "game waited for the replay
// worker" is the game's submit blocked on a full job queue (vka_worker.c push: the replay is a frame behind and still recording); "replay recording" the worker's time in
// submissions; "replay waited for the encoder" the replay thread blocked on the command encoder's ring (vka_enc.c); "cache save" the saver thread's time writing the
// pipeline cache (off the frame path since 2026-11-03, listed to rule it out); "waited for prewarm" the frame path waiting for a prewarm thread that was making the same
// pipeline; "pool placement" the time memory pools took to become placed Vulkan memory on any thread (vka_mem.c; the work only, not the wait for another placement),
// "give-back" the time finalized pools took to become anonymous memory again (with the wait for the GPU to be done with them), and "the pool table's lock waited for"
// the lookups that waited for the segment table meanwhile, on the replay thread and on the others (the game's NVN calls). mtl_gpu_extra, when the line is printed (8 frames later): the GPU's span against its busy time (vka_exec.c): a span far above the busy time is GPU time spent
// waiting for the recording, i.e. a CPU stall on the replay thread, not GPU work
void vka_worker_waits(uint64_t *room_ns, uint64_t *sub_ns); uint64_t vka_enc_waits(void); uint64_t vka_worker_sub_cpu(void);
void vka_mem_waits(uint64_t *place_ns, uint64_t *place_bytes, uint64_t *place_n, uint64_t *give_ns, uint64_t *wait_rec_ns, uint64_t *wait_other_ns);
void vka_tex_new_stats(uint64_t *n, uint64_t *ns);   // vka_tex.c: new images and the time they took on the replay thread (with their first content), for "new images" below
// The busiest threads of a long frame. A sampler thread (dm-lfthreads) reads every thread's run time (/proc/self/task/<tid>/schedstat, ns; else stat's utime + stime in
// clock ticks) every DM_LONGFRAME_THREADS ms (250; 0 = off, restart) into a ring. A frame of at least 100 ms posts a request at its end; the sampler takes a fresh reading
// and names the 3 threads that ran most since the newest reading older than the frame's start (the window is the frame plus at most one period, and the moment the sampler
// took it). The line is printed 8 frames later (mtl_gpu_extra), by when the answer is in; the presenting thread never scans /proc itself. Names are /proc's comm: the guest
// threads carry "<handle> <guest name>" (hle_thread.c), the replay's "vk-â€¦". A loading hitch whose own thread is idle then says who ran: the game's loader, a vk- thread, nobody
enum { TS_MAX = 192, TS_RING = 16, TS_REQ = 16 };
typedef struct { uint64_t t; int n; struct { int tid; uint64_t ns; } e[TS_MAX]; } tsnap;
static tsnap g_ts[TS_RING]; static unsigned g_tsn;
static struct { uint64_t f, since; int state; char s[220]; } g_tsq[TS_REQ];   // state 1 = asked, 2 = answered (under g_tsmu)
static pthread_mutex_t g_tsmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_tscv = PTHREAD_COND_INITIALIZER;
static uint64_t ts_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static int ts_read(tsnap *s) {
    DIR *d = opendir("/proc/self/task"); if (!d) return 0;
    static long hz; if (!hz) { hz = sysconf(_SC_CLK_TCK); if (hz <= 0) hz = 100; }
    struct dirent *de; s->n = 0; s->t = ts_now(); char path[64], b[512];
    while ((de = readdir(d)) && s->n < TS_MAX) {
        int tid = atoi(de->d_name); if (tid <= 0) continue;
        uint64_t ns = 0; int ok = 0;
        snprintf(path, sizeof path, "/proc/self/task/%d/schedstat", tid);
        FILE *f = fopen(path, "re");
        if (f) { unsigned long long r; ok = fscanf(f, "%llu", &r) == 1; fclose(f); ns = ok ? r : 0; }
        if (!ok) {
            snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
            if ((f = fopen(path, "re"))) {
                size_t k = fread(b, 1, sizeof b - 1, f); fclose(f); b[k] = 0;
                char *q = strrchr(b, ')'); unsigned long long ut, st;
                if (q && sscanf(q + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) == 2) { ns = (ut + st) * (1000000000ull / (uint64_t)hz); ok = 1; }
            }
        }
        if (ok) { s->e[s->n].tid = tid; s->e[s->n].ns = ns; s->n++; }
    }
    closedir(d);
    return s->n;
}
static int ts_period_ms(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_LONGFRAME_THREADS"); v = e ? atoi(e) : 250; if (v < 0) v = 0; } return v; }
static void ts_busiest(const tsnap *base, const tsnap *now, char *out, size_t n) {   // "busiest threads over <ms>: '<name>' <ms>, â€¦" between two readings
    struct { int tid; uint64_t d; } top[3] = {{0}};
    for (int i = 0; i < now->n; i++) {
        uint64_t prev = 0; for (int j = 0; j < base->n; j++) if (base->e[j].tid == now->e[i].tid) { prev = base->e[j].ns; break; }   // a thread born since: all of its time
        uint64_t d = now->e[i].ns > prev ? now->e[i].ns - prev : 0;
        for (int k = 0; k < 3; k++) if (d > top[k].d) { for (int m = 2; m > k; m--) top[m] = top[m - 1]; top[k].tid = now->e[i].tid; top[k].d = d; break; }
    }
    size_t o = (size_t)snprintf(out, n, "busiest threads over %.0f ms:", (now->t - base->t) / 1e6);
    for (int k = 0; k < 3 && top[k].d && o < n; k++) {
        char path[64], nm[32] = "?"; snprintf(path, sizeof path, "/proc/self/task/%d/comm", top[k].tid);
        FILE *f = fopen(path, "re"); if (f) { if (fgets(nm, sizeof nm, f)) nm[strcspn(nm, "\n")] = 0; fclose(f); }
        o += (size_t)snprintf(out + o, n - o, "%s '%s' %.0f", k ? "," : "", nm, top[k].d / 1e6);
    }
}
static void *ts_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "dm-lfthreads");
    tsnap *tmp = malloc(sizeof *tmp), *base = malloc(sizeof *base); if (!tmp || !base) return NULL;
    uint64_t next = 0;
    pthread_mutex_lock(&g_tsmu);
    for (;;) {
        int q = -1; for (int i = 0; i < TS_REQ; i++) if (g_tsq[i].state == 1) { q = i; break; }
        uint64_t now = ts_now();
        if (q < 0 && now < next) {   // nothing asked and not yet time for a reading: wait for either
            uint64_t dl = next - now; struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_sec += (time_t)(dl / 1000000000ull); ts.tv_nsec += (long)(dl % 1000000000ull); if (ts.tv_nsec >= 1000000000l) { ts.tv_sec++; ts.tv_nsec -= 1000000000l; }
            pthread_cond_timedwait(&g_tscv, &g_tsmu, &ts); continue;
        }
        uint64_t since = q >= 0 ? g_tsq[q].since : 0, fq = q >= 0 ? g_tsq[q].f : 0;
        pthread_mutex_unlock(&g_tsmu);
        int ok = ts_read(tmp);
        pthread_mutex_lock(&g_tsmu);
        if (q >= 0) {
            int got = 0;
            for (unsigned k = 0; k < TS_RING && k < g_tsn; k++) { const tsnap *s = &g_ts[(g_tsn - 1 - k) % TS_RING]; if (s->t <= since) { *base = *s; got = 1; break; } }
            g_tsq[q].s[0] = 0;
            char b[220] = "";
            if (got && ok) { pthread_mutex_unlock(&g_tsmu); ts_busiest(base, tmp, b, sizeof b); pthread_mutex_lock(&g_tsmu); }
            if (g_tsq[q].f == fq && g_tsq[q].state == 1) { memcpy(g_tsq[q].s, b, sizeof b); g_tsq[q].state = 2; }   // (else a newer frame took the slot meanwhile: asked again)
        }
        if (ok) { g_ts[g_tsn++ % TS_RING] = *tmp; next = ts_now() + (uint64_t)ts_period_ms() * 1000000ull; }
    }
    return NULL;
}
void mtl_frame_extra(uint64_t f, char *out, size_t n) {
    static uint64_t proom, psub, penc, psave, ppw, ppl, pplb, ppln, pgv, pwr, pwo, pt, psc, pnn, pnns; static int init;
    uint64_t nn = 0, nns = 0; vka_tex_new_stats(&nn, &nns);
    uint64_t room = 0, sub = 0, enc = vka_enc_waits(), save = 0, pw = 0, pl = 0, plb = 0, pln = 0, gv = 0, wr = 0, wo = 0, t = ts_now(), sc = vka_worker_sub_cpu(); vka_worker_waits(&room, &sub); vka_pso_waits(&save, &pw);
    vka_mem_waits(&pl, &plb, &pln, &gv, &wr, &wo);
    static int ts_on = -1; if (ts_on < 0) { ts_on = ts_period_ms() > 0; if (ts_on) { pthread_t th; if (pthread_create(&th, NULL, ts_main, NULL)) ts_on = 0; else pthread_detach(th); } }
    char m7f[160]; { void vka_m7_frame_worst(char *b, size_t n); vka_m7_frame_worst(m7f, sizeof m7f); }   // (284-fix1 M7: the frame's largest placement, its path and thread)
    if (init && n) {
        snprintf(out, n, "game waited for the replay worker %.1f, replay recording %.1f (its CPU %.1f), replay waited for the encoder %.1f, cache save %.1f, waited for prewarm %.1f; "
                         "pool placement %.1f ms (%llu pools, %.1f MB), give-back %.1f ms, the pool table's lock waited for: replay %.1f, others %.1f; new images %llu, %.1f ms with their first content%s",
                 (room - proom) / 1e6, (sub - psub) / 1e6, (sc - psc) / 1e6, (enc - penc) / 1e6, (save - psave) / 1e6, (pw - ppw) / 1e6,
                 (pl - ppl) / 1e6, (unsigned long long)(pln - ppln), (plb - pplb) / 1048576.0, (gv - pgv) / 1e6, (wr - pwr) / 1e6, (wo - pwo) / 1e6,
                 (unsigned long long)(nn - pnn), (nns - pnns) / 1e6, m7f);
        if (ts_on && t - pt >= 100000000ull) {   // a long frame: the sampler names its busiest threads (read back at print time, mtl_gpu_extra)
            pthread_mutex_lock(&g_tsmu);
            int q = (int)(f % TS_REQ); g_tsq[q].f = f; g_tsq[q].since = pt; g_tsq[q].state = 1; g_tsq[q].s[0] = 0;
            pthread_cond_signal(&g_tscv);
            pthread_mutex_unlock(&g_tsmu);
        }
    } else if (n) out[0] = 0;
    proom = room; psub = sub; penc = enc; psave = save; ppw = pw; ppl = pl; pplb = plb; ppln = pln; pgv = gv; pwr = wr; pwo = wo; pt = t; psc = sc; pnn = nn; pnns = nns; init = 1;
}
void mtl_gpu_extra(uint64_t f, char *out, size_t n) {
    double s = vka_gpu_span_ms(f), b = mtl_gpu_ms(f);
    if (!n) return;
    size_t o = 0; out[0] = 0;
    if (s >= 0 && b >= 0) o = (size_t)snprintf(out, n, " (busy; span %.1f ms, %.1f waiting for the recording)", s, s > b ? s - b : 0.0);
    pthread_mutex_lock(&g_tsmu);
    int q = (int)(f % TS_REQ);
    if (g_tsq[q].f == f && g_tsq[q].state == 2 && g_tsq[q].s[0] && o < n) snprintf(out + o, n - o, "; %s", g_tsq[q].s);
    else if (g_tsq[q].f == f && g_tsq[q].state == 1 && o < n) snprintf(out + o, n - o, "; busiest threads: not read yet");
    pthread_mutex_unlock(&g_tsmu);
}
#endif
