// Controlled Vulkan swapchain present-mode selector (DM_VK_PRESENT_MODE) for vka_present.c, free of Vulkan for dm/host/tests/t_android_pmode.c.
// Allows deterministic A/B testing of FIFO (default), MAILBOX, FIFO_RELAXED, and IMMEDIATE when offered by the surface,
// always falling back cleanly to FIFO if the requested mode is unsupported or invalid.
#ifndef VKA_PMODE_H
#define VKA_PMODE_H
#include <stdint.h>
#include <stddef.h>

enum {
    VKA_PM_IMMEDIATE = 0,     // VK_PRESENT_MODE_IMMEDIATE_KHR
    VKA_PM_MAILBOX = 1,       // VK_PRESENT_MODE_MAILBOX_KHR
    VKA_PM_FIFO = 2,          // VK_PRESENT_MODE_FIFO_KHR
    VKA_PM_FIFO_RELAXED = 3   // VK_PRESENT_MODE_FIFO_RELAXED_KHR
};

static inline const char *vka_pmode_name(uint32_t m) {
    return m == VKA_PM_FIFO ? "FIFO" :
           m == VKA_PM_MAILBOX ? "MAILBOX" :
           m == VKA_PM_FIFO_RELAXED ? "FIFO_RELAXED" :
           m == VKA_PM_IMMEDIATE ? "IMMEDIATE" : "other";
}

static inline int vka_pm_ieq(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        char ca = *a >= 'A' && *a <= 'Z' ? (char)(*a + 32) : *a;
        char cb = *b >= 'A' && *b <= 'Z' ? (char)(*b + 32) : *b;
        if (ca != cb) return 0;
        a++;
        b++;
    }
    return *a == 0 && *b == 0;
}

static inline uint32_t vka_pmode_parse(const char *env) {
    if (!env || !*env) return VKA_PM_FIFO;
    if (vka_pm_ieq(env, "fifo")) return VKA_PM_FIFO;
    if (vka_pm_ieq(env, "mailbox")) return VKA_PM_MAILBOX;
    if (vka_pm_ieq(env, "fifo_relaxed") || vka_pm_ieq(env, "relaxed")) return VKA_PM_FIFO_RELAXED;
    if (vka_pm_ieq(env, "immediate") || vka_pm_ieq(env, "novsync")) return VKA_PM_IMMEDIATE;
    return VKA_PM_FIFO;
}

static inline uint32_t vka_pmode_pick(const char *env, const uint32_t *offered, uint32_t n_offered, int *fell_back) {
    uint32_t want = vka_pmode_parse(env);
    if (fell_back) *fell_back = 0;
    if (want == VKA_PM_FIFO) return VKA_PM_FIFO;
    for (uint32_t i = 0; i < n_offered; i++) {
        if (offered[i] == want) return want;
    }
    if (fell_back) *fell_back = 1;
    return VKA_PM_FIFO;
}

// Auto-selects MAILBOX when DM_VK_PRESENT_MODE is unset or "auto" and fps_target is uncapped (0) or >= 45 and MAILBOX is offered; otherwise FIFO.
static inline uint32_t vka_pmode_pick_auto(const char *env, int fps_target, const uint32_t *offered, uint32_t n_offered, int *fell_back) {
    if (fell_back) *fell_back = 0;
    if (!env || !*env || vka_pm_ieq(env, "auto")) {
        if (fps_target == 0 || fps_target >= 45) {
            for (uint32_t i = 0; i < n_offered; i++) {
                if (offered[i] == VKA_PM_MAILBOX) return VKA_PM_MAILBOX;
            }
        }
        return VKA_PM_FIFO;
    }
    return vka_pmode_pick(env, offered, n_offered, fell_back);
}
#endif
