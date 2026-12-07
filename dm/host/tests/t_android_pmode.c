// Unit test for controlled present-mode selection (dm/gfx/vk_android/vka_pmode.h).
#include "../../gfx/vk_android/vka_pmode.h"
#include <stdio.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    const uint32_t fifo_only[] = {VKA_PM_FIFO};
    const uint32_t all_modes[] = {VKA_PM_FIFO, VKA_PM_MAILBOX, VKA_PM_FIFO_RELAXED, VKA_PM_IMMEDIATE};
    int fb = 0;

    CHECK(vka_pmode_pick(NULL, all_modes, 4, &fb) == VKA_PM_FIFO && !fb, "default FIFO");
    CHECK(vka_pmode_pick("MAILBOX", all_modes, 4, &fb) == VKA_PM_MAILBOX && !fb, "mailbox when offered");
    CHECK(vka_pmode_pick("mailbox", fifo_only, 1, &fb) == VKA_PM_FIFO && fb, "mailbox falls back to FIFO");
    CHECK(vka_pmode_pick("fifo_relaxed", all_modes, 4, &fb) == VKA_PM_FIFO_RELAXED && !fb, "fifo_relaxed");
    CHECK(vka_pmode_pick("immediate", all_modes, 4, &fb) == VKA_PM_IMMEDIATE && !fb, "immediate");
    CHECK(vka_pmode_pick("bogus", all_modes, 4, &fb) == VKA_PM_FIFO && !fb, "unknown string defaults to FIFO");
    CHECK(vka_pmode_pick_auto(NULL, 30, all_modes, 4, &fb) == VKA_PM_FIFO && !fb, "auto @ 30fps -> FIFO");
    CHECK(vka_pmode_pick_auto(NULL, 45, all_modes, 4, &fb) == VKA_PM_MAILBOX && !fb, "auto @ 45fps -> MAILBOX");
    CHECK(vka_pmode_pick_auto("auto", 60, all_modes, 4, &fb) == VKA_PM_MAILBOX && !fb, "auto @ 60fps -> MAILBOX");
    CHECK(vka_pmode_pick_auto(NULL, 0, all_modes, 4, &fb) == VKA_PM_MAILBOX && !fb, "auto uncapped -> MAILBOX");
    CHECK(vka_pmode_pick_auto("auto", 60, fifo_only, 1, &fb) == VKA_PM_FIFO && !fb, "auto without mailbox -> FIFO");
    CHECK(vka_pmode_pick_auto("fifo", 60, all_modes, 4, &fb) == VKA_PM_FIFO && !fb, "explicit fifo overrides auto");

    if (!g_fail) printf("t_android_pmode: ok\n");
    return g_fail != 0;
}
