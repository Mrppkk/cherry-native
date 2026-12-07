// Unit test for adaptive prewarm history (dm/gfx/vk_android/vka_pwhist.h).
#include "../../gfx/vk_android/vka_pwhist.h"
#include <stdio.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    pwh_tab t;
    pwh_init(&t);
    CHECK(pwh_note(&t, 0x1111ull, 250000u, 120u, 1), "insert heavy early");
    CHECK(pwh_note(&t, 0x2222ull, 2000u, 2800u, 1), "insert cheap late");
    CHECK(pwh_note(&t, 0x1111ull, 350000u, 90u, 1), "update heavy earlier");

    const pwh_ent *e1 = pwh_find(&t, 0x1111ull);
    const pwh_ent *e2 = pwh_find(&t, 0x2222ull);
    CHECK(e1 && e1->uses == 2u && e1->first_frame == 90u && e1->cost_us == 275000u, "ema and min first_frame");
    CHECK(e2 && e2->uses == 1u && e2->first_frame == 2800u, "second entry");
    CHECK(pwh_score(e1) > pwh_score(e2) && pwh_score(e2) > 0, "score ranks heavy/early/frequent higher");

    uint8_t *buf = NULL;
    size_t len = 0;
    CHECK(pwh_serialize(&t, &buf, &len) && buf && len == sizeof(pwh_hdr) + 2u * sizeof(pwh_ent), "serialize");

    pwh_tab t2;
    pwh_init(&t2);
    CHECK(pwh_load_buf(&t2, buf, len) == 2, "round-trip load");
    const pwh_ent *r1 = pwh_find(&t2, 0x1111ull);
    CHECK(r1 && r1->uses == 2u && r1->cost_us == 275000u && r1->first_frame == 90u, "round-trip values");

    buf[0] = 'X';
    pwh_tab t3;
    pwh_init(&t3);
    CHECK(pwh_load_buf(&t3, buf, len) == -1, "corrupt magic rejected");
    CHECK(pwh_load_buf(&t3, buf, 4) == -1, "truncated buffer rejected");

    free(buf);
    pwh_free(&t);
    pwh_free(&t2);
    pwh_free(&t3);
    if (!g_fail) printf("t_android_pwhist: ok\n");
    return g_fail != 0;
}
