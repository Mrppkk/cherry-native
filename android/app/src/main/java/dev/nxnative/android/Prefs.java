package dev.nxnative.android;

import android.content.Context;
import android.content.SharedPreferences;

/** The launcher's own settings (the on-screen controls keep theirs in TouchControls): the overlay over the game, frame generation. */
final class Prefs {
    private Prefs() {}

    /**
     * A settings file, read again whenever another process has written it. The launcher and the game (GameActivity, in its own process :game) each keep the file in memory:
     * with MODE_PRIVATE a change made in the game's panel stayed unseen by the launcher, whose next write put its old copy back over it, so in-game settings came back
     * as they were. MODE_MULTI_PROCESS reloads the file on each getSharedPreferences when it changed on disk (deprecated, still honoured), so every access goes through
     * here, and writes use commit(): written before the call returns, so Stop (which ends the game's process) cannot drop one still queued by apply().
     */
    @SuppressWarnings("deprecation")
    static SharedPreferences open(Context c, String name) { return c.getSharedPreferences(name, Context.MODE_MULTI_PROCESS); }
    /** DEF-B B1: the launcher's settings, as three files behind one (SplitPrefs, PrefsSplit: settings_s2, settings_s1, settings_app); the old "launcher" file is kept, read once */
    static SharedPreferences of(Context c) { return SplitPrefs.of(c); }

    /**
     * The update channel (Settings › Updates › Update channel; UpdateCheck.STABLE or HOTFIX): "update_channel", else the older Small fix updates switch
     * ("hotfix_updates", 0.3.42 to 0.3.45: on = Hotfix, off = Stable) when it was ever written, else UpdateCheck.DEFAULT_CHANNEL (UpdateCheck.channel). Read
     * on every check, nothing is migrated at start. A choice writes both keys, so an older app installed later (a rollback) keeps the player's choice too.
     */
    static String updateChannel(Context c) {
        SharedPreferences p = of(c);
        return UpdateCheck.channel(p.getString("update_channel", null), p.contains("hotfix_updates") ? p.getBoolean("hotfix_updates", true) : null);
    }
    static void updateChannel(Context c, String channel) {
        of(c).edit().putString("update_channel", channel).putBoolean("hotfix_updates", !UpdateCheck.skipsHotfix(channel)).commit();
    }

    /** Settings › Updates › Back up saves before updating (UpdateBackupUi): every changed save is backed up before an in-app update installs; on by default, written only when toggled */
    /** The update tag the player last saw in Settings (the update dot on Home's Settings button goes until a newer one comes) */
    static String updateSeen(Context c) { return of(c).getString("update_seen", ""); }
    static void updateSeen(Context c, String tag) { of(c).edit().putString("update_seen", tag).apply(); }
    static boolean backupBeforeUpdate(Context c) { return of(c).getBoolean("backup_before_update", true); }
    static void backupBeforeUpdate(Context c, boolean on) { of(c).edit().putBoolean("backup_before_update", on).commit(); }

    /** The overlay over the game (master switch: the frame rate and the other items top right, Overlay; the build tag top left is always shown); on by default. DM_OVERLAY=0 / 1 in env.txt overrides it for a run. */
    static boolean overlay(Context c) { return of(c).getBoolean("overlay", true); }
    static void overlay(Context c, boolean on) { of(c).edit().putBoolean("overlay", on).commit(); }
    /** A game's own overlay switch (its Game settings › Overlay, the in-game panel), else the main screen's; titleId null: the main screen's */
    static boolean overlay(Context c, String titleId) { return titleId == null ? overlay(c) : of(c).getBoolean(gameKey("overlay", titleId), overlay(c)); }
    static void overlay(Context c, String titleId, boolean on) { if (titleId == null) overlay(c, on); else of(c).edit().putBoolean(gameKey("overlay", titleId), on).commit(); }
    /** The overlay's item keys (Overlay.ITEMS, in its order): the game's own values are kept per key */
    static final String[] OVERLAY_KEYS = {"fps", "throttle", "gpu", "cpu", "battery", "tag", "memory"};
    /** Whether the game has its own overlay settings (the switch or any item) */
    static boolean ownOverlay(Context c, String titleId) {
        SharedPreferences p = of(c);
        if (p.contains(gameKey("overlay", titleId))) return true;
        for (String k : OVERLAY_KEYS) if (p.contains(gameKey("overlay_" + k, titleId))) return true;
        return false;
    }
    /** The game follows the main screen's overlay again (switch and items) */
    static void overlayDefault(Context c, String titleId) {
        SharedPreferences.Editor e = of(c).edit().remove(gameKey("overlay", titleId));
        for (String k : OVERLAY_KEYS) e.remove(gameKey("overlay_" + k, titleId));
        e.commit();
    }

    /** The title ID of the game an activity runs (GameActivity's intent "title_id"), null for any other context: what the game's own settings are read for */
    static String gameOf(Context c) {
        if (!(c instanceof android.app.Activity)) return null;
        android.content.Intent i = ((android.app.Activity) c).getIntent();
        String id = i == null ? null : i.getStringExtra("title_id");
        return id == null || id.isEmpty() ? null : id;
    }

    /** Whether GameActivity shows the newest log lines over the black screen until the game's first frame (on by default; crashes still show). */
    static boolean startupLog(Context c) { return of(c).getBoolean("startup_log", false); }
    static void startupLog(Context c, boolean on) { of(c).edit().putBoolean("startup_log", on).commit(); }

    /** Home's tile order (GameOrder: game ids, one per line): a recency list (played or added last first) the player may change with Move; empty: the order the games were added in */
    static java.util.List<String> gameOrder(Context c) { return GameOrder.decode(of(c).getString("game_order", "")); }
    static void gameOrder(Context c, java.util.List<String> ids) { of(c).edit().putString("game_order", GameOrder.encode(ids)).commit(); }
    /** The names the player gave games (GameNames: one line per game); empty: none */
    static String gameNames(Context c) { return of(c).getString("game_names", ""); }
    static void gameNames(Context c, String v) { of(c).edit().putString("game_names", v).commit(); }
    /** Whether Home's order was stored once as it was shown (MainActivity.orderRecent: the games already there keep their places; only games added later go first) */
    static boolean orderRecent(Context c) { return of(c).getBoolean("game_order_recent", false); }
    static void orderRecent(Context c, boolean on) { of(c).edit().putBoolean("game_order_recent", on).commit(); }
    /** Home's layout (HomeLayout): 0 the sideways row of tiles (default), 1 a grid with the names, 2 a list */
    static int homeLayout(Context c) { return of(c).getInt("home_layout", 0); }
    static void homeLayout(Context c, int v) { of(c).edit().putInt("home_layout", v).commit(); }

    /** The bananas popped on the launcher's background (BananaBackgroundView), all time; shown in Settings › About */
    static long bananasPopped(Context c) { return of(c).getLong("bananas_popped", 0); }
    static long addBananaPopped(Context c) { long n = bananasPopped(c) + 1; of(c).edit().putLong("bananas_popped", n).commit(); return n; }
    /** The in-game clean picture: stats, log, build tag, on-screen controls and the panel arrow hidden together. One saved flag, so hiding survives a
     *  restart as a whole; the overlay and log settings themselves are not changed, and showing everything returns to them. */
    static boolean clean(Context c) { return of(c).getBoolean("clean", false); }
    static void clean(Context c, boolean on) { of(c).edit().putBoolean("clean", on).commit(); }

    /** One item of the overlay (Overlay.ITEMS); all on by default, shown only while the overlay is on */
    static boolean overlayItem(Context c, String key) { return of(c).getBoolean("overlay_" + key, !"measure".equals(key)); }   // EVOLVED: 271 — the measurement item starts off
    static void overlayItem(Context c, String key, boolean on) { of(c).edit().putBoolean("overlay_" + key, on).commit(); }
    /** A game's own value of an item, else the main screen's; titleId null: the main screen's */
    static boolean overlayItem(Context c, String key, String titleId) { return titleId == null ? overlayItem(c, key) : of(c).getBoolean(gameKey("overlay_" + key, titleId), overlayItem(c, key)); }
    static void overlayItem(Context c, String key, String titleId, boolean on) { if (titleId == null) overlayItem(c, key, on); else of(c).edit().putBoolean(gameKey("overlay_" + key, titleId), on).commit(); }

    /**
     * The "Building shaders (N)" label over the game (LayerStatus.shown): Off, the count alone (default: tiny, it says the game is still filling its shaders and no more), or the full words.
     * A build that is paused (hot phone, low battery, full storage) is always said, in every choice. A choice made before this setting existed (the Overlay's old "shaders" item switched
     * off) reads as Off. Hiding the label never stops the build
     */
    static int layerLabel(Context c) {
        android.content.SharedPreferences p = of(c);
        if (!p.contains("layer_label")) return p.getBoolean("overlay_shaders", true) ? LayerStatus.LABEL_NUMBER : LayerStatus.LABEL_OFF;
        return Math.max(LayerStatus.LABEL_OFF, Math.min(LayerStatus.LABEL_FULL, p.getInt("layer_label", LayerStatus.LABEL_NUMBER)));
    }
    static void layerLabel(Context c, int v) { of(c).edit().putInt("layer_label", v).commit(); }
    /** A game's own label choice (Game settings, the in-game panel), else the main screen's; titleId null: the main screen's */
    static int layerLabel(Context c, String titleId) {
        if (titleId == null || !of(c).contains(gameKey("layer_label", titleId))) return layerLabel(c);
        return Math.max(LayerStatus.LABEL_OFF, Math.min(LayerStatus.LABEL_FULL, of(c).getInt(gameKey("layer_label", titleId), LayerStatus.LABEL_NUMBER)));
    }
    static boolean ownLayerLabel(Context c, String titleId) { return of(c).contains(gameKey("layer_label", titleId)); }
    /** null: back to the default */
    static void layerLabel(Context c, String titleId, Integer v) {
        if (titleId == null) { if (v != null) layerLabel(c, (int) v); return; }
        if (v == null) of(c).edit().remove(gameKey("layer_label", titleId)).commit(); else of(c).edit().putInt(gameKey("layer_label", titleId), v).commit();
    }

    /** The game's window size (Game resolution): DM_WINDOW_SIZE for the host (loader.c window_apply), "1920x1080" (Phone 1080p, the default), "original" (the game's own, 2880x1620 in Donkey Kong Bananza), "1280x720" (Phone 720p: less GPU time a frame), "2560x1440" (Phone 1440p: for QHD screens), "960x540" (Phone 540p: for weaker GPUs) or "848x480" (Phone 480p). DM_WINDOW_SIZE in env.txt overrides it for a run.
     *  A game whose profile has graphics_scale rows gets the graphics scale and operation mode that give the size instead (Profile.resolutionEnv).
     *  Listed from the largest. The stored value is the size itself, so the order can change; the default is WINDOW_DEFAULT. */
    static final String[] WINDOWS = {"original", "2560x1440", "1920x1080", "1280x720", "960x540", "848x480"},
            WINDOW_NAMES = {Tx.s(R.string.game_original_the_game_s_own), Tx.s(R.string.game_phone_1440p_2560x1440), Tx.s(R.string.game_phone_1080p_1920x1080), Tx.s(R.string.game_phone_720p_1280x720), Tx.s(R.string.game_phone_540p_960x540), Tx.s(R.string.game_phone_480p_848x480)},
            WINDOW_SHORT = {Tx.s(R.string.game_original), "1440p", "1080p", "720p", "540p", "480p"};
    static final String WINDOW_DEFAULT = "1920x1080";   // Phone 1080p
    /** A window size's name in the lists, its short name for a settings row (short); the value itself when it is none of WINDOWS (an env.txt-style size) */
    static String windowName(String v, boolean shortName) {
        int i = java.util.Arrays.asList(WINDOWS).indexOf(v);
        return i < 0 ? v : (shortName ? WINDOW_SHORT : WINDOW_NAMES)[i];
    }
    static String window(Context c) { return of(c).getString("window", WINDOW_DEFAULT); }
    static void window(Context c, String v) { of(c).edit().putString("window", v).commit(); }

    // ---- A game's own settings (its Manage sheet › Game settings, the in-game panel), stored per title ID as "<key>@<title ID>"; a game without its own value
    // takes the default (the main screen's Settings, global). DKB with nothing of its own set runs exactly as before ----
    static String gameKey(String key, String titleId) { return key + "@" + titleId; }
    /** A settings file as OwnSetting reads it (a group of keys with a default and a game's own value each) */
    static OwnSetting.Store store(SharedPreferences p) {
        return new OwnSetting.Store() {
            @Override public boolean has(String k) { return p.contains(k); }
            @Override public boolean bool(String k, boolean d) { return p.getBoolean(k, d); }
            @Override public int num(String k, int d) { return p.getInt(k, d); }
            @Override public float real(String k, float d) { return p.getFloat(k, d); }
        };
    }
    /** Removes the given keys (OwnSetting.ownKeys: a game's own values of a group) */
    static void remove(SharedPreferences p, String[] keys) { SharedPreferences.Editor e = p.edit(); for (String k : keys) e.remove(k); e.commit(); }
    /** Rumble (Rumble.java): the main screen's default (on), then each game's own */
    static boolean rumble(Context c) { return of(c).getBoolean("rumble", true); }
    static void rumbleDefault(Context c, boolean on) { of(c).edit().putBoolean("rumble", on).commit(); }
    static boolean rumble(Context c, String titleId) { return of(c).getBoolean(gameKey("rumble", titleId), rumble(c)); }
    static void rumble(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("rumble", titleId), on).commit(); }
    static boolean ownRumble(Context c, String titleId) { return of(c).contains(gameKey("rumble", titleId)); }
    /** null: back to the default (the main screen's value) */
    static void rumbleOwn(Context c, String titleId, Boolean on) {
        if (on == null) of(c).edit().remove(gameKey("rumble", titleId)).commit(); else rumble(c, titleId, on);
    }
    /** Use fast cores (Native.pinThreads): on by default so busy game/replay threads stay on prime cores while background compilers stay on non-prime cores */
    static boolean pinThreads(Context c) { return of(c).getBoolean("pin_threads", true); }
    static void pinThreadsDefault(Context c, boolean on) { of(c).edit().putBoolean("pin_threads", on).commit(); }
    static boolean pinThreads(Context c, String titleId) { return of(c).getBoolean(gameKey("pin_threads", titleId), pinThreads(c)); }
    static void pinThreads(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("pin_threads", titleId), on).commit(); }
    /** Xbox button label swap: 0 off; 1 labels (the prompts' A/B and X/Y drawn the Xbox way: DM_XBOX_LABELS, hle_fs.c); 2 labels + confirm with A (A and B by label,
     *  DM_PAD_LABELLED=2, so only X/Y are redrawn). The main screen's default (off), then each game's own */
    static final String[] XBOX_NAMES = {"Off", "Swap labels for X/Y and A/B", "Swap labels for X/Y, swap buttons A/B"};
    static int xboxButtons(Context c) { int v = of(c).getInt("xbox_buttons", 0); return v >= 0 && v < XBOX_NAMES.length ? v : 0; }
    static void xboxButtonsDefault(Context c, int v) { of(c).edit().putInt("xbox_buttons", v).commit(); }
    static int xboxButtons(Context c, String titleId) { int v = of(c).getInt(gameKey("xbox_buttons", titleId), xboxButtons(c)); return v >= 0 && v < XBOX_NAMES.length ? v : 0; }
    static boolean ownXboxButtons(Context c, String titleId) { return of(c).contains(gameKey("xbox_buttons", titleId)); }
    /** null: back to Default (follows Settings) */
    static void xboxButtons(Context c, String titleId, Integer v) {
        if (v == null) of(c).edit().remove(gameKey("xbox_buttons", titleId)).commit(); else of(c).edit().putInt(gameKey("xbox_buttons", titleId), v).commit();
    }
    static String xboxLabel(int v) { return Tx.arr(R.array.arr_xbox)[v]; }
    /** The in-game panel's Player 1 (PadOrder): the chosen gamepad's InputDevice descriptor, for every game; "" = automatic */
    static String padFirst(Context c) { return of(c).getString("pad_first", ""); }
    static void padFirst(Context c, String key) { of(c).edit().putString("pad_first", key == null ? "" : key).commit(); }

    /** Button mapping (PadMap, DM_PAD_MAP): Settings' default ("" = none: the host's default), then each game's own (unset = Settings'; "" = none for this game) */
    static String padMap(Context c) { return of(c).getString("pad_map", appPadMap()); }
    /** The app's own default Button mapping (Wave 4: the controllers page measures its set-up against it) */
    static String appPadMap() { return !BuildConfig.NX_PEANUTS_ID.isEmpty() ? PEANUTS_PAD_MAP : ""; }   // PEANUTS: a Peanuts build, whatever its -PnxAppId
    /** PEANUTS: the Peanuts app's default Button mapping: the face buttons by name (A=A, B=B, X=X, Y=Y), i.e. A/B and X/Y swapped from the positional default; the editor changes it */
    static final String PEANUTS_PAD_MAP = "BUTTON_A=A,BUTTON_B=B,BUTTON_X=X,BUTTON_Y=Y";
    static void padMapDefault(Context c, String spec) { of(c).edit().putString("pad_map", spec == null ? "" : spec).commit(); }
    /** PEANUTS: "Reset to default" forgets the saved mapping, so the app's own default applies again (the Peanuts app's named map; "" elsewhere, as before) */
    static void padMapReset(Context c) { of(c).edit().remove("pad_map").commit(); }
    static String padMap(Context c, String titleId) { return of(c).getString(gameKey("pad_map", titleId), padMap(c)); }
    static boolean ownPadMap(Context c, String titleId) { return of(c).contains(gameKey("pad_map", titleId)); }
    /** null: back to Default (follows Settings) */
    static void padMap(Context c, String titleId, String spec) { put(c, gameKey("pad_map", titleId), spec); }

    /** Game settings › Display (per game): false = Fit (keep aspect, letterboxed; the default), true = Stretch to screen (DM_VK_STRETCH=1: the picture fills the display) */
    /** Settings › Screen rotation: false = Landscape (the default: the game window is locked to landscape on a phone), true = Automatic (no orientation request, the window follows the display, portrait too) */
    static final String[] ROTATION_NAMES = {"Landscape", "Automatic"};
    static boolean rotationAuto(Context c) { return of(c).getBoolean("rotation_auto", false); }
    static void rotationAuto(Context c, boolean on) { of(c).edit().putBoolean("rotation_auto", on).commit(); }
    /** A game's own value if it has one, else the main screen's */
    static boolean rotationAuto(Context c, String titleId) { return of(c).getBoolean(gameKey("rotation_auto", titleId), rotationAuto(c)); }
    static boolean ownRotationAuto(Context c, String titleId) { return of(c).contains(gameKey("rotation_auto", titleId)); }
    /** null: back to the default */
    static void rotationAuto(Context c, String titleId, Boolean on) {
        if (on == null) of(c).edit().remove(gameKey("rotation_auto", titleId)).commit(); else of(c).edit().putBoolean(gameKey("rotation_auto", titleId), on).commit();
    }
    static final String[] DISPLAY_NAMES = {"Fit (keep aspect)", "Stretch to screen"};
    /** Fit or Stretch: the main screen's default (Fit), then each game's own (Game settings › Display, the in-game panel's Picture) */
    static boolean stretch(Context c) { return of(c).getBoolean("stretch", false); }
    static void stretchDefault(Context c, boolean on) { of(c).edit().putBoolean("stretch", on).commit(); }
    static boolean stretch(Context c, String titleId) { return of(c).getBoolean(gameKey("stretch", titleId), stretch(c)); }
    static void stretch(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("stretch", titleId), on).commit(); }
    static boolean ownStretch(Context c, String titleId) { return of(c).contains(gameKey("stretch", titleId)); }
    /** null: back to the default */
    static void stretchOwn(Context c, String titleId, Boolean on) { if (on == null) of(c).edit().remove(gameKey("stretch", titleId)).commit(); else stretch(c, titleId, on); }
    /** The Picture size: the picture's share of its fitted or stretched size, PictureFit.SIZE_MIN..100 % (DM_VK_PICTURE_SIZE; 100, the built-in default, is not passed): the main
     *  screen's default, then each game's own (Game settings › Picture size, the in-game panel) */
    static int pictureSize(Context c) { return PictureFit.size(of(c).getInt("picture_size", PictureFit.SIZE_MAX)); }
    static void pictureSizeDefault(Context c, int pct) { of(c).edit().putInt("picture_size", PictureFit.size(pct)).commit(); }
    static int pictureSize(Context c, String titleId) { return PictureFit.size(of(c).getInt(gameKey("picture_size", titleId), pictureSize(c))); }
    static void pictureSize(Context c, String titleId, int pct) { of(c).edit().putInt(gameKey("picture_size", titleId), PictureFit.size(pct)).commit(); }
    static boolean ownPictureSize(Context c, String titleId) { return of(c).contains(gameKey("picture_size", titleId)); }
    /** null: back to the default */
    static void pictureSizeOwn(Context c, String titleId, Integer pct) { if (pct == null) of(c).edit().remove(gameKey("picture_size", titleId)).commit(); else pictureSize(c, titleId, pct); }

    /** The in-game panel's own size and text size (PanelLook: 0 Small, 1 Normal, 2 Large), for every game */
    static int panelSize(Context c) { return PanelLook.of(of(c).getInt("panel_size", PanelLook.NORMAL)); }
    static void panelSize(Context c, int v) { of(c).edit().putInt("panel_size", PanelLook.of(v)).commit(); }
    /** Settings › Controller: in-game panel (PadPanel.OPEN_*): how a controller opens and closes the in-game panel, for every game; Home, or − and + held, by default */
    static int panelPad(Context c) { return PadPanel.open(of(c).getInt("panel_pad", PadPanel.OPEN_BOTH)); }
    static void panelPad(Context c, int v) { of(c).edit().putInt("panel_pad", PadPanel.open(v)).commit(); }
    /** A game's own value if it has one, else the main screen's */
    static int panelPad(Context c, String titleId) { return PadPanel.open(of(c).getInt(gameKey("panel_pad", titleId), panelPad(c))); }
    static boolean ownPanelPad(Context c, String titleId) { return of(c).contains(gameKey("panel_pad", titleId)); }
    /** null: back to the default */
    static void panelPad(Context c, String titleId, Integer v) {
        if (v == null) of(c).edit().remove(gameKey("panel_pad", titleId)).commit(); else of(c).edit().putInt(gameKey("panel_pad", titleId), PadPanel.open(v)).commit();
    }
    /** The one-time hint over the game that says how the panel opens (GameActivity.panelHint), once it has been shown */
    static boolean panelHinted(Context c) { return of(c).getBoolean("panel_hint", false); }
    static void panelHinted(Context c, boolean v) { of(c).edit().putBoolean("panel_hint", v).commit(); }
    static int panelText(Context c) { return PanelLook.of(of(c).getInt("panel_text", PanelLook.NORMAL)); }
    static void panelText(Context c, int v) { of(c).edit().putInt("panel_text", PanelLook.of(v)).commit(); }
    /** Games whose speed follows the measured frame rate (their profile has fps_decouple sead: the host's sead_rate) get a frame limit instead of 60 / 30 / 20 locking.
     *  The limit is one of PACE_CAPS: 0 = 60 fps (the game's fastest rate, where the measured rate is clamped), or at most that many frames a second (paceOf) */
    static final int[] PACE_CAPS = {0, 45, 40, 30, 20};   // saved as the rate itself (fps_cap), not an index: 20 was added last, the others keep their meaning
    // PEANUTS: Optional presentation caps use the maximum from the profile.
    static int paceMax(String titleId) { return FrameRateCaps.paceMax(Profile.of(titleId)); }
    /** The frame limits the game's profile allows, whatever the display (FrameRateCaps.paceCaps); what the menus enable is paceOffered */
    static int[] paceCaps(String titleId) { return FrameRateCaps.paceCaps(Profile.of(titleId)); }
    // PEANUTS begin: caps above 60 only where the game's display can show them (fps cap audit B5)
    /** The highest refresh rate of a display at its current resolution (Display.getSupportedModes; GameActivity's present and vsync Hz use it too), 60 when it cannot be read */
    static int displayMaxHz(android.view.Display d) {
        if (d == null) return 60;
        int hz = Math.round(d.getRefreshRate());
        android.view.Display.Mode current = d.getMode();
        for (android.view.Display.Mode m : d.getSupportedModes())
            if (current == null || m.getPhysicalWidth() == current.getPhysicalWidth() && m.getPhysicalHeight() == current.getPhysicalHeight()) hz = Math.max(hz, Math.round(m.getRefreshRate()));
        return hz >= 30 && hz <= 240 ? hz : 60;
    }
    /** The display the game runs on: the activity's own (the game's screen, the launcher), else the phone's built-in display (adb, a service) */
    static int displayMaxHz(Context c) {
        android.view.Display d = null;
        try { if (c instanceof android.app.Activity) d = Compat.display((android.app.Activity) c); } catch (RuntimeException e) { d = null; }
        if (d == null) {
            android.hardware.display.DisplayManager dm = (android.hardware.display.DisplayManager) c.getSystemService(Context.DISPLAY_SERVICE);
            d = dm == null ? null : dm.getDisplay(android.view.Display.DEFAULT_DISPLAY);
        }
        return displayMaxHz(d);
    }
    /** The frame limits the menus enable for a limited game: paceCaps without those above the display's highest refresh rate */
    static int[] paceOffered(Context c, String titleId) { return FrameRateCaps.paceOffered(Profile.of(titleId), displayMaxHz(c)); }
    /** Why a cap the profile allows is greyed on this display, null when none is: "This screen shows up to 60 fps." */
    static String screenNote(Context c, String titleId) {
        if (!limited(titleId)) return null;
        int hz = displayMaxHz(c);
        return FrameRateCaps.hidesAbove(paceCaps(titleId), hz) ? "This screen shows up to " + FrameRateCaps.screenMax(hz) + " fps." : null;
    }
    /** A stored limit above what the display shows is kept, and the game runs at the display's highest rate: the line that says so, or null */
    static String screenRunsNote(Context c, String titleId) {
        if (!limited(titleId)) return null;
        int v = paceCap(c, titleId), hz = displayMaxHz(c), run = FrameRateCaps.onScreen(v, hz);
        return run != v ? (v <= 0 ? 60 : v) + " fps runs at " + FrameRateCaps.limitRate(v, hz) + " fps on this screen." : null;
    }
    /**
     * The caps the game's Frame rate cap row enables, as stored values: a limited game's paceOffered, else the fps_target list's (FrameRateCaps.targetCaps) from the rates the
     * host said it holds. liveRates: the host's answer while the game runs (Native.fpsCapStatus), -1 for none: the last run's (hostRates), or the profile's alone before a run.
     * Game settings, the in-game panel, the stats page and adb (dev.peanuts.ctl) all take it, so they enable the same caps
     */
    static int[] offeredCaps(Context c, String titleId, int liveRates) {
        if (limited(titleId)) return paceOffered(c, titleId);
        int rates = liveRates >= 0 ? liveRates : ownRate(c, titleId) ? 0 : hostRates(c, titleId);
        return FrameRateCaps.targetCaps(Profile.of(titleId), rates);
    }
    static int[] offeredCaps(Context c, String titleId) { return offeredCaps(c, titleId, -1); }
    /** The host's rates mask from the game's last run (GameActivity.noteOwnRate, the panel), -1 before one: it adds 40 and 45 for an Unreal game whose t.MaxFPS the rewriter
     *  found, which the profile alone cannot say */
    static int hostRates(Context c, String titleId) { return limited(titleId) ? -1 : of(c).getInt(gameKey("host_rates", titleId), -1); }
    static void hostRates(Context c, String titleId, int mask) { if (of(c).getInt(gameKey("host_rates", titleId), -1) != mask) of(c).edit().putInt(gameKey("host_rates", titleId), mask).commit(); }
    // PEANUTS end
    static boolean paced(String titleId) { Profile p = Profile.of(titleId); return p != null && p.decoupled; }
    /** Games that count frames and keep their speed by skipping late frames' presents through their own draw flag (fps_decouple skip: dm/host/android/mtf_speed.c). No frame
     *  limit and no change to presentation: the game's own interval holds a shown frame for the frames skipped before it */
    static boolean frameSkip(String titleId) { Profile p = Profile.of(titleId); return p != null && p.frameSkip; }
    /** Games that show Full game speed at low frame rates (decouple): the paced ones and the frame-skip ones */
    static boolean fullSpeed(String titleId) { return paced(titleId) || frameSkip(titleId); }
    /** Games the host's frame limiter caps (hle_fpslock.c fps_limit_wait, DM_FPS_LIMIT): the paced ones, and those whose profile sets a default limit (game.tsv fps_limit, a game
     *  with no limiter of its own the host can write). Both get a frame limit (PACE_CAPS) in place of 60 / 30 / 20 locking */
    /** Full game speed at low frame rates (per game, default on), for paced games: sead's controller hands the game the measured frame rate (hle_fpslock.c sead_rate); for frame-skip
     *  games: frames behind real time are not presented (mtf_speed.c).
     *  Off: the game's own 60 / interval, as on the console (DM_FPS_DECOUPLE=0 at start, Native.decoupleSet while it runs). Game settings and the in-game panel share it */
    static boolean decouple(Context c, String titleId) { return of(c).getBoolean(gameKey("decouple", titleId), true); }
    static void decouple(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("decouple", titleId), on).commit(); }
    /** Games whose framework runs whole fixed steps a frame that the host holds (game.tsv fps_steps: hle_fpslock.c steps_tick), as Mario Kart World's */
    // PEANUTS: Elapsed-time hooks do not use whole-vsync steps.
    static boolean steps(String titleId) { return FrameRateCaps.steps(Profile.of(titleId)); }
    /** Hold 60 fps (per game, default off), for steps games at the cap of 60: one step a frame always, where the game's own mode runs two (30 fps) after a frame its work
     *  overran. A frame that runs long then plays a little slower instead of dropping to 30 (DM_FPS_HOLD60=1 at start, Native.hold60Set while it runs) */
    static boolean meshOff(Context c, String id) { return of(c).getInt(gameKey("mesh_replay_policy", id), 0) == 1; }   // BUILD-A item 6: unset = mesh on (the default preset is Fidelity); a player's own choice is kept
    static boolean fullVegetation(Context c, String titleId) { return of(c).getBoolean(gameKey("full_vegetation", titleId), Recommend.bool(rec(c, titleId, Recommend.VEGETATION), true)); }
    static void fullVegetation(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("full_vegetation", titleId), on).commit(); }
    /** Advanced › 3D scene (Game settings, a game with scene_scale rows: SceneRes; before the Resolution presets, Scene resolution): the row's name, "" for Game default (the game's own palette).
     *  Applies under Advanced only (resolutionChoice); a value from before the presets picks the preset it matches (ResPresets.current) */
    static String sceneRes(Context c, String titleId) { return of(c).getString(gameKey("scene_res", titleId), ""); }
    static void sceneRes(Context c, String titleId, String name) {
        if (name == null || name.isEmpty()) of(c).edit().remove(gameKey("scene_res", titleId)).commit(); else of(c).edit().putString(gameKey("scene_res", titleId), name).commit();
    }
    static boolean gameOption(Context c, String titleId, String env) { return of(c).getBoolean(gameKey("opt_" + env, titleId), Recommend.bool(rec(c, titleId, Recommend.OPTION + env), false)); }
    static void gameOption(Context c, String titleId, String env, boolean on) { of(c).edit().putBoolean(gameKey("opt_" + env, titleId), on).commit(); }
    /** 297 S1: an option group's pick (Peanuts 0.1.11): env on, every other member off; "" picks the group's Default (all off) */
    static void gameOptionGroup(Context c, String titleId, String group, String env) {
        Profile p = Profile.of(titleId); if (p == null) return;
        SharedPreferences.Editor e = of(c).edit();
        for (Profile.Option o : Profile.groupMembers(p.options, group)) e.putBoolean(gameKey("opt_" + o.env, titleId), o.env.equals(env));
        e.commit();
    }
    /** 297 S1: whether the Switch 1 game has an FPS variant (its 60 fps build of the game's speed) */
    static boolean fpsVariant(String titleId) { Profile p = Profile.of(titleId); return p != null && p.s1 && p.hasFpsVariant(); }
    static final String FPS_VARIANT_NOTE = "60 fps plays the game with its speed fixed for 60 fps. Your pick applies at the next start.";
    static boolean hold60(Context c, String titleId) { return of(c).getBoolean(gameKey("hold60", titleId), Recommend.bool(rec(c, titleId, Recommend.HOLD60), false)); }
    static void hold60(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("hold60", titleId), on).commit(); }
    static String HOLD60_TEXT() { return Tx.s(R.string.game_hold60_text); }
    static boolean limited(String titleId) { Profile p = Profile.of(titleId); return p != null && (p.decoupled || p.fpsLimit > 0); }
    /** The profile's default frame limit (game.tsv fps_limit), 0 without one */
    static int profileLimit(String titleId) { Profile p = Profile.of(titleId); return p == null ? 0 : p.fpsLimit; }
    /** A saved cap as one of PACE_CAPS: the highest at or below it, 20 below that (the main screen's 15 for the other games). Since 20 was added a saved 20 or 15 (only the main
     *  screen's default can be one) is 20 fps here, where it was 30 */
    static int paceOf(int v) { return v <= 0 || v >= 60 ? 0 : v >= 45 ? 45 : v >= 40 ? 40 : v >= 30 ? 30 : 20; }
    static String paceLabel(int v) { return Tx.s(R.string.game_n_fps, v <= 0 ? 60 : v); }   // 0 is 60: the game's own fastest rate, where the decoupling's rate is clamped
    /** A limited game's cap as saved, without capOf (which turns 45 and 40 into 30 for the other games): its own, else its profile's fps_limit, else the main screen's default, as one of PACE_CAPS */
    static boolean zelda(String id) { return "0400486024DEC000".equals(id); }
    static final int[] ZELDA_CAPS = {0, 20, 30, 60};
    static int[] paceChoices(String id) { return zelda(id) ? ZELDA_CAPS : PACE_CAPS; }
    static String paceLabel(String id, int v) { return v == FrameRateCaps.GAME_OWNED ? Tx.s(R.string.game_fps_game_owned) : zelda(id) && v == 0 ? "Original" : paceLabel(v); }   // Game owned as Peanuts shows it: paceCap reads it as 60, which the game does not run at
    static int paceCap(Context c, String titleId) {
        migrateFpsCap(c, titleId);
        int pl = profileLimit(titleId);
        Integer r = recCap(c, titleId);   // the recommended limit comes before the profile's and the main screen's (Recommend.effective)
        int value = of(c).getInt(gameKey("fps_cap", titleId), r != null ? r : pl > 0 ? pl : of(c).getInt("fps_cap", -1));
        if (zelda(titleId)) return value == 0 || value == 60 || value == 20 ? value : 30;
        return paceOf(value);
    }
    /** 297 S7: the quick menu's row in use among FrameRateCaps.menu() (Game owned, 120, 90 kept as saved; any other value as paceCap's), so exactly one row is checked */
    static int paceMenuValue(Context c, String titleId) {
        int pc = paceCap(c, titleId);
        Integer r = recCap(c, titleId); int pl = profileLimit(titleId);
        int raw = of(c).getInt(gameKey("fps_cap", titleId), r != null ? r : pl > 0 ? pl : of(c).getInt("fps_cap", -1));
        if (!zelda(titleId) && (raw == FrameRateCaps.GAME_OWNED || raw == 120 || raw == 90)) return raw;
        return pc;
    }
    /** The recommended frame rate cap as the launcher stores it (Recommend.cap), null for none */
    static Integer recCap(Context c, String titleId) { return Recommend.cap(rec(c, titleId, Recommend.FPS_CAP), limited(titleId)); }
    /** Game settings › Reset to defaults: every choice of the game's own back to the main screen's default (Extra environment's lines stay) */
    static final String[] GAME_SETTINGS = {"mesh_replay_policy", "native_nearest", "present_fsr_sharp", "window", "render_pct", "gfx_quality", "fps_cap", "gpu_driver", "gpu_ts", "pause_return", "ndsr_choice2", "ndsr_sharp", "drs2", "ram_saver", "ram_saver_strong", "decouple", "hold60", "vk_adpf_span_any", "full_vegetation", "gsr2_clarity", "dlss_sharp", "dlss_mode", "scene_res", "res_preset", "aspect", "cheats", "screen_scale", "custom_card", "op_mode", "res_factor", "upscaler", "vrs_rate", "stretch", "picture_size", "motion_pct", "layer_label", "overlay", "lsfg", "lsfg_mult", "lsfg_target", "lsfg_flow", "lsfg_quality", "res_migrated"};   // EVOLVED: 273 — official #583 merged with 272's GameDisplay keys
    static void resetGame(Context c, String titleId) {
        SharedPreferences.Editor e = of(c).edit();
        for (String k : GAME_SETTINGS) e.remove(gameKey(k, titleId));
        e.remove(gameKey("lp_mode", titleId));   // Turn Link Play off, retaining the saved host and room for next time.
        for (String k : OVERLAY_KEYS) e.remove(gameKey("overlay_" + k, titleId));
        TouchControls.lookDefault(c, titleId);   // the on-screen controls' look (their own file)
        Profile p = Profile.of(titleId);
        if (p != null) {
            for (Profile.Option opt : p.options) e.remove(gameKey("opt_" + opt.env, titleId));
        }
        e.commit();
    }

    // ---- Recommended settings per phone (game.tsv recommend rows: Recommend). Computed at each read, never stored: a release that changes a recommendation reaches every
    // player who did not set that setting for the game. The game's own value wins, then the recommendation, then the main screen's default, then the built-in one ----

    /** What the readiness check found on a driver (Recommend.keep of its answer), kept per driver choice (Recommend.SYSTEM or an installed driver's folder name):
     *  GameActivity's start-up check and the Readiness check screen write it; the matches read it */
    static void rememberFacts(Context c, String driverChoice, String vulkan) {
        String k = Recommend.keep(vulkan);
        // PEANUTS begin: the driver's driverInfo beside them (vk_info@<choice>), for the known bad builds (KnownDrivers) in the driver pickers; the matches never read it
        if (k.isEmpty()) return;
        String info = Readiness.facts(vulkan).getOrDefault("driver.info", "");
        SharedPreferences p = of(c);
        if (!k.equals(p.getString("vk_facts@" + driverChoice, "")) || !info.equals(p.getString("vk_info@" + driverChoice, "")))
            p.edit().putString("vk_facts@" + driverChoice, k).putString("vk_info@" + driverChoice, info).commit();
        // PEANUTS end
    }
    /** The phone's own driver's facts from GLES (Recommend.glFacts; GpuGl at the launcher's start), kept only while no readiness check has answered on that driver, so
     *  the recommendations show from a fresh install on; the check's own answer replaces them */
    static void rememberGlFacts(Context c, String glFacts) {
        String k = Recommend.keep(glFacts);
        if (!k.isEmpty() && of(c).getString("vk_facts@" + Recommend.SYSTEM, "").isEmpty()) of(c).edit().putString("vk_facts@" + Recommend.SYSTEM, k).commit();
    }
    static java.util.Map<String, String> facts(Context c, String driverChoice) { return Readiness.facts(of(c).getString("vk_facts@" + driverChoice, "")); }
    // PEANUTS begin: facts() with the driver's driverInfo (driver.info) when a check kept it, what KnownDrivers.find reads
    static java.util.Map<String, String> driverFacts(Context c, String driverChoice) {
        java.util.Map<String, String> f = facts(c, driverChoice);
        String info = of(c).getString("vk_info@" + driverChoice, "");
        if (!info.isEmpty()) f.put("driver.info", info);
        return f;
    }
    // PEANUTS end

    /** The game's process pins the recommended driver when its readiness check starts (GameActivity.readinessHold): the driver opens once a process, so facts the check
     *  writes cannot move the start to another driver than the one checked */
    private static String pinnedFor, pinnedDriver;
    static void pinDriver(Context c, String titleId) { pinnedDriver = recommendedDriver(c, titleId); pinnedFor = titleId; }

    /** The recommended driver choice (Recommend.SYSTEM or an installed driver's folder) of the rows matching the phone's own driver, null for none (or none installed) */
    static String recommendedDriver(Context c, String titleId) {
        if (titleId == null) return null;
        if (titleId.equals(pinnedFor)) return pinnedDriver;
        Profile p = Profile.of(titleId);
        if (p == null || p.recommend.isEmpty()) return null;
        java.util.Map<String, String> sys = facts(c, Recommend.SYSTEM);
        String want = Recommend.driver(Recommend.parse(p.recommend), sys);
        if (want == null) return null;
        java.util.Map<String, java.util.Map<String, String>> inst = new java.util.LinkedHashMap<>();
        for (GpuDriver.Info i : GpuDriver.installed(c)) inst.put(i.dir.getName(), facts(c, i.dir.getName()));
        return Recommend.resolveDriver(want, sys, inst, of(c).getString("gpu_driver", ""));
    }

    /** The driver choice a game starts with (GpuDriver.selected's): Recommend.SYSTEM or a folder name */
    static String driverChoice(Context c, String titleId) {
        GpuDriver.Info i = GpuDriver.selected(c, titleId);
        return i == null ? Recommend.SYSTEM : i.dir.getName();
    }

    /** The recommended values for a game on this phone, setting → value in a row's words (the driver as a driver choice): the rows on the facts of the driver it starts
     *  with, and the driver rows on the phone's own driver's. Empty without rows, or before the readiness check has run on that driver (only "any" rows then) */
    static java.util.Map<String, String> recommended(Context c, String titleId) {
        Profile p = titleId == null ? null : Profile.of(titleId);
        if (p == null || p.recommend.isEmpty()) return java.util.Collections.emptyMap();
        java.util.Map<String, String> out = new java.util.LinkedHashMap<>(Recommend.values(Recommend.parse(p.recommend), facts(c, driverChoice(c, titleId))));
        String d = recommendedDriver(c, titleId);
        if (d != null) out.put(Recommend.DRIVER, d);
        return out;
    }
    static String rec(Context c, String titleId, String setting) { return recommended(c, titleId).get(setting); }

    /** Every recommended setting the game offers (Game settings shows each), as it stands: its value, the player's own or not, the recommendation */
    static java.util.List<Recommend.State> recStates(Context c, String titleId) {
        java.util.List<Recommend.State> out = new java.util.ArrayList<>();
        Profile p = Profile.of(titleId);
        if (p == null) return out;
        java.util.Map<String, String> r = recommended(c, titleId);
        // EVOLVED: 276 item 7 — a GameDisplay game's Resolution and Upscaler are its Mode / Resolution / Upscaler ("display:" line): the old preset and upscaler states go
        boolean disp = GameDisplay.on(p);
        if (!disp && !ResPresets.presets(p).isEmpty()) out.add(state(Recommend.RES_PRESET, resolutionChoice(c, titleId), ownResolution(c, titleId), r));
        out.add(state(Recommend.DRIVER, driverChoice(c, titleId), GpuDriver.choice(c, titleId) != null, r));
        boolean dlss = dlssGame(titleId);
        if (!disp) out.add(state(Recommend.UPSCALER, dlss ? Recommend.DLSS_MODES[GameUpscaler.dlssMode(c, titleId)] : Recommend.UPSCALERS[GameUpscaler.mode(c, titleId)],
                      dlss ? GameUpscaler.ownDlssMode(c, titleId) : GameUpscaler.ownMode(c, titleId), r));
        if (steps(titleId)) out.add(state(Recommend.HOLD60, Recommend.onOff(hold60(c, titleId)), own(c, "hold60", titleId), r));
        boolean lim = limited(titleId);
        out.add(state(Recommend.FPS_CAP, Recommend.capName(lim ? paceMenuValue(c, titleId) : fpsCap(c, titleId), lim), ownFpsCap(c, titleId), r));
        if (drsGame(titleId)) out.add(state(Recommend.DRS, Recommend.DRS_VALUES[drs(c, titleId)], ownDrs(c, titleId), r));
        if (p.vegetationDetail) out.add(state(Recommend.VEGETATION, Recommend.onOff(fullVegetation(c, titleId)), own(c, "full_vegetation", titleId), r));
        out.add(state(Recommend.KEEP_GPU, Recommend.onOff(keepGpuUp(c, titleId)), own(c, "vk_adpf_span_any", titleId), r));   // DEF-B B2
        if (skipLayersGame(titleId)) out.add(state(Recommend.SKIP_LAYERS, Recommend.onOff(skipLayers(c, titleId)), own(c, "vk_skip_layers", titleId), r));
        for (Profile.Option o : p.options) {
            String k = Recommend.OPTION + o.env;
            out.add(new Recommend.State(k, o.label, Recommend.onOff(gameOption(c, titleId, o.env)), own(c, "opt_" + o.env, titleId), r.get(k)));
        }
        return out;
    }
    private static Recommend.State state(String setting, String value, boolean own, java.util.Map<String, String> r) {
        String v = setting.equals(Recommend.DRIVER) && Recommend.SYSTEM.equals(value) ? "system" : value, rv = r.get(setting);
        if (setting.equals(Recommend.DRIVER) && Recommend.SYSTEM.equals(rv)) rv = "system";
        return new Recommend.State(setting, Recommend.label(setting), v, own, rv);
    }
    private static boolean own(Context c, String key, String titleId) { return of(c).contains(gameKey(key, titleId)); }

    /** The player picked Custom on the Recommended / Custom card of Game settings (kept per game, so it survives leaving the page, an app update and Prepare again: the card shows
     *  Custom while the player's own values for settings that have no recommendation, such as RAM saver, stand); only Recommended (backToRecommended) and Reset to defaults clear it */
    static boolean customPicked(Context c, String titleId) { return of(c).getBoolean(gameKey("custom_card", titleId), false); }
    static void customPicked(Context c, String titleId, boolean on) { if (on) of(c).edit().putBoolean(gameKey("custom_card", titleId), true).commit(); else of(c).edit().remove(gameKey("custom_card", titleId)).commit(); }

    /** Game settings › Use recommended (the "Recommended for this phone" card): the game's own values of the settings that have a recommendation on this phone are removed, so they take it again; the rest stays */
    static void backToRecommended(Context c, String titleId) {
        SharedPreferences.Editor e = of(c).edit();
        e.remove(gameKey("custom_card", titleId));
        for (Recommend.State s : recStates(c, titleId))
            if (s.recommended != null) for (String k : Recommend.prefKeys(s.setting, dlssGame(titleId))) e.remove(gameKey(k, titleId));
        e.commit();
    }

    /** A recommended value's short name, as the player reads it (a changed row's "Recommended: …" line, a list's "Recommended (…)"): the preset's label, the driver's name
     *  without its version, the Upscaler's or Dynamic resolution's name as its list shows it, a cap in fps, On / Off */
    static String recName(Context c, String titleId, String setting, String v) {
        if (setting.equals(Recommend.RES_PRESET)) { ResPresets.Preset p = ResPresets.of(ResPresets.presets(Profile.of(titleId)), v); return p == null ? v : p.label; }
        if (setting.equals(Recommend.DRIVER)) {
            if (v.equals("system")) return "System";
            for (GpuDriver.Info i : GpuDriver.installed(c)) if (i.dir.getName().equals(v)) return i.name;
        }
        if (v.equals("on") || v.equals("off")) return v.equals("on") ? "On" : "Off";
        if (setting.equals(Recommend.UPSCALER)) {
            boolean dl = dlssGame(titleId);
            int i = Recommend.index(dl ? Recommend.DLSS_MODES : Recommend.UPSCALERS, v);
            String n = i < 0 ? v : (dl ? Tx.arr(R.array.arr_dlss_modes) : Tx.arr(R.array.arr_upscaler_modes))[i];
            return n.contains(" (") ? n.substring(0, n.indexOf(" (")) : n;
        }
        if (setting.equals(Recommend.DRS)) { int i = Recommend.index(Recommend.DRS_VALUES, v); return i < 0 ? v : DRS_NAMES[i]; }
        if (setting.equals(Recommend.FPS_CAP)) return v.equals("own") ? "the game's own" : v + " fps";
        return v;
    }

    /** A recommended value's name in the "Recommended for this phone" card, where it stands without its row: on / off and numbers say what they are ("Hold 60 off", "30 fps cap") */
    static String recCardName(Context c, String titleId, String setting, String v) {
        String n = recName(c, titleId, setting, v);
        if (v.equals("on") || v.equals("off")) {
            String what = setting.equals(Recommend.HOLD60) ? "Hold 60" : setting.startsWith(Recommend.OPTION) ? optionLabel(titleId, setting) : Recommend.label(setting);
            return what + " " + v;
        }
        if (setting.equals(Recommend.FPS_CAP)) return n + " cap";
        if (setting.equals(Recommend.DRS)) return "Dynamic resolution " + n;
        return n;
    }
    private static String optionLabel(String titleId, String setting) {
        Profile p = Profile.of(titleId);
        if (p != null) for (Profile.Option o : p.options) if (setting.equals(Recommend.OPTION + o.env)) return o.label;
        return setting;
    }

    /** Dynamic resolution, for games whose profile has drs_ctl rows (the host steers them: probe.c drs_install): the range the render size moves in, as % of the window,
     *  always up to 100 %; {100, 100} is off: the full size and no upscaling. Stored as an index into DRS, the main screen's default then each game's own */
    static boolean drsGame(String titleId) { Profile p = Profile.of(titleId); return p != null && p.drs; }
    /** A game whose DLSS runs on the host's GSR2 stand-in (game.tsv dlss_standin): its Upscaler row in Game settings and the in-game panel offers the stand-in's modes, with Motion clarity and Temporal sharpness (GameUpscaler, DlssTune) */
    /** Whether this game's frame limit only paces the presents (game.tsv fps_limit_present): the cap screens add PRESENT_ONLY_NOTE() */
    static boolean presentOnly(String titleId) { Profile p = Profile.of(titleId); return p != null && p.presentOnly; }
    static String PRESENT_ONLY_NOTE() { return Tx.s(R.string.game_present_only_note); }
    static boolean dlssGame(String titleId) { Profile p = Profile.of(titleId); return p != null && p.dlss; }
    static final int[][] DRS = {{100, 100}, {80, 100}, {70, 100}, {60, 100}, {50, 100}, {40, 100}, {30, 100}};   // 30 %: the game's rate table stops at 3x (640x360 at 1080p)
    static final String[] DRS_NAMES = {"Off", "80%", "70%", "60%", "50%", "40%", "30%"};   // the lowest render size, as % of the window (always up to 100 %)
    static final int DRS_DEFAULT = 5;   // 40-100 %
    static int drs(Context c) { int v = of(c).getInt("drs2", DRS_DEFAULT); return v >= 0 && v < DRS.length ? v : DRS_DEFAULT; }
    static void drsDefault(Context c, int v) { of(c).edit().putInt("drs2", v).commit(); }
    static boolean ownDrs(Context c, String titleId) { return of(c).contains(gameKey("drs2", titleId)); }
    static int drs(Context c, String titleId) {
        int r = Recommend.index(Recommend.DRS_VALUES, rec(c, titleId, Recommend.DRS)), d = r >= 0 ? r : drs(c);   // the recommended range before the main screen's
        int v = of(c).getInt(gameKey("drs2", titleId), d);
        return v >= 0 && v < DRS.length ? v : d;
    }
    /** null removes the game's own choice */
    static void drs(Context c, String titleId, Integer v) {
        if (v == null) of(c).edit().remove(gameKey("drs2", titleId)).commit(); else of(c).edit().putInt(gameKey("drs2", titleId), v).commit();
    }

    /** The game's window size: its own choice, else the default (defaultWindow) */
    static String gameWindow(Context c, String titleId) { return of(c).getString(gameKey("window", titleId), defaultWindow(c, titleId)); }
    /** A game's default window size: the main screen's when the player chose one there, else its profile's android_window (a workaround for one game, game.tsv), else Phone 1080p */
    static String defaultWindow(Context c, String titleId) {
        if (of(c).contains("window")) return window(c);
        Profile p = Profile.of(titleId);
        return p != null && java.util.Arrays.asList(WINDOWS).contains(p.window) ? p.window : WINDOW_DEFAULT;
    }
    /** null: back to the default */
    static void gameWindow(Context c, String titleId, String v) { put(c, gameKey("window", titleId), v); }
    static boolean ownWindow(Context c, String titleId) { return of(c).contains(gameKey("window", titleId)); }

    /** Resolution (a game whose profile has res_preset rows: ResPresets): the stored preset id or ResPresets.ADVANCED, "" when the player chose neither. null: back to the default */
    static String resPreset(Context c, String titleId) { return of(c).getString(gameKey("res_preset", titleId), ""); }
    static void resPreset(Context c, String titleId, String v) { put(c, gameKey("res_preset", titleId), v); }
    /**
     * The Resolution choice in force for a game with presets: a preset id or ResPresets.ADVANCED; "" for a game without presets. Nothing stored: the preset that the choices
     * from before the presets match (the game's own Game resolution or the main screen's, and Scene resolution: ResPresets.current), the profile's default without them
     */
    static String resolutionChoice(Context c, String titleId) {
        Profile p = Profile.of(titleId);
        java.util.List<ResPresets.Preset> ps = ResPresets.presets(p);
        if (ps.isEmpty()) return "";
        boolean legacy = ownWindow(c, titleId) || of(c).contains("window") || !sceneRes(c, titleId).isEmpty();
        String stored = ResPresets.mapStored(ps, p.presetFrom, resPreset(c, titleId)), r = rec(c, titleId, Recommend.RES_PRESET);
        if (stored.isEmpty() && !ownResolution(c, titleId) && ResPresets.of(ps, r) != null) stored = r;   // nothing of the game's own: the recommended preset, before the main screen's window
        return ResPresets.current(ps, p, SceneRes.presets(p), stored, legacy, gameWindow(c, titleId), sceneRes(c, titleId));
    }
    /**
     * Tester rows (Settings › Help › Tester settings, off by default): the launcher rows that only testers need. For a game with Resolution presets they are the Advanced choice with
     * its Window and 3D scene rows, the Upscaler and the Dynamic resolution slider (simpleRes); a player sees Resolution's presets alone. What is stored keeps applying either way
     */
    static boolean testerRows(Context c) { return of(c).getBoolean("tester_rows", false); }
    static void testerRows(Context c, boolean on) { of(c).edit().putBoolean("tester_rows", on).commit(); }
    /** Whether a game shows the simple Resolution only: its profile has Resolution presets and the tester rows are off */
    static boolean simpleRes(Context c, String titleId) { return !testerRows(c) && !ResPresets.presets(Profile.of(titleId)).isEmpty(); }
    /** Whether the player chose this game's Resolution: a preset or Advanced, or (from before the presets) its own window or 3D scene */
    static boolean ownResolution(Context c, String titleId) {
        return !resPreset(c, titleId).isEmpty() || ownWindow(c, titleId) || !sceneRes(c, titleId).isEmpty();
    }
    /** The window the game starts with: its Resolution preset's, else (Advanced, or a game without presets) Game resolution's (gameWindow) */
    static String startWindow(Context c, String titleId) {
        return ResPresets.window(ResPresets.presets(Profile.of(titleId)), resolutionChoice(c, titleId), gameWindow(c, titleId));
    }
    /** The 3D scene overlay the game starts with, by its name in the pack's scene_res rows ("" for the game's own palette): its preset's, else (Advanced, or a game without presets) Advanced › 3D scene's */
    static String startScene(Context c, String titleId) {
        java.util.List<ResPresets.Preset> ps = ResPresets.presets(Profile.of(titleId));
        return ps.isEmpty() ? sceneRes(c, titleId) : ResPresets.scene(ps, resolutionChoice(c, titleId), sceneRes(c, titleId));
    }

    /**
     * Resolution, Upscaling quality and Graphics quality of a game whose profile has a render_cfg row (Profile.renderCfg): the output in "window" (the Game resolution key, so
     * an older choice carries over), the render scale in "render_pct" and the graphics quality in "gfx_quality" (1 quality, 0 performance), each per game. Read through
     * Profile.renderSetting (the lazy migration of an older Game resolution value); a pick writes all three
     */
    static Profile.Render render(Context c, Profile p, String titleId) {
        return p.renderSetting(gameWindow(c, titleId), of(c).getInt(gameKey("render_pct", titleId), -1), of(c).getInt(gameKey("gfx_quality", titleId), -1));
    }
    static void render(Context c, String titleId, Profile.Render r) {
        of(c).edit().putString(gameKey("window", titleId), r.out).putInt(gameKey("render_pct", titleId), r.pct).putInt(gameKey("gfx_quality", titleId), r.quality ? 1 : 0).commit();
    }
    /** The device class of the host's render target pool choice (vka_low_ram: MemTotal 12 GiB or less; ActivityManager's totalMem is MemTotal) */
    static boolean lowRam(Context c) {
        android.app.ActivityManager am = (android.app.ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return true;
        android.app.ActivityManager.MemoryInfo m = new android.app.ActivityManager.MemoryInfo();
        am.getMemoryInfo(m);
        return m.totalMem <= (12L << 30);
    }

    /**
     * The frame rate cap (the in-game panel): -1 = not set (the game profile's fps_target), 0 = the game's own, else 15, 20, 30 or 60. DM_FPS_TARGET for the host at
     * start, and Native.fpsCapSet while the game runs. A DM_FPS_TARGET line in env.txt overrides it for a run. The main screen offers these for every game; 40 and 45 (PEANUTS: frame rate caps (0.1.8))
     * only a game's own list offers, where its engine rows hold any rate (FrameRateCaps.targetCaps): elsewhere a stored 40 or 45 reads as the next lower cap (capOf).
     */
    static final int[] FPS_CAPS = {0, 60, 30, 20, 15};
    // EVOLVED: 273 — 40 fps (seedds/nxnative 5fc927d5ed FRAME_STEP_120): offered only when the panel runs at a multiple of 120 Hz (Display.getSupportedModes); the host
    // steps it in ticks of 1/120 s for a game whose stub takes them and holds 30 otherwise ([nvn] 40 fps: ...)
    static final int[] FPS_CAPS_120 = {0, 60, 40, 30, 20, 15};
    static volatile int panelMaxHz;   // the panel's top refresh rate (panelMaxHz(Context)); 0 = not read yet
    static boolean panel120(int hz) { return hz >= 120 && hz % 120 == 0; }
    static int[] caps() { return panel120(panelMaxHz) ? FPS_CAPS_120 : FPS_CAPS; }
    /** The panel's top refresh rate across its modes, kept for caps() and passed to the host as DM_PANEL_MAX_HZ */
    static int panelMaxHz(Context c) {
        int top = 0;
        try {
            android.view.Display d = ((android.hardware.display.DisplayManager) c.getSystemService(Context.DISPLAY_SERVICE)).getDisplay(android.view.Display.DEFAULT_DISPLAY);
            for (android.view.Display.Mode m : d.getSupportedModes()) top = Math.max(top, Math.round(m.getRefreshRate()));
        } catch (RuntimeException ignored) { }
        panelMaxHz = top; return top;
    }
    /** A stored cap as one of FPS_CAPS: -1 and 0 as they are, else the highest offered cap at or below it (45 → 30), the game's own when none is */
    static int capOf(int v) {
        if (v <= 0) return v;
        int best = 0;
        for (int k : caps()) if (k > 0 && k <= v && k > best) best = k;
        return best;
    }
    static int fpsCap(Context c) { return capOf(of(c).getInt("fps_cap", 60)); }
    static void fpsCap(Context c, int v) { of(c).edit().putInt("fps_cap", v).commit(); }
    /** The game's cap: its own (set in its Game settings or its in-game panel), else the recommended one, else the default */
    // PEANUTS: without the player's own cap or a recommended one, a profile's fps_target beats the main screen's default 60 (-1: passed as nothing, the host starts at the
    // profile's target; EA SPORTS FC 27's 30, fps cap audit B3); a main screen cap the player set still applies. A stored cap the game's list does not offer reads as the
    // nearest one it does (FrameRateCaps.targetCap: 45 and 40 stay where the engine rows hold them)
    static int fpsCap(Context c, String titleId) {
        migrateFpsCap(c, titleId);
        Integer r = limited(titleId) ? null : recCap(c, titleId);
        int dflt = FrameRateCaps.targetDefault(Profile.of(titleId), of(c).contains("fps_cap") ? fpsCap(c) : null);
        int v = of(c).getInt(gameKey("fps_cap", titleId), r != null ? r : dflt);
        return limited(titleId) ? capOf(v) : FrameRateCaps.targetCap(v, offeredCaps(c, titleId));
    }
    /** Whether the game starts with a cap chosen for it, its own or the recommended one (a limited game passes DM_FPS_LIMIT only then: GameActivity) */
    static boolean chosenFpsCap(Context c, String titleId) { return ownFpsCap(c, titleId) || recCap(c, titleId) != null; }

    /**
     * Whether the host found that this game picks its own frame rate (its cap status reports no rate it can hold: Native.fpsCapStatus rates 0), as the last run
     * saw it: its Game settings and its in-game panel then show no cap choices, which would do nothing. Written by GameActivity and the panel while the game runs.
     */
    static boolean ownRate(Context c, String titleId) { return !limited(titleId) && !steps(titleId) && of(c).getBoolean(gameKey("own_rate", titleId), false); }
    static void ownRate(Context c, String titleId, boolean v) { if (ownRate(c, titleId) != v) of(c).edit().putBoolean(gameKey("own_rate", titleId), v).commit(); }
    /** null: back to the default */
    static void fpsCap(Context c, String titleId, Integer v) {
        if (v == null) of(c).edit().remove(gameKey("fps_cap", titleId)).putString(gameKey(FPS_LIST, titleId), fpsList(titleId)).commit();
        else of(c).edit().putInt(gameKey("fps_cap", titleId), v).putString(gameKey(FPS_LIST, titleId), fpsList(titleId)).commit();
    }
    static boolean ownFpsCap(Context c, String titleId) { migrateFpsCap(c, titleId); return of(c).contains(gameKey("fps_cap", titleId)); }
    // PEANUTS begin: a saved cap keeps its meaning when its game moves between the two lists (fps cap audit B9: 0 is Game owned on the fps_target list, 60 fps on the
    // frame limit list). The list a cap was saved for is kept beside it (fps_cap_list@<title ID>: "limit" or "target"); a cap saved before the marker existed was saved for
    // the list of the rule before 0.1.8 (FrameRateCaps.legacyLimited). Once per game: afterwards the marker names the list the game is on
    static final String FPS_LIST = "fps_cap_list";
    static String fpsList(String titleId) { return FrameRateCaps.list(Profile.of(titleId)); }
    static void migrateFpsCap(Context c, String titleId) {
        SharedPreferences sp = of(c);
        String key = gameKey("fps_cap", titleId), marker = gameKey(FPS_LIST, titleId);
        boolean saved = sp.contains(key);
        FrameRateCaps.Saved s = FrameRateCaps.migrateSaved(Profile.of(titleId), sp.getString(marker, null), saved ? sp.getInt(key, -1) : null);
        if (s == null) return;   // the marker names the game's list already, or nothing to move
        SharedPreferences.Editor e = sp.edit().putString(marker, s.marker);
        if (saved) { if (s.cap == null) e.remove(key); else e.putInt(key, s.cap); }
        e.commit();
    }
    // PEANUTS end

    /** Pause on return (per game, on by default): the game's screen coming back from the background shows it paused, suspended until a tap (GameActivity.onStart) */
    /** Game settings › Controls › Motion sensitivity: how far the phone's gyro turns the game's aim, a step of MOTION_PCT (100 % = the real turn, as on a console); DM_MOTION_SENS, always
     *  passed (default 50 %: a held phone is heavier and less steady than a Switch); stored as the percentage, so the steps can change */
    static final int[] MOTION_PCT = {10, 20, 30, 40, 50, 60, 75, 100, 125, 150};
    static final String[] MOTION_NAMES = {"10%", "20%", "30%", "40%", "50%", "60%", "75%", "100%", "125%", "150%"};
    static final int MOTION_DEFAULT = 4;
    static boolean ownMotionSens(Context c, String titleId) { return of(c).contains(gameKey("motion_pct", titleId)); }
    /** The step nearest a stored percentage */
    static int motionStep(int pct) {
        int best = MOTION_DEFAULT;
        for (int i = 0; i < MOTION_PCT.length; i++) if (Math.abs(MOTION_PCT[i] - pct) < Math.abs(MOTION_PCT[best] - pct)) best = i;
        return best;
    }
    /** The main screen's default (Settings › Motion sensitivity, 50 % unless set), which a game without its own value takes */
    static int motionSens(Context c) { return motionStep(of(c).getInt("motion_pct", MOTION_PCT[MOTION_DEFAULT])); }
    static void motionSensDefault(Context c, int step) { of(c).edit().putInt("motion_pct", MOTION_PCT[step]).commit(); }
    static int motionSens(Context c, String titleId) { return motionStep(of(c).getInt(gameKey("motion_pct", titleId), MOTION_PCT[motionSens(c)])); }
    static float motionFactor(Context c, String titleId) { return MOTION_PCT[motionSens(c, titleId)] / 100f; }
    /** null removes the game's own choice */
    static void motionSens(Context c, String titleId, Integer v) {
        if (v == null) of(c).edit().remove(gameKey("motion_pct", titleId)).commit(); else of(c).edit().putInt(gameKey("motion_pct", titleId), MOTION_PCT[v]).commit();
    }
    /** Pause when the game comes back from the background: the main screen's default (on), then each game's own (Game settings, the in-game panel's General) */
    static boolean pauseOnReturn(Context c) { return of(c).getBoolean("pause_return", true); }
    static void pauseOnReturnDefault(Context c, boolean on) { of(c).edit().putBoolean("pause_return", on).commit(); }
    static boolean pauseOnReturn(Context c, String titleId) { return of(c).getBoolean(gameKey("pause_return", titleId), pauseOnReturn(c)); }
    static void pauseOnReturn(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("pause_return", titleId), on).commit(); }
    static boolean ownPauseOnReturn(Context c, String titleId) { return of(c).contains(gameKey("pause_return", titleId)); }
    /** null: back to the default */
    static void pauseOnReturnOwn(Context c, String titleId, Boolean on) { if (on == null) of(c).edit().remove(gameKey("pause_return", titleId)).commit(); else pauseOnReturn(c, titleId, on); }
    /** Game settings › Speedhack: Turn off hidden layers (experimental), for a game whose profile names such layers (game.tsv skip_layers): draws of those pixel shaders are
     *  dropped (DM_VK_SKIP_FS). Off by default: the layers were judged hidden by eye in a few places only */
    static boolean skipLayersGame(String titleId) { Profile p = Profile.of(titleId); return p != null && !p.skipLayers.isEmpty(); }
    static String skipLayersKeys(String titleId) { Profile p = Profile.of(titleId); return p == null ? "" : p.skipLayers; }
    static boolean skipLayers(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_skip_layers", titleId), Recommend.bool(rec(c, titleId, Recommend.SKIP_LAYERS), false)); }
    static void skipLayers(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_skip_layers", titleId), on).commit(); }
    /** Game settings › Cheats (Experimental), for a game whose profile has cheat files (Profile.cheats): off by default; while off the launcher passes no DM_CHEATS and the
     *  in-game panel has no Cheats section (Cheats.env, Cheats.panel). Reset to defaults turns it off; the toggles below stay */
    /** The mods the player turned off for a game (Mods.encodeOff); a mod not listed is on */
    static java.util.Set<String> modsOff(Context c, String titleId) { return Mods.decodeOff(of(c).getString(gameKey("mods_off", titleId), "")); }
    static void modOff(Context c, String titleId, String name, boolean off) {
        java.util.Set<String> s = modsOff(c, titleId);
        if (off) s.add(name); else s.remove(name);
        of(c).edit().putString(gameKey("mods_off", titleId), Mods.encodeOff(s)).commit();
    }
    static boolean cheatsGame(String titleId) { Profile p = Profile.of(titleId); return p != null && p.cheats; }
    static boolean cheats(Context c, String titleId) { return cheatsGame(titleId) && of(c).getBoolean(gameKey("cheats", titleId), false); }
    static void cheats(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("cheats", titleId), on).commit(); }
    /** The cheats turned on in the in-game panel, by key (Cheats.Entry.key), kept per game and written into &lt;build&gt;.enabled before each start (Cheats.install) */
    static java.util.Set<String> cheatsOn(Context c, String titleId) { return Cheats.decodeOn(of(c).getString(gameKey("cheats_on", titleId), "")); }
    static void cheatsOn(Context c, String titleId, java.util.Set<String> on) { of(c).edit().putString(gameKey("cheats_on", titleId), Cheats.encodeOn(on)).commit(); }
    static void cheatOn(Context c, String titleId, String key, boolean on) {
        java.util.Set<String> s = cheatsOn(c, titleId);
        if (on) s.add(key); else s.remove(key);
        cheatsOn(c, titleId, s);
    }
    /** Game settings › Instanced draws (DM_VK_INSTANCE): runs of draws that repeat one mesh drawn as one instanced draw. Off by default (a GPU loss on Adreno 830 with Turnip, open) */
    static boolean instancedDraws(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_instance", titleId), false); }
    static void instancedDraws(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_instance", titleId), on).commit(); }
    /** Game settings › Background pipelines (DM_VK_PSO_ASYNC): a pipeline the cache doesn't have yet is made on two background threads instead of on the frame,
     *  so a cold cache gives a short pop-in instead of a freeze (Bananza's heaviest area with an empty cache: worst frame 8.1 s → 3.7 s). On by default */
    static boolean psoAsync(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_pso_async", titleId), true); }
    static void psoAsync(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_pso_async", titleId), on).commit(); }
    /**
     * RAM saver (per game, off by default; from Anka Native, NOTICE.md): DM_MEM_FILEBACK=1 with DM_MEM_FILEBACK_KINDS=shader,texture for the host (shader-code pools are
     * file-backed for every game by default; this adds the texture kind), so the game's large write-once texture pools live in a file in the app's cache folder instead of anonymous memory: clean file pages the kernel drops instead of compressing them into
     * zram. For phones short of RAM with free storage; it writes the pools' data to storage at each area load. Lines in env.txt or the game's own lines win
     */
    /** Returns true when device total RAM is <= 12 GiB (matches native vka_lowram.h threshold). */
    static boolean lowRamDevice(Context c) {
        if (c == null) return false;
        android.app.ActivityManager am = (android.app.ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return false;
        android.app.ActivityManager.MemoryInfo mi = new android.app.ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return mi.totalMem > 0 && mi.totalMem <= 12L * 1024L * 1024L * 1024L;
    }
    static boolean ramSaver(Context c, String titleId) { return of(c).getBoolean(gameKey("ram_saver", titleId), lowRamDevice(c)); }
    static void ramSaver(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("ram_saver", titleId), on).commit(); }
    /** RAM saver Strong (a second switch beside RAM saver; the stored "ram_saver" stays a boolean, so old true = level 1): off 0, saver 1, strong 2. Strong includes the saver */
    static boolean ramSaverStrong(Context c, String titleId) { return of(c).getBoolean(gameKey("ram_saver_strong", titleId), false); }
    static void ramSaverStrong(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("ram_saver_strong", titleId), on).commit(); }
    static int ramSaverLevel(Context c, String titleId) { return ramSaverStrong(c, titleId) ? 2 : ramSaver(c, titleId) ? 1 : 0; }
    /** Game settings › Classic render passes (DM_VK_CLASSIC_RP): VkRenderPasses with imageless framebuffers instead of dynamic rendering. Off by default (a GPU loss on Adreno 830 with Turnip, open) */
    static boolean classicPasses(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_classic_rp", titleId), false); }
    static void classicPasses(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_classic_rp", titleId), on).commit(); }
    /**
     * Game settings › Speed › Keep GPU clock up (DM_VK_ADPF_SPAN_ANY=1): the performance hint session's reports measure each frame against the game's shortest
     * period whenever any GPU clock floor is on, so a system that caps the GPU from the reports (a host-DCVS Adreno) does not walk the cap down in a menu and keep it there.
     * Off by default: the GPU stays at a higher clock in menus for every game, so the phone runs warmer (docs/reference/frame-rate.md "The GPU stays at a low clock after a menu")
     */
    static boolean keepGpuUp(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_adpf_span_any", titleId), Recommend.bool(rec(c, titleId, Recommend.KEEP_GPU), false)); }   // DEF-B B2: the profile's recommend keep_gpu
    /** Game settings › Hold 30 fps when hot (DM_THERMAL_CAP): off unless the player turns it on, a profile's thermal_cap included */
    static boolean thermalCap(Context c, String titleId) { return of(c).getBoolean(gameKey("thermal_cap", titleId), false); }
    static void thermalCap(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("thermal_cap", titleId), on).commit(); }
    static void keepGpuUp(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_adpf_span_any", titleId), on).commit(); }
    /** Game settings › Fast FP16 shader math (TU_DEBUG=fp16, FD_MESA_DEBUG=fp16: Mesa reads them, the host reads no DM_ switch): native 16-bit half-precision ALU instructions on Turnip. Off by default */
    static boolean fp16(Context c, String titleId) { return of(c).getBoolean(gameKey("vk_fp16", titleId), false); }
    static void fp16(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("vk_fp16", titleId), on).commit(); }

    /**
     * The game's own environment lines (KEY=VALUE, one a line; its Game settings), given to the host after the launcher's settings and env.txt, so they win for
     * this game; env-&lt;title ID&gt;.txt in the app's folder (adb) comes after them. "" = none
     */
    /** GPU timing (Game settings): "segment" or "submission" passed to the host as DM_NVN_GPU_TS, null for the game's default (its profile's gpu_timestamps) */
    static String gpuTs(Context c, String titleId) { return of(c).getString(gameKey("gpu_ts", titleId), null); }
    static void gpuTs(Context c, String titleId, String mode) { put(c, gameKey("gpu_ts", titleId), mode); }

    /** Whether the launcher takes the adb control commands of the intents that start it (AdbControl: add a game, start Prepare, install or pick a GPU driver, export or
     *  import a pack; android/TESTING.md): a test build always; a play or release build only while Settings › Help › ADB control (debug) is on, off by default */
    // PEANUTS: the Peanuts Native release counts as a release here too. It is built with -PnxApp=peanuts, which made it a "test build" for this gate: its exported
    // MainActivity took the control extras (add a game, start Prepare, import a pack, install a GPU driver from a zip) from any app on the device, in 0.1.0 and 0.1.1
    static boolean adbControl(Context c) { return AdbControl.allowed(BuildConfig.NX_PLAY || BuildConfig.NX_RELEASE, of(c).getBoolean("adb_control", false)); }
    static void adbControl(Context c, boolean on) { of(c).edit().putBoolean("adb_control", on).commit(); }

    /** Keep the screen on while a game is prepared (Settings › System, on by default): Home keeps it on while the job runs and its card shows (Ondevice) */
    static boolean keepScreenPreparing(Context c) { return of(c).getBoolean("keep_screen_preparing", true); }
    static void keepScreenPreparing(Context c, boolean on) { of(c).edit().putBoolean("keep_screen_preparing", on).commit(); }

    /**
     * Update a game's shaders by themselves (Settings › System, on by default): when a game's library is not this app version's and the dump can make it, Home's check
     * and Play start the update in the background (Ondevice.autoUpdate, with its quick check first). Off: nothing starts by itself; the card says "Ready · update"
     * and the game's page offers Update shaders
     */
    static boolean autoShaderUpdate(Context c) { return of(c).getBoolean("auto_shader_update", true); }
    static void autoShaderUpdate(Context c, boolean on) { of(c).edit().putBoolean("auto_shader_update", on).commit(); }

    /** Game language (Game settings): a console language code (GameLanguage.CODES) passed as DM_LANG, null for the phone's language (the default) */
    static String gameLang(Context c, String titleId) { return of(c).getString(gameKey("lang", titleId), null); }
    static void gameLang(Context c, String titleId, String code) { put(c, gameKey("lang", titleId), code); }

    /** The optional shader update's row (GameSettings) was dismissed for this game at this shader library version (dev.nxnative.android.Chains.VK()): it comes back with the next version */
    static boolean shaderUpdateDismissed(Context c, String titleId, String chain) { return chain.equals(of(c).getString(gameKey("shader_update_dismissed", titleId), "")); }
    static void dismissShaderUpdate(Context c, String titleId, String chain) { put(c, gameKey("shader_update_dismissed", titleId), chain); }
    /** The folded row opened again (GameSettings: a tap on "Shaders: built while playing") */
    static void undismissShaderUpdate(Context c, String titleId) { put(c, gameKey("shader_update_dismissed", titleId), null); }

    static String gameEnv(Context c, String titleId) { return of(c).getString(gameKey("env", titleId), ""); }

    /**
     * Game settings › Shaders while playing (on by default; the game page's shaders row and its Advanced section; Settings › Advanced links DM_VK_LAYER here): off gives
     * the host DM_VK_LAYER=0 (GameActivity), so nothing is built while the game runs, and a game with no shader library is then held back from Play as before (Shaders needed)
     */
    static boolean layerBuild(Context c, String titleId) { return of(c).getBoolean(gameKey("layer_build", titleId), true); }
    static void layerBuild(Context c, String titleId, boolean on) { of(c).edit().putBoolean(gameKey("layer_build", titleId), on).commit(); }

    /** The game's own lines as the shader layer's rules read them (ShaderLibs.layerCovers): with DM_VK_LAYER=0 added while {@link #layerBuild} is off */
    static String layerEnv(Context c, String titleId) {
        String e = gameEnv(c, titleId);
        return layerBuild(c, titleId) ? e : (e.isEmpty() ? "" : e + "\n") + "DM_VK_LAYER=0";
    }

    /** The one-time explanation at the first start of a game that builds its shaders as it plays (MainActivity.launch) was shown */
    static boolean layerExplained(Context c, String titleId) { return of(c).getBoolean(gameKey("layer_explained", titleId), false); }
    static void markLayerExplained(Context c, String titleId) { of(c).edit().putBoolean(gameKey("layer_explained", titleId), true).commit(); }
    static void gameEnv(Context c, String titleId, String text) { put(c, gameKey("env", titleId), text == null || text.trim().isEmpty() ? null : text.trim()); }

    private static void put(Context c, String key, String v) {
        if (v == null) of(c).edit().remove(key).commit();
        else of(c).edit().putString(key, v).commit();
    }

    /**
     * The user clock the next game start gets: "YYYY-MM-DDTHH:MM[:SS]" (the host's DM_TIME), "" = the phone's clock. A DM_TIME or
     * DM_TIME_OFFSET line in env.txt still wins for a run; DM_FIXED_TIME= overrides both (deterministic replays).
     */
    static String timeOverride(Context c) { return of(c).getString("time_override", ""); }
    static void timeOverride(Context c, String v) { put(c, "time_override", v == null || v.isEmpty() ? null : v); }

    /**
     * Folders the user picked (main screen, Folders…), as /storage paths; null = the default. Kept in the app's preferences, so an APK update keeps them (an
     * uninstall does not). "pack_<title ID>": the game's pack folder (pack.tsv and shaders/; default the app's packs/<id> when it holds one, else
     * <game>/../<id>-work/android-pack, Pack.find; the older single-game "pack" key is still read when it holds a pack of that title, Folders.packFor);
     * "save_<title ID>": the game's save folder, given to the host as DM_SAVE (default the app's saves/<id>, AppStorage.save).
     */
    static String folder(Context c, String key) { return of(c).getString("folder_" + key, null); }
    static void folder(Context c, String key, String path) { of(c).edit().putString("folder_" + key, path).commit(); }

    /**
     * The default save folder of versions up to 0.1.0, on shared storage: <Switch2 root>/saves/<id> for the play app, saves-test/<id> for the others, the root
     * being the folder that holds the game folder or the .nup. The default is now the app's own saves/<id> (AppStorage.save); a save found here is copied in once
     * (SaveMigrate, GameActivity.saveDir), and this folder is never changed
     */
    static java.io.File oldSaveDefault(java.io.File game, String id) {
        return new java.io.File(game.getAbsoluteFile().getParentFile(), (BuildConfig.NX_PLAY ? "saves/" : "saves-test/") + id);
    }

    /** The old default save folder whose save was copied into app storage (SaveMigrate), null when none was. Written by the game's process (GameActivity) */
    static String migratedFrom(Context c, String titleId) { return of(c).getString(gameKey("save_migrated", titleId), null); }
    static void migratedFrom(Context c, String titleId, String path) { put(c, gameKey("save_migrated", titleId), path); }

    /** Where a game's save backups go (SaveStore): <Switch2 root>/save-backups/<id>, the root being the game folder's parent, for the play and the test app alike
     *  (each backup's manifest says which save folder it came from) */
    static java.io.File backupsDir(java.io.File game, String id) {
        return new java.io.File(game.getAbsoluteFile().getParentFile(), "save-backups/" + id);
    }

    /**
     * Which build a log or a screenshot came from. Play app: "Banana Native 0.1 · 6a6448d" (the version up to its "-", the commit);
     * test app: "Banana Native test · int@6a6448d" (the branch without "android-", the commit). "+dirty" follows the commit when the
     * tree had changes. The play app adds " · official" when the release key signed the APK, else " · unofficial build" (Signer). The main screen shows it and it
     * is the first line of every game log ("[nxlaunch] build ...").
     */
    static String buildTag(Context ctx) { return Signer.tag(buildTag(), BuildConfig.NX_PLAY, signers(ctx)); }

    private static String[] signers;

    /** The SHA-256 of each certificate that signed this APK (its current signers, not past ones of a rotated key), read once; empty when it cannot be read */
    static synchronized String[] signers(Context ctx) {
        if (signers != null) return signers;
        try {
            android.content.pm.SigningInfo si = ctx.getPackageManager().getPackageInfo(ctx.getPackageName(), android.content.pm.PackageManager.GET_SIGNING_CERTIFICATES).signingInfo;
            android.content.pm.Signature[] sig = si == null ? new android.content.pm.Signature[0] : si.getApkContentsSigners();
            String[] h = new String[sig.length];
            for (int i = 0; i < sig.length; i++) h[i] = Signer.sha256(sig[i].toByteArray());
            signers = h;
        } catch (android.content.pm.PackageManager.NameNotFoundException e) {
            signers = new String[0];
        }
        return signers;
    }

    /** Which key signed this APK, for logs and reports: the signer's SHA-256, first 16 hex digits */
    static String signerId(Context ctx) { return Signer.shortId(signers(ctx)); }

    /** The build identifier alone (Signer.buildId): "launcher-2@4a15067", "0.1 · 6a6448d". Home shows it under its title (the build tag would not fit a phone's width) */
    static String buildId() {
        if (!BuildConfig.NX_PEANUTS_ID.isEmpty()) return BuildConfig.NX_PEANUTS_ID;   // PEANUTS: "peanuts-native-0.1.1" (release), "peanuts-native-0.1.1-dev" (any other build): build.gradle nxPeanutsId
        return Signer.buildId(BuildConfig.NX_PLAY, BuildConfig.VERSION_NAME, BuildConfig.NX_COMMIT, BuildConfig.NX_DIRTY, BuildConfig.NX_BRANCH);
    }

    /** This build's kind (BuildKind.of on BuildConfig): preview, hotfix, critical, major, or "" for a test build */
    static String buildKind() { return BuildKind.of(BuildConfig.VERSION_NAME, BuildConfig.NX_RELEASE_KIND); }

    private static String buildTag() { return Signer.buildTag(BuildConfig.NX_PLAY, buildId(), BuildConfig.VERSION_NAME, BuildConfig.VERSION_CODE); }   // EVOLVED: 278 item 6 — "Cherry Native 1.0 · 278@<commit>"

    /** Game settings › Aspect ratio, for a game whose profile has a variant labelled w:h (Profile.aspectVariant; a native 4:3 mod): the label chosen ("4:3"), null = as
     *  shipped (16:9). GameActivity passes DM_PATCH_VARIANT=<variant> and DM_VK_PICTURE_ASPECT=<label>; the pack holds both versions (pack_android.py rewrite_variants) */
    static String aspect(Context c, String titleId) { return of(c).getString(gameKey("aspect", titleId), null); }
    static void aspect(Context c, String titleId, String label) { put(c, gameKey("aspect", titleId), label); }

    // ---- Look: theme, background, UI sounds (Settings › Appearance) ----
    static final String[] THEME_NAMES = {"Follow the system", "Light", "Dark"};
    static final String[] BACKGROUND_NAMES = {"Bananas", "Plain", "My picture"};
    /** The launcher's theme: 0 follows the system, 1 light, 2 dark (NxApp.applyTheme) */
    static int theme(Context c) { return of(c).getInt("ui_theme", 0); }
    static void theme(Context c, int v) { of(c).edit().putInt("ui_theme", v).commit(); }
    /** The launcher's background: 0 drifting bananas (the default), 1 plain, 2 the user's picture (UiLook.backgroundFile) */
    static int background(Context c) { return of(c).getInt("ui_background", 0); }
    static void background(Context c, int v) { of(c).edit().putInt("ui_background", v).commit(); }
    /** The launcher's click and focus sounds (UiSound); on by default */
    static boolean uiSounds(Context c) { return of(c).getBoolean("ui_sounds", true); }
    static void uiSounds(Context c, boolean on) { of(c).edit().putBoolean("ui_sounds", on).commit(); }
    /** Test builds: Home shows sample games (MainActivity.refreshDemo) */
    static boolean demoGames(Context c) { return of(c).getBoolean("demo_games", false); }
    static void demoGames(Context c, boolean on) { of(c).edit().putBoolean("demo_games", on).commit(); }
    // PEANUTS: (EVOLVED: 273, §14 — brought with the Peanuts UI)
    static final String FPS_VARIANT_MISSING = "60 fps is not in this game's build, so the game started at its own frame rate. Build the game again to add it.";
}
