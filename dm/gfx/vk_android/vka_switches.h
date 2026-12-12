// The switch table: every switch the Android replay reads (VKA_ENV, vka_env_str, getenv in dm/gfx/vk_android) and the DM_VK_* switches the host reads elsewhere,
// one line each, expanded by vka_ctl.c only:
//   X(name, default, kind, group, on, tmp, "description")
//   default  exactly the call site's default: a number, or an expression of V and the driver IDs (vka_ctl.c evaluates it); VKS_AT_USE when the call site computes it
//            from its own file's constants or locals, or reads the switch as a string (getenv, vka_env_str)
//   kind     live: read again after a ctl.txt "env" line; restart: read once, takes effect at the next start; env: read with getenv, live only where read at use;
//            driver: a variable of the GPU driver (Mesa / Turnip) the app sets, read by the driver when its first device is made
//   group    pool, tex, draw, sync, mem, pso, shader, present, perf, nan, dev, host, driver, misc: for the ctl.txt commands "switches [group]" and "logs <group> on|off";
//            the same names as the log groups of dm/host/dm.h, so "logs <group> on" turns on both the group's always-on lines and its log switches
//   on       the value "logs <group> on" sets ("" = not a group log switch; "off" sets 0): only live logs with a line budget or a rate that need no other switch
//   tmp      1 = a log or probe added for one bug hunt: delete it, its line and its call sites, when that hunt is over
// vka_ctl.c uses it for the kind an "env" line reports, a warning for an "env" line naming a DM_VK_* switch not listed here, the commands above, and a check at
// each VKA_ENV call site's first read that its default is the one listed here (one log line if not, so a default changed in one place only shows).
// Adding a switch: its VKA_ENV call and one line here;
// docs/env_switches.tsv keeps each switch's full meaning.
#ifndef VKA_SWITCHES_H
#define VKA_SWITCHES_H
#define VKS_AT_USE NAN
#define VKS_TABLE(X) \
    X(DM_BUILD_COMMIT,           VKS_AT_USE, env, host, "", 0, "The commit the build was made from, which the host logs at start-up; the Android launcher sets it from the...") \
    X(DM_CODEC_PICTURE_TRACE,    0, live, host, "", 1, "=<width>: traces codec reads of pictures of that width (and half-width chroma)") \
    X(DM_CTL,                    VKS_AT_USE, restart, host, "", 0, "=<file>: the host polls the file every 100 ms and runs each appended line: button presses, shot, passdump,...") \
    X(DM_FPS,                    VKS_AT_USE, restart, present, "", 0, "30 or 60: pins the frame rate the display link and frame pacing aim for; otherwise it follows the game's...") \
    X(DM_LOG,                    VKS_AT_USE, live, host, "", 0, "=<group>[,...] | all | none: the log groups whose always-on lines print (dm/host/dm.h Log groups; default none on Android); live: ctl logs <group> on|off") \
    X(DM_LONGFRAME_THREADS,      VKS_AT_USE, restart, perf, "", 0, "=<ms>: a sampler thread reads every thread's run time that often, and a [longframe] line of a frame of 100 ms...") \
    X(DM_LSFG,                   VKS_AT_USE, live, present, "", 0, "1 / 0: Lossless Scaling frame generation on or off; the launcher sets it from its Frame generation setting,...") \
    X(DM_LSFG_AUTOFLOW,          25, live, present, "", 0, "=<pct>: frame generation lowers its flow resolution a step of 25 points (not under 25 %) when its measured...") \
    X(DM_LSFG_CAP_HOLD,          3000, live, present, "", 0, "=<ms>: how long a new verdict of frame generation's refresh cap (generated frames that fit in the game's...") \
    X(DM_LSFG_DLL,               VKS_AT_USE, restart, present, "", 0, "=<file>: the Lossless.dll frame generation loads its shaders from; the launcher sets it to its private copy;...") \
    X(DM_LSFG_DUMP,              0, live, present, "", 0, "=<n>: the next n game frames that generate write the frame generation chain's images (inputs, flow input,...") \
    X(DM_LSFG_FIT,               1, live, present, "", 0, "0: frame generation's chain keeps the size of the game's picture (the window texture's crop) when the screen...") \
    X(DM_LSFG_FLOW,              VKS_AT_USE, live, present, "", 0, "=<pct>: frame generation's motion estimation resolution in % (25-100; 0 auto, the game's own resolution); the...") \
    X(DM_LSFG_GEN_PREWAIT,       1, live, present, "", 0, "Present generated images after their game frame reaches its timeline fence.") \
    X(DM_LSFG_GPUTIME,           1, live, present, "", 0, "0: no GPU timestamps around frame generation; with them, every 600 game frames that generate the log gets...") \
    X(DM_LSFG_MIN_FPS,           30, live, present, "", 0, "=<fps>: for a game whose speed follows its measured frame rate (fps_decouple), frame generation only runs...") \
    X(DM_LSFG_MULT,              VKS_AT_USE, live, present, "", 0, "=<n>: frame generation's frames per game frame, 2 to 4; the launcher sets it") \
    X(DM_LSFG_PACE_GAME,         1, live, present, "", 0, "0: frame generation paces by the present thread's clock and chains each game frame's first image on the one before (as before upstream #604)") \
    X(DM_LSFG_PCACHE,            1, restart, present, "", 0, "0: frame generation keeps no pipeline cache file (<DM_TEMP or HOME>/lsfg-<driver>.vkpc, its own beside the...") \
    X(DM_LSFG_QUALITY,           VKS_AT_USE, live, present, "", 0, "1 / 0: frame generation's quality shader set (lsfg-vk's v3.1: twice the channels in its motion passes: about...") \
    X(DM_LSFG_SCHED,             1, live, present, "", 0, "0: frame generation runs its passes in Eden's order, one generated frame after another with a barrier before...") \
    X(DM_LSFG_STILL,             1, live, present, "", 0, "0: frame generation keeps generating between identical game frames; by default after three identical game...") \
    X(DM_LSFG_TARGET,            VKS_AT_USE, live, present, "", 0, "=<fps>: a target frame rate for frame generation instead of the fixed multiplier (the multiplier follows it);...") \
    X(DM_MEM_FILEBACK,           VKS_AT_USE, restart, mem, "", 0, "0: memory pools of the kinds DM_MEM_FILEBACK_KINDS names become, at nvnMemoryPoolInitialize, a shared mapping...") \
    X(DM_MEM_FILEBACK_KEEP_MB,   VKS_AT_USE, restart, mem, "", 0, "=<MiB>: with DM_MEM_FILEBACK: a pool moved to the file at nvnMemoryPoolInitialize keeps its pages in memory...") \
    X(DM_MEM_FILEBACK_KINDS,     VKS_AT_USE, env, mem, "", 0, "=shader,texture (default, every game), shader (shader code only): shader = SHADER_CODE pools, texture = large pools that...") \
    X(DM_MEM_FILEBACK_MB,        VKS_AT_USE, env, mem, "", 0, "=<MiB>: with DM_MEM_FILEBACK_KINDS holding texture: smaller pools of that kind stay anonymous") \
    X(DM_MEM_KEEP,               VKS_AT_USE, restart, mem, "", 0, "0: no resident keeper: by default one thread, vk-keep, looks every 250 ms at up to 256 MiB of the file-backed...") \
    X(DM_MEM_KEEP_FLOOR_MB,      VKS_AT_USE, restart, mem, "", 0, "=<MiB>: with DM_MEM_KEEP: while MemAvailable (/proc/meminfo, read at most once a second) is under it the...") \
    X(DM_MEM_KEEP_MB,            VKS_AT_USE, restart, mem, "", 0, "=<MiB>: with DM_MEM_KEEP: the most the resident keeper asks back a second (a quarter of it each 250 ms pass),...") \
    X(DM_MEM_COOL_BELOW_MB,      VKS_AT_USE, restart, mem, "", 0, "=<MiB>: with DM_MEM_KEEP: while MemAvailable is under it the resident keeper writes file-backed texture pool pages back and marks them cold instead of asking pages back (0: off)") \
    X(DM_MEM_COOL_MB,            VKS_AT_USE, restart, mem, "", 0, "=<MiB>: with DM_MEM_COOL_BELOW_MB: the most the keeper cools a second (default 256)") \
    X(DM_MEM_RSSLOG,             VKS_AT_USE, restart, mem, "", 0, "=<seconds>: one [mem] rss: line at the first presented frame and every that many seconds: the process's RSS /...") \
    X(DM_NVN_CAPTURE,            VKS_AT_USE, env, host, "", 0, "=<frame>:1:<path>: writes that frame (from its first submit to its present) to one file: pool bytes,...") \
    X(DM_NVN_CAPTURE_DRY,        VKS_AT_USE, env, host, "", 0, "1: a capture that records the frame's commands and memory but submits nothing of the frame to the GPU (no...") \
    X(DM_NVN_GPU_TS,             VKS_AT_USE, env, sync, "", 0, "segment or submission: : what timestamp reports record (GPU start / end of the segment holding each report,...") \
    X(DM_NVN_SHDUMP,             VKS_AT_USE, env, shader, "", 0, "=<dir>: saves programs missing from the shader map as <key>.ctl (control section) and <key>.code, to find the...") \
    X(DM_STEADY_LEGACY,          0, restart, host, "", 0, "1 uses awake seconds since boot for standard steady points and snapshots") \
    X(DM_TEMP,                   VKS_AT_USE, env, host, "", 0, "Temporary storage folder (default $DM_ROOT/run/platform/temp); stand-in system data goes in...") \
    X(DM_VK_ADPF,                VKS_AT_USE, restart, perf, "", 0, "0: no ADPF performance hint session (APerformanceHint, vka_perf.c): the replay reports no work durations to...") \
    X(DM_VK_ADPF_GPU,            1, live, perf, "", 0, "0: ADPF work duration reports leave out the frame's GPU time (with 1 they carry it when the platform has...") \
    X(DM_VK_ADPF_PIPELINE,       1, restart, perf, "", 0, "0: the ADPF session is made plainly instead of as part of the graphics pipeline...") \
    X(DM_VK_ADPF_SPAN,           -1, live, perf, "", 0, "=<p>: ADPF reports each frame's span (recording start to the GPU end of its last submission) against p % of...") \
    X(DM_VK_ADPF_SPAN_ANY,       0, live, perf, "", 0, "1: the ADPF reports carry the frame's span against the game's shortest period (DM_VK_ADPF_SPAN 100) with any...") \
    X(DM_VK_AFF_ALL,             0, live, perf, "", 0, "=<mask>: sets the CPU affinity of every thread of the process to that CPU bit mask when the value changes...") \
    X(DM_VK_AFF_REPLAY,          0, live, perf, "", 0, "=<mask>: sets the replay worker thread's CPU affinity to that CPU bit mask when the value changes") \
    X(DM_VK_BANDS,               1, live, tex, "", 0, "0: a tracked block-linear 2D texture whose storage the CPU wrote is re-uploaded whole instead of only the...") \
    X(DM_VK_BAR_KEEP,            1, live, sync, "", 0, "1: a game barrier inside an open draw pass is taken inside the pass when no draw of the pass wrote memory...") \
    X(DM_VK_BAR_NARROW,          1, live, sync, "", 0, "0: records every game barrier outside a draw pass as a full barrier at once, as before 2026-11-10; default 1:...") \
    X(DM_VK_BC_RT,               1, live, draw, "", 0, "0: a block-compressed texture drawn into through an uncompressed view of its blocks (a GPU block encoder) is...") \
    X(DM_VK_BIGIMG_MB,           64.0, live, tex, "", 0, "=<MiB>: logs a large image: line (texture serial, size, format, flags, pool) for each image whose memory is...") \
    X(DM_VK_BIND_LOG,            VKS_AT_USE, live, draw, "", 0, "=<hex key>[,…]: logs the binding records of those compute shaders' dispatches (the first 12 in all): each...") \
    X(DM_VK_BIND_LOG_ALL,        0, live, draw, "", 1, "1/2: with DM_VK_BIND_LOG, every binding of the logged dispatches (2 also dumps their bytes)") \
    X(DM_VK_BISECT,              VKS_AT_USE, live, draw, "", 0, "=<stage>:<mask hex>:<value hex>: drops the draws (NVN stage 0 vertex, 1 pixel, 2 geometry, 3 and 4...") \
    X(DM_VK_CAPTURE,             VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<dir>: writes every SPIR-V module the game creates to <dir>/<key>.spv; the NSP script's Vulkan shader...") \
    X(DM_VK_CB_RELEASE,          0, live, mem, "", 0, "=1: an experiment for the memory maps that grow at each area change: the replay's command buffers (submission...") \
    X(DM_VK_CHUNK,               600, live, sync, "", 0, "=<n>: a long submission goes to the queue in parts: after n draws of the part in progress it is ended and...") \
    X(DM_VK_CHUNK_PASS,          600, live, sync, "", 0, "=<n>: a part is also ended and submitted inside an open pass after n draws, when the pass can be split there...") \
    X(DM_VK_CLASSIC_RP,          VKS_AT_USE, restart, draw, "", 0, "1: the game's passes as VkRenderPasses begun with imageless framebuffers instead of dynamic rendering,...") \
    X(DM_VK_COALESCE_PCT,        40, live, mem, "", 0, "=<percent>: the share of vm.max_map_count the process's memory maps must reach before the Vulkan replay joins...") \
    X(DM_VK_COMPILER_BG_CORES,   1, restart, pso, "", 0, "1: pins background pipeline compiler threads (vk-psopt, vk-prewarm, vk-psoasync) to non-prime CPU cores so they never preempt vk-replay or the main game thread; 0 leaves scheduling to the kernel.") \
    X(DM_VK_COPY_FMT,            1, live, tex, "", 0, "Use the texture formats for copies and convert between linear and sRGB colour") \
    X(DM_VK_CRASH_TRACE,         0, restart, sync, "", 0, "1: tracks GPU completion of guest render passes and compute dispatches. On a hang, reports the last observed...") \
    X(DM_VK_CRUMBS,              VKS_AT_USE, restart, sync, "", 0, "=<level>: GPU breadcrumbs: the GPU writes a number into host memory at each part's start and end of a...") \
    X(DM_VK_CS_ASYNC,            1, live, pso, "", 0, "0: the frame waits for a compute pipeline a dispatch needs; 1 a compute pipeline the map lacks is made on the...") \
    X(DM_VK_CS_SHARED_OVER,      0, live, shader, "", 0, "1: makes compute programs whose shared memory exceeds the device's maxComputeSharedMemorySize anyway (by...") \
    X(DM_VK_CS_WAIT_MS,          150, live, pso, "", 0, "=<ms>: how long a dispatch waits for a compute pipeline that neither the map nor the pipeline cache has...") \
    X(DM_VK_DEPTH_BOUNDS,        1, restart, dev, "", 0, "0: ignores NVN's depth bounds (nvnCommandBufferSetDepthBounds), as before they were applied; by default a...") \
    X(DM_VK_DEVICE_FAULT,        VKS_AT_USE, restart, sync, "", 0, "0: leaves VK_EXT_device_fault off; by default, on a device that has it, a lost device's fault report (the...") \
    X(DM_VK_DIRECT_POOLS,        1, live, tex, "", 0, "Resolve direct descriptors against the pools selected by the executing queue") \
    X(DM_VK_DISPATCH_LOG,        0, live, draw, "", 0, "1: logs one line per dispatch (its index in the frame, shader key, groups, workgroup size, shared memory,...") \
    X(DM_VK_DISPATCH_ORDER,      0, live, sync, "", 0, "1: records a full barrier after every compute dispatch, as before 2026-11-09; default 0: the barrier after a...") \
    X(DM_VK_DISPATCH_SKIP,       VKS_AT_USE, live, draw, "", 0, "=<from>[,<to>]: dispatches from..to of each frame (by DM_VK_DISPATCH_LOG's index; default to the end) are...") \
    X(DM_VK_DISPATCH_SKIP_KEY,   VKS_AT_USE, live, draw, "", 0, "=<hex key>[,…]: the dispatches of those compute shaders are recorded without their vkCmdDispatch, as...") \
    X(DM_VK_DISP_OBJ,            VKS_AT_USE, env, draw, "", 0, "=<hex key>[,…] or 1: (Android, restart) takes each dispatch of those shaders as one object's, known by the...") \
    X(DM_VK_DISP_OBJ_EVERY,      600, live, draw, "", 0, "=<frames>: with DM_VK_DISP_OBJ, the frames between its lines (default 600)") \
    X(DM_VK_DLSS,                3, live, present, "", 0, "what draws NVN2's DLSS in place of the network (vka_dlss.c): 4 FSR 3.1 (vka_fsr3.c; FSR 1 when its inputs do...") \
    X(DM_VK_DLSS_JX,             1, live, present, "", 0, "the sign of the DLSS jitter's x for the stand-in upscalers (default 1; -1 for A/B)") \
    X(DM_VK_DLSS_JY,             1, live, present, "", 0, "the sign of the DLSS jitter's y for the stand-in upscalers (default 1; -1 for A/B)") \
    X(DM_VK_DLSS_SHARP,          15, live, present, "", 0, "=<0..100>: the DLSS stand-in's RCAS sharpening; the launcher's Temporal sharpness (0..30) for dlss_standin...") \
    X(DM_VK_DLSS_UNJITTER,       1, live, present, "", 0, "FSR 1 stand-in: how much of the frame's jitter EASU's sampling position is moved by (default 1; 0 off, -1 for...") \
    X(DM_VK_DONE_LAST,           0, live, sync, "", 0, "1: the completion thread waits for the last fence handed to the queue instead of the next one, as before (it...") \
    X(DM_VK_DRAW,                -1, live, draw, "", 0, "0 / 1: turns draws and dispatches off or on (their records are skipped; events, counters and fences still...") \
    X(DM_VK_DRAW_SKIP_KEY,       VKS_AT_USE, restart, draw, "", 0, "=<hex pixel shader key>[,…]: the draws of those pixel shaders are not drawn (their render pass still opens...") \
    X(DM_VK_DRIVER,              VKS_AT_USE, restart, dev, "", 0, "=<folder> or =<file>.so: a custom Vulkan driver (a folder with a meta.json naming its library, loaded through...") \
    X(DM_VK_DRV_MEMO,            1, live, draw, "", 0, "a driver segment (c0, c2, the push bank) or the gmem table whose bytes equal the last draw's binds the same...") \
    X(DM_VK_DRV_STAMP,           1, live, draw, "", 0, "0: a graphics stage's driver segment (c0, c2, the push bank) is filled and compared with the last draw's at...") \
    X(DM_VK_DS_FIRST_HERE,       1, live, tex, "", 0, "=0: a depth / stencil target's first content (its zero clear, a zero-shared image's new memory) goes through...") \
    X(DM_VK_DYN_FILTER,          1, live, draw, "", 0, "0 / 2: 1 skips dynamic state and pipeline binds equal to the last ones; 0 sets them at every draw; 2 sets...") \
    X(DM_VK_EAGER_TEX,           0, live, tex, "", 0, "1: a texture pool slot makes and uploads its texture when the slot is written, and the image cache keeps...") \
    X(DM_VK_OOT_LIGHT_ATLAS_PREFETCH, 0, live, tex, "", 0, "1: prepare Hyrule Field's baked-lighting atlases when their sampled pool slots are written") \
    X(DM_VK_ENC,                 1, live, sync, "", 0, "0: the replay makes its vkCmd* calls itself instead of through the command encoder thread (vka_enc.c,...") \
    X(DM_VK_ENC_BATCH,           4096, live, sync, "", 0, "=<bytes>: the replay feeds the command encoder thread in batches of that many bytes instead of waking it for...") \
    X(DM_VK_ENC_SPIN,            200, live, sync, "", 0, "=<us>: how long the command encoder thread and the replay thread wait for each other on WFE before they sleep...") \
    X(DM_VK_ENC_TAIL,            16384, live, sync, "", 0, "=<bytes>: the command encoder thread tells the replay thread how far it has got (its tail: a store, a full...") \
    X(DM_VK_EVENT_GATE,          VKS_AT_USE, restart, sync, "", 0, "0: a GPU wait for an event the CPU sets parks the replay of its queue, as in v0.2.8, instead of being a gate...") \
    X(DM_VK_EVENT_LOG,           VKS_AT_USE, restart, sync, "", 0, "=<n>: logs the first n parks, gates and releases at GPU waits: the queue, the submission, the wait and the...") \
    X(DM_VK_EVENT_PARK_MS,       VKS_AT_USE, restart, sync, "", 0, "=<ms>: how long a queue parked at a GPU wait waits for its producer before it is released with a [RED] line...") \
    X(DM_VK_EVENT_WAIT,          VKS_AT_USE, restart, sync, "", 0, "0: every GPU event and sync wait passes at once, as before 2026-11-09: submissions run in the order the game...") \
    X(DM_VK_FD_ALIAS,            VKS_AT_USE, restart, mem, "", 0, "0: on a driver without working placed maps, the readiness check and the replay's device do not try guest...") \
    X(DM_VK_FG,                  VKS_AT_USE, env, host, "", 0, "(read outside vk_android) not read as a switch: a prefix in the Vulkan replayer's list of the live run's settings it does not take from...") \
    X(DM_VK_FG_OWNFMT,           1, live, present, "", 0, "0: makes frame generation blit a window texture that shares its image with another format in the image's...") \
    X(DM_VK_FG_REFRESH_CAP,      1, live, present, "", 0, "frame generation makes no more images per game frame than the panel's refreshes in the game's period (display...") \
    X(DM_VK_FIRST_EDGES_AFTER_UPLOAD, 0, restart, tex, "", 0, "1: hash edges after the first tracked compressed texture upload") \
    X(DM_VK_FOUT_COMPS,          1, live, shader, "", 0, "0: pixel shaders' colour outputs write every component of their targets, as before, instead of only the...") \
    X(DM_VK_FOUT_RETYPE,         1, live, draw, "", 0, "=0: a pixel shader's float output into a UINT / SINT attachment is not retyped (vka_spv_fout_retype); that...") \
    X(DM_VK_FRAME_RATE,          1, live, present, "", 0, "0: the window is not given the game's frame rate (ANativeWindow_setFrameRate, held by DM_VK_FRAME_RATE_HOLD);...") \
    X(DM_VK_FRAME_RATE_HOLD,     5000, live, present, "", 0, "=<ms>: the window's frame rate is the highest the game used in that time: up at once, down only after the...") \
    X(DM_VK_FSR,                 0, live, present, "", 0, "1: the picture is scaled up to the window with AMD FidelityFX Super Resolution 1 (EASU, then RCAS sharpening;...") \
    X(DM_VK_FSR3_JX,             1, live, present, "", 0, "=<factor>: multiplies the game's jitter x before FSR 3.1 (sign checks); DM_VK_FSR3_JY, DM_VK_FSR3_MX,...") \
    X(DM_VK_FSR3_JY,             1, live, present, "", 0, "see DM_VK_FSR3_JX") \
    X(DM_VK_FSR3_MX,             1, live, present, "", 0, "see DM_VK_FSR3_JX") \
    X(DM_VK_FSR3_MY,             1, live, present, "", 0, "see DM_VK_FSR3_JX") \
    X(DM_VK_FSR3_OUT_H,          0, live, present, "", 0, "see DM_VK_FSR3_OUT_W") \
    X(DM_VK_FSR3_OUT_W,          0, live, present, "", 0, "=<pixels>: FSR 3.1 upscales to this width (with DM_VK_FSR3_OUT_H) and a linear blit takes that to the game's...") \
    X(DM_VK_FSR3_RESET,          0, live, present, "", 0, "1: FSR 3.1 drops its history every frame (no accumulation)") \
    X(DM_VK_FSR3_SHARP,          0.5, live, present, "", 0, "=<0-1>: FSR 3.1's sharpening (RCAS): 1 the most, 0 off; the launcher's Sharpness slider sets it (its step /...") \
    X(DM_VK_FSR3_WAVE,           V.driver_id == VK_DRIVER_ID_MESA_TURNIP, restart, present, "", 0, "=0|1: FSR 3.1's luma and shading pyramids reduce with quad shuffles (1, where compute reports them) or with...") \
    X(DM_VK_FSR_SHARP,           0.25, live, present, "", 0, "=<stops>: DM_VK_FSR's RCAS sharpening in stops: 0 is the strongest, each stop halves it (AMD's scale,...") \
    X(DM_VK_GATE_EVENT,          VKS_AT_USE, restart, sync, "", 0, "0: a gate (a GPU wait for an event the CPU sets, DM_VK_EVENT_GATE) has no host event: the gated work waits...") \
    X(DM_VK_GMEM_REACH,          0, restart, mem, "", 0, "=<MiB>: with DM_VK_SB_PEEK, each 64-bit word among the first 32 of a peeked storage buffer that lies in a...") \
    X(DM_VK_GPL,                 VKS_AT_USE, restart, pso, "", 0, "0: graphics pipeline libraries off: a pipeline the cache lacks is made whole instead of linked from stage...") \
    X(DM_VK_GPL_GIVEUP,          3, live, pso, "", 0, "=<n>: graphics pipeline libraries are turned off for the run after n refused pre-rasterization libraries...") \
    X(DM_VK_GPL_PROBE,           0, live, pso, "", 0, "1: the first refused pre-rasterization library runs a probe that makes it again with one thing changed at a...") \
    X(DM_VK_GPUPROF,             0, live, perf, "", 0, "=<n>: times one frame in n step by step with GPU timestamps between the full barriers: gpu prof: lines with...") \
    X(DM_VK_GPUPROF_LIST,        0, live, perf, "", 0, "1: with DM_VK_GPUPROF, logs every step of the timed frame in order (source line, draws, ops, pass)") \
    X(DM_VK_GPUPROF_MESH,        0, live, perf, "", 0, "1: with DM_VK_GPUPROF, makes each task and mesh dispatch of the mesh draws through compute a step of its own...") \
    X(DM_VK_GPUPROF_SPLIT,       0, live, perf, "", 0, "=<n>: with DM_VK_GPUPROF, ends each render pass of the timed frame after every n draws and opens it again...") \
    X(DM_VK_GPU_FLOOR,           100, live, perf, "", 0, "=<pct>: the GPU clock floor: through VK_QCOM_queue_perf_hint in % of the highest clock (0 the driver's...") \
    X(DM_VK_GPU_FLOOR_ADPF,      1, live, perf, "", 0, "0: no GPU clock floor without VK_QCOM_queue_perf_hint; with 1 the ADPF session reports each frame's span and...") \
    X(DM_VK_GPU_FLOOR_AUTO,      0, live, perf, "", 0, "1 / 2: 1: the floor follows each frame's span (recording start to GPU end, p90 over 30 frames) against its...") \
    X(DM_VK_GPU_FLOOR_HI,        2.0, live, perf, "", 0, "=<ms>: DM_VK_GPU_FLOOR_AUTO=1 raises the floor a step when the span's p90 is within that many ms of the period") \
    X(DM_VK_GPU_FLOOR_KGSL,      1, restart, perf, "", 0, "0: no GPU clock floor through KGSL (a power constraint on the queue's kernel context, for drivers without...") \
    X(DM_VK_GPU_FLOOR_LO,        5.0, live, perf, "", 0, "=<ms>: DM_VK_GPU_FLOOR_AUTO=1 lowers the floor a step when the span's p90 is more than that many ms below the...") \
    X(DM_VK_GPU_FLOOR_LOG,       0, live, perf, "1", 0, "1 / 2: 1 logs each change of the automatic GPU clock floor (frame, span p90, period); 2 also every floor the...") \
    X(DM_VK_GPU_FLOOR_PERIOD,    0.0, live, perf, "", 0, "=<ms>: the period every GPU clock floor aims at (DM_VK_GPU_FLOOR_AUTO=1, the ADPF floor); 33.3 the cap before...") \
    X(DM_VK_GPU_TAKEOVER_RELOAD, 0, live, tex, "", 1, "1/2: a texture taking over a GPU-owned image of a dead pool (2: any) reloads it") \
    X(DM_VK_GSR2_BOXMOTW,        NAN, live, present, "", 0, "=<w>: overrides the GSR2 tune's motion -> history box shrink (dev A/B on top of the row)") \
    X(DM_VK_GSR2_BSMOV,          NAN, live, present, "", 0, "=<0..1>: overrides the GSR2 tune's history box shrink along the motion ramp") \
    X(DM_VK_GSR2_CLARITY,        2, live, present, "", 0, "=<0..4>: the GSR2 stand-in's Motion clarity step: 0 Steadiest .. 2 Balanced (tune m2) .. 4 Clearest (less...") \
    X(DM_VK_GSR2_HMIN,           0.1f, live, present, "", 0, "=<h>: GSR2's history weight floor") \
    X(DM_VK_GSR2_KFOV,           1, live, present, "", 0, "=<k>: GSR2's depth-clip field-of-view factor") \
    X(DM_VK_GSR2_MINLERP,        0.3f, live, present, "", 0, "=<m>: GSR2's minimum lerp contribution") \
    X(DM_VK_GSR2_MV,             1, live, present, "", 0, "the sign of the game's motion vectors for GSR2 (default 1; -1 for A/B)") \
    X(DM_VK_GSR2_MVNEAR,         NAN, live, present, "", 0, "=<0|1>: overrides the GSR2 tune's motion source: 1 the output pixel's render texel, 0 bilinear") \
    X(DM_VK_GSR2_SFCAP,          NAN, live, present, "", 0, "=<cap>: overrides the GSR2 tune's cap of the still-pixel history box size (upstream 20)") \
    X(DM_VK_GSR2_TUNE,           -1, live, present, "", 0, "=<0..7>: forces a GSR2 tune row instead of the Motion clarity step: 0 m1, 1 r3, 2 upstream, 3..7 c0..c4;...") \
    X(DM_VK_GSR2_VK,             NAN, live, present, "", 0, "=<slope>: overrides the GSR2 tune's velocity rejection slope (per pixel of a 640x360 grid)") \
    X(DM_VK_GSR2_VLO,            NAN, live, present, "", 0, "=<px>: overrides the GSR2 tune's velocity rejection threshold (pixels of a 640x360 grid)") \
    X(DM_VK_GSR2_VREJ,           NAN, live, present, "", 0, "=<0..1>: overrides the GSR2 tune's velocity rejection strength") \
    X(DM_VK_GS_CLAIM,            1, restart, shader, "", 0, "0: geometry shaders' memory writes are not put under a per-primitive claim (vka_spv_gs_claim): they are...") \
    X(DM_VK_GS_FILL,             V.driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY, restart, shader, "", 0, "0 / 1: a geometry shader that may end a run without emitting anything emits one degenerate primitive instead...") \
    X(DM_VK_GS_LINK,             1, live, shader, "", 0, "0: a geometry shader is not given outputs for the pixel shader's inputs it does not write (vka_spv_gs_link):...") \
    X(DM_VK_GS_SPV,              VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<file>: a geometry shader SPIR-V module t_android_spvpatch runs the memory write claim rewrite on and checks") \
    X(DM_VK_GUEST_FPCR,          VKS_AT_USE, restart, dev, "", 0, "1: the replay's threads and the driver's compiles (device creation, shader modules, pipelines) keep the FPCR...") \
    X(DM_VK_GW_HOSTWRITE,        0, live, tex, "", 1, "=<mode>: what a CPU write into a GPU-written image does (experiment)") \
    X(DM_VK_GW_HOSTWRITE_LOG,    64, live, tex, "", 1, "=<n> (default 64): with DM_VK_GW_HOSTWRITE, the most lines") \
    X(DM_VK_GW_SORT_KEEP,        1, live, tex, "", 0, "0: the live images are sorted by storage address again at every submission start with a done GPU write into...") \
    X(DM_VK_HALF_BCAST,          V.driver_id == VK_DRIVER_ID_MESA_TURNIP, restart, shader, "", 0, "0 / 1 / =<stage mask>: half-subgroup shuffles as two broadcasts and a select in task and mesh shaders (1)...") \
    X(DM_VK_HANG_EXIT,           1, live, sync, "", 0, "0: after a GPU hang the game runs on without the GPU instead of the host exiting") \
    X(DM_VK_HANG_S,              6.0, live, sync, "", 0, "=<s>: the seconds a fence may stay unreached before a GPU hang is declared") \
    X(DM_VK_HOOKDIR,             VKS_AT_USE, restart, dev, "", 0, "=<folder>: where libadrenotools' hook libraries are for DM_VK_DRIVER; default the folder libnxhost.so was...") \
    X(DM_VK_HOSTMEM,             0, restart, mem, "", 0, "=1: the instance and the device are made with an allocator of the replay's (vka_hostmem.c), and the memory...") \
    X(DM_VK_ID_LOG,              0, live, tex, "", 0, "=<first texture ID>: id log: lines for that texture ID and the DM_VK_ID_LOG_N - 1 after it: each registration...") \
    X(DM_VK_ID_LOG_N,            16, live, tex, "", 0, "=<n>: with DM_VK_ID_LOG, how many texture IDs from the first one are logged") \
    X(DM_VK_IMGMEM,              1, live, tex, "", 0, "images under 4 MiB that the driver does not want dedicated share 64 MiB blocks of their memory type...") \
    X(DM_VK_IMGMEM_BLOCK_MB,     VKS_AT_USE, restart, tex, "", 0, "=<MiB>: the size of the blocks small images share, 8 to 64 (a power of two; default 64): a smaller block empties sooner...") \
    X(DM_VK_IMGMEM_FIT,          1, restart, tex, "", 0, "1: an image takes the fullest block it fits, so blocks drain and are freed; 0: the newest block first (before 2026-12-08)") \
    X(DM_VK_IMG_AGE,             0, live, tex, "", 0, "=<frames>: at most every 60 frames the texture cache evicts uploadable images unused for that many frames") \
    X(DM_VK_IMG_DRAIN_MB,      256, live, tex, "", 0, "=<MiB>: while the image blocks hold more free space than this, the blocks whose every image may be uploaded again are emptied and freed; 0: off") \
    X(DM_VK_IMG_MOVE_MB,        32, live, tex, "", 0, "=<MiB>: the block drain also empties blocks over half free by moving their images in use or GPU-written, with their content, up to that much a pass, when nothing earlier is on the GPU; 0: evictions only") \
    X(DM_VK_IMG_DEFICIT,         -1, live, tex, "", 0, "1: under the reserve, half of what MemAvailable lacks comes off the texture cache's limit at each update (never under the working set); 0 off; default -1: on while file-backed pools are counted out") \
    X(DM_VK_IMG_DIAG,            0.0, live, tex, "", 0, "=<s>: the image cache pressure line every s seconds: the cache's limit, its images and working set,...") \
    X(DM_VK_IMG_FB_AVAIL,        1, live, tex, "", 0, "0: the file-backed pools' bytes count as free memory in the texture cache's RAM rule, as before (default 1: counted out of MemAvailable once at least the reserve)") \
    X(DM_VK_IMG_GPU_AVAIL_MB,    0, live, tex, "", 0, "=<MiB>: GPU-written images unused for 120 frames may be evicted while MemAvailable is under this many MiB") \
    X(DM_VK_IMG_GPU_REDRAWN,     1, live, tex, "", 0, "=0: under memory pressure any GPU-written image unused 120 frames may go, also one drawn once (its content is lost: Ocarina's plaid floor); default 1: only one the game draws again before reading") \
    X(DM_VK_IMG_HOLD,            0, live, tex, "", 0, "1: while MemAvailable is under the reserve the texture cache's limit does not rise above the last one") \
    X(DM_VK_IMG_KEEP_FRAMES,     300, live, tex, "", 0, "=<frames>: while the file-backed pools' deficit gives memory back, every image used in the last that many frames stays (default 300)") \
    X(DM_VK_IMG_LIMIT_MB,        0, live, tex, "", 0, "=<MiB>: the texture cache's limit instead of the measured one and of the profile's low_ram_img_cache_max_mb...") \
    X(DM_VK_IMG_PARK_DRAWN_ONCE, 1, live, tex, "", 0, "=0: a parked GPU-written image the game read long after drawing it expires after DM_VK_IMG_PARK frames like the others (its content is lost: Ocarina's plaid floor); default 1: it stays until a new image is made over its storage or its pool goes") \
    X(DM_VK_IMG_PARK,            0, live, tex, "", 0, "=<frames>: an image whose last texture object was finalized waits that many frames and a new texture object of the same storage and shape takes it again") \
    X(DM_VK_IMG_PSI,             1, live, tex, "", 0, "1 / 0: the texture cache's answer to memory pressure (/proc/pressure/memory): 1 watches it with hysteresis...") \
    X(DM_VK_IMG_PSI_EASE,        VKS_AT_USE, live, tex, "", 0, "=<percent>: the some avg10 below which the pressure policy lets go, once MemAvailable also holds the reserve...") \
    X(DM_VK_IMG_PSI_HOLD,        VKS_AT_USE, live, tex, "", 0, "=<percent>: the some avg10 at which the texture cache answers memory pressure: the reserve becomes an eighth...") \
    X(DM_VK_IMG_PSI_SHRINK,      VKS_AT_USE, live, tex, "", 0, "=<percent>: the some avg10 from which the cache gives an eighth of the image bytes that are not its working...") \
    X(DM_VK_IMG_RESERVE_MB,      0, live, tex, "", 0, "0 / =<MiB>: the RAM the texture cache's limit keeps free: 0 a 32nd of MemTotal and at least 512 MiB, an...") \
    X(DM_VK_IMG_RETYPE,          1, live, tex, "", 0, "0: a compute shader's float storage images bound to integer textures (an R32_UINT view of an RGB9E5 target)...") \
    X(DM_VK_IMG_SAMP_MEMO,       0, restart, tex, "", 0, "Reuse combined sampled image and sampler descriptors during recording.") \
    X(DM_VK_IMG_SPV,             VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<file>:<binding>[,…]: SPIR-V modules and the set 0 binding of a float storage image in each that...") \
    X(DM_VK_IMG_SUPERSEDE,       0, live, tex, "", 0, "1: GPU-written images whose storage a texture of another size took are evicted like uploadable ones after 30 unused frames") \
    X(DM_VK_IMG_UPDATE_MS,       0, live, tex, "", 0, "=<ms>: the texture cache limit is measured again once that much time went by, not only every 60 frames") \
    X(DM_VK_IMG_UPGRADE,         1, live, tex, "", 0, "0: a texture bound as a shader image without NVN's IMAGE flag is no longer remade with storage use, and an...") \
    X(DM_VK_IMG_WATCH,           VKS_AT_USE, live, tex, "", 1, "=<serial>[,...]: logs where those images are written each frame (img watch lines)") \
    X(DM_VK_IMG_WATCH_LINES,     400, live, tex, "", 1, "=<n> (default 400): with DM_VK_IMG_WATCH, the most lines") \
    X(DM_VK_IMPORT_PROGRESS,     VKS_AT_USE, env, shader, "", 0, "Android import worker and game path for the saved compute cursor for this driver configuration; while it is not complete the boot hold makes the library's compute pipelines.") \
    X(DM_VK_IND_PEEK,            0, live, draw, "1", 0, "1: logs each indirect draw's arguments as guest memory holds them while the draw is recorded (what the GPU...") \
    X(DM_VK_IND_PEEK_LINES,      200, live, draw, "", 0, "=<n>: with DM_VK_IND_PEEK, how many ordinary lines are logged (default 200)") \
    X(DM_VK_INSTANCE,            0, live, draw, "", 0, "1: runs of direct indexed draws that repeat one mesh and move only one vertex and one pixel uniform block by...") \
    X(DM_VK_INSTANCE_FAST,       1, live, draw, "", 0, "0: a draw joins an instanced run only through the full path (the descriptor walk), never by the fast...") \
    X(DM_VK_KGSL_FILTER,         1, restart, dev, "", 0, "0: leaves the Vulkan driver's own kernel calls as they are; with 1 the libraries the driver brings call ioctl...") \
    X(DM_VK_KIRBY_PROBE_SHOT,    0, live, draw, "", 1, "Kirby over-lit menu hunt: a probe screenshot request") \
    X(DM_VK_KIRBY_TILE_LIGHTS,   0, live, draw, "", 1, "Kirby over-lit menu hunt: tile-light experiment mode") \
    X(DM_VK_LAYER,               1, restart, shader, "", 0, "0: no run-time shader layer: a shader the prepared library lacks is only noted ([shaders-missing],...") \
    X(DM_VK_LAYER_DIR,           VKS_AT_USE, restart, shader, "", 0, "=<folder>: the run-time shader layer's folder (requests in req/, the layer in...") \
    X(DM_VK_LAYER_DROP,          VKS_AT_USE, restart, shader, "", 0, "=<n>: a test of the shader layer: the prepared library is taken to lack the shaders whose key mod 1000 is...") \
    X(DM_VK_LC_GLOBAL,           1, restart, pso, "", 0, "the recording thread's address lookup cache lives in a global the first recording thread owns, not in TLS (a...") \
    X(DM_VK_LEVEL_SHARE,         1, live, tex, "", 0, "0: gives a texture over mip levels of another texture's storage an image of its own instead of those levels...") \
    X(DM_VK_LOG,                 VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =1: logs Vulkan object creation in the Vulkan-on-Metal layer") \
    X(DM_VK_LOW_RAM,             -1, restart, mem, "", 0, "0 / 1: the profile's low-RAM keys (low_ram_place_part_mb, low_ram_img_cache_max_mb, low_ram_app_pool_mb,...") \
    X(DM_VK_LRZ_TOUCH,           0, live, draw, "", 0, "1: before a render pass with a depth image, the depth image the pass before used is read and written back one...") \
    X(DM_VK_MAPS,                1, restart, mem, "", 0, "0: the memory maps thread is not started: no count of /proc/self/maps, no memory maps: lines, no coarser...") \
    X(DM_VK_MAPS_BUDGET,         VKS_AT_USE, live, mem, "", 0, "=<percent>: the share of vm.max_map_count from which placed segments split by write protection get their CPU...") \
    X(DM_VK_MAPS_CACHE,          1, live, mem, "", 0, "placing and giving back memory pools take the page protections from a snapshot of /proc/self/maps, read again...") \
    X(DM_VK_MAPS_COMPACT,        1, live, mem, "", 0, "0: placed segments are not compacted past DM_VK_MAPS_BUDGET (the dirty tracker's blocks still get coarser as...") \
    X(DM_VK_MAPS_COMPACT_N,      8, live, mem, "", 0, "=<n>: placed segments compacted in one round (a round at most every 20 s)") \
    X(DM_VK_MAPS_HIST,           40, live, mem, "", 0, "=<percent>: from this share of vm.max_map_count the memory maps thread logs the 10 largest groups of maps...") \
    X(DM_VK_MAPS_PERIOD_S,       5, live, mem, "", 0, "=<s>: seconds between two counts of the process's memory maps") \
    X(DM_VK_MAPS_SUBBLOCK,       VKS_AT_USE, restart, mem, "", 0, "Track 16 KiB protection changes within 256 KiB map snapshot blocks") \
    X(DM_VK_MDI_GPU,             1, live, draw, "", 0, "0: reads an indirect-count multi-draw's count on the CPU while recording and makes each record a draw of its...") \
    X(DM_VK_MEMLOG,              VKS_AT_USE, env, mem, "", 0, "=<MiB>: a memory: log line each time the replay's placed pools, images and scratch memory have taken that...") \
    X(DM_VK_MEMU_BENCH,          VKS_AT_USE, restart, shader, "", 0, "1: runs a compute benchmark once the Vulkan device is made and logs mesh bench: lines: first the invocations...") \
    X(DM_VK_MEMU_LIB,            VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<dmsh_vk.lib> t_android_memu: converts every task and mesh module of that library to compute (both GL depth...") \
    X(DM_VK_MEMU_OUT,            VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<dir>: with DM_VK_MEMU_LIB, t_android_memu writes each module (folded) and its converted forms there (keep...") \
    X(DM_VK_MEM_LOCK_WHOLE,      0, restart, mem, "", 0, "1: a memory pool placement holds the segment table's write lock for its whole duration, as before 2026-11-03...") \
    X(DM_VK_MESH,                VKS_AT_USE, restart, shader, "", 0, "0 / 1: 0 leaves VK_EXT_mesh_shader off: NVN2 task and mesh shaders run through compute (DM_VK_MESH_EMU) or...") \
    X(DM_VK_MESH_EMU,            VKS_AT_USE, restart, shader, "", 0, "1 / 0: NVN2 task and mesh draws through compute and a generated vertex shader; 1 on a device with mesh...") \
    X(DM_VK_MESH_EMU_BAR,        1, live, shader, "", 0, "0: stops the mesh draws' look-ahead at every game barrier, as before 2026-11-14; with 1 it goes on past one...") \
    X(DM_VK_MESH_EMU_BATCH,      0, live, shader, "", 0, "=<n>: the most mesh draws one batch of mesh draws through compute takes (1 to 128). Unset it is 128, and half...") \
    X(DM_VK_MESH_EMU_COND,       1, live, shader, "", 0, "0: stops the mesh draws' look-ahead at every render condition, as before 2026-11-19, and at every...") \
    X(DM_VK_MESH_EMU_HOLLOW,     0, live, shader, "", 0, "1: the mesh draws through compute keep their batches (setup and distribution passes, barriers, pass splits)...") \
    X(DM_VK_MESH_EMU_MB,         256, live, shader, "", 0, "=<MiB>: the most arena one batch of mesh draws through compute may take (one submission's with...") \
    X(DM_VK_MESH_EMU_PREDICT,    1, live, shader, "", 0, "0: the old arena sizing for an A/B: each arena starts at DM_VK_MESH_EMU_START_MB and doubles only after a...") \
    X(DM_VK_MESH_EMU_RESET,      1, restart, shader, "", 0, "0: mesh draws through compute hand out their arena across the whole submission, as before 2026-11-23; with 1...") \
    X(DM_VK_MESH_EMU_SEARCH,     0, live, shader, "", 0, "0: each mesh workgroup through compute finds its task in all 17 steps of the binary search, as before...") \
    X(DM_VK_MESH_EMU_SOA,        0, live, shader, "", 0, "0: the mesh draws through compute write their vertices vertex-major (word w of vertex v at v x words + w), as...") \
    X(DM_VK_MESH_EMU_START_MB,   16, live, shader, "", 0, "=<MiB>: the least arena a submission's mesh draws through compute get, the size every arena had at the start...") \
    X(DM_VK_MESH_EMU_VCUT,       0, live, shader, "", 0, "1: a mesh draw that Lower vegetation detail omits (DM_VK_VEGETATION=0, the profile's mesh_vegetation_cut...") \
    X(DM_VK_MESH_IND,            1, live, shader, "", 0, "0: draws an indirect mesh draw from its NVN2 record itself (x = count, y = first workgroup: nothing drawn)...") \
    X(DM_VK_MESH_LOG,            0, live, shader, "1", 0, "1: logs each task / mesh / pixel shader triple of a mesh draw once, with its first draw's workgroup count and...") \
    X(DM_VK_MESH_OCCLUSION,      0, live, shader, "", 0, "1: a batch of mesh draws through compute with a task shader the profile's mesh_occlusion lists builds a depth...") \
    X(DM_VK_MESH_PAYLOAD_DIRECT, VKS_AT_USE, env, shader, "", 0, "1: enables direct mesh payload reads for shader accesses the compute translator can resolve.") \
    X(DM_VK_MESH_PREPASS_DEPTH,  1, live, shader, "", 0, "0: the mesh_prepass_cut workaround without its depth draw: the colour pass tests LEQUAL instead of EQUAL and...") \
    X(DM_VK_MESH_PREPASS_SIDE,   1, live, shader, "", 0, "0: with the mesh_prepass_cut workaround, a cut prepass draw whose task or mesh shader writes guest memory is...") \
    X(DM_VK_MESH_PREPASS_SKIP,   -1, live, shader, "", 0, "0 / 1: the profile's mesh_prepass_cut workaround: 0 draws the listed depth-only mesh prepass draws as the...") \
    X(DM_VK_MESH_SKIP,           VKS_AT_USE, env, shader, "", 0, "=<mesh key>,...: skips the mesh draws of those mesh shaders (through compute their task and mesh work too), to find a wrong mesh draw or see what one costs...") \
    X(DM_VK_MOD_RELEASE,         1, restart, shader, "", 0, "0: every shader module is kept for the process, as before 2026-11-21, instead of being given back to the...") \
    X(DM_VK_NANSCAN,             VKS_AT_USE, restart, nan, "", 0, "1 / 2: after every render pass scans the float colour attachments (and the float storage images each dispatch...") \
    X(DM_VK_NANSCAN_BIG,         VKS_AT_USE, restart, nan, "", 0, "=<value>: with DM_VK_NANSCAN, finite texels with a channel above that value (absolute) count as infinite: to...") \
    X(DM_VK_NANSCAN_DRAWS,       VKS_AT_USE, restart, nan, "", 0, "=<from>-<to>: with DM_VK_NANSCAN=2, split only the game's passes whose index is in that range (default all)") \
    X(DM_VK_NANSCAN_DUMP,        VKS_AT_USE, live, nan, "", 0, "=<format>x<width>: with DM_VK_NANSCAN, writes level 0 of ASTC textures of that format (hex) and width to...") \
    X(DM_VK_NANSCAN_FROM,        VKS_AT_USE, restart, nan, "", 0, "=<frame>: with DM_VK_NANSCAN, scans the passes only from that frame on, so the 200 logged lines are not spent...") \
    X(DM_VK_NANSCAN_FS,          VKS_AT_USE, restart, nan, "", 0, "=<key>: with DM_VK_NANSCAN, a fragment shader key (hex) whose draw, once a frame, has its inputs scanned for...") \
    X(DM_VK_NANSCAN_LINES,       VKS_AT_USE, restart, nan, "", 0, "=<n>: with DM_VK_NANSCAN, the most result lines logged in a run (default 200)") \
    X(DM_VK_NANSCAN_SERIAL,      VKS_AT_USE, restart, nan, "", 0, "=<serial>: with DM_VK_NANSCAN=2, split only passes into the image of that texture serial (default any)") \
    X(DM_VK_NANSCAN_STEP,        VKS_AT_USE, restart, nan, "", 0, "=<n>: with DM_VK_NANSCAN=2, the pass is ended and scanned after every n draws") \
    X(DM_VK_NDSR,                4, live, present, "", 0, "=<n>: what runs in place of a game's neural upscaler (agl's NDSR network: Donkey Kong Bananza, Ocarina of...") \
    X(DM_VK_NDSR_INPUT,          VKS_AT_USE, live, present, "", 0, "linear / sqrt: what the NDSR network's input holds when DM_VK_NDSR replaces it; sqrt squares the result") \
    X(DM_VK_NDSR_SHARP,          0.25, live, present, "", 0, "=<stops>: how much FSR sharpens after scaling up in place of the neural upscaler: 0 the most, each stop...") \
    X(DM_VK_OBJCOUNT,            1, restart, mem, "", 0, "0: no Vulkan objects live (made in all): line beside the memory maps line: the replay's live images, image...") \
    X(DM_VK_OCCLUSION,           1, restart, sync, "", 0, "0: samples-passed reports are not counted with Vulkan occlusion queries: every one writes 1, as before...") \
    X(DM_VK_ONE_LANE,            VKS_AT_USE, restart, shader, "", 0, "=1: runs the profile's subgroup_one_lane shaders' subgroup operations as one-invocation subgroups on any...") \
    X(DM_VK_ONE_LANE_BASE,       VKS_AT_USE, restart, shader, "", 0, "0: a compute shader whose subgroup operations run as one-invocation subgroups takes its base module, not its...") \
    X(DM_VK_OQ_MIN1,             0, live, sync, "", 0, "1: a counted samples-passed report of 0 writes 1 (diagnostic: nothing is hidden by occlusion, report timing kept)") \
    X(DM_VK_OQ_SPLIT_PASS,       VKS_AT_USE, live, sync, "", 0, "0 or 1 to override closing a depth pass after an active occlusion query is reported. On Qualcomm when the...") \
    X(DM_VK_OVERLAY,             1, live, present, "", 0, "0: the launcher's overlay (build tag, frame rate and its items) is shown by Android views over the game...") \
    X(DM_VK_PACE_LOG,            5000, live, perf, "", 0, "=<ms>: a [vk] pace line every that many ms: intervals, fps, GPU busy and span p50/p90, the replay's recording...") \
    X(DM_VK_PACE_PROF,           16, live, perf, "", 0, "=<n>: with DM_VK_PACE_LOG, one draw in n is timed by phase for the [vk] pace cost line (ten counter reads in...") \
    X(DM_VK_PARTLOG,             0, live, sync, "", 0, "1: one line for each part a submission goes to the queue in (its draws, when it ended) and for each part the...") \
    X(DM_VK_PART_SERIAL,         0, live, sync, "", 0, "1: the queue is idle before each submission and each continuation of one is recorded, so the GPU never runs...") \
    X(DM_VK_PASS_CLEARS,         1, live, sync, "", 0, "0: clears of the bound targets are made outside the render pass instead of inside the pass over them (each...") \
    X(DM_VK_PASS_KEEP,           1, live, draw, "", 0, "0: a render target change ends the open pass at once instead of only when the next draw's targets differ") \
    X(DM_VK_PCACHE,              VKS_AT_USE, restart, pso, "", 0, "=<file>: the Vulkan pipeline cache file; 0 no file; default $DM_TEMP/vk_pipelines-fp0.bin...") \
    X(DM_VK_PCACHE_KEEP,         50, restart, pso, "", 0, "=<percent>: a pipeline cache file of another shader library is read while the shaders it holds that the new...") \
    X(DM_VK_PCACHE_SAVE_BIG_S,    0, live, pso, "", 0, "=<s>: a cache over 32 MiB outside the boot hold is saved at most every s seconds, after DM_VK_PCACHE_SAVE_CALM_S quiet ones (0: only at suspend and Stop)") \
    X(DM_VK_PCACHE_SAVE_CALM_S,   10, live, pso, "", 0, "=<s>: with DM_VK_PCACHE_SAVE_BIG_S over 0, seconds with no new pipeline before a cache over 32 MiB is saved") \
    X(DM_VK_PCACHE_SAVE_S,       20, live, pso, "", 0, "=<s>: the pipeline cache file is saved at most every s seconds while new pipelines are made, checked at each...") \
    X(DM_VK_PCACHE_SAVE_SLOW_S,  3, live, pso, "", 0, "=<s>: after a pipeline that took over 1 s on the frame path, the pipeline cache file is saved when its last...") \
    X(DM_VK_PFB_LOG,             0, live, pool, "64", 0, "=<n>: the first n pool reads of a slot that held the null view, one pfb log: line each: the texture (ID,...") \
    X(DM_VK_PFB_SPV_DIR,         VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<folder>: each .spv module there that reads the texture pool rewritten by vka_spv_pool_fb and validated") \
    X(DM_VK_PICTURE_ASPECT,      VKS_AT_USE, live, present, "", 0, "=<w>:<h>: the picture is fitted to the screen at that shape instead of the frame's own: a native 4:3 mod's...") \
    X(DM_VK_PICTURE_SIZE,        100, live, present, "", 0, "=<percent>: the game's picture is drawn at that share of its fitted (or, with DM_VK_STRETCH, stretched) size,...") \
    X(DM_VK_PLACED,              VKS_AT_USE, restart, mem, "", 0, "0: memory pools stay anonymous memory instead of placed Vulkan memory, so the GPU sees none (draws then...") \
    X(DM_VK_PLACED_PROBE,        1, restart, mem, "", 0, "0: on a driver that lists neither VK_EXT_map_memory_placed nor VK_KHR_map_memory2, the readiness check and...") \
    X(DM_VK_PLACE_GRANULE_MB,    16, restart, mem, "", 0, "=<MB>: the part size of a memory pool placed by parts (DM_VK_PLACE_PART_MB): only the parts the GPU is given...") \
    X(DM_VK_PLACE_JOIN_MB,       256, restart, mem, "", 0, "=<MB>: the largest run of parts of a memory pool placed by parts that a range given to the GPU lies across,...") \
    X(DM_VK_PLACE_LAZY,          1, restart, mem, "", 0, "0: every memory pool is placed when it is made, instead of when the GPU is first given an address in it...") \
    X(DM_VK_PLACE_PART_MB,       VKS_AT_USE, restart, mem, "", 0, "=<MB>: memory pools of at least this size are placed by parts of DM_VK_PLACE_GRANULE_MB instead of whole...") \
    X(DM_VK_PLACE_SHADER_POOLS,  VKS_AT_USE, restart, host, "", 0, "(read outside vk_android) 1: NVN SHADER_CODE memory pools are placed for their address and buffer objects over them again, as before;...") \
    X(DM_VK_POOL_EAGER,          0, live, pool, "", 0, "1: before taking the texture pool readbacks that are done, the recording thread waits (at most the hang time)...") \
    X(DM_VK_POOL_FB,             1, restart, pool, "", 0, "0: the GPU no longer reports the texture IDs shaders read through the texture pool: every module made gets...") \
    X(DM_VK_POOL_FB_EARLY,       1, live, pool, "", 0, "0: no pixel module that reports its pool reads gets EarlyFragmentTests; its depth and stencil tests then run...") \
    X(DM_VK_POOL_HANDLES,        1, live, pool, "", 0, "0: compute dispatches with a pool no longer make the images named by the handles in their uniform buffers before they run (default 1)") \
    X(DM_VK_POOL_HANDLES_LOG,    0, live, pool, "", 1, "=<lines>: with DM_VK_BIND_LOG, every handle of the logged dispatches: its texture and the slot image") \
    X(DM_VK_POOL_REL_REWRITE,    1, live, pool, "", 0, "0: a released pool-named image does not get its pool slots rewritten (default 1)") \
    X(DM_VK_POOL_REWRITE,        0, live, pool, "", 1, "=<n>: rewrites the texture pool tables (a change re-runs it)") \
    X(DM_VK_POOL_SHARE,          1, live, pool, "", 0, "0: a pool slot names only an image made for its texture's serial, as before 0.3.44-aw14; by default a texture...") \
    X(DM_VK_POOL_SHARE_FRAMES,   2, live, pool, "", 0, "=<n> (default 2): frames a released pool image stays shareable") \
    X(DM_VK_POOL_SHARE_LOG,      0, live, pool, "64", 1, "=<n>: lines naming the image a texture without one of its own got (pool share)") \
    X(DM_VK_POOL_SHARE_REDRAWN,  1, live, pool, "", 0, "(undocumented)") \
    X(DM_VK_POOL_SLOT_BIND,      0, live, pool, "", 0, "1: a direct texture or image binding writes its own view (its shape and class) into the pool table's slot, as...") \
    X(DM_VK_POOL_SWAP_LATE,      1, live, pool, "", 0, "0: a pool slot that gets a new image is written at once and an image is destroyed at its release, as before...") \
    X(DM_VK_POOL_SWAP_LATE_LIVE, 1, live, pool, "", 0, "0: a late pool slot swap looks for the old image in the map and the zombies only, not among the live images (default 1)") \
    X(DM_VK_POOL_SWAP_LATE_SAME, 1, live, pool, "", 0, "0: no late pool slot swap to the same image (default 1)") \
    X(DM_VK_PREDICT,             0, restart, pso, "", 0, "1: in the boot hold, one recorded recipe for each declared program no recipe names, compiled into a prediction store and loaded when a draw needs it...") \
    X(DM_VK_PREDICT_HEAVY,       2, restart, pso, "", 0, "=<n> (default 2): boot predictions with a .heavy shader compiling at once, each in an ordinary slot of the gate (1: one at a time; recorded keys' run alone)") \
    X(DM_VK_PREDICT_MB,          1024, restart, pso, "", 0, "=<MiB> (default 1024): the most the boot predictions' store (DM_VK_PREDICT, <cache>.pstore) keeps on disk; nothing of it stays in memory") \
    X(DM_VK_PREDICT_STOP_MS,     120000, live, pso, "", 0, "=<ms> (default 120000): the longest the boot hold waits after Skip or its end for the builds of the hold still compiling...") \
    X(DM_VK_PREFAULT,            VKS_AT_USE, restart, mem, "", 0, "0: placed maps are not faulted in after placing; a diagnostic to measure whether the driver needs it") \
    X(DM_VK_PREPARE,             1, restart, pso, "", 0, "0: no boot hold: the prewarm list (vk_pipelines-<driver>.keys and the profile's seed,...") \
    X(DM_VK_PREPARE_CLOCK,       1, live, pso, "", 0, "0: lets the guest clock run while the boot hold (DM_VK_PREPARE) keeps the game waiting, as before (default:...") \
    X(DM_VK_PREPARE_MAX_S,       0, restart, pso, "", 0, "=<s>: the longest the boot hold (DM_VK_PREPARE) keeps the game waiting; then the prewarm threads go on beside...") \
    X(DM_VK_PREPARE_SHOW_MS,     1000, live, pso, "", 0, "=<ms>: how long the boot hold must run before the host reports it to the launcher...") \
    X(DM_VK_PREPARE_SLOTS,       VKS_AT_USE, live, pso, "", 0, "=<n>: background compiles at once during the boot hold (DM_VK_PREPARE), when more than DM_VK_PSO_SLOTS's own;...") \
    X(DM_VK_PRESENT_GATE_WAIT,   VKS_AT_USE, live, present, "", 0, "=<ms> (30 on Turnip, 150 there with DM_VK_RC_GPU=1, else 0): the longest a present waits until no gate is pending, so its copy is not held back in the driver's...") \
    X(DM_VK_PRESENT_MODE,        VKS_AT_USE, restart, present, "", 0, "=auto|fifo|mailbox|fifo_relaxed|immediate: swapchain present mode (auto picks MAILBOX at >=45 fps or uncapped when offered, else FIFO).") \
    X(DM_VK_PRESENT_NEAREST,     0, live, present, "", 0, "1: the picture is scaled to the window with nearest neighbor instead of smooth filtering; the launcher's...") \
    X(DM_VK_PRESENT_OWNFMT,      1, live, present, "", 0, "0: makes the present read a window texture that shares its image with another format in the image's format...") \
    X(DM_VK_GATE_SYNC_OPENS,     0, live, sync, "", 0, "1: the game's own SyncWait on a gated submission opens that gate after DM_VK_GATE_CPU_MS, as before 2026-12-06 (Ocarina of Time's blinking vegetation)") \
    X(DM_VK_GATE_CPU_MS,         2, live, sync, "", 0, "=<ms>: how long a gate waits for its event while a CPU thread is blocked on work at or after it (not the game's own SyncWait on it) before it opens") \
    X(DM_VK_GATE_AFTER_PRESENT,  1, live, present, "", 0, "0: the replay makes a gate without first waiting until the presents it filled are on the queue (vka_present_settle)") \
    X(DM_VK_PRESENT_ORDER,       1, live, present, "", 0, "0: the present copy waits for its frame's timeline value again (as before upstream #604); 1: by the queue's order and a barrier when the frame is all on the queue") \
    X(DM_VK_PRESENT_PREWAIT,     1, live, present, "", 0, "0: the present thread does not wait on the CPU for the frame before it takes the queue lock (as before; for...") \
    X(DM_VK_PRESENT_SCALE,       VKS_AT_USE, live, present, "", 0, "=nearest|bilinear|bicubic|fsr1|sgsr1|device: how the present scales the picture to the screen, in place of...") \
    X(DM_VK_PRETRANSFORM,        1, live, present, "", 0, "0: no pre-rotation: the compositor rotates the picture instead of it being drawn in the panel's own...") \
    X(DM_VK_PREWARM,             V.qcom_old ? 0 : 4, restart, pso, "", 0, "=<n>: threads that make the prewarm list's pipelines (vk_pipelines-<driver>.keys, the keys of earlier runs on...") \
    X(DM_VK_PREWARM_FILE,        VKS_AT_USE, restart, pso, "", 0, "=<file>: the prewarm list's path; default <DM_VK_PCACHE file>.keys, else $DM_TEMP/vk_pipelines-<driver>.keys...") \
    X(DM_VK_PREWARM_HEAVY_MS,    1000, restart, pso, "", 0, "=<ms>: a prewarm thread holds its next compile while any pipeline build in the process has run this long, or...") \
    X(DM_VK_PREWARM_KEEP,        16384, live, pso, "", 0, "=<n>: the prewarm list keeps at most the newest n records when written; the oldest loaded keys (ones no...") \
    X(DM_VK_PREWARM_MAX,         8192, restart, pso, "", 0, "=<n>: the prewarm threads make at most n pipelines of the list") \
    X(DM_VK_PREWARM_MEM_MB,      2048, restart, pso, "", 0, "=<MiB>: every prewarm thread but the first waits while the phone's MemAvailable is under this: compiles take...") \
    X(DM_VK_PREWARM_OVERLAP,     0, restart, pso, "", 0, "1: every background pipeline compile (prewarm, asynchronous, optimizer) runs on its own, ungated, each...") \
    X(DM_VK_PREWARM_SEED,        1, restart, pso, "", 0, "0: leaves the profile's seed list (dm/games/<id>/vk_prewarm.bin, compiled into the host) out of the prewarm...") \
    X(DM_VK_PREWARM_WHY,         64, live, pso, "", 0, "=<n>: for the first n pipelines the frame path makes, a log line saying why the prewarm list did not have...") \
    X(DM_VK_PROF,                0, live, perf, "", 0, "1: times the draw recording path's steps (resolve, layout, pipeline, sets, vertex buffers, draw; set writes...") \
    X(DM_VK_PROFILE_EDITS,       VKS_AT_USE, env, shader, "", 0, "1: applies this game profile’s shader edits after validating the module digests.") \
    X(DM_VK_PROFILE_EDITS_OPTIONAL, 1, env, shader, "", 0, "0: leaves out the profile's optional shader edits (shader_edits_optional.bin), which apply only with DM_VK_PROFILE_EDITS=1.") \
    X(DM_VK_PRUNE_MS,            0, live, tex, "", 0, "=<ms>: the most replay-thread time one frame gives to texture cache evictions; a prune (from the limit down a...") \
    X(DM_VK_PSO_ASYNC,           0, restart, pso, "", 0, "=<n>: threads that make the graphics pipelines the frame path misses (a cache-only try still runs on the...") \
    X(DM_VK_PSO_ASYNC_BLEND,     1, restart, pso, "", 0, "0: every draw waits for a new graphics pipeline on the frame path; 1 a draw that can come late (it blends...") \
    X(DM_VK_PSO_ASYNC_LAYER,     1, restart, pso, "", 0, "0: only the blend rule decides which new pipelines are made in the background; 1 a program with a shader of...") \
    X(DM_VK_PSO_FAIR_MS,         2000, restart, pso, "", 0, "=<ms>: with DM_VK_PSO_ORDER on: how long the oldest pipeline the asynchronous threads have queued waits...") \
    X(DM_VK_PSO_LIBS_AHEAD,      0, restart, pso, "", 0, "0: a program's shader libraries are made at its first draw; 1 when the game creates a program...") \
    X(DM_VK_PSO_LIBS_AHEAD_MB,   512, restart, pso, "", 0, "=<MiB>: with DM_VK_PSO_LIBS_AHEAD: no more shader libraries are made ahead while the driver's pipeline cache...") \
    X(DM_VK_PSO_ORDER,           1, restart, pso, "", 0, "0: the asynchronous threads (DM_VK_PSO_ASYNC) take queued pipelines in arrival order; 1 the one of least...") \
    X(DM_VK_PSO_PREP_GUARD,      1, restart, pso, "", 0, "Record interrupted library compute compiles and omit them during the boot hold.") \
    X(DM_VK_PSO_PREP_MIN_AVAIL_MB, 1024, restart, pso, "", 0, "Stop boot pipeline preparation below this many MiB of available memory. Zero disables the floor.") \
    X(DM_VK_PSO_SLOTS,           VKS_AT_USE, live, pso, "", 0, "=<n>: background pipeline compiles that run at once at most; fewer while MemAvailable is under 2 GiB plus 512...") \
    X(DM_VK_PUSH_DEDUP,          1, live, draw, "", 0, "0: a push descriptor update equal to the last one of its bind point is pushed again instead of skipped") \
    X(DM_VK_PUSH_DELTA,          1, live, draw, "", 0, "1: push descriptor updates write only the descriptors that changed since the last push of the same set; off...") \
    X(DM_VK_QS_TRACE,            VKS_AT_USE, restart, sync, "", 0, "=<n>: keeps the last n events of the GPU-wait scheduler and the submissions (each submission taken, park,...") \
    X(DM_VK_QUAD_IND,            1, live, sync, "", 0, "0: converts non-indexed indirect QUADS draws (nvnCommandBufferDrawArraysIndirect) on compute before the...") \
    X(DM_VK_RAM_BUDGET_MB,       0, live, mem, "", 0, "=<MiB>: override the RAM saver's process budget at the next texture limit update. 0 uses the level's default.") \
    X(DM_VK_RAM_SAVER,           0, live, mem, "", 0, "1 targets 70% of MemTotal for the process (DM_VK_RAM_BUDGET_MB overrides) with one background compile in play. 2 (older settings) is the same with two soft texture levels.") \
    X(DM_VK_RAM_SAVER_KEEP_FRAMES, 300, live, mem, "", 0, "=<frames>: RAM saver protects images used within this window. Default 300, minimum 9.") \
    X(DM_VK_PREWARM_PICK,        1, restart, pso, "", 0, "0 / 1: the prewarm pick (recipes by sessions, build time, heavy shaders); 0 prewarms every recipe. Default 1.") \
    X(DM_VK_RAM_SAVER_PREWARM_MS, 50, restart, pso, "", 0, "=<ms>: the prewarm pick (DM_VK_PREWARM_PICK) takes recipes whose measured peak build time reaches this threshold.") \
    X(DM_VK_RAM_SAVER_PREWARM_PCT, 12, restart, pso, "", 0, "=<percent>: the prewarm pick (DM_VK_PREWARM_PICK) takes recipes used in at least this share of the highest session count, rounded down to a minimum of one session.") \
    X(DM_VK_RANGE_WATCH,         VKS_AT_USE, live, draw, "", 0, "=<hex addr>[+<hex bytes>]: finds who writes those guest bytes whatever the path (a storage binding, a store...") \
    X(DM_VK_RANGE_WATCH_FRAMES,  3, live, draw, "", 0, "=<n>: with DM_VK_RANGE_WATCH, how many frames are followed (default 3); each step costs a copy and a barrier") \
    X(DM_VK_RANGE_WATCH_FROM,    0, live, draw, "", 0, "=<frame>: with DM_VK_RANGE_WATCH, the first frame followed (default 0)") \
    X(DM_VK_RANGE_WATCH_LINES,   400, live, draw, "", 0, "=<n>: with DM_VK_RANGE_WATCH, the most lines logged in a run (default 400)") \
    X(DM_VK_RAWLOAD,             0, restart, shader, "", 0, "1 or 9: the 16-byte raw global memory loads of a shader (docs/reference/shaders.md, Raw global memory loads...") \
    X(DM_VK_RAWLOAD_SPV,         VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<file>: a SPIR-V module with a 16-byte raw global memory load helper that t_android_spvpatch rewrites with...") \
    X(DM_VK_RC_GPU,              0, live, sync, "", 0, "=1: render conditions on occlusion reports still in flight are decided on the GPU (VK_EXT_conditional_rendering) instead of drawing as unknown on the CPU") \
    X(DM_VK_RC_LOG,              0, restart, sync, "", 0, "=<lines>: logs render conditions as the replay decides them (rc lines): counter resets and query reports,...") \
    X(DM_VK_RC_LOG_FROM,         0, live, sync, "", 0, "=<frame>: with DM_VK_RC_LOG, logs only from that frame on (reports before it are still recorded for the rc...") \
    X(DM_VK_RC_QUERY_MEM,        0, live, sync, "", 0, "1: a render condition on a report the replay writes as a constant, or on a counted samples-passed report...") \
    X(DM_VK_RD_SPLIT,            0, live, draw, "", 0, "1: runs of rasterizer-discard draws (vertex shaders that write memory) get a render pass of their own, as...") \
    X(DM_VK_RD_TOUCH,            0, live, draw, "", 0, "1: a 4-byte transfer read of each buffer a rasterizer-discard run wrote where the run ends (vka_draw.c...") \
    X(DM_VK_READTEXELS,          1, live, tex, "", 0, "0: the game's CPU texel reads (nvnTextureReadTexels) leave its destination unwritten, as before (vka_tex.c...") \
    X(DM_VK_REMAP_SPV,           VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<pixel module .spv>:<map, 16 hex digits>: that module's inputs moved or made constant by vka_spv_input_remap...") \
    X(DM_VK_REPLAY_HOT,          0, restart, draw, "", 0, "Use lock-free fence reads, larger descriptor memos and single-pass push comparisons.") \
    X(DM_VK_REPLAY_NICE,         -8, live, sync, "", 0, "=<nice>: the replay thread's priority, as the command encoder's and the completion thread's; 0 leaves it as...") \
    X(DM_VK_RESOLVE_FIT,         1, live, tex, "", 0, "Fit color resolves to both image rectangles and mip extents") \
    X(DM_VK_REUP_LOG,            0, live, tex, "64", 0, "=<n>: the first n re-uploads of tracked images whose pages the CPU wrote, one reup log: line each: the image,...") \
    X(DM_VK_ROWS,                1, live, tex, "", 0, "0: a tracked linear 2D texture whose storage the CPU wrote is re-uploaded whole instead of only the rows...") \
    X(DM_VK_RP_AREA,             1, live, draw, "", 0, "0: a pass that loads attachments of at least 16M pixels (Splatoon Raiders' 6400x6400 ink map) and draws...") \
    X(DM_VK_RP_SHARED,           0, restart, draw, "", 0, "1: with classic render passes (DM_VK_CLASSIC_RP), graphics pipelines are made against the same VkRenderPass...") \
    X(DM_VK_RT_LOG,              VKS_AT_USE, live, draw, "", 0, "=<w>x<h>: every render pass of that size logs its begin (rt log pass: targets, load ops, clear values, late...") \
    X(DM_VK_RT_LOG_LINES,        400, live, draw, "", 0, "=<n>: with DM_VK_RT_LOG, the most lines in a run (default 400; only logged lines count, so raising it later...") \
    X(DM_VK_SAMP_FILTER,         1, restart, tex, "", 0, "1: select direct samplers by the bound view format and size the sampler cache to the device limit") \
    X(DM_VK_SAMP_RAW,            1, live, tex, "", 0, "Read a type-2 sampler ID from its uniform word") \
    X(DM_VK_SB_PEEK,             VKS_AT_USE, restart, draw, "", 0, "=<hex key>[,…]: logs the storage buffers those shaders bind (draws and dispatches): their address and first...") \
    X(DM_VK_SB_PEEK_AT,          VKS_AT_USE, live, draw, "", 0, "=<word>[,<word>…]: with DM_VK_SB_PEEK, the first of the 8 words each line shows (default 0; the first 64...") \
    X(DM_VK_SB_PEEK_FROM,        0, live, draw, "", 0, "=<frame>: with DM_VK_SB_PEEK, logs only from that frame on, so the lines are not spent on the first frames...") \
    X(DM_VK_SB_PEEK_LINES,       200, live, draw, "", 0, "=<n>: with DM_VK_SB_PEEK, the most lines logged in a run (default 200); only logged lines count, so raising...") \
    X(DM_VK_SB_WATCH,            0, live, draw, "", 0, "1: with DM_VK_SB_PEEK, watches the storage buffers the peeked shaders may write and logs once each other...") \
    X(DM_VK_SCRATCH_KEEP_MS,     2000.0, live, mem, "", 0, "=<ms>: idle staging blocks are kept up to the peak in use over that span (at least 64 MiB); 0: only the 64 MiB, as through 1.0.8") \
    X(DM_VK_SCRATCH_READY,       2, live, mem, "", 0, "=<n>: 16 MiB staging blocks a helper (vk-stage) makes and maps ahead, taken when no idle block fits; 0: none") \
    X(DM_VK_SET_NULLS,           0, restart, draw, "", 0, "1: writes null descriptors into descriptor sets written with vkUpdateDescriptorSets as before; by default an...") \
    X(DM_VK_SHADER_STATS,        0, live, shader, "1", 0, "1: counts draws and vertices per vertex / pixel / geometry shader set and logs the top 14 every 2 s as shader...") \
    X(DM_VK_SHARED_SPILL_MB,     16, live, draw, "", 0, "=<MiB>: the shared memory spill buffer of compute programs over the device's shared memory (vka_draw.c...") \
    X(DM_VK_SHLIB,               VKS_AT_USE, restart, shader, "", 0, "=<file>: the Vulkan shader library to load; default <module dir>/shaders/<Vulkan chain dir>/<library file>;...") \
    X(DM_VK_SHLIB_ALL,           VKS_AT_USE, env, host, "", 0, "(read outside vk_android) set: t_android_shlib checks every entry of the real library (DM_VK_SHLIB) instead of a sample (every 97th...") \
    X(DM_VK_SHLIB_CHECK,         VKS_AT_USE, restart, shader, "", 0, "1: when the shader library loads, builds every shader module and compute pipeline of it and logs a shader...") \
    X(DM_VK_SHPOOL_LOG,          VKS_AT_USE, restart, host, "", 0, "(read outside vk_android) 1: logs each NVN SHADER_CODE pool's uses once per pool and kind (its address, buffer objects, textures, each...") \
    X(DM_VK_SHUFFLE_LDS,         VKS_AT_USE, restart, shader, "", 0, "0 / 1: compute shaders take their DMSH_VK_MOD_SHUFFLE_LDS module (32-bit subgroup shuffles through workgroup...") \
    X(DM_VK_TINT_FS,             VKS_AT_USE, live, draw, "", 0, "=<pixel shader key>[,…]: draws of those pixel shaders blend every float colour target they write to magenta (diagnostic: finds a draw that paints black)") \
    X(DM_VK_SKIP_FS,             VKS_AT_USE, live, draw, "", 0, "=<pixel shader key>[,…]: drops every draw of those pixel shaders; the launcher's Game settings › Game options...") \
    X(DM_VK_SKIP_NDVE,           1, live, shader, "", 0, "0: runs the NDVE compute shaders the Vulkan replay skips by default (vka_is_ndve_key, vka_draw.c, vka_pso.c)") \
    X(DM_VK_SKIP_WARN,           VKS_AT_USE, restart, sync, "", 0, "=<percent>: the skipped-work warning. When the replay skips more than that share of the draws and dispatches...") \
    X(DM_VK_SPARSE_DENSE_MB,     128.0, live, tex, "", 0, "=<MiB>: a sampled sparse-pool texture with no sparse residency image (its format has none, as no...") \
    X(DM_VK_SPARSE_LEVELS,       VKS_AT_USE, env, tex, "", 0, "=0: makes every sampled texture of a sparse pool an image at its full size, as before, instead of an image of...") \
    X(DM_VK_SPARSE_RES,          VKS_AT_USE, env, tex, "", 0, "=0: makes large sampled textures of sparse pools dense images again instead of sparse residency images bound...") \
    X(DM_VK_SPARSE_RES_MB,       32.0, live, tex, "", 0, "=<MiB>: the size from which a sampled sparse-pool texture's image (from its base level) is a sparse residency...") \
    X(DM_VK_SPEC_FOLD,           1, restart, shader, "", 0, "0: leaves task and mesh shaders' specialization constants as they are (a VkSpecializationInfo) instead of...") \
    X(DM_VK_SPEC_MAPS_PCT,       VKS_AT_USE, live, pso, "", 0, "=<n>: speculative pipeline compiles (prewarm, optimizer) wait while the memory maps are at n % of...") \
    X(DM_VK_SPV_DIR,             VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<dir> t_android_spvpatch: runs the vertex input retype rewrite on every .spv module there and checks them") \
    X(DM_VK_SPV_OVERRIDE,        VKS_AT_USE, restart, shader, "", 0, "=<original.spv>:<patched.spv>[,…]: a library module whose SPIR-V is byte for byte the original file is...") \
    X(DM_VK_STATS,               1, live, perf, "", 0, "0: no replay up to frame statistics lines every 300 frames; the replayer sets it to 0") \
    X(DM_VK_STORAGE_FIRST_USE,   1, live, tex, "", 0, "=0: an uncompressed texture first used as a sampled texture ID is not taken from its storage (cleared...") \
    X(DM_VK_STRETCH,             0, live, present, "", 0, "1: the game's picture is stretched over the whole window instead of fitted with its aspect ratio kept...") \
    X(DM_VK_SUBGROUP_GS,         V.driver_id != VK_DRIVER_ID_MESA_TURNIP, restart, shader, "", 0, "0 / 1: 0: the geometry stage runs one-lane subgroups; 1: as the device reports; default 0 on Turnip (which...") \
    X(DM_VK_SUBGROUP_PIN,        1, restart, shader, "", 0, "=<stage mask>: the stages (VkShaderStageFlags) whose subgroup size is pinned to the shader library's; 0 none") \
    X(DM_VK_SWAP_RB,             VKS_AT_USE, env, present, "", 0, "=<n>: the present's red/blue swap (vka_present.c vka_swap_rb; default the profile's DM_GAME_SWAP_RB, else 0)") \
    X(DM_VK_SYNCLOG,             0, live, sync, "64", 0, "=<n>: logs the game's next n waits together with each submission's recording and queueing times and timestamp...") \
    X(DM_VK_TAKEOVER_LOG,        64, live, tex, "64", 1, "=<n> (default 64, so on in play): lines for each texture that takes over a GPU-drawn image") \
    X(DM_VK_TBUF,                1, restart, tex, "", 0, "0: binds no buffer texture (as before 2026-11-13: texel buffers and buffer textures read as images are null,...") \
    X(DM_VK_TBUF_RECOPY,         0, live, tex, "", 0, "1: every dispatch copies the buffer textures it reads as images again from guest memory, to tell a copy that...") \
    X(DM_VK_TESS,                1, live, draw, "", 0, "0: skips patch draws; 1: draws patches with the recorded size and both tessellation stages") \
    X(DM_VK_TEST_HANG,           VKS_AT_USE, restart, sync, "", 0, "=<mode>[,<ticket>]: at that present the copy waits for a timeline value no earlier batch signals: mode 1 the...") \
    X(DM_VK_TEXU_ELEM,           1, live, tex, "", 0, "0: makes an array of handles in a uniform buffer read every element from its base instead of element k from...") \
    X(DM_VK_TEX_MEMO,            1, live, tex, "", 0, "0: the recording thread looks every texture and sampler ID up again instead of reusing its memo of the last...") \
    X(DM_VK_TEX_PEEK,            VKS_AT_USE, restart, tex, "", 0, "=<hex key>[,…] or =all: logs each texture and shader-image binding of those shaders' draws and dispatches...") \
    X(DM_VK_TEX_PEEK_FROM,       0, live, tex, "", 0, "=<frame>: with DM_VK_TEX_PEEK, logs only from that frame on") \
    X(DM_VK_TEX_PEEK_LINES,      400, live, tex, "", 0, "=<n>: with DM_VK_TEX_PEEK, the most lines logged in a run (default 400)") \
    X(DM_VK_TEX_RELOAD,          VKS_AT_USE, live, tex, "", 1, "=<serial>[,...]: reloads those textures from guest memory once per change") \
    X(DM_VK_TEX_RETYPE,          1, live, tex, "", 0, "0: a graphics stage's float textures and images bound to texture views of an integer format (R16G16_UINT,...") \
    X(DM_VK_TEX_SCOPED,          0, restart, tex, "", 0, "Expire views by texture serial bucket when a mapping is removed.") \
    X(DM_VK_TEX_SOFT,            VKS_AT_USE, live, tex, "", 0, "0 / 1: overrides the profile's tex_soft (on by default; Game settings › Texture detail Full is 0): large block-compressed...") \
    X(DM_VK_TEX_SOFT_LEVELS,     VKS_AT_USE, live, tex, "", 0, "=<n>: how many of the finest levels a soft texture (DM_VK_TEX_SOFT) leaves out, 1 to 3, at least two levels...") \
    X(DM_VK_TEX_SPV,             VKS_AT_USE, env, host, "", 0, "(read outside vk_android) =<file>:<binding>[,…]: SPIR-V modules and the set 0 binding of a float texture (combined image and sampler,...") \
    X(DM_VK_TEX_STATS,           VKS_AT_USE, live, tex, "", 0, "=<fragment shader key>[,…]: the first draw of each frame with one of those fragment shaders has level 0 of...") \
    X(DM_VK_TEX_STATS_DRAWS,     1, live, tex, "", 0, "=<n>: with DM_VK_TEX_STATS, the first n draws of each frame with one of its fragment shaders are scanned...") \
    X(DM_VK_TEX_STATS_HANDLES,   VKS_AT_USE, live, tex, "", 1, "=<b>:<first>:<stride>:<count>: with DM_VK_TEX_STATS, the handle table to read") \
    X(DM_VK_TEX_STATS_LEVELS,    0, live, tex, "", 0, "=<n>: with DM_VK_TEX_STATS, every mip level of each sampled texture is scanned instead of level 0 only, the...") \
    X(DM_VK_TEX_STATS_LINES,     200, live, tex, "", 0, "=<n>: with DM_VK_TEX_STATS, the most tex stats: value lines logged for one value of it (default 200; only...") \
    X(DM_VK_TEX_STATS_TABLE,     VKS_AT_USE, live, tex, "", 0, "=<sb>,<base ub>:<word>,<bias ub>:<word>,<index ub>:<word>[/<word>…],<offset>[/<offset>…]: with...") \
    X(DM_VK_TEX_TRACK,           1, live, tex, "", 0, "0: textures whose storage the CPU may write are filled once instead of tracked and re-uploaded when their...") \
    X(DM_VK_TEX_WILLNEED,        1, live, tex, "", 0, "0: a texture's storage is not read ahead (MADV_WILLNEED) before its first image is made from it; pages dropped to flash or swap come back one fault at a time") \
    X(DM_VK_TF,                  V.vstores, live, draw, "", 0, "Capture direct vertex-list transform feedback under rasterizer discard when vertex storage writes are supported") \
    X(DM_VK_TF_BARRIER,          0, live, sync, "", 0, "Order transform feedback control copies from the transfer stage.") \
    X(DM_VK_TF_GS,               1, restart, draw, "", 0, "Capture stream-zero geometry shader output during rasterizer-discard transform feedback") \
    X(DM_VK_TF_INDEXED,          1, restart, draw, "", 0, "Capture direct indexed point, line and triangle lists under rasterizer discard") \
    X(DM_VK_TL_HOST,             VKS_AT_USE, restart, dev, "", 0, "1 / 0: submissions get fences and the host signals their timeline values instead of the GPU (on for drivers...") \
    X(DM_VK_TL_POLL,             0, live, sync, "", 0, "1: the host's waits for the replay timeline (completion thread, present) read the counter every 0.25 ms...") \
    X(DM_VK_TSCAL,               0, live, sync, "16", 0, "=<n>: for the next n submissions, one gpu clock: line with the host's times beside the GPU's own (vka_exec.c...") \
    X(DM_VK_TS_LOG,              0, restart, sync, "", 0, "=<n>: logs the first n submissions that carry timestamp reports (ts log lines): the completion time, how many...") \
    X(DM_VK_TS_TICK,             1, live, sync, "", 0, "0: keeps the driver's timestampPeriod. By default the five-window estimate in vka_tstick.h replaces the...") \
    X(DM_VK_TU_UBWC_HINT,        1, restart, dev, "", 0, "0: Turnip on an Adreno 740 does not get FD_DEV_FEATURES=enable_tp_ubwc_flag_hint=<1|0> from the system...") \
    X(DM_VK_UBWC,                1, live, tex, "", 0, "0: every colour image is MUTABLE_FORMAT without a format list, as before (any view format; no UBWC...") \
    X(DM_VK_UB_DEFER,            1, live, draw, "", 0, "0: an inline uniform update (OP_UPDATE_UB) ends an open render pass at once, as before; by default it is...") \
    X(DM_VK_UB_JOIN,             0, restart, draw, "", 0, "Join touching inline uniform writes and stage them together at pass end.") \
    X(DM_VK_UB_PEEK,             VKS_AT_USE, restart, draw, "", 0, "=<hex key>[,…]: logs the uniform buffers (constant buffers) those shaders' draws and dispatches bind from...") \
    X(DM_VK_UB_PEEK_AT,          VKS_AT_USE, live, draw, "", 0, "=<word>[,<word>…]: with DM_VK_UB_PEEK, the first of the 16 words each line shows (default 0); a list (at most...") \
    X(DM_VK_UB_SHADOWS,          0, restart, draw, "", 0, "Reuse up to eight uniform buffer shadows until their contents change.") \
    X(DM_VK_UNPLACE_ASYNC,        0, restart, mem, "", 0, "1: the give-back worker waits for the GPU fence, then returns detached heap/alias pool pages to anonymous memory") \
    X(DM_VK_UNPLACE_REMAP,       0, live, mem, "", 0, "1: giving back a memory pool maps its Vulkan memory again where the driver likes before moving the anonymous...") \
    X(DM_VK_UNPLACE_SPARSE,      0, live, mem, "", 0, "Copy back only populated pages when returning pool memory.") \
    X(DM_VK_UPLOAD_BATCH,        1, live, tex, "", 0, "=0: records a new image's first content into the submission being recorded instead of an upload batch whose...") \
    X(DM_VK_UPLOAD_BATCH_MB,     64.0, live, tex, "", 0, "=<MiB>: the staging an upload batch takes before it goes to the queue") \
    X(DM_VK_UPLOAD_INFLIGHT_MB,  256.0, live, tex, "", 0, "=<MiB>: the batch staging in flight above which the replay thread waits for the oldest upload batch") \
    X(DM_VK_UPLOAD_MT,           3, live, tex, "", 0, "=<n>: helper threads (vk-upload) deswizzle big block-linear texture uploads with the replay thread, in runs...") \
    X(DM_VK_UPLOAD_MT_MIN,       256 << 10, live, tex, "", 0, "=<bytes>: the smallest texture upload DM_VK_UPLOAD_MT spreads over the helper threads") \
    X(DM_VK_UP_BAR_NARROW,       1, live, sync, "", 0, "0: the barrier at an upload batch's end and the bounce barriers of a copy are full ALL_COMMANDS barriers again, as before 2026-12-11; by ...") \
    X(DM_VK_VALIDATE,            VKS_AT_USE, restart, dev, "", 0, "1: turns on the Khronos validation layer when it is installed") \
    X(DM_VK_VATTR_CLEAR,         1, live, draw, "", 0, "0: a vertex attribute state bind keeps the attributes past its count from the earlier binds (the old merge)...") \
    X(DM_VK_VB_FILTER,           1, live, draw, "", 0, "vertex buffers (consecutive slots in one call), the vertex input state and the index buffer are bound only...") \
    X(DM_VK_VEGETATION,          1, live, draw, "", 0, "Full vegetation (default 1). 0 omits the reviewed vegetation mesh draws in a game profile.") \
    X(DM_VK_VIEW_LEARN,          1, live, tex, "", 0, "a texture of another format over a live image's memory, or a view in a format the image's list lacks, is...") \
    X(DM_VK_VIN_DYN,             VKS_AT_USE, restart, shader, "", 0, "0 / 1 the vertex input set per draw (VK_EXT_vertex_input_dynamic_state) off / on wherever the device has it;...") \
    X(DM_VK_VIN_SKIP,            1, live, draw, "", 0, "0: the vertex input descriptions are built and the vertex buffers bound (and compared) at every draw instead...") \
    X(DM_VK_WB_FOLLOW,           1, live, tex, "", 0, "0: stops uploading a GPU-written linear texture's storage after the CPU writes it (the copy-back case of...") \
    X(DM_VK_WORKER,              VKS_AT_USE, restart, sync, "", 0, "0: submissions and presents are replayed inline on the game's thread instead of on the replay worker thread") \
    X(DM_VK_WORKER_FRAMES,       VKS_AT_USE, restart, sync, "", 0, "=<n>: the replay worker may be at most n presents behind the game") \
    X(DM_VK_XP_DISCARD,          0, live, perf, "", 0, "1: to 7 (Android, live, 0 = off) an experiment with a wrong picture: rasterizer discard for the draws of one...") \
    X(DM_VK_XP_DISCARD_W,        0, live, perf, "", 0, "=<px>: DM_VK_XP_DISCARD only in passes whose target is that many pixels wide") \
    X(DM_VK_XP_SCISSOR,          0, live, perf, "", 0, "=<px>: an experiment with a wrong picture: every draw's scissor is cut to px x px pixels, to split a pass's...") \
    X(DM_VK_XP_TS,               0, live, perf, "", 0, "=<mask>: an experiment: a bottom-of-pipe timestamp (on Turnip a wait for idle) after a pass end's barrier...") \
    X(DM_VK_XP_TS_SEL,           0, live, perf, "", 0, "=<mask>: narrows DM_VK_XP_TS bit 4: 1 only when the depth image differs from the last depth pass's, 2 only...") \
    X(DM_VK_ZEROLOG,             0, live, tex, "64", 0, "=<n>: the first n textures made as zero images whose storage holds data at their first use (virtual pools...") \
    X(DM_VK_ZLOG,                0, restart, draw, "", 0, "1: with DM_VK_PARTLOG, logs each draw of a depth pass of at least DM_VK_ZLOG_MIN pixels a side (its depth...") \
    X(DM_VK_ZLOG_LINES,          30000, restart, draw, "", 0, "=<n>: the most lines DM_VK_ZLOG writes in a run") \
    X(DM_VK_ZLOG_MIN,            4096, restart, draw, "", 0, "=<px>: the smallest side of a depth pass DM_VK_ZLOG logs") \
    X(DM_VK_ZSHARE,              1, live, tex, "", 0, "0: every image has memory of its own, as before; on, a large image whose content is the GPU's and that...") \
    X(DM_VK_ZSHARE_MAX_MB,       -1.0, live, tex, "", 0, "=<MiB>: the largest color image that may share zeroed memory (DM_VK_ZSHARE); 0 no limit; default no limit on...") \
    X(DM_VK_ZSHARE_MB,           4.0, live, tex, "", 0, "=<MiB>: the smallest storage of an image DM_VK_ZSHARE shares; 0 turns it off") \
    X(FD_DEV_FEATURES,           VKS_AT_USE, driver, driver, "", 0, "enable_tp_ubwc_flag_hint=0|1 on an Adreno 740 with Turnip (vka_driver.c ubwc_hint, DM_VK_TU_UBWC_HINT=0 leaves it); a value set already is kept") \
    X(FD_MESA_DEBUG,             VKS_AT_USE, driver, driver, "", 0, "fp16 with TU_DEBUG (Fast FP16 shader math); Mesa's freedreno debug flags, read when the first device is made") \
    X(NXHOST_VK_SELFTEST,        VKS_AT_USE, restart, present, "", 0, "1: runs the Vulkan self-test at start") \
    X(TU_DEBUG,                  VKS_AT_USE, driver, driver, "", 0, "fp16 when Game settings > Fast FP16 shader math is on (GameActivity); Turnip reads it when its first device is made") \

#endif
