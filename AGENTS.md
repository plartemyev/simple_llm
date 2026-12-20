# Tooling notes
- Arch installs the toolkit under `/opt/cuda`; add `/opt/cuda/bin` to PATH
  or CMake "Could not find nvcc".
- llama.cpp v1.2.0 `llama-server` needs its full `build/bin/` (companion
  `libllama*.so`) plus `libcudart.so.13` / `libcublas*` from the toolkit —
  it does not bundle them. Host `libcuda.so.1` arrives only with
  `--gpus`.
- ggml-vulkan CMake needs Arch `spirv-headers` (+ `shaderc` for glslc).
- AMD Vulkan needs no host-driver mounts: the image bakes in Mesa's RADV
  (`vulkan-radeon`), which drives the host `amdgpu` kernel driver via
  `/dev/dri` render nodes (stable kernel ABI). Conversely, never bake
  `nvidia-utils` into an image — NVIDIA userspace must be injected by
  nvidia-container-toolkit to match the host driver. AMD runs use
  `--device /dev/dri` + `GGML_VK_VISIBLE_DEVICES` (`SLM_GPU_DRIVER=amd`
  in the scripts; `vulkan-nvidia` / `vulkan-amd` services in compose.yaml).
  Render-node permissions: Arch udev makes `/dev/dri/renderD*` 0666, but
  Debian-family hosts commonly restrict them to `0660 root:render` — with
  non-root containers that needs `--group-add <render-gid>`
  (`SLM_GROUP_ADD` in the scripts, `group_add` in compose); find the gid
  with `stat -c %g /dev/dri/renderD128`.
- llama.cpp v1.2.0 native env options (`LLAMA_ARG_*`, e.g.
  `LLAMA_ARG_CPU_MOE` / `LLAMA_ARG_N_CPU_MOE` / `LLAMA_ARG_OVERRIDE_TENSOR`)
  are parsed before CLI flags (CLI wins). Compose `VAR:` null keys are
  omitted from the container env when the host variable is unset (verified
  with `docker compose run --entrypoint /usr/bin/env`; `config` shows null).
  A set-but-EMPTY value (`-e LLAMA_ARG_N_CPU_MOE=`, `.env` line `VAR=` or
  exported empty) fails fast in both v0.7.0 and v1.2.0 (`stoi` / invalid
  value) — pass non-empty values only.
- llama.cpp v1.2.0: `--mlock` is gone — pinning is a `--load-mode` value
  (`-lm auto|none|mmap|mlock|mmap+mlock|dio`). `mmap+mlock` locks the whole
  file mapping (VmLck ≈ file size, including pages of tensors also resident
  on the GPU); plain `mlock` (no-mmap mode) segfaulted with CPU overrides
  on v0.7.0 (`llama-mmap.cpp GGML_ASSERT(addr) failed`) — re-checked on
  v1.2.0 with a tensor override to CPU, works, but `mmap+mlock` stays the
  deployed mode. Docker's default memlock ulimit (8 MiB) must be raised
  first: compose `ulimits: memlock: -1`. `--n-cpu-moe N` with N ≥ layer
  count is just "all layers" (Qwen3.6-35B-A3B: block_count 40 → 48 ≡ 999).
  Deployed on this host (8 GB Vega): `-ot` first-5 pinning
  (`LLAMA_ARG_OVERRIDE_TENSOR=blk.[0-4].ffn_.*_exps=Vulkan0,exps=CPU`,
  0.93 GiB free) → gen 20.7 vs 18.6 tok/s, pp 215 vs 190 tok/s;
  ≈ +0.4 tok/s gen (+5 pp) per moved layer (~0.46 GB VRAM each). Which
  layers to pin is a wash — every token routes through all layers (8/256
  experts each) and mlock keeps all pages resident; measured first-4 ≡
  last-4 within noise. v1.2.0 `-ot` GPU buffer name on Vulkan is still
  `Vulkan0` (exact match; a wrong name fails the load listing "Available
  buffer types") — the pre-fix README said `VULKAN0`.
- llama.cpp v1.2.0 flash-attn / KV cache: `-fa/--flash-attn` takes an
  optional `on|off|auto` (default `auto`; native env
  `LLAMA_ARG_FLASH_ATTN`), `-ctk/-ctv` = `LLAMA_ARG_CACHE_TYPE_K/V`
  (allowed: f32 f16 bf16 f8_e4m3 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1). Quantized V
  cache requires FA on — `SLM_KV_QUANT` wraps the exact trio
  (`--flash-attn on -ctk/-ctv <type>`) in `docker/entrypoint.sh`.
- llama.cpp v1.2.0 server slots/cache endpoints and ACTIVE defaults (verified
  2026-11-02 on v0.7.0 + re-verified 2026-12-20 on v1.2.0 source/local Vulkan):
  the slots endpoint is `GET /slots` — `/v1/slots` 404s (older docs/AGENTS
  entries said /v1/slots); `GET /metrics` 501s without `--metrics` (the
  endpoint is compiled in — the 501 is a runtime gate, "Start it with
  --metrics"; our entrypoint passes `--metrics` on every service since
  2026-11-02; behind the API key when one is set, only /health is public).
  Slot fields use `id`/`is_processing`/`n_prompt_tokens` (not `id_slot`;
  idle entries omit the processing fields). Unset-but-active flags on our servers:
  `--slot-prompt-similarity 0.1` (LCP-based idle-slot pick; miss → LRU path
  which force-saves the slot state into the RAM prompt cache = a full
  VRAM↔RAM copy even when restoring the slot's own state),
  `--cache-ram 8192` MiB prompt cache (anon RAM, NOT page-cache reclaimable —
  matters for the no-mlock slack budget), `--ctx-checkpoints 32` per slot
  (`--checkpoint-min-step 8192`, prefix-KV copies in RAM, never after mtmd
  image chunks), `--cache-idle-slots on`, `--cont-batching on`. Sequential
  append-only chat/tool flows normally need NO cache copies: similarity path
  picks the slot with f_keep≈1 and launch-time LCP prefills only the new
  suffix (observed live: 560-token prefill on a 9.9k-token slot). Prompt-cache
  internals log only at `-lv 4` (trace; default 3).
- llama.cpp v1.2.0 behavior changes (checked against our setup): the server
  default port is 9931 (no impact — entrypoint always passes `--port`);
  `--jinja` is default-enabled (the entrypoint's explicit `--jinja` is
  redundant but still accepted); `--moe-cache-mib N` (MoE expert GPU cache)
  errors on dense models ("MoE cache requires a MoE model"); new
  `--moe-cache-cpu-share F`, `--load-mode dio` and `f8_e4m3` KV type;
  `/etc/llama.cpp/config.ini` and user config are read before env/CLI
  (absent in our image: HOME=/data/cache); default server log output is
  much terser than v0.7.0 (`-lv 4` restores detail).
- Compose 5.x: profiled services resolve via `docker compose config <service>`
  (positional); `--profile` flag no longer exists on `config`. Same for
  `down`/`stop`: with every service under a profile, plain `docker compose
  down` is a SILENT NO-OP — pass the service name or `--profile`. A `${VAR:?}`
  interpolation in compose.yaml makes EVERY subcommand (`down`, `logs`, ...)
  require the variable — inline it per command or put it in `.env`
  (auto-loaded from the project dir, already git-ignored here).
- llama.cpp server log timestamps are `MM:SS.mmm` since process start, not
  seconds — "6.20.889" = 6 min 20 s (e.g. the silent `-hf` model download
  happens before the `load_model:` line, so a long pre-load silence with a
  slowly-growing container netIO is a normal download, not a hang).
- The HF download cache under `data/cache` is host-user-owned: the run
  scripts pass `--user $(id -u):$(id -g)` (compose: `user: SLM_UID:SLM_GID`,
  default 1000) and the directory is tracked in git via an inner `.gitignore`
  (`*` / `!.gitignore`) so only the directory itself is committed. To fix
  ownership of files written by older root containers without host sudo:
  `docker run --rm --entrypoint /bin/chown -v "$PWD/data/cache:/c"
  simple_llm:vulkan -R "$(id -u):$(id -g)" /c` (the image ENTRYPOINT
  hijacks plain `docker run <image> chown ...`).
- Granite 4.x models are reasoning models: with the default reasoning
  parser, small `max_tokens` yields empty `content` (text goes to
  `reasoning_content`); budget tokens for the thinking or pass
  `SLM_EXTRA_ARGS="--reasoning off"` like integration_test.sh does.
- The integration suite runs pytest INSIDE the container against the code
  baked in at build time (`COPY . /app`) — after changing `tests/`,
  `simple_llm/client/` or any other in-image code, rebuild the image
  (`scripts/build_image.sh <backend>`; cached llama.cpp layers make it
  fast) or the suite silently runs the stale copy.
- Vision (mmproj): opt-in via `SLM_MMPROJ` — unset (the default) makes the
  entrypoint pass `--no-mmproj` so nothing is downloaded or loaded even for
  vision-capable repos; `auto` restores llama.cpp's `--mmproj-auto`. With
  `-hf`, llama.cpp v1.2.0 selects the projector via `find_best_sibling` —
  closest quant to the tag, first file wins ties; for unsloth Qwen3-VL repos
  that is `mmproj-BF16.gguf` (Q4_K_M tag → 16-bit tie BF16/F16), and only
  that file is downloaded. `--mmproj-auto` is a no-op for `-m` models (the
  projector path is only ever filled by the `-hf` download plan).
- For long-running commands (e.g. `docker compose up --build`), detach with `setsid ... </dev/null >path/.tmp/run.log 2>&1 & disown` and poll the log in separate tool calls; do not pipe through `tail` (it buffers until EOF, so a hanging build shows no output and times out the tool).
- When investigating network/services unavailability use `nc -zvw 1 TARGET TARGET_PORT`, `curl -vkL TARGET >/dev/null`, `mtr --json --aslookup --mpls --timeout 30 TARGET`;
- `nc -zuvw2 host port` "succeeding" proves nothing for UDP: a UDP `connect()` never fails on a remote host, so it reports success even when every packet is silently dropped. Verify UDP reachability with a server-side `tcpdump -ni <wan_if> udp port <port>` while generating traffic, or `mtr --udp`;
- HAL8999 htop monitoring (identified 2026-11-02): the `llama-s:disk$0` rows (comm bytes od-verified, `$` is literal and easy to misread as digits at small fonts) are NOT llama.cpp code — no such strings in `/app/bin/*`; the `disk$` literal lives in Mesa `/usr/lib/libvulkan_radeon.so`. They are RADV's shader-disk-cache worker queue threads, named `<comm-truncated-to-7>:<queue>$<index>`; two cache queues → both show index `$0`. Created at RADV init, they async-write the pipeline caches (container `$HOME/.cache/{mesa_shader_cache,radv_builtin_shaders}`) once during model load, then park forever on a condvar at nice 19 with ~0 CPU (TIME+ <0.2 s over 5.5 h) — harmless. htop CPU-meter BLUE = the nice>0 bucket (htop CRT.c `CPU_NICE`); `--prio -1` = GGML_SCHED_PRIO_LOW which does `setpriority(PRIO_PROCESS, 0, 5)` (common.cpp) + SCHED_BATCH on pool threads (ggml-cpu.c) → the whole llama-server runs at nice 5 and all inference time paints blue by design; red tail = kernel/system time, green = nice-0 user time (qemu vCPU threads).
- HAL8999 `secondary` service: experiment CONCLUDED 2026-11-02, brought
  down (`docker compose down secondary`) — not needed. Deployed stack is
  `vulkan-amd` chat + `embedder-amd` only. The SLM_SECONDARY_* config in
  the host `.env` and the `compose.override.yaml` stanza are kept, so a
  re-enable is just `docker compose up -d secondary`.

## Upstream watch list (deployment: HAL8999 vulkan-amd)
- LANDED in llama.cpp v0.7.0 (was: RFC #28248 / issue #20757): GPU cache
  for MoE experts kept in host memory — `--moe-cache-mib N` (MiB; LRU,
  shared across GPUs via #30112, up to ~2.2x decode per release notes).
  BENCHED on HAL8999 (2026-10-20): `--cpu-moe --moe-cache-mib 2048` vs
  `-ot` first-4 static pinning → gen 16.5 vs 20.2 tok/s (−18%), pp
  unchanged (207 vs 211), VRAM free 1.16 vs 1.38 GiB. Cause: 2048 MiB ≈
  ~28 slots/layer of 256; general-text routing touches 150+ distinct
  experts/layer → LRU thrash + host→VRAM copy traffic per miss; and with
  `--cpu-moe` all expert compute starts on CPU, so the cache can only
  approach, never beat, static pinning on high-entropy routing. Static
  `-ot` pinning stays the deployment config (currently first-5). A cache
  wins only with a
  small expert working set (narrow-domain load), a bigger VRAM budget, or
  lower-entropy routing — re-test if the workload changes. (v1.2.0 reworked
  the cache further: class-LRU/SLRU, `--moe-cache-cpu-share`, in-graph
  lookup/scratch reuse — the 2026-10-20 bench predates all of that.)
  (Plausible
  near-term flip: newer model generations with deliberately concentrated
  routing shrink the expert working set — the win condition is
  working-set size vs cache budget, i.e. LRU locality, not model size.)
- vLLM RFC #38256 — same idea (GPU hot-expert cache, LFRU, cross-layer
  prediction); different engine, useful as a design/benchmark reference.
- Qwen3.8-Flash-Next (2026-08, 125B+51B-ngram/6B active, `qwen4_exp`
  Qwen4 preview) — the offload-first model generation: 512 fine-grained
  experts, 10 routed + 1 shared per token (1.95% activation), a 51B
  n-gram lookup table explicitly "more amenable to offloading than MoE",
  tiny KV via QSA sparse attention. Structurally ideal for
  `--moe-cache-mib` (units ~2.8 MB @Q4 → same budget holds ~55% more
  units than Qwen3.6-35B). BLOCKED on HAL8999 by system RAM, not VRAM:
  smallest GGUF (ISTA-DASLab expert-pruned Coder IQ1_M) = 58.4 GB vs
  62 GiB RAM (~45 usable with the qemu VM). Re-evaluate on a RAM
  upgrade, qemu teardown (borderline, IQ1_M quality), or a smaller
  qwen4_exp-family open release.
