# TriPi CIX P1 Engine Architecture & CIX P1 Silicon Characterization

## 1. Hardware Topology (CIX P1 / CD8180 Sky1)

- **LPDDR5-6400 Fabric:** 4× 32-bit channels (128-bit bus, `ddrc0..3_dficlk = 800 MHz`), `102.4 GB/s` theoretical peak, **`~70.2 GB/s`** empirical simultaneous multi-master ceiling (`47.7 GB/s` decode roofline on 2-way NPU + 7× A720).
- **Arm China Zhouyi V3 NPU (`14260000.aipu`):** 1 cluster × 3 cores × 4 TECs (12 hardware tasks), `1.2 GHz` sysclk, `750 MHz` memclk, `4 MiB` shared GM SRAM, `32 KiB` LSRAM/TEC, behind `arm-smmu-v3` (4× 4 GiB ASID windows). Effective streaming ceiling: `~19.0 GB/s` (`Q8_0`): **0% DDR slowdown** under simultaneous CPU/GPU saturation.
- **Arm Mali-G720 Immortalis MC10 (`15000000.gpu`):** 10 shader cores @ up to `1,000 MHz`, mainline `panthor` + Mesa `26.2.7+` `panvk` Vulkan 1.3/1.4 (`subgroupSize = 16`, `uma = 1`, `VK_KHR_shader_integer_dot_product`, `VK_EXT_external_memory_dma_buf`).
  - Peak ALU: **1,174.5 GFLOPS FP32**, **2,098.2 GFLOPS FP16**, **2,149.0 GOPS INT8** (`dotPacked4x8EXT`).
  - Peak Read BW (`uvec4`, 256 MB): **55.85 GB/s** (`46.8 GB/s` unified `HOST_COHERENT` zero-copy: identical to `DEVICE_LOCAL`).
  - Coherent flag-spin dispatch latency: **`16.1 µs`** (vs `198.9 µs` empty fence roundtrip).
  - **Valhall microarchitecture rules:** No dedicated shared-memory SRAM; register occupancy cliff above 32 live 32-bit registers; `subgroupBroadcast` + `dotPacked4x8EXT` achieves `~800+ GOPS` live `Q4_g128` GEMM; on-GPU 1-WG final argmax reduction shrinks uncached readback from 64 KB → 64 bytes.
- **12-Core Armv9.2-A CPU (`fp16`, `i8mm`, `dotprod`, `sve2`):**
  - `cpu0` (`2.6 GHz` A720): NPU host & `/dev/aipu` IRQ handler in **7-core Dense-27B / Gemma-4** cooperative mode (`dense_worker_loop`, default `TRIPI_NPU_CPU=0`, leaving `cpu5..11` for the 7× A720 pool); participates as A720 worker 0 in **8-core MoE / pure-CPU** mode.
  - `cpu9, 10, 11` (`2.5-2.6 GHz` A720) + `cpu5, 6` (`2.3 GHz`) + `cpu7, 8` (`2.2 GHz`): **7-thread clock-weighted `i8mm`/`USMMLA` worker pool** (8-thread including `cpu0` on pure CPU and MoE passes; `scheduler_main` pins explicitly to `P.cpu_ids[0]` while `tripi_scheduler_create` restores the caller's full affinity mask).
  - `cpu1` (`1.8 GHz` A520): **Dedicated futex-sleeping Vulkan submit + coherent flag-poll helper** (`TRIPI_A520_VULKAN=1`, `0.00%` idle CPU).
  - `cpu2` (`1.8 GHz` A520): **MoE NPU worker** (`npu_worker_loop`, default `TRIPI_NPU_CPU=2`, zero overlap with 8× A720 `cpu0,5..11` or Vulkan `cpu1`).
  - `cpu2..4` (`3× 1.8 GHz` A520): **Shared efficiency pool for HTTP/SSE workers, persistent MongrelDB `v0.70.4` recall workers (`encode_worker` / `conn_worker`, shared via `csrc/tripi_affinity.h` and configurable via `TRIPI_RECALL_CPUS`), and Linlon VPU video producer (`pin_a520_thread`)**: verified on board to deliver the best concurrent recall p50/p95/p99 (`7.67 / 9.11 / 12.26 ms`) with zero A720 inference contention.
- **Arm Linlon VPU (`/dev/video0` `amvx`):** Hardware H.264/HEVC video & image decoder exporting zero-copy 3-plane `RGBM` DMA-BUF frames (`0.32 ms` median warm frame, `13.55 ms` cold) directly into `libtripi_vision.so`.

---

## 2. Four-Complex Heterogeneous Execution Flow

```mermaid
flowchart TB
    subgraph HOST["Host Thread (cpu0 @ 2.6 GHz: NPU IRQ & Scheduler)"]
        SCHED["TriPiHeteroModel<br/>KV-Only Prefill (L0..13+L14K) | Prefix KV Cache | [1,4,8] Bayes Router"]
    end

    subgraph NPU["Zhouyi V3 NPU (1.2 GHz, 12 TECs, 4 MiB GM SRAM)"]
        BODY_N["Single-Block Fused PLE + 35L TCB Chain (1 submit/pass, 557x fewer IRQs)<br/>Custom VLIW q4t (18 cyc/pair M=5..8, 10-bundle expand_q4t M=12/24/48)<br/>FMAE/FMAO FP16 & INT8 KV Attn (FAST_HIST 2-key + ALT_KV M=8)"]
        HEAD_N["Partial Tied LM Head<br/>33-37% rows"]
    end

    subgraph A720["7x Boosted Cortex-A720 Pool (cpu9..11 @ 2.5-2.6 GHz, cpu5..8 @ 2.2-2.3 GHz)"]
        CHAIN["210-Step DDR REQ/ACK Doorbell (3.8 us barrier)<br/>Zero-Buffer FP16-Max Dynamic Work-Stealing Prep<br/>0-Spill Cross-Column USMMLA M=8xN=4 (qblk=32) + dc cvac C-Tile Scatter"]
        HEAD_C["CPU Tied LM Head Slice<br/>54-67% rows (Q4_g128 / Q4_g32 / Q8)"]
        DSPARK["100% Native C/NEON DSpark Markov Speculative Tree + PLD<br/>3.89 ms total draft (2.23ms body + 1.07ms Q4_g32 32K head + 0.59ms tree)"]
    end

    subgraph A520["Cortex-A520 (cpu1 @ 1.8 GHz)"]
        VK_H["Dedicated Vulkan Submit + Coherent Flag Poll<br/>Futex-sleeping between chains (0% idle CPU, -4.68ms on M=48)"]
    end

    subgraph GPU["Mali-G720 Immortalis MC10 (PanVK @ 1.0 GHz)"]
        CHAIN_G["3-Way M=24/48 FFN (gu + dn Split-K)<br/>70 slots, 401 MB coherent, gwait=0.04ms"]
        HEAD_G["Valhall Q4_g128 LM Head<br/>M=12 & Chunked B=24/48 (6.97x speedup!)"]
    end

    SCHED -->|"1-submit TCB + fd-poll"| BODY_N
    BODY_N <-->|"3.8 us REQ/ACK zero-copy DDR"| CHAIN
    CHAIN -->|"wake on M>=24"| VK_H
    VK_H -->|"16 us vkQueueSubmit + gflag poll"| CHAIN_G
    CHAIN_G -->|"7-way NEON C-tile scatter"| BODY_N
    BODY_N -->|"zero-copy aux hidden (0ms)"| DSPARK
    BODY_N & HEAD_G & HEAD_C -->|"Global Argmax"| SCHED
```

---

## 3. Key Subsystem Designs

### 3.1 Gemma 4 E2B Anatomy & KV-Shared Layer Elimination
Gemma 4 E2B (`35` layers, `H=1536`, `PLE=256`, `vocab=262,144`) has **15 KV-owning layers** (`L0..14`: 12 sliding-window `W=512, HD=256` + 3 global `L4, L9, L14, HD=512`) and **20 KV-shared layers** (`L15..34`, which reuse KV caches from `L0..14` and never write KV).
- **Prefill Optimization (`TRIPI_KV_ONLY_PREFILL=1`, `TRIPI_KV_STOP_LAST=1`):** For any prompt of length `N > 1`, prefix tokens `0..N-2` only need `L0..13` plus `L14`'s `qkv` + KV write (skipping `L14` attention/O/FFN and ALL 20 heavy `FF=12288` layers `L15..34`!). Only the single final token `N-1` executes all 35 layers + LM head (`M=1`).
- **Result:** **100.000% mathematically bit-exact** (`16/16` parity across all 3 tiers) while cutting prefill FLOPs & traffic `~3.0×` (**`1,018.6 tok/s`** raw `KV48`, **`811.4 tok/s`** `256t`, **`742.5 tok/s`** `pp512`, **`454.0 tok/s`** `4K`, and **`3m 57s`** real `32,768t` unbounded / **`72.5 s`** with `19.12 MiB` bounded-KV!).

### 3.2 Custom Zhouyi V3 VLIW & FMAE/FMAO Attention Kernels (`csrc/tripi_g4_kernels.c`, `csrc/tripi_v3_asm.c`, `csrc/tripi_build_tnpu.c`)
- **`q4t` `RT=2` (`M=5..8`) VLIW GEMM:** Hand-assembled 18-cycle/pair (10-bundle) VLIW loop reaching `89%` pure MMA slot utilization using `t31 = 0x10101010` nibble expansion folded into ALU slots beside MMA bundles.
- **`expand_q4t` (`M=12/24/48`):** 10-bundle/64B pipelined nibble unpack (`H = x & 0xF0`, `L = sub.b(x, H)`) + double-buffered B DMA (`BPF`) sustaining `600+ GFLOP/s` on Zhouyi V3.
- **FP16 & INT8 KV Attention (`FAST_HIST` + `ALT_KV`):**
  - `TRIPI_ATTN_FAST_HIST=1`: Unmasked historical block fast path with 2-key Q-register unroll (`+7.4%` prefill at `4K–8K`).
  - `TRIPI_ATTN_ALT_KV=4`: Alternating 2-buffer K/V DMA pipeline (`KB` + `VB = 2×BT×HD×2`) on `M=8` global attention (`HD=512`), unlocking `HG=8, BT=2, P=3` (eliminating the `BT=1` cliff → **`+44.8%` on `M=8` @ 8K**, `199 → 138 ms`!).
  - Optional `TRIPI_KV_INT8=1`: Symmetric INT8 KV with hardware `uxtl`/`uxth` subnormal FMAE/FMAO dequantization (`3.76×` RAM savings vs FP32, `111 MB` @ 32K, `4/4` exact `tok0` parity up to `32,768t`).

### 3.3 Zero-Spill ARMv9.2 `USMMLA` & Zero-Buffer Dynamic Prep (`csrc/tripi_cix.c`)
- **Cross-Column Activation-Reuse `M=8×N=4` L2-Tiled Kernels (`chain_q4_m4_rb2`, `chain_q4_g32_m4_rb2`, `chain_comp_step_T`):** Load 8-row activation slices once across both column pairs `[0,1]` and `[2,3]` with **0 register spills** (`objdump -d` verified) and L2-resident `qblk_small=32` (`101 KB` tile) weight reuse across all row blocks (`M=12, 24, 48`).
- **Zero-Buffer FP16-Max + Dynamic Atomic Work-Stealing Prep (`TRIPI_FAST_PREP=1`, `TRIPI_A520_PREP=1`):** Eliminates `7.5 KB` stack transpose buffers by computing exact FP16 `amax` in 6 NEON `float16x8_t` registers and direct-interleaving straight into `chain_xq_i8mm` (+ `gc_xq` when GPU active) via lock-free `__atomic_fetch_add`, naturally balancing `2.6 GHz` vs `2.2 GHz` A720 cores (`M=48 copy_ms 10.2 → 7.97 ms`).

### 3.4 3-Tier Quality-First Quantization (`csrc/tripi_pack_npu.c`, `recipes/rco_v*.json`)
Zero degraded 2-bit/3-bit quantization: empirically proved **"Quality IS Speed"** under speculative decoding (`Q2_TERN` boosted `M=1` `+16%` to `36 tok/s`, yet *dropped* speculative decode `77.3 → 66.4 tok/s` due to acceptance collapse!):
1. **`fast` (`q4t-hgsq0`, `4.125 bpw`, `0.14 KL`, `100%` Top-5):** Uniform `Q4_g128` + Hessian-weighted GSQ per-block scale clipping (`1.18 GB` NPU).
2. **`balanced` (`RCO-v5`, `4.6 bpw`, `0.023 KL`, `98.6%` Top-1):** Sensitivity-guided mixed precision combining `70` `Q4_g128` + `55` affine `Q4_g32` (`Q4_K_M`) + `85` sensitive `Q8_0` GEMMs (`1.31 GB` NPU).
3. **`lossless` (`Q8_0`, `8.5 bpw`, `0.000 KL`):** Full `Q8_0` (`2.43 GB` NPU, `remap=True` with `10 × 84 MB` dynamic block slots).

### 3.5 C/NEON DSpark Speculative Tree, PLD, Prefix Cache & Long-Context Router
- **Sub-4ms DSpark Tree (`csrc/tripi_dflash2.inc`):** Single-pass parallel block-diffusion drafter (`2.23 ms` `Q4_g128` body + `1.07 ms` 0-spill `Q4_g32` 32K head + `0.59 ms` acceptance-calibrated Markov tree = `3.89 ms`), native FP16 KV cache, zero-copy `25 µs` tree KV compaction (`tripi_kv_compact_f16`), and O(1) 3-gram Prompt Lookup Decoding (`--pld 4`, pushing 6-workload GeoMean to **`87.6–89.4 tok/s`**).
- **Persistent Multi-Turn Prefix KV Cache + Hybrid Tail-Aux:** Tracks `committed_kv_ids` + SWA ring high-water safety (`R - W + 1 = 65` tokens) + DSpark `set_ctx_len` rollback, delivering **`0.076–0.343 s` warm `256t–4K` TTFT (`10×–114×`)** and **`1.148 s` warm `32,876t` TTFT (`213.1×` faster, `28,644 eff tok/s`)**: verified `100%` bit-exact under aligned geometry (`48/48` DSpark, `16/16` standalone `prefill`).
- **Long-Context `[1, 4, 8]` Bayes Router:** Online EMA per `(ctx_bucket, M)` with analytical `1.25 µs/tok × M` `ALT_KV` prior maximizes `E[tokens(m)] / (T_draft + T_verify(m, pos))` across all context lengths (`256t` uses `M=4/8` for `79–104+ tok/s`; `32K` seamlessly blends `M=1/4/8` for **`12.93 tok/s` GeoMean**, **`+42.4%`** over `geos=[4,8]`!).

### 3.6 Verified Zero-Copy `/dev/aipu ↔ PanVK` `dma-buf` Interop (`csrc/dmabuf_ct_probe.c`)
Empirically verified on `6.19.0-sky1-latest.r5` (with `uint64_t exec_id` ABI extension):
- **AIPU → PanVK:** `AIPU_IOCTL_ALLOC_DMA_BUF(2 MB)` → `VK_EXT_external_memory_dma_buf` import → live `valhall_chain_sk_red.spv` writes `46,080` floats (`184 KB`) straight into NPU ASID_0 DDR with **`0 / 46,080` mismatches** (`188 µs` avg20, no `DMA_BUF_IOCTL_SYNC` needed).
- **PanVK → AIPU:** `vkGetMemoryFdKHR` → `AIPU_IOCTL_ATTACH_DMA_BUF` succeeds (`rc=0`, single contiguous 2 MiB SMMU IOVA).

### 3.7 Tokenizer-Free Byte-Level `pixelLM-10M` Backend (`csrc/tripi_pixel.{h,c}`, `csrc/tripi_pixel_{q8,batch}.inc`)
- **Direct SafeTensors Loader & Identity Byte Adapter:** `tripi_engine_create()` detects `summerAIO/pixelLM-10M` directories or `model.safetensors` files before GGUF open, instantiating `TRIPI_FAMILY_PIXELLM` with an identity byte tokenizer (`0..255` raw bytes + `EOS=256`, length-aware decode preserving `0x00`, no invented chat template or special tokens, `errors="ignore"` UTF-8 SSE buffering).
- **Hierarchical Virtual-Layer KV & AdaLN Precomputation:** Maps `12` global loops x `2` blocks into `24` virtual global KV layers (`7 x 128 x 64` BF16, `5.25 MiB`) and `3` local loops x `2` blocks into `6` virtual local KV layers (`4 x 2 x 64` BF16, `12 KiB`). Precomputes all global AdaLN modulations (`12 x 2 x 6 x 448`, `252 KiB` FP32) at load time, batches local AdaLN (`M=3`) per 6-byte patch, skips the local decoder on completed prompt patches during prefill, and applies exact pos-0 (`y = v0`) and pos-1 2-element sigmoid attention shortcuts.
- **L3-Resident ARMv9.2 `Q8_0` SDOT / `I8MM SMMLA` Execution:** Active `Q8_0` weights (`~7.4 MiB`, zero-padding global FFN `W3` `K=1232 -> 1248` for 32-element groups and padding `257`-class channel heads to `264` with masked sampling) stay inside CIX P1's `12 MiB` shared L3 cache across a persistent 8-core A720 worker pool (`7,407.6 B/s` `B=1` SDOT, `17,883.9 agg B/s` `B=8` stage-grouped I8MM SMMLA). Profiling confirmed pure A720 NEON avoids Mali-G720 (`2.42 ms/patch` dispatch overhead) and Zhouyi V3 submit latency across `B=1..64`.

---

## 4. Multi-Architecture Kernel Engine (`libtripi_v2.so`)

TriPi's C11 kernel library (`libtripi_v2.so`) supports arbitrary GGUF models (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ2_XXS`, `IQ2_S`, `TQ1_0`, `PQ2_0`, `MXFP4`, `F16`, `BF16`, `F32`) with zero-copy mmap weight streaming, clock-weighted 8-thread Cortex-A720 pools (`seq_cst` StoreLoad-safe barrier), and selective NPU/GPU co-execution:

1. **Dense GQA (`ERNIE-4.5-0.3B`: `840.8 / 142.2` Q4_K_M, `1,101.8 / 99.0` Q8_0):**
   - Losslessly prepacks `Q4_K` -> `Q4_g32` (`USMMLA` 0-spill `M=4`, `621 GOPS`) and `Q5_K`/`Q6_K`/`Q8_0` -> `Q8_i8mm4` (`SMMLA` `M=8`, `610 GOPS`) for `M>1` prefill while keeping min-bandwidth native GGUF formats for `M=1` decode.
   - 4-query tiled FP16 KV GQA (`v2_attn_task`) loads every K/V row once per 4 queries with vectorized NEON `v2_fast_exp_f32x4` softmax, pushing `ERNIE-4.5` prefill to **`2.36x-2.37x`** stock `llama.cpp`.
2. **Standard MoE + True 3-Way Heterogeneous Co-Execution (`Qwen3-30B-A3B Q4_K_M`: `78.49 / 17.84` at `split_e=56`):**
   - **30 GiB RAM Fit Law:** Loads ONLY experts `[0..split_e)` (`gate/up/down`, `9.21 GB` at `split_e=56` + `18.55 GB` full GGUF = `27.76 GB < 30 GiB`) into Zhouyi V3 NPU DDR with zero repacking.
   - **Concurrent NPU \|\| CPU MoE Pipeline:** 8x A720 (`cpu0,5..11`) runs `Q4_g32` USMMLA attention + 4-query tiled GQA + parallel router (populating FP16 KV directly in-place), then launches Zhouyi V3 NPU experts `[0..split_e)` from `npu_worker_loop` on `cpu2` (`TRIPI_NPU_CPU=2`) **concurrently** with 8x A720 experts `[split_e..128)`, merged via parallelized ARMv9 PoC cache maintenance (`dc civac`/`dc cvac`) with overlapped `slot_map` and parallel MoE activation quantization.
   - **Mali-G720 GPU LM Head Physics (`csrc/tripi_cix.c`):** PanVK submit+fence overhead is `~1.5-2.0 ms`, and `Q8_valhall` is `8 bpw`. Splitting `25%` of wide `Q6_K` heads (`Qwen3-30B` `255 MB`) onto Mali-G720 accelerates `tg128` with 100% greedy parity, whereas compact (`ERNIE`/`LFM2`) or `Q4_K` heads (`Qwen3.5` `286 MB` `4.5 bpw`) remain faster on pure 8x A720 CPU.
3. **Hybrid ShortConv + MoE (`LFM2-8B-A1B Q4_K_M`: `143.38 / 36.82`, `1.51x` `pp512`):**
   - Vectorized NEON 3-tap ShortConv + leading dense SwiGLU + prepacked `Q4_g32` (`gate`/`up`, 2x `M=4`) paired with `M=8` `Q8_i8mm4` (`down`) cutting `down` DRAM traffic in half.
4. **Pre-Attention ReLU MoE + SWA (`SmallThinker-21B-A3B Q3_K_S`: `31.06 / 14.94`, `1.71x` `pp512`):**
   - Custom vectorized `Q3_K` weight-stationary `M=8` SDOT kernel + 4-chunk lock-free work-stealing `M=1` MoE balancing asymmetric `2.6/2.4/2.2 GHz` A720 clusters.
5. **Gated DeltaNet + Gated Full Attention + 256E MoE (`Qwen3.5-35B-A3B UD-IQ2_XXS`: `109.55 / 19.16-20.84`, `3.27x` `pp512` / `1.36x-1.47x` `tg128`):**
   - **Single-Pass L1-Fused Gated DeltaNet (`v2_gdn_recurrence_task`):** Exploits row independence of `S[128, 128]` (`64 KB`, L1/L2-resident per head) and algebraic factoring `S_new * q = decay*(S * q) + delta*(k * q)` to fuse 4 passes (`scale`, `dot k`, `mad k`, `dot q`) into 1 single read-modify-write pass per token across 32 atomic work-stolen V-heads (`hk = hv % 16`), paired with zero-copy alternating committed/speculative GDN double buffering.
   - **Weight-Stationary `IQ2_XXS` / `IQ2_S` `M=8` SDOT + `Q5_K -> Q8_i8mm4` `SMMLA`:** Stock KleidiAI has no `Q5_K` kernel and `llama.cpp` runs `nrc=1` for `IQ2_XXS`/`IQ2_S`; TriPi prepacks all `Q5_K`/`Q6_K` mixers & gated shared experts to `610 GOPS` `Q8_i8mm4` and executes 4-row/`M=8` `vmlaq_n_s32` integer SDOT over `IQ2_XXS`/`IQ2_S` grids.
   - **True 3-Way Hetero Prefill (`split_e=144`, Dynamic NPU Slot Ladder) + Official `jinzex/DSpark` Dynamic-k + Watch Your Norms (`r=6`):** Packs 144 of 256 `IQ2_XXS` experts into Zhouyi V3 NPU DDR (`hidden_cos=0.998114`, `s_miss=0`) concurrently with 8x A720 `[144..256)` + gated shared expert (`pp512`: **`109.55 tok/s`**, **`3.27x`** `llama.cpp`), and pairs official `jinzex/DSpark` speculative verification with MoE dynamic-k (`19.16 tok/s`, **`1.36x`**) and optional WYN Eq. 4 (`r=6`, **`20.84 tok/s`**, **`1.47x`**).
6. **4-Stream Hyper-Connections + Streaming 3-Gram PLE + QSA + 256E MoE + Continuous Batching (`Qwen4-35B-A3B` `GSQ-RCO-IQ3_XXS` & `UD-IQ4_NL`):**
   - **Streaming On-Demand `pread` 3-Gram PLE (`csrc/tripi_qwen4.inc`):** Keeps the `11.52 GB` 160M-row 3-gram `IQ4_NL` `per_layer_token_embd` table strictly off resident RAM via direct NVMe `pread` per token: slashing peak resident HWM to **`13.4-14.5 GiB`** on `GSQ-RCO-IQ3_XXS` (and **`18.8-18.9 GiB`** on the `33.09 GB` `UD-IQ4_NL` split GGUF) so 100% of active weights + NPU partial experts fit comfortably inside 30 GiB RAM.
   - **Zero-Copy On-The-Fly ARMv9.2 `Q8_0` `SMMLA` (`762.2 GOPS` @ `M=8`, `cos=1.000000`, 0 extra RAM) + Dynamic NPU Slot Ladder (`split_e=128`) + KV-Only MTP Refresh:** `GSQ-RCO-IQ3_XXS` hits **`90.70 tok/s` `pp512`** (`2.87x` `llama.cpp`), **`14.1` plain**, and **`20.2 tok/s` Native MTP `blk.40`** (`24.6` code).
   - **Continuous Batched `B=1..8` Serving + Vectorized 8-Core NEON Stochastic Verify:**
     - 16-slot independent `Q4StateSlot` pool (`0..7` prefix cache, `8..11` live decode slots holding KV+QSA+GDN+Conv+PLE+MTP state), widened `M=16` LM-head & `n <= 32` MoE SMMLA, O(1) GDN pointer swap, single-`memmove` rollback, and 1-thread bit-exact parity (`B=1` & `B=2 == ref`).
     - Aggregate decode (`GSQ-RCO-IQ3_XXS`, `14.46 GiB` HWM): Plain `B=1: 12.19` -> `B=2: 17.32` -> **`B=4: 23.03 tok/s`** (`1.89x`); Native MTP `blk.40` `B=1: 19.55` -> `B=2: 24.35` -> **`B=4: 28.52 tok/s`** (`2.39x` vs plain `B=1`, beating multi-slot `RadixArk/DFlash2` `18.51 tok/s` by `+54%`).
     - **8-Core NEON Batched Stochastic Speculative Verify** (`tripi_v2_verify_stochastic_batch_f16/f32`, C/NEON analog of `jundot/omlx#6203`): 16-wide NEON threshold-filtered top-K with exact full-vocab binary-search nucleus fallback (`v2_find_exact_nucleus_cut`) and exact sparse-`Q` residual resampling (`max(0, P(y) - Q(y))`) runs in **`0.097 ms` (`B=2`) / `0.173 ms` (`B=4`)** on `V=248,320` FP16 (**`2.66x-5.88x`** faster than Apple M5 Ultra `0.46-0.57 ms`).
     - **Unmodified `Weschera/qwen4-mac-agents`:** Continuous batching (`--max-batch 4 --coalesce-ms 15`) cuts two-agent wall time **`53.17 s -> 47.49 s`** (`1.12x`, **`24/24`**, `78.2%` prefix reuse, `avg_prefill_batch=1.92`, `avg_verify_batch=1.87`, `13.88 GiB` HWM).
7. **27B Dense 3-Way Three-Phase Heterogeneous Execution (`Ternary-Bonsai-2.5-27B`, `Loyal 6GB`, & `Qwen3.8-27B`):**
   - Across all 64 layers (48 GDN + 16 Gated Full-Attn), Zhouyi V3 NPU executes Phase 1 (`attn_gate` / `attn_q`, geometry-adaptive `8064` @ `M>=24` with zero-copy 128-group `6144` prefix @ `M<24`) concurrently with 7x A720 QKV/Conv1D/L2-norm, Phase 1b Dual-WO (`wo_npu=2304`, 4 exact 12-TEC waves @ `M>=24`) concurrently with CPU `o_proj`, and Phase 2 (`ffn[0..ff_npu)`) concurrently with 7x A720 `ffn[ff_npu..17408)` over shared 2-slot ping-pong SMMU buffers (`MT_NORMAL_NC` 7-core burst reads), with DMA-fused `had_sw_a32d_nrb_src`/`had_sw_a32d_compact_src` (`6.0x` faster), L1-fused SwiGLU+Hadamard+pack (`TRIPI_PQ48_BLOCK=64`), 32-row L1-tiled GDN recurrence (`TRIPI_GDN_TILE=32`), and `4.34x` fewer AIPU IRQs (`TRIPI_D27_TCB_OPT=1`, `TRIPI_TCB_INTER_IRQ_MASK=0x11c`).
   - **`Ternary-Bonsai-2.5-27B` & `Loyal AI Loyal 6GB`:** Both run on TriPi's Wave 3.5 ternary `PQ2_0` CPU `USMMLA` + `dense-tern` Zhouyi V3 NPU kernels (`25.25-25.57 tok/s pp512`, `8.9x-9.0x` `llama.cpp` `Q2_0`), with Loyal 6GB folding `explicit-post` Hadamard signs losslessly from `TQ1_0` and running native NEON `F16` linear kernels for its `96` GDN `ssm_alpha`/`ssm_beta` projections.
   - **`Qwen3.8-27B (UD-Q4_K_M, 15.67 GiB HWM)`:** `pp512` **`16.82-17.18 tok/s`** (`4.02x-4.11x` `llama.cpp`, `10.74x` NPU-only) with 3-Way NPU + Mali-G720 GPU LM Head and `DFlash2` (`k=7`).
   - **`Sabi-Noema-1.5 (Q4_K_M, LoopRes R=2, 96 effective layers)`:** Executes physical middle layers `[16..48)` a second time through a trained FP32 8-head depth-attention router (`csrc/tripi_v2.c`, tiled 4-token-per-weight-row `a_q`/`b_q` low-rank query MLP and linear `vld1q_f32_x4` value mixing) backed by separate `A_FULL` virtual state slots (`nl_mem = nl + (R-1)*(loop_end-loop_start) = 96`) for Pass-2 KV cache and Gated DeltaNet states. Reuses the 64-layer Zhouyi V3 NPU WBUF (`6,016 MiB`, zero extra NPU RAM) with collision-free ping-pong prefetch wrap (`47 -> 16` and `47 -> 48`), exact Pass-`R` / post-exit DFlash2 aux hidden-state capture for stock `Qwen3.8-27B-DFlash2` speculation (`10.12 tok/s pp512` plain / `10.00` spec, **`3.91* tok/s`** chat `tg128` GeoMean, **`5.05*`** math, `16/16` parity), and fail-closed validation across all architectures and batching/slot APIs so Pass 2 is never silently skipped.
   - **`SmolSwarm-9B (Q4_K_M, 32L GDN 3:1 + Gated Full-Attn + Vision, B=1..8 Batched NPU+GPU)`:** Uses the same `TNPU0002` `dense-q4t` path with a balanced 9B split (`ff_npu=5632, attn_npu=4096, wo_npu=1536`, `1,600 MiB` WBUF, `45.97 pp512`, `8.97` plain / `9.15*` PLD GeoMean), automatic `Q8_0` KV (`2,176 MiB` at `128K` context across the 8 full-attention layers), and additive engine-level batched APIs (`tripi_engine_batch_forward`, `tripi_engine_head_batch_argmax`, `tripi_engine_batch_mtp_draft`) that cooperate across `tripi_dense27b_batch_forward` (Zhouyi V3 NPU FFN + 7x A720) and Mali-G720 GPU head (`23.20 agg tok/s` at `B=4` with `50.76 MiB` serialized GDN+KV turn-boundary checkpoints).
8. **4-Accelerator Vision Pipeline & Live OpenAI Multimodal HTTP Server (`csrc/tripi_vision.c`, `csrc/tripi_vpu.c`, `csrc/tripi_mm.c`, `csrc/tripi_server.c`):**
   - Linlon VPU (`/dev/video0` `amvx`, with zero-subprocess Annex-B H.264 SPS resolution probing and `POLLERR`/`CLOCK_MONOTONIC` hardening) decodes H.264/HEVC directly to 3-plane `RGBM` DMA-BUF (`0.32 ms` warm, `13.6-16.3 ms` cold), feeding unified `libtripi_vision.so` (Mali-G720 GPU offload with chunked `> max_tokens` dispatch + ARMv9.2 `BFMMLA` + 2-Query NEON Tiled ViT Attention + NEON `GELU_ERF` + sparse window attention) across Gemma 4 E2B (`142.5 ms` @ 240), Qwen3.8-27B (`347.9 ms`, `6.01x` vs CPU), Qwen4-35B (`420.2 ms`), Qwen3.5-35B (`420.7 ms`), Ternary-Bonsai-2.5-27B (`547.1 ms`), and Muse Glimmer 1.5 / SuperMuse Glimmer 1.5 (`TRIPI_VIS_ARCH_MUSE_GLIMMER`).
   - Wired directly into `/v1/chat/completions` (`image_url` + `video_url` + SSE) in `build/tripi-server`.
9. **Fleet-Wide Continuous Batching, Non-MTP MoE Lossless Speculation & Semantic HNSW Recall:**
   - **Continuous Batching + NEON Stochastic Verify:** Multi-slot `B=1..8` continuous batching + 8-core NEON stochastic verify (`tripi_v2_verify_stochastic_batch_{f16,f32}`) across `Qwen4-35B-A3B`, `Qwen3.5-35B-A3B` (`csrc/tripi_moe_batch.inc` -> **`31.16 agg tok/s`** at `B=4`), `LFM2-8B-A1B`, and `Gemma 4 E2B` (**`94.27 agg tok/s`** Greedy `B=2`, `100%` stochastic seed parity).
   - **Lossless Speculative Decode for Non-MTP MoEs:** Multi-N-gram PLD + Watch-Your-Norms self-speculation + deterministic per-expert `M=1` MoE reduction in `csrc/tripi_v2.c`.
   - **Semantic HNSW Vector Recall on Cortex-A520:** Stores mean-pooled, L2-normalized, PCA-debiased hidden states in MongrelDB `v0.70.4`'s native HNSW vector index + RRF hybrid fusion (`sparse 0/7 -> ann 5/7 @5` zero-overlap paraphrase recall on live 32K Gemma 4 E2B Layer 34 in **`2.42 ms` p50**, `100%` exact-cosine HNSW fidelity, `3.59 MiB` disk, `62 B` WAL).
10. **Six Extended Architectures (`Matilda Quokka 1`, `Nanbeige4.3-3B`, `LFM3-1.7B`, `NVIDIA Nemotron-3.5-Bolt-E4B`, `FLUNG-8B`, `ZAYA1.5-8B-Diffusion`):**
    - **`Matilda Quokka 1 (40B, 96L + FP32 Affine Relay)`:** Runs 72 Gated DeltaNet + 24 Gated Full-Attn layers (`H=5120, FF=17408, NH=24, NKV=4, HD=256`) with post-L43 FP32 affine relay (`csrc/tripi_v2.c`) and 3-Way `TNPU0002` FFN offload (`ff_npu=5376`, `4.03 GiB` WBUF) + Mali-G720 GPU LM Head (`6.79 pp512` `+10.8%`, `1.82 tok/s` GeoMean `+9.0%`, `-3.1 GiB` host RSS).
    - **`Nanbeige4.3-3B (22L x2 Loop + SentencePiece BPE-by-Score + DFlash2)`:** Executes `num_loops=2` (`44` effective layers) with inter-loop RMSNorm, exact max-heap SentencePiece BPE-by-score tokenization (`csrc/tripi_tokenizer.c`), FFN-only `TNPU0002` offload (`ff_npu=6144`, `660 MiB` WBUF), Mali-G720 GPU LM Head, and official `Nanbeige4.3-3B-DFlash2` (`56.07 pp512` `+33.9%`, `13.77* tok/s` GeoMean `+55.6%`).
    - **`LFM3-1.7B (24L Hybrid 7-Tap ShortConv + SWA/Full GQA)`:** Supports 7-tap ShortConv causal state, sandwich norms, scalar `attn_gate`, and partial RoPE (`rope_freqs.weight`) on `8x A720` (`239.15 pp512`, `36.39 tok/s` GeoMean, `1.15 GiB` RSS in `QAD-Q4_0`).
    - **`NVIDIA Nemotron-3.5-Bolt-E4B-4GB (Gemma-4 E4B TNPU0004 + Vision + DFlash)`:** Extends Gemma-4 direct `/dev/aipu` replay to `TNPU0004` (`42L`, `own=24`, `H=2560`, `FF=10240`, `PLE=256`, `vsame=false`, `softcap=30.0`, `2.44 GiB` WBUF) with `M=1..12` Valhall `Q4_g128` 3-way GPU LM head (`tripi_head_init_q4_g128_3way`), `NOUNROLL` 6-`float8` `pnss_nrb` kernels, `proj_dim=2560` vision, and `DFlash` `k=3` (`243.24 pp512` plain, `20.77* tok/s` GeoMean spec).
    - **`FLUNG-8B (34L TextDiT Continuous-Latent Flow-Matching Block-Diffusion)`:** Dedicated semi-autoregressive block-diffusion runtime (`csrc/tripi_flung.c`) operating on `L=128` continuous latent blocks (`H=3584, FF=9600, NH=NKV=56, HD=64`) with `Q5_1`/`Q4_1` quant kernels, 32/64-step ODE denoising + early stable-stop (`stable_stop=4`), and balanced 16% `TNPU0002` NPU offload (`flung-q4t`, `ff_npu=1536, attn_npu=1536, wo_npu=0`: `76.09 pp512`, `1.92 tok/s` `tg128` NPU / `2.43` CPU GeoMean).
    - **`ZAYA1.5-8B-Diffusion (40L 16E Top-1 CCA + EDA + Skip-Expert MoE)`:** Implements Compressed Convolutional Attention (CCA), pre-folded residual scaling, nonlinear cross-layer EDA routing with 17th skip-expert class (`169.70 pp512`, `29.38 tok/s` GeoMean CPU), `TNPU0001` NPU prefill (`split_e=8`) + Mali-G720 GPU LM head (`26.86 tok/s`), and opt-in lossless `single_forward` parallel diffusion (`--draft-heads` / `TRIPI_ZAYA_SF=1`, `8.00* tok/s`, `tau=1.95`).
11. **`Muse Glimmer 1.5 30B` (52L Hybrid 3:1 SWA/NoPE + Gated Attention + DFlash-2 + ATEM XML):**
    - 52-layer `muse-glimmer` (`H=6656, FF=19968, NH=32, NKV=2, HD=128, V=202048` untied) with unit-weight embedding RMSNorm, 3:1 sliding-window (`W=2048`) RoPE + full-attention NoPE, separate gated attention, sandwich post-norms (`1e-8` eps), `logit_scale=1/sqrt(26)`, and `final_logit_softcapping=20.0`.
    - Accelerated with 3-Way Zhouyi V3 NPU (`TNPU0002` `dense-q4t`, `ff_npu=11264, attn_npu=4096, wo_npu=3328`, `0` fallbacks), Mali-G720 GPU LM Head (`gpu_head_frac=0.12`), and official DFlash-2 lossless speculation (`13.27 pp512` `+55.4%`, `5.61* tok/s` chat `tg128` GeoMean, `6.57*` math, `tau_gm=2.95`), paired with `inkling2` (`o200k`-style) BPE pre-tokenization and non-streaming + SSE ATEM XML (`<atem:function_calls>`) tool calling.

---

### 4.7 Bounded-KV Design & Why `19.12 MiB` (`W_global=2048, S=64`) Is the Exact Default

TriPi caps resident KV memory to a constant **`19.12 MiB`** on Gemma 4 E2B at any logical context length (`32K -> 1,048,576+` tokens, **`321x`** smaller than unbounded `6.15 GiB @ 1M`) while preserving full long-range fact retrieval via **Cortex-A520 (`cpu2..4`) MongrelDB `v0.70.4`** ([`csrc/tripi_recall.c`](../csrc/tripi_recall.c), [`csrc/tripi_recall_plan.c`](../csrc/tripi_recall_plan.c)).

#### A. Exact Resident FP16 KV Memory Math (`19.12 MiB = 6.75 + 12.38 MiB`)
Gemma 4 E2B has 35 layers, of which only **15 layers own KV caches** (`L0..14`; layers `L15..34` reuse KV from `L0..14` with zero additional allocation):
1. **Immutable Local Sliding-Window Floor: `6.75 MiB`:**
   - **12 local SWA KV-owning layers** (`W = 512`, physical ring `512 + 64 = 576` rows for `M=48` prefill overlap + alignment, `NKV = 1`, `HD = 256`, FP16 K+V):
   - `12 layers × 576 rows × 1 head × 256 dim × 2 (K,V) × 2 bytes = 7,077,888 bytes = 6.75 MiB`.
   - This floor is fixed by Gemma 4 E2B's architecture regardless of global context length.
2. **Scalable Global Ring Buffer: `12.38 MiB` at `W_global = 2048`:**
   - Only **3 global KV-owning layers** (`L4, L9, L14`, `NKV = 1`, `HD = 512`, FP16 K+V) attend beyond `512` tokens, costing **`6 KiB/token`** (`3 × 1 × 512 × 2 × 2 = 6,144 B/tok`).
   - Physical ring size is `W_global + 48 + 16 = W_global + 64` rows: the first `S = 64` physical rows hold **permanent attention sinks** (`pos ∈ [0..64)`), and the remaining `ring_rec = ring - S` rows form a circular recent window (`W_rec = W_global - S = 1984` recent tokens).
   - At `W_global = 2048`: `3 layers × 2112 rows × 1 head × 512 dim × 2 (K,V) × 2 bytes = 12,976,128 bytes = 12.375 MiB`.
   - **Total Resident FP16 KV:** `6.75 + 12.375 = 19.125 MiB` (`19.12 MiB`).
3. **1M+ Token RoPE Rebasing (`rebase_bounded_kv`):** Whenever logical position approaches the `36,864`-entry precomputed RoPE table, `tripi_kv_rebase_f16` applies exact inverse `-shift` RoPE un-rotation to the `W_rec` recent keys in **`119.7 ms`**, keeping permanent sinks `[0..64)` intact and resetting physical position to `W_global = 2048` so streaming continues indefinitely with zero growth beyond `19.12 MiB`.

#### B. Why `19.12 MiB` Was Not Arbitrary: 11-Point Empirical Pareto Proof (`bench/bounded_kv_gamut_results.json`)
To verify whether `19.12 MiB` (`W=2048, S=64`) is truly optimal or whether a smaller/larger budget leaves speed or quality on the table, we ran an isolated-subprocess 8-point RAM gamut (`8.62 → 204.75 MiB`) + 4-point sink ablation (`S ∈ {0, 16, 64, 128}`) at real `32,768`-token non-repetitive codebase/docs context, computing exact full-vocab (`262,144`-row softcapped) `PPL`, `KL`, `Top-1`, hidden cosine vs unbounded `32K`, and 7-depth needle recall (`-250t` to `-24,000t`):

| Config (`W`, `S`) | Resident KV | Cold 32K PF (`TTFT`) | Plain `M=1` (`M8` verify) | Spec Decode | Cont. PPL (`ΔPPL`) | KL vs 32K | Top-1 | Native 7-Needle | + MongrelDB A520 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W256_S64` | `8.62 MiB` | `628.8 tok/s` (`52.1 s`) | `29.23` (`53.6 ms`) | `54.99 tok/s` | `10.745` (`+354.3%`) | `1.553` | `69.3%` | `0/7` | **`7/7`** |
| `W512_S64` | `10.12 MiB` | `594.6 tok/s` (`55.1 s`) | `28.89` (`56.3 ms`) | `53.70 tok/s` | `10.515` (`+344.6%`) | `1.580` | `69.8%` | `1/7` | **`7/7`** |
| `W1024_S64` | `13.12 MiB` | `538.5 tok/s` (`60.9 s`) | `28.45` (`61.4 ms`) | `51.29 tok/s` | `6.680` (`+182.4%`) | `1.265` | `75.0%` | `2/7` | **`7/7`** |
| **`W2048_S64` (Default)** | **`19.12 MiB`** | **`452.2 tok/s`** (`72.5 s`) | **`27.93`** (`72.2 ms`) | **`45.78 tok/s`** | **`2.682` (`+13.4%`)** | **`0.581`** | **`88.0%`** | `3/7` | **`7/7`** |
| `W4096_S64` | `31.12 MiB` | `349.2 tok/s` (`93.9 s`) | `25.71` (`94.5 ms`) | `39.11 tok/s` | `2.941` (`+24.4%`) | `0.379` | `90.6%` | `4/7` | **`7/7`** |
| `W8192_S64` *(Quality Tier)* | `55.12 MiB` | `245.8 tok/s` (`133.4 s`) | `23.03` (`139.9 ms`) | `30.05 tok/s` | `2.584` (`+9.3%`) | `0.296` | `91.7%` | `5/7` | **`7/7`** |
| `W16384_S64` | `103.12 MiB` | `168.5 tok/s` (`194.6 s`) | `18.74` (`232.4 ms`) | `20.43 tok/s` | `2.488` (`+5.2%`) | `0.094` | `94.8%` | `6/7` | **`7/7`** |
| `unbounded_32k` *(Ref)* | `204.75 MiB` | `134.2 tok/s` (`244.3 s`) | `13.59` (`409.3 ms`) | `13.38 tok/s` | `2.365` (`+0.0%`) | `0.000` | `100.0%` | `7/7` | **`7/7`** |

Three decisive empirical findings lock in **`19.12 MiB` (`W=2048, S=64`)**:
1. **Razor-Sharp Quality Cliff Below `19.12 MiB`:** At `W ≤ 1024` (`≤ 13.12 MiB`), Gemma 4 E2B's 3 global layers lose the medium-range document structure (imports, definitions, narrative context spanning `1K–2K` tokens), blowing continuation perplexity up `+182%` to `+354%`. Investing just **`+6.0 MiB`** (`13.12 → 19.12 MiB`) collapses `ΔPPL` by **`13.6×`** (`+182.4% → +13.4%`), cuts `KL` in more than half (`1.265 → 0.581`), and boosts Top-1 agreement **`+13.0 pts`** (`75.0% → 88.0%`).
2. **Severe Diminishing Returns & Speculative Verify Collapse Above `19.12 MiB`:** Because `M=8` global attention scales linearly with `W_global` (`72.2 ms` @ `2K` → `139.9 ms` @ `8K` → `409.3 ms` @ `32K`), doubling or quadrupling the global window rapidly destroys both prefill and speculative decode (forcing the Bayes router back toward `M=1`):
   - `19.12 → 55.12 MiB` (`2.88×` RAM) sacrifices **`-45.6%` prefill** and **`-34.4%` spec decode** to recover just `0.098` PPL (`2.682 → 2.584`).
   - `19.12 → 204.75 MiB` (`10.7×` RAM @ 32K, `321×` @ 1M) sacrifices **`3.37×` prefill** and **`3.42×` spec decode** (`45.78 → 13.38 tok/s`).
3. **Sink Count `S=64` Is the Exact Optimum at `W=2048` (`19.12 MiB`):**
   - `S=0`: `PPL = 3.341` (`+41.3%`, `KL = 0.838`, `83.8%` Top-1): omitting permanent sinks triples `ΔPPL` due to softmax denominator instability once BOS/early tokens are evicted.
   - `S=16`: `PPL = 2.729` (`+15.4%`, `KL = 0.625`, `87.5%` Top-1).
   - **`S=64`**: **`PPL = 2.682` (`+13.4%`, lowest PPL)**, `KL = 0.581`, **`88.0%` Top-1** (peak).
   - `S=128`: `PPL = 2.900` (`+22.6%`, `KL = 0.564`, `88.0%` Top-1): reserving `128` sink rows shrinks the active recent window (`2048 - 128 = 1920`), degrading continuation PPL.

#### C. Zero-Interference Offload to Cortex-A520 MongrelDB `v0.70.4`
Native in-RAM needles match the exact mathematical window horizon (`0/7 → 1/7 → 2/7 → 3/7 → 4/7 → 5/7 → 6/7 → 7/7`), while asynchronous chunk indexing & retrieval on the 3 idle Cortex-A520 cores (`cpu2..4`) backed by **MongrelDB `v0.70.4`** (`libmongreldb.so` + native C batch ingest `libtripi_recall.so`, Global Index v8 lazy `SparseIndex`/`FmIndex`, LZ4 `.sr` checkpoints, `history_retention_epochs=0` WAL pruning keeping `_wal/` = `62 B`) rescues **`7/7` needles across all 11 configurations** in **`2.22 ms` median query latency** with zero SQLite dependency and zero contention on the NPU/GPU/A720 inference path.

**Profile Guidance:**
- **Default (`19.12 MiB`, `TRIPI_GLOBAL_KV_WINDOW=2048`, `TRIPI_GLOBAL_KV_SINKS=64`):** Best overall speed/RAM/quality Pareto optimum (`3.37×` prefill, `3.42×` spec decode, `19.12 MiB @ 1M`, `7/7` with MongrelDB).
- **Optional Quality Tier (`55.12 MiB`, `TRIPI_GLOBAL_KV_WINDOW=8192`, `TRIPI_GLOBAL_KV_SINKS=64`):** For workloads demanding `KL < 0.30`, `ΔPPL < 10%`, and `5/7` native in-RAM horizon (`-6K` tokens) without retrieval while still beating unbounded `32K` by `1.83×` prefill / `2.25×` spec decode.

---

## 5. Full 5-Complex Engine, ABI & Relocatable Packaging

TriPi consolidates the entire 5-complex stack into standalone C11 + Vulkan SPIR-V shared libraries and executables built via an object-file dependency graph (`make -j8`, `-MMD -MP`, optional `ccache`):

- **Shared-Library ABI, Visibility & Relocatable Paths (`Makefile`, `csrc/exports/libtripi_*.map`, `csrc/tripi_paths.h`):** Every `libtripi_*.so` ships with `-Wl,-soname,libtripi_<name>.so.1`, `-fvisibility=hidden`, and an explicit linker `--version-script` so internal helpers (such as `tripi_sha256_*` in `libtripi_npu.so`) are never preempted across shared-library boundaries. `tripi_v2_check_abi()` enforces header/library ABI compatibility at engine creation and binary startup. Binaries embed `-Wl,-rpath,'$ORIGIN:$ORIGIN/../lib'` and resolve SPIR-V shaders and shared libraries via `TRIPI_SPV_DIR` / `TRIPI_LIB_DIR`, `/proc/self/exe`, and `PREFIX` install paths (`make install`), so all tools and tests run cleanly from outside the repository directory.
- **Zero-Copy GGUF Reader & Tokenizer (`csrc/tripi_gguf.c`, `csrc/tripi_tokenizer.c`):** Single-file and multi-shard GGUF v2/v3 mmap parser (`10x to 19.6x` faster open), FP32/quant dequantizers (`TQ1_0`, `PQ2_0`, `Q2_K..Q8_0`, `IQ*`, `MXFP4`, `F16`, `BF16`), BPE / `inkling2` (`o200k`-style) / SPM-BPE / SentencePiece Viterbi tokenizer (`6.1x to 11.5x` faster tokenization, `66 to 200 us` per 512 tokens, 100% token-ID parity), streaming UTF-8 decoder, and architecture-aware chat templates (including `qwen35`, `qwen4`, `muse-glimmer`, `gemma4`, `llama3`, `ernie4_5`, `harmony`, and ChatML).
- **Unified Inference Engine, Planner & Pack Cache (`csrc/tripi_engine_c.c`, `csrc/tripi_engine_load.c`, `csrc/tripi_engine_backend.c`, `csrc/tripi_generate.c`, `csrc/tripi_stop_match.c`, `csrc/tripi_sampler.c`, `csrc/tripi_io.c`, `csrc/tripi_planner.c`, `csrc/tripi_pack_cache.c`, `csrc/tripi_pld.c`, `csrc/tripi_cli.c` -> `build/tripi-cli`):** Separates engine lifecycle (`tripi_engine_c.c`), GGUF and SafeTensors family loaders (`tripi_engine_load.c`), cache discovery and NPU attachment (`tripi_engine_backend.c`), generation and speculative orchestration (`tripi_generate.c`), request-scoped stop matching (`tripi_stop_match.c`), isolated sampling (`tripi_sampler.c`), and checked atomic file I/O (`tripi_io.c`). Drives Dense GQA, MoE, ShortConv, Hybrid GDN, Qwen4 (4-stream HC + NVMe PLE + QSA + `Q8_0` KV + native MTP `blk.40` + Hybrid PLD+MTP), Dense-27B (`Qwen3.8-27B`, `Bonsai 2.5 27B`, `Loyal 6GB`), Muse Glimmer 1.5, Gemma 4 E2B, Nemotron-3.5-Bolt-E4B, `pixelLM-10M`, `Anima-Gem-2.9B`, GPT-OSS + Eagle3, `io_uring` NVMe streaming (`prefetch_mode=4`), Mali-G720 GPU LM head, parallel 8-thread `PackBatch` with persistent `~/.cache/tripi/packs/*.tpack` caching, fused parallel `Q8_0` top-k logits (`TRIPI_W2_FUSED_TOPK`), and `/dev/cpu_dma_latency=0` directly from C.
- **Direct-C `/dev/aipu` Zhouyi V3 NPU Runtime (`csrc/tripi_npu.c` -> `build/libtripi_npu.so`, `csrc/tripi_dense27b.c`, `csrc/tripi_gemma4.c`, `csrc/tripi_flung.c`, `csrc/tripi_anima_npu.c`):** Issues Linux `/dev/aipu` UAPI ioctls (`QUERY_CAP`, `ALLOC_GRID_ID`, `REQ_BUF`, `WBUF_ALLOC`, `SLOT_ALLOC`/`MAP`, `SCHEDULE_JOB`, `WAIT_STATUS` with `BUSY_POLL`), loading pre-compiled `.tnpu` binary replay bundles (`TNPU0001` MoE, `TNPU0002` Dense-27B / Muse Glimmer 1.5 / SmolSwarm-9B / Quokka / Nanbeige / FLUNG, `TNPU0003` Gemma-4 E2B, `TNPU0004` Gemma-4 E4B, `TNPU0005` Anima-Gem-2.9B DiT) with `SYNC_TO_GM` GM SRAM preload and dedicated async worker threads (`2.94x` faster cold-to-ready startup with 100% bit-exact parity).
- **Anima-Gem-2.9B Text-to-Image Pipeline (`csrc/tripi_anima.h`, `csrc/tripi_anima_text.c`, `csrc/tripi_anima_vae.c`, `csrc/tripi_anima_dit.c`, `csrc/tripi_anima_npu.c`, `csrc/tripi_png.{h,c}`, `shaders/valhall_anima_attn.comp`):** Combines native HuggingFace `tokenizer.json` loaders (Qwen2/3 BPE + T5 Unigram SPM), `Qwen3-0.6B` + 6-layer `AnimaLLMAdapter`, a 40-layer `CosmosTransformer3DModel` DiT (`Q8_0` / `Q4_t` `USMMLA` / `BF16`, `TNPU0005` cooperative N-split with A520 async submitter, opt-in Mali-G720 FP16 Flash-Attention, FlowMatch Euler + DPM++ 2M + opt-in TeaCache), an exact `T=1` 2D-collapsed `BFMMLA` Wan 2.1 VAE decoder, and a zero-dependency C11 PNG + Base64 encoder.
- **Speculation, Continuous Batching & OpenAI HTTP/1.1 + SSE + Multimodal + Image + Recall Server (`csrc/tripi_drafter.c`, `csrc/tripi_safetensors.c`, `csrc/tripi_scheduler.c`, `csrc/tripi_mm.c`, `csrc/tripi_server.c`, `csrc/tripi_recall_plan.c` -> `build/tripi-server`):** Serves `/health`, `/v1/models`, `/metrics`, `/v1/chat/completions` (text, `image_url`, `video_url`, SSE), `/v1/completions`, `/v1/images/generations` (`b64_json` PNG), and `/v1/recall/{ingest,query,compress,range}` with Bearer auth, `<think>` splitting, split-prefix caching, and direct `dlopen` of `libmongreldb.so` (`v0.70.4`) + `libtripi_recall.so` on Cortex-A520.
- **Deterministic Small-M MoE Reduction, Quantized KV, & Explicit Multi-Instance ABI (`csrc/tripi_v2.c`, `csrc/tripi_v2_pack.c`, `csrc/tripi_v2_attn.c`, `csrc/tripi_arm_bfmmla.h`, `csrc/tripi_stream.c`, `csrc/tripi_kv.inc`, `csrc/tripi_v4_model.c` -> `build/libtripi_v4.so`):** Separates stateless weight packers (`tripi_v2_pack.c`), explicit-input attention and RoPE (`tripi_v2_attn.c`/`.h`), and the shared ARMv9.2 BFMMLA kernel (`tripi_arm_bfmmla.h`, shared with `tripi_vision.c`) from the V2 runtime core. Disjoint per-assignment slot outputs (`M.sm_slot_out`, `Q4.thr_acc`) eliminate thread-order nondeterminism (`1,000 -> 1` unique output hashes); `Q8_0`/`Q4_0` KV cuts 32K KV RAM by `46.9%-71.9%` while accelerating attention `1.30x-1.62x`; `MXFP4`, `FP8`, `MLA`, and `TriPiVerifyTree` are built into the native C kernel library.
- **Offline Packers, Indexer, Verification Suite, & Benchmarks:** `build/tripi-pack-stream` (`.tstream` + CRC32C + checked manifest publication via `csrc/tripi_io.c`), `build/tripi-pack-npu` (`moe-q4m`, `dense-q4t`, `dense-tern`, `flung-q4t`, `gemma4-*`, `anima-q8`, `anima-q4t`), `build/tripi-build-tnpu` (`TNPU0001/2/3/4/5`), `build/tripi-index` (MongrelDB `v0.70.4` repo indexer), `build/tripi-test` (`csrc/tripi_test.c` runner/registry + modular `tests/*.c` suites: `make strict-test` + `make sanitize`), `build/tripi-bench` (`make bench`), and the Mali Vulkan microbenchmarks (`gpu_{gemm,head,tune}_bench` sharing `csrc/gpu_bench_common.c`).

---

## 6. Concurrent Model & Mixed-Workload Serving Rules (Board-Verified)

Board experiments on a 32 GiB CIX P1 system establish clear operating boundaries for multi-request and multi-model serving:

- **Default Single-Process Mixed Serving (`F16` + `F17`):** Keep one `tripi-server` process for mixed short-decode + long-prefill traffic. Interleaved mixed prefill chunking (`TRIPI_SCHED_MIXED_PF_CHUNK`, default `128`) bounds p99 decode pauses from `~3.9 s` (`c511`) down to `~1.06 s` while preserving aggregate throughput and full 8-core 4K TTFT (`31.35 s` vs `46.52 s` when splitting 4T decode + 4T prefill across two processes, `+48.4%` worse TTFT and `+38.4%` worse total wall time). Tuning `TRIPI_SCHED_MIXED_PF_CHUNK` down to `64` or `32` further lowers p99 tail pauses (`599 ms` / `373 ms`) at the cost of higher median inter-token latency (`461 ms` / `289 ms`).
- **Disjoint Core Pinning for Multi-Instance Serving:** Because `tripi_v2_init_pool` pins workers to Cortex-A720 cores (`cpu0, 5..11`), running two unpinned CPU server instances collides on the same cores. Pinning two CPU-only instances to disjoint 4-core A720 sets with `taskset -c 0,9-11 ... --threads 4` and `taskset -c 5-8 ... --threads 4` cuts two-request wall time by `21.6%` on `LFM2-8B-A1B` (`15.41 s -> 12.08 s`, `39.09 agg tok/s`) and `31.1%` on `ERNIE-4.5-0.3B` (`10.72 s -> 7.39 s`, `120.85 agg tok/s`), while sharing read-only mmap weight pages via `MAP_SHARED` (`PSS 10.23 GiB` total for two `LFM2-8B-A1B` instances vs `9.84 GiB` isolated).
- **Distinct Co-Resident Models & Memory/Bandwidth Limits:** Pairing a small dense model with a large MoE on disjoint cores scales cleanly (`Qwen3.5-35B-A3B` 6T + `ERNIE-4.5-0.3B` 2T completes `1.39x` faster than sequential at `11.32 GiB` combined PSS). Pairing two distinct `~10 GiB` MoE models (`Qwen3.5-35B` + `Qwen4-35B-RCO`, `20.8 GiB` combined PSS) stays resident without OOM via kernel page reclaim, but triggers heavy major page faults and bandwidth collapse consistent with LPDDR5 saturation (`15.33 -> 7.74 tok/s` and `11.04 -> 7.05 tok/s`). Only one process may own `/dev/aipu` at a time (`--no-npu` required on secondary instances).
- **Cross-Process Prefix Reuse (`B1` Session Checkpoints & Async Disk Worker):** For batch-to-interactive prefix handoff on a shared model, `B1` (`TCKP0001`) session checkpoints in a private, size-bounded `/dev/shm` or `--checkpoint-dir` directory transfer a 4K-token KV + recurrent state (`48.75 MiB` on `LFM2-8B-A1B`) with exact output parity and `401.8 ms` cold-resumed TTFT (`113.9x` faster than `45.76 s` recompute). As of `v1.12.0`, `TriPiScheduler` runs SHA-256 verification, atomic write, `fsync()`, and `rename()` on a `512 MiB` byte-bounded background worker thread backed by a strictly causal in-memory `DiskCkptIndex` (longest-complete-prefix match only, never suffix reuse), save-in-flight coherence, and submit-time async pre-read with `req_gen` stale discard on cancel.
