// rebuild tag: G=8 (11-11 evening), paged v5 (tail after loop), paged v4 (uniform votes), paged diag 3/5, paged v3 (tail-only masking), paged v2 (page-major smem); diag modes; P scaled by 2^10 (11-11); rev 3b (restored 7c86ad7: producer warp, sleep, unrolled stages), 11-11
// Hopper-native NVFP4 KV decode attention (11-10 night). Same skeleton as decode_int4.cu (TMA bulk producer warp, two
// compute warpgroups owning half a stage each, wgmma m64n8k16 with the reconstructed K / V^T straight from registers,
// P' through shared memory); what changes is reconstruction and scaling.
//
// E2M1 -> FP16 by bit placement: code (s e1 e0 m); (e1 e0 m) at FP16 bits 11..9 and s at bit 15 is the value * 2^-14
// (0.5 becomes the FP16 subnormal 2^-15, exact). Write-time bit layout: a 32-bit word holds 4 pairs (low/high half of
// an f16x2 register, same relative position in both halves):
//   slot A: value bits 9-11, sign 15      ->  w & 0x8E008E00
//   slot B: value bits 6-8,  sign 12      ->  (w << 3) & 0x8E008E00
//   slot C: value bits 0-2,  sign 13      ->  ((w << 9) & 0x0E000E00) | ((w << 2) & 0x80008000)
//   slot D: value bits 3-5,  sign 14      ->  ((w << 6) & 0x0E000E00) | ((w << 1) & 0x80008000)
// (4 slots of the form {p, p+1, p+2, p+6} cannot tile 16 bits, so two slots need the longer form.)
// Scales: one E4M3 per 16 values (one wgmma k-step for K; one 16-dim group for V), applied with HMUL2 after
// reconstruction (Hopper tensor cores have no block scaling); cvt.rn.f16x2.e4m3x2 turns 2 scale bytes into f16x2.
// The FP32 tensor scales and the 2^14 go into the closing multiplies (scores, output).
//   K word (lane t, word i), rows g / g+8 loaded separately: A = (dims 32i+2t, +1) = R0 of k-step 2i, B = (32i+2t+8, +9)
//   = R2 of k-step 2i, C = (32i+16+2t, +1) = R0 of k-step 2i+1, D = (32i+24+2t, +1) = R2 of k-step 2i+1.
//   K scales per stage (2 KB): [wg 2][sub 2][warp 4][g 8][k 4][(grp 2k: row g, row g+8), (grp 2k+1: row g, row g+8)].
//   V word as decode_int4's [wg][kh][mt][warp][lane][kk] with A = R0 (dim g; tokens 2t, 2t+1), B = R1 (dim g+8; same),
//   C = R2 (dim g; tokens 2t+8, 2t+9), D = R3 (dim g+8; same).
//   V scales per stage (2 KB): [wg 2][kh 2][mt 2][warp 4][t 4][kk 4][j 2][e 2], token 128wg + 16(4kh+kk) + 2t + 8j + e,
//   group 4mt + warp.
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "common.cuh"

namespace {
using namespace kv4cu;

__device__ __forceinline__ void mma_pv_sync(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Keep the original normalized partial and the float multiply/divide from merge_kernel.
__device__ __forceinline__ __nv_bfloat16 merge_single(float value, float maximum, float total) {
  const float m = fmaxf(-INFINITY, maximum);
  const float w = exp2f(maximum - m) * total;
  float num = 0.f, den = 0.f;
  num += w * value;
  den += w;
  return __float2bfloat16(num / den);
}

__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::
               "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}

constexpr float P_SHIFT = 10.f;

constexpr int D = 128;
constexpr int ROW_BYTES = 64;
constexpr int STAGE = 256;
constexpr int HALF = 128;
constexpr int NCWARPS = 8;
constexpr int NTHREADS = NCWARPS * 32 + 32;
constexpr int NPAD = 8;
constexpr int MIXED_KV_HEADS = 8;
constexpr int MIXED_MIN_BATCH = 32;
constexpr int MIXED_MAX_BATCH = 64;
constexpr int MIXED_MIN_TABLE_PAGES = 128;
constexpr int MIXED_MAX_EXTRA_TASKS = 64;

enum MixedPlanSlot { MIXED_SPLIT_ROWS, MIXED_HAS_TASK_LIST, MIXED_TASK_COUNT, MIXED_HEADER_SIZE };

struct MixedTask {
  int row, first_partial, split, splits;

  // Up to 64 rows, 128 compact partial slots and 32 splits per row.
  __device__ int pack() const {
    return row | (first_partial << 6) | (split << 13) | (splits << 18);
  }

  __device__ static MixedTask unpack(int code) {
    return {code & 63, (code >> 6) & 127, (code >> 13) & 31, code >> 18};
  }
};

struct MixedDecodeSchedule {
  const int* plan = nullptr;
  const int* tasks = nullptr;
  __nv_bfloat16* output = nullptr;
  int batch = 0;
  int task_capacity = 0;
};

__host__ __device__ constexpr int mixed_extra_capacity(int rows, int split_cap) {
  const int extra = rows * ((split_cap < 8 ? split_cap : 8) - 1);
  return extra < MIXED_MAX_EXTRA_TASKS ? extra : MIXED_MAX_EXTRA_TASKS;
}

bool mixed_shape_supported(int batch, int split_cap) {
  return batch >= MIXED_MIN_BATCH && batch <= MIXED_MAX_BATCH &&
         split_cap >= 4 && split_cap <= 32 && (split_cap & (split_cap - 1)) == 0;
}

__device__ __forceinline__ int mixed_splits(int stages, int target, int cap) {
  int splits = 1;
  while (stages > splits * target && splits < cap) splits *= 2;
  return splits;
}

__global__ void plan_mxfp4_mixed(const int* __restrict__ lens, int batch, int split_cap, int cta_slots,
                                 int* __restrict__ plan, int* __restrict__ work) {
  const int lane = threadIdx.x;
  constexpr unsigned full = 0xffffffffu;
  const int st0 = (lens[lane] + STAGE - 1) / STAGE;
  const int st1 = lane + 32 < batch ? (lens[lane + 32] + STAGE - 1) / STAGE : 0;
  const int total_stages = __reduce_add_sync(full, st0 + st1);
  const int capacity = mixed_extra_capacity(batch / 4, split_cap);
  // Estimate the work per resident CTA, with slack for partially filled stages.
  const int one_wave = max(8, (MIXED_KV_HEADS * total_stages + cta_slots - 1) / cta_slots);
  int target = (11 * one_wave + 9) / 10;
  int sp0, sp1, slow, split_rows, extra_tasks;
  unsigned low, high;
  while (true) {
    sp0 = mixed_splits(st0, target, split_cap);
    sp1 = mixed_splits(st1, target, split_cap);
    low = __ballot_sync(full, sp0 > 1);
    high = __ballot_sync(full, sp1 > 1);
    slow = __popc(low);
    split_rows = slow + __popc(high);
    extra_tasks = __reduce_add_sync(full, sp0 + sp1 - 2);
    if (split_rows <= batch / 4 && extra_tasks <= capacity) break;
    target *= 2;
  }
  // Larger unsplit rows run before the short tail. The split tasks run first.
  const bool valid1 = lane + 32 < batch;
  const int big = __reduce_max_sync(full, max(sp0 == 1 ? st0 : 0, valid1 && sp1 == 1 ? st1 : 0));
  const int small = __reduce_min_sync(full, min(sp0 == 1 ? st0 : INT_MAX,
                                              valid1 && sp1 == 1 ? st1 : INT_MAX));
  const int threshold = max(16, big / 2 + 1);
  const bool bucket = big - small >= 4 && big >= threshold;
  const unsigned heavy0 = __ballot_sync(full, bucket && sp0 == 1 && st0 >= threshold);
  const unsigned heavy1 = __ballot_sync(full, bucket && valid1 && sp1 == 1 && st1 >= threshold);
  const int heavy_low = __popc(heavy0), heavy_rows = heavy_low + __popc(heavy1);
  if (split_rows == 0 && (heavy_rows == 0 || heavy_rows == batch)) {
    if (lane == 0) {
      plan[MIXED_SPLIT_ROWS] = 0;
      plan[MIXED_HAS_TASK_LIST] = 0;
      plan[MIXED_TASK_COUNT] = batch;
    }
    return;
  }
  int scan0 = sp0 == 1 ? 0 : sp0;
  int scan1 = sp1 == 1 ? 0 : sp1;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int p0 = __shfl_up_sync(full, scan0, offset);
    const int p1 = __shfl_up_sync(full, scan1, offset);
    if (lane >= offset) {
      scan0 += p0;
      scan1 += p1;
    }
  }
  const int low_tasks = __shfl_sync(full, scan0, 31);
  const int split_tasks = split_rows + extra_tasks;
  if (lane == 0) {
    plan[MIXED_SPLIT_ROWS] = split_rows;
    plan[MIXED_HAS_TASK_LIST] = 1;
    plan[MIXED_TASK_COUNT] = batch + extra_tasks;
  }
  const unsigned before = (1u << lane) - 1u;
  const auto append = [&](int row, int splits, int rank, int end, int near, bool heavy) {
    if (splits > 1) {
      const int start = end - splits;
      plan[MIXED_HEADER_SIZE + rank] = MixedTask{row, start, 0, splits}.pack();
      for (int i = 0; i < splits; ++i) work[start + i] = MixedTask{row, start, i, splits}.pack();
    } else {
      const int offset = heavy ? near : heavy_rows + row - rank - near;
      work[split_tasks + offset] = MixedTask{row, 0, 0, 1}.pack();
    }
  };
  append(lane, sp0, __popc(low & before), scan0, __popc(heavy0 & before), (heavy0 >> lane) & 1u);
  if (valid1) {
    append(lane + 32, sp1, slow + __popc(high & before), low_tasks + scan1,
           heavy_low + __popc(heavy1 & before), (heavy1 >> lane) & 1u);
  }
}

constexpr int GQA = 4;  // default group size; G = 8 (11-11) fills the wgmma N = 8 with real query heads
constexpr int CODE_BYTES = STAGE * ROW_BYTES;  // 16 KB

// scale bytes per stage: NVFP4 8 E4M3 per token row (2 KB); MXFP4 4 E8M0 per token row (1 KB)
template <bool MX>
constexpr int sc_bytes() { return STAGE * (MX ? 4 : 8); }

__device__ __forceinline__ uint32_t fA(uint32_t w) { return w & 0x8E008E00u; }
__device__ __forceinline__ uint32_t fB(uint32_t w) { return (w << 3) & 0x8E008E00u; }
__device__ __forceinline__ uint32_t fC(uint32_t w) { return ((w << 9) & 0x0E000E00u) | ((w << 2) & 0x80008000u); }
__device__ __forceinline__ uint32_t fD(uint32_t w) { return ((w << 6) & 0x0E000E00u) | ((w << 1) & 0x80008000u); }

__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t lo16) {
  uint32_t r;
  asm("{\n .reg .b16 x;\n cvt.u16.u32 x, %1;\n cvt.rn.f16x2.e4m3x2 %0, x;\n}" : "=r"(r) : "r"(lo16));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// a * (s.lo, s.lo) and a * (s.hi, s.hi): written with mov.b32 {x, x} so ptxas can use HMUL2's .H0_H0 / .H1_H1
// operand selectors instead of a separate PRMT.
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.f16x2 %0, %1, t;\n}"
      : "=r"(r) : "r"(a), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.f16x2 %0, %1, t;\n}"
      : "=r"(r) : "r"(a), "r"(s));
  return r;
}

template <int NST, bool MX, int G = 4>
constexpr size_t smem_bytes() {
  return 2 * NST * (CODE_BYTES + sc_bytes<MX>()) + NPAD * D * 2 + 2 * NPAD * HALF * 2 + 2 * (16 * G) * 4 + 2 * NST * 8;
}

// ---- P2 cumulative ablation (11-22; docs/plan_EN.md "P2"). Template switch ABL of the dense NVFP4 G = 4 kernel,
// default 7 = the shipped kernel (all ABL code is behind `if constexpr`, so ABL = 7 compiles to the same kernel):
//   bit 0 LAYF  write-time layout: codes / scales in register-fragment order (0: the quantizer's natural layout,
//               row-major nibbles, dims 2j / 2j+1 in byte j, 8 scale bytes per token row)
//   bit 1 AREG  decoded K / V^T go straight from registers into wgmma as A (0: they are stored to a shared-memory
//               tile, one 16 KB tile per warpgroup, and wgmma reads both operands from shared memory)
//   bit 2 BITD  bit-placement decode with the A-D slot layout (0: generic decode of standard fp4x2 bytes with a
//               16-entry PRMT table, lut4 below)
//   bit 3 SWP   staged tiles only: LBO / SBO fields of the tile descriptor swapped (fallback if the convention is wrong)
// Built: 7 (full), 3, 1, 0 (the ladder), 5 (layout + staging + bit decode), 8 / 9 / 13 (SWP fallbacks).
constexpr int TILE_BYTES = 16384;  // per warpgroup: 64 rows x 128 dims fp16 (QK subtile) or 128 dims x 64 tokens (PV)
template <int NST, bool MX, int G = 4>
constexpr size_t tile_off() { return (smem_bytes<NST, MX, G>() + 127) / 128 * 128; }

// Generic E2M1 decode (the table lookup a kernel without bit tricks would use; the PRMT form of llama.cpp's
// get_int_from_table_16): word w = 4 standard fp4x2 bytes; byte k (low nibble -> low half) -> r[k] = f16x2.
// The table holds the high byte of value * 2^-14 (all low bytes are 0), i.e. the same numbers the bit placement
// gives, so outputs are bit-identical to the full kernel. 15 instructions per 8 values (bit placement: 11).
__device__ __forceinline__ void lut4(uint32_t w, uint32_t (&r)[4]) {
  const uint32_t P0 = 0x06040200u, P1 = 0x0E0C0A08u, N0 = 0x86848280u, N1 = 0x8E8C8A88u;
  const uint32_t e = w & 0x77777777u;                          // magnitude index per nibble (bit 3 clear for PRMT)
  const uint32_t idx = ((w >> 1) & 0x44444444u) | 0x32103210u;  // byte j from the positive (j) or negative (j + 4) row
  const uint32_t x0 = __byte_perm(__byte_perm(P0, P1, e), __byte_perm(N0, N1, e), idx);
  const uint32_t e1 = e >> 16, i1 = idx >> 16;
  const uint32_t x1 = __byte_perm(__byte_perm(P0, P1, e1), __byte_perm(N0, N1, e1), i1);
  r[0] = __byte_perm(x0, 0u, 0x1404u);  // (0, t(n0), 0, t(n1))
  r[1] = __byte_perm(x0, 0u, 0x3424u);
  r[2] = __byte_perm(x1, 0u, 0x1404u);
  r[3] = __byte_perm(x1, 0u, 0x3424u);
}
__device__ __forceinline__ uint64_t make_desc2(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
// D(64x8, fp32) += A(64x16, fp16, shared memory; TA = 1: M-major) * B(16x8, fp16, shared memory)
template <int TA>
__device__ __forceinline__ void mma_ss(float (&d)[4], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, %7, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(da), "l"(db), "r"(scale_d), "n"(TA));
}
__device__ __forceinline__ void stsm4(uint32_t addr, const uint32_t (&a)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a[0]), "r"(a[1]),
               "r"(a[2]), "r"(a[3])
               : "memory");
}
__device__ __forceinline__ void sts128(uint32_t addr, const uint32_t (&a)[4]) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])
               : "memory");
}

// MXFP4: two E8M0 bytes -> f16x2 bits (e - B) << 10 with one PRMT and one IMAD; B (per tensor, from Python) keeps
// the FP16 exponent field in [1, 30]. negB = -(B * 1024 * 65537) mod 2^32 (no borrow across lanes since e - B >= 1).
__device__ __forceinline__ uint32_t mx_lo(uint32_t x, uint32_t negB) { return __byte_perm(x, 0, 0x4240) * 1024u + negB; }
__device__ __forceinline__ uint32_t mx_hi(uint32_t x, uint32_t negB) { return __byte_perm(x, 0, 0x4341) * 1024u + negB; }

// The first warp builds and inverts a stable two-bin partition for the CTA's row slot.
__device__ __forceinline__ int h800_ordered_row(const int* seq_lens, int batch, int slot) {
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x;
  const bool high_valid = lane + 32 < batch;
  const int low_len = seq_lens[lane];
  const int high_len = high_valid ? seq_lens[lane + 32] : low_len;
  const int maximum = __reduce_max_sync(full, max(low_len, high_len));
  if (maximum < 4096) return slot;
  const int minimum = __reduce_min_sync(full, min(low_len, high_len));
  if (maximum - minimum < 1024) return slot;
  const int threshold = max(4096, maximum / 2 + 1);
  unsigned low = __ballot_sync(full, low_len >= threshold);
  unsigned high = __ballot_sync(full, high_valid && high_len >= threshold);
  const int heavy_rows = __popc(low) + __popc(high);
  if (heavy_rows == 0 || heavy_rows == batch) return slot;
  if (slot >= heavy_rows) {
    slot -= heavy_rows;
    const unsigned valid_high = batch == 64 ? full : (1u << (batch - 32)) - 1u;
    low = ~low;
    high = valid_high ^ high;
  }
  const int low_count = __popc(low);
  if (slot < low_count) return __fns(low, 0, slot + 1);
  return 32 + __fns(high, 0, slot - low_count + 1);
}
// MX = false: NVFP4 (E4M3 per 16, FP32 tensor scale). MX = true: MXFP4 (E8M0 per 32).
//   MXFP4 K scales per stage (1 KB): [wg 2][sub 2][warp 4][g 8][k 2][(grp 2k, row g), (grp 2k+1, row g),
//   (grp 2k, row g+8), (grp 2k+1, row g+8)] (groups of 32 dims = code word i covers k-steps 2i, 2i+1 = group i).
//   MXFP4 V scales per stage (1 KB): [wg 2][kh 2][mt 2][warp pair 2][t 4][kk 4][(tok 2t), (tok 2t+8), (tok 2t+1),
//   (tok 2t+9)], group 2mt + warp / 2.
// DIAG (11-11 diagnosis of the H200 FP4 plateau): 0 normal; 1 no reconstruction (raw code words go to the tensor
// cores); 2 no matrix multiplies (reconstruction kept alive by XOR-folding it into the accumulators).
// Paged-only diagnostics (11-11, valid only for in-order pages at full length): 3 page ids computed as
// b * max_pages + j instead of read from the block table; 5 the same with a head-major pool (HKV, num_pages,
// PAGE_BYTES), num_pages passed in S, so each head's pages are contiguous.
// PAGED (11-11): the cache is a pool of 64-token pages, each holding one (K codes, K scales, V codes, V scales) block
// per kv head in exactly the order one quarter of a stage has in shared memory, addressed through a block table, with
// a length per sequence; the last stage of a sequence is masked (scores -inf, V register halves zeroed so stale or
// uninitialized page bytes cannot inject NaN). Splits with no tokens write O = 0, l = 0, m = -inf.
// G (11-11): query heads per kv head, 4 or 8. The QK and PV wgmmas have N = 8 query rows either way; with G = 4 rows
// 4..7 are zero padding and lanes t = 2, 3 take row g + 8 of heads 0..3 (shuffle), with G = 8 every lane owns heads
// 2t, 2t + 1 over both rows g and g + 8, so the softmax work per lane doubles and the tensor-core work is unchanged.
template <int NST, bool MX, bool ILP, int DIAG = 0, bool PAGED = false, int G = 4, int ABL = 7,
          bool H20_MX = false, bool H800_MX = false, bool MERGE_SINGLE = false, bool PREP_QUERY = false,
          bool RELEASE_MERGE = false, bool ADAPTIVE_SPLIT = false, bool MIXED_BATCH = false,
          bool ORDER_H800_ROWS = false>
__global__ void __launch_bounds__(NTHREADS, 2) decode_nvfp4_kernel(const uint8_t* __restrict__ kp,   // (B,HKV,S,64)
                                                                const uint8_t* __restrict__ ksc,  // (B,HKV,S,8)
                                                                const uint8_t* __restrict__ vp,
                                                                const uint8_t* __restrict__ vsc,
                                                                const std::conditional_t<PREP_QUERY, __nv_bfloat16, __half>* __restrict__ qh,
                                                                std::conditional_t<MERGE_SINGLE, __nv_bfloat16, float>* __restrict__ out_o,
                                                                float* __restrict__ out_ml,
                                                                int S, int HKV, float score_mul, float out_mul,
                                                                uint32_t negbk, uint32_t negbv,
                                                                const uint8_t* __restrict__ pages,
                                                                const int* __restrict__ block_table,
                                                                const int* __restrict__ seq_lens, int max_pages,
                                                                int live_heads, int l2_bytes,
                                                                int64_t q_batch_stride, int64_t q_head_stride, int split_cutoff,
                                                                MixedDecodeSchedule mixed) {
  constexpr int SC_BYTES = sc_bytes<MX>();
  constexpr int SCQ = SC_BYTES / 4, PAGE_BYTES = 2 * (CODE_BYTES / 4 + SCQ);  // per page per kv head
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* s_k = smem;
  uint8_t* s_v = s_k + NST * CODE_BYTES;
  uint8_t* s_ks = s_v + NST * CODE_BYTES;
  uint8_t* s_vs = s_ks + NST * SC_BYTES;
  __half* s_q = reinterpret_cast<__half*>(s_vs + NST * SC_BYTES);
  __half* s_p = s_q + NPAD * D;
  float* s_wmax = reinterpret_cast<float*>(s_p + 2 * NPAD * HALF);
  float* s_lc = s_wmax + 16 * G;
  uint64_t* full = reinterpret_cast<uint64_t*>(s_lc + 16 * G);
  uint64_t* empty = full + NST;
  static_assert(!H20_MX || (PAGED && MX && DIAG == 0 && ABL == 7 && !ILP));
  static_assert(!H800_MX || (PAGED && MX && DIAG == 0 && ABL == 7 && !ILP && !H20_MX));
  static_assert(!MERGE_SINGLE || (PAGED && MX && DIAG == 0 && ABL == 7 && !ILP && !H20_MX));
  static_assert(!PREP_QUERY || (PAGED && MX && DIAG == 0 && ABL == 7 && !ILP && !H20_MX));
  constexpr bool QK_HALF_PIPE = H20_MX && G == 4;
  constexpr bool WARP_PV = H20_MX || H800_MX;

  static_assert(!ADAPTIVE_SPLIT || RELEASE_MERGE);
  static_assert(!MIXED_BATCH || (PAGED && H800_MX && PREP_QUERY && G == 4 && !MERGE_SINGLE && !RELEASE_MERGE));
  int split = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  if constexpr (ORDER_H800_ROWS) {
    static_assert(PAGED && H800_MX && MERGE_SINGLE && PREP_QUERY && G == 4 && !MIXED_BATCH);
    __shared__ int ordered_row;
    if (threadIdx.x < 32) {
      const int row = h800_ordered_row(seq_lens, gridDim.z, b);
      if (threadIdx.x == 0) ordered_row = row;
    }
    __syncthreads();
    b = ordered_row;
  }
  const int layout_splits = gridDim.x;
  int splits = ADAPTIVE_SPLIT && seq_lens[b] < split_cutoff ? 16 : layout_splits;
  int scratch_start = 0;
  if constexpr (MIXED_BATCH) {
    const int work = blockIdx.y;
    h = blockIdx.x;
    if (work >= mixed.plan[MIXED_TASK_COUNT]) return;
    if (!mixed.plan[MIXED_HAS_TASK_LIST]) {
      b = work;
      split = 0;
      splits = 1;
    } else {
      const auto task = MixedTask::unpack(mixed.tasks[work]);
      b = task.row;
      split = task.split;
      splits = task.splits;
      scratch_start = task.first_partial;
    }
  }
  const bool release_merge = RELEASE_MERGE && (!ADAPTIVE_SPLIT || splits == 16);
  if constexpr (ADAPTIVE_SPLIT) {
    // A captured graph reserves 32 slots, but only the first 16 participate
    // for a short request. Inactive blocks can release immediately.
    if (split >= splits) {
      cudaTriggerProgrammaticLaunchCompletion();
      return;
    }
  }
  const int tok_per = S / splits, tok0 = split * tok_per;
  int niter = tok_per / STAGE, len = S, g0 = tok0 / STAGE;  // g0: first stage of this split within the sequence
  const size_t bh = (size_t)b * HKV + h;
  const size_t scratch_head = MIXED_BATCH ? (size_t)(scratch_start + split) * HKV + h
                                         : bh * layout_splits + split;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  if constexpr (PAGED) {
    len = seq_lens[b];
    const int nstb = (len + STAGE - 1) / STAGE, per = (nstb + splits - 1) / splits;
    g0 = split * per;
    niter = max(0, min(nstb, g0 + per) - g0);
    if (niter == 0) {  // nothing for this split: a neutral partial for the merge
      if constexpr (MIXED_BATCH) {
        if (splits == 1) {
          auto* o = mixed.output + bh * G * D;
          for (int i = tid; i < G * D; i += NTHREADS) o[i] = merge_single(0.f, -INFINITY, 0.f);
          return;
        }
      }
      if constexpr (MERGE_SINGLE) {
        auto* o = out_o + bh * live_heads * D;
        for (int i = tid; i < live_heads * D; i += NTHREADS) {
          o[i] = merge_single(0.f, -INFINITY, 0.f);
        }
      } else {
        float* o = out_o + (scratch_head * G) * D;
        for (int i = tid; i < G * D; i += NTHREADS) o[i] = 0.f;
        if (tid < G) {
          float* ml = out_ml + (scratch_head * G + tid) * 2;
          ml[0] = -INFINITY, ml[1] = 0.f;
        }
      }
      if constexpr (ADAPTIVE_SPLIT) {
        if (release_merge) cudaTriggerProgrammaticLaunchCompletion();
      }
      return;
    }
  }

  static_assert(!RELEASE_MERGE || (H800_MX && PREP_QUERY && !MERGE_SINGLE));
  bool stream_kv = false;
  if constexpr (H800_MX) {
    // Graph-captured page tables include the model's length padding. Estimate
    // the payload from this request's actual length, which is already loaded.
    const size_t batch_kv_bytes = (static_cast<size_t>(len) + 63) / 64 * (MIXED_BATCH ? mixed.batch : gridDim.z) * HKV * PAGE_BYTES;
    stream_kv = batch_kv_bytes >= l2_bytes / 2 && batch_kv_bytes <= static_cast<size_t>(3) * l2_bytes;
  }
  auto load_page = [&](void* dst, const void* src, uint64_t* barrier) {
    if constexpr (H800_MX) {
      if (stream_kv) {
        bulk_g2s_hint(dst, src, PAGE_BYTES, barrier);
        return;
      }
    }
    bulk_g2s(dst, src, PAGE_BYTES, barrier);
  };
  auto init_pipeline = [&]() {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], NCWARPS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  };

  if constexpr (H800_MX) {
    // Slot zero can start loading while consumers initialize the disjoint Q/P region.
    // The first producer reuse of this slot still waits for the usual empty phase.
    if (tid == NCWARPS * 32) {
      init_pipeline();
      fence_proxy_async();
      const int pg0 = g0 * 4;
      const int nvalid = min(4, (len - pg0 * 64 + 63) / 64);
      mbar_expect_tx(&full[0], nvalid * PAGE_BYTES);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < nvalid) {
          const int id = block_table[(size_t)b * max_pages + pg0 + j];
          load_page(s_k + j * PAGE_BYTES, pages + ((size_t)id * HKV + h) * PAGE_BYTES, &full[0]);
        }
      }
    }
  }

  if constexpr (PREP_QUERY) {
    if (warp < NPAD) {
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (warp < live_heads) {
        const auto* src = qh + b * q_batch_stride + (h * live_heads + warp) * q_head_stride + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(src[i]);
        hadamard128_lane(x, lane);
      }
      // prep_q_rot rounds to FP16 before decode's Q transpose. Write the
      // same four rounded values directly into the transposed shared tile.
      const int d = lane * 4;
      auto* dst = reinterpret_cast<__half2*>(s_q + (d / 8) * NPAD * 8 + warp * 8 + d % 8);
      dst[0] = __floats2half2_rn(x[0], x[1]);
      dst[1] = __floats2half2_rn(x[2], x[3]);
    }
  } else if constexpr (H800_MX) {
    // A 16-byte Q fragment is contiguous in both layouts. Transpose the
    // fragment indices instead of scattering each half element separately.
    constexpr int VECTOR_WIDTH = sizeof(uint4) / sizeof(__half);
    constexpr int FRAGMENTS_PER_HEAD = D / VECTOR_WIDTH;
    constexpr int Q_FRAGMENTS = NPAD * FRAGMENTS_PER_HEAD;
    if (tid < Q_FRAGMENTS) {
      const auto* q = reinterpret_cast<const uint4*>(qh) + bh * Q_FRAGMENTS;
      reinterpret_cast<uint4*>(s_q)[(tid % FRAGMENTS_PER_HEAD) * NPAD + tid / FRAGMENTS_PER_HEAD] = q[tid];
    }
  } else {
    for (int i = tid; i < NPAD * D; i += NTHREADS) {
      const int n = i / D, dim = i % D;
      s_q[(dim / 8) * 64 + n * 8 + dim % 8] = qh[bh * NPAD * D + i];
    }
  }
  if constexpr (H800_MX) {
    constexpr int VECTOR_WIDTH = sizeof(uint4) / sizeof(__half);
    static_assert(2 * NPAD * HALF / VECTOR_WIDTH <= NTHREADS);
    if (tid < 2 * NPAD * HALF / VECTOR_WIDTH) reinterpret_cast<uint4*>(s_p)[tid] = uint4{};
  } else {
    for (int i = tid; i < 2 * NPAD * HALF; i += NTHREADS) s_p[i] = __float2half(0.f);
  }
  if constexpr (!H800_MX) {
    if (tid == 0) init_pipeline();
  }
  fence_proxy_async();
  __syncthreads();

  if (warp == NCWARPS) {
    constexpr int first_stage = H800_MX ? 1 : 0;
    if (lane == 0 && (!H800_MX || niter > first_stage)) {
      const size_t row0 = bh * S + tok0;
      int nxt[4] = {0, 0, 0, 0};  // PAGED: page ids of the next stage
      if constexpr (PAGED) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int pj = (g0 + first_stage) * 4 + j;
          nxt[j] = pj * 64 < len ? (DIAG >= 3 ? b * max_pages + pj : block_table[(size_t)b * max_pages + pj]) : 0;
        }
      }
      for (int it = first_stage; it < niter; ++it) {
        const int s = it % NST;
        mbar_wait_sleep(&empty[s], ((it / NST) & 1) ^ 1);
        if constexpr (PAGED) {
          // page-major stage layout (11-11 v2): page j of slot s at s_k + (4 s + j) PAGE_BYTES, one copy per page
          // (16 small copies per stage were 12-17% slower than dense); page ids are fetched one stage ahead
          const int pg0 = (g0 + it) * 4, nvalid = min(4, (len - pg0 * 64 + 63) / 64);
          int ids[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) ids[j] = nxt[j];
          if (it + 1 < niter) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int pj = pg0 + 4 + j;
              nxt[j] = pj * 64 < len ? (DIAG >= 3 ? b * max_pages + pj : block_table[(size_t)b * max_pages + pj]) : 0;
            }
          }
          mbar_expect_tx(&full[s], nvalid * PAGE_BYTES);
          for (int j = 0; j < nvalid; ++j)
            load_page(s_k + (s * 4 + j) * PAGE_BYTES,
                     pages + (DIAG == 5 ? (size_t)h * S + ids[j] : (size_t)ids[j] * HKV + h) * PAGE_BYTES,
                     &full[s]);
          continue;
        }
        mbar_expect_tx(&full[s], 2 * (CODE_BYTES + SC_BYTES));
        const size_t r = row0 + (size_t)it * STAGE;
        bulk_g2s(s_k + s * CODE_BYTES, kp + r * ROW_BYTES, CODE_BYTES, &full[s]);
        bulk_g2s(s_ks + s * SC_BYTES, ksc + r * (SC_BYTES / STAGE), SC_BYTES, &full[s]);
        bulk_g2s(s_v + s * CODE_BYTES, vp + r * ROW_BYTES, CODE_BYTES, &full[s]);
        bulk_g2s(s_vs + s * SC_BYTES, vsc + r * (SC_BYTES / STAGE), SC_BYTES, &full[s]);
      }
    }
    if (release_merge) cudaTriggerProgrammaticLaunchCompletion();
    return;
  }

  const int wg = warp / 4, wi = warp % 4, g = lane / 4, t = lane % 4, hp = t & 1;
  const bool hi = t >= 2;
  constexpr int NR = G == 8 ? 2 : 1;            // token rows per lane in the softmax (g and g + 8 when G = 8)
  const int hb = G == 8 ? 2 * t : 2 * hp;        // this lane's two query heads: hb, hb + 1
  constexpr int RED0 = G == 8 ? 4 : 2;          // first xor offset of the over-tokens reductions
  const uint64_t desc_q = make_desc(smem_u32(s_q));
  __half* Pw = s_p + wg * NPAD * HALF;
  const uint64_t desc_p = make_desc(smem_u32(Pw));
  float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
  float O[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  // P2 ablation switches (see tile_off above); ABL = 7 leaves every branch below on the shipped path.
  constexpr bool LAYF = ABL & 1, AREG = ABL & 2, BITD = ABL & 4, SWP = ABL & 8;
  static_assert(ABL == 7 || (!PAGED && !MX && !ILP && DIAG == 0 && G == 4), "ablation only for dense NVFP4, G = 4");
  static_assert(!BITD || LAYF, "the bit-placement decode needs the slot layout");
  static_assert(LAYF || !AREG, "natural layout only with staged operands");
  // staged tile of this warpgroup. K-major tiles (QK subtile, fragment-layout V^T): k-step j at 2048 j, core matrix
  // (8-row group rg, 8-column half c) at 256 rg + 128 c. M-major V^T tile (natural layout): (kk, mt) block at
  // 2048 (2 kk + mt), core (k half kb, m group mb) at 1024 kb + 128 mb, 16 B per token row.
  const uint32_t tile = smem_u32(smem + tile_off<NST, MX, G>() + wg * TILE_BYTES);
  const uint64_t desc_tk = SWP ? make_desc2(tile, 256, 128) : make_desc2(tile, 128, 256);   // (LBO = K, SBO = M)
  const uint64_t desc_tv = SWP ? make_desc2(tile, 128, 1024) : make_desc2(tile, 1024, 128);
  // stmatrix: lane supplies row (lane & 7) of matrix lane >> 3 = fragment register: rows +8 for odd, cols +8 for >= 2
  const uint32_t stsm_lane = tile + (2 * wi + ((lane >> 3) & 1)) * 256 + (lane >> 4) * 128 + (lane & 7) * 16;
  // natural layout: decode 64 rows x 128 dims (4 chunks of 32 dims per row; 2 chunks per thread) into the tile.
  // V_ = false: K rows -> K-major QK tile; V_ = true: V token rows -> M-major V^T tile (wgmma transposes A).
  auto stage_nat = [&](auto v_c, const uint8_t* codes, const uint8_t* scs) {
    constexpr bool V_ = decltype(v_c)::value;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int itm = wi * 32 + lane + 128 * m, r = itm >> 2, c = itm & 3;
      const uint4 w = *reinterpret_cast<const uint4*>(codes + r * ROW_BYTES + c * 16);
      const uint32_t sf = e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(scs + r * 8 + 2 * c));  // groups 2c, 2c+1
      const uint32_t x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {  // word q: dims 32c + 8q .. + 7, group 2c + q / 2
        uint32_t rr[4];
        lut4(x[q], rr);
#pragma unroll
        for (int e = 0; e < 4; ++e) rr[e] = q < 2 ? hmul2_lo(rr[e], sf) : hmul2_hi(rr[e], sf);
        uint32_t off;
        if constexpr (V_) {
          const int mbg = 4 * c + q;
          off = ((r >> 4) * 2 + (mbg >> 3)) * 2048 + ((r >> 3) & 1) * 1024 + (mbg & 7) * 128 + (r & 7) * 16;
        } else {
          off = (2 * c + (q >> 1)) * 2048 + (r >> 3) * 256 + (q & 1) * 128 + (r & 7) * 16;
        }
        sts128(tile + off, rr);
      }
    }
  };

  // 11-11: the stage loop is unrolled by NST so the stage index s is a compile-time constant: every shared-memory
  // address becomes a per-thread base plus an immediate, and the modulo / parity arithmetic disappears.
  // 11-11 paged v4: loop control on niter / len (from seq_lens in global memory) goes through warp votes, which ptxas
  // knows are uniform. Alone this did not change the SASS (slot 1 still 64 R2UR); v5 below is what fixed it.
  auto uni = [](bool c) { return PAGED ? __all_sync(0xffffffffu, c) : c; };
  // 11-11 paged v5: the last, partial stage (tail) runs once after the loop, so the hot loop holds exactly the NST
  // full-stage bodies, as in dense (v4's loop held 2 NST bodies; slot 1 lost its uniform-register descriptors: 870
  // instructions per stage vs 764 dense, 6.6% more, matching the 6.5% slowdown).
  int nfull = niter;
  bool has_tail = false;
  if constexpr (PAGED) {
    has_tail = uni((g0 + niter) * STAGE > len);
    nfull = niter - (has_tail ? 1 : 0);
  }
  // 11-11 paged v3: the stage body is compiled twice. Full stages get no masking code at all; only the last,
  // partial stage of a sequence (tail) masks scores, zeroes V halves and guards m = -inf. A runtime `tail` tested
  // inside the unrolled reconstruction split it into small blocks and cost 10-18% (in-order and shuffled pages
  // were equally slow, so page placement was not the cause).
  auto stage_body = [&](auto tail_c, const int s, const int it) {
    const int tbase = (g0 + it) * STAGE;  // first token of this stage in the sequence
    using TailT = decltype(tail_c);
    constexpr bool tail = TailT::value;

    // ---- QK
    const uint8_t* kb = s_k + s * CODE_BYTES;
    float sc[2][NR][2];
    uint32_t AQ[ILP ? 2 : 1][8][4];
    float dq[2][4];
    // one subtile's scores from its accumulator (lanes t = 2, 3 take row + 8 from lane t - 2)
    auto qk_scores = [&](int sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i) fence_operand(dq[sub][i]);
      if constexpr (G == 8) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          sc[sub][r][0] = dq[sub][2 * r] * score_mul;
          sc[sub][r][1] = dq[sub][2 * r + 1] * score_mul;
          if constexpr (TailT::value) {
            if (tbase + wg * HALF + sub * 64 + wi * 16 + g + 8 * r >= len) sc[sub][r][0] = sc[sub][r][1] = -INFINITY;
          }
        }
      } else {
        const float u2 = __shfl_up_sync(0xffffffffu, dq[sub][2], 2), u3 = __shfl_up_sync(0xffffffffu, dq[sub][3], 2);
        sc[sub][0][0] = (hi ? u2 : dq[sub][0]) * score_mul;
        sc[sub][0][1] = (hi ? u3 : dq[sub][1]) * score_mul;
        if constexpr (TailT::value) {
          if (tbase + wg * HALF + sub * 64 + wi * 16 + g + (hi ? 8 : 0) >= len) sc[sub][0][0] = sc[sub][0][1] = -INFINITY;
        }
      }
    };
    if constexpr (QK_HALF_PIPE) {
      // Interleave two subtiles in groups of four k16 operations.
      // Each accumulator sees its k16 operations in the original order.
      uint32_t fragments[2][2][4][4];
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t (&A)[4][4] = fragments[kh][sub];
          const uint8_t* page = s_k + (s * 4 + wg * 2 + sub) * PAGE_BYTES;
          const uint8_t* rows = page + (wi * 16 + g) * ROW_BYTES + t * 16 + kh * 8;
          const uint2 code0 = *reinterpret_cast<const uint2*>(rows);
          const uint2 code1 = *reinterpret_cast<const uint2*>(rows + 8 * ROW_BYTES);
          const uint32_t packed = *reinterpret_cast<const uint32_t*>(
              page + CODE_BYTES / 4 + (wi * 8 + g) * 8 + 4 * kh);
          const uint32_t low[2] = {code0.x, code0.y};
          const uint32_t high[2] = {code1.x, code1.y};
          const uint32_t scales[2] = {mx_lo(packed, negbk), mx_hi(packed, negbk)};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const uint32_t x = low[i], y = high[i], scale = scales[i];
            A[2 * i][0] = hmul2_lo(fA(x), scale);
            A[2 * i][1] = hmul2_hi(fA(y), scale);
            A[2 * i][2] = hmul2_lo(fB(x), scale);
            A[2 * i][3] = hmul2_hi(fB(y), scale);
            A[2 * i + 1][0] = hmul2_lo(fC(x), scale);
            A[2 * i + 1][1] = hmul2_hi(fC(y), scale);
            A[2 * i + 1][2] = hmul2_lo(fD(x), scale);
            A[2 * i + 1][3] = hmul2_hi(fD(y), scale);
          }
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int step = 4 * kh + j;
            mma_rs(dq[sub], A[j], desc_q + 16 * step, step != 0);
          }
          wg_commit();
          // Drain the previous group before changing its accumulator again.
          if ((kh | sub) != 0) wg_wait<1>();
        }
      }
      qk_scores(0);
      wg_wait<0>();
      qk_scores(1);
    } else {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t (&A)[8][4] = AQ[ILP ? sub : 0];
        if constexpr (LAYF) {
          const int r0 = wg * HALF + sub * 64 + wi * 16 + g;
          // PAGED: rows r0, r0 + 8 lie in page 2 wg + sub of the slot, at row (r0 % 64)
          const uint8_t* krow = PAGED ? s_k + (s * 4 + wg * 2 + sub) * PAGE_BYTES + (wi * 16 + g) * ROW_BYTES
                                      : kb + r0 * ROW_BYTES;
          const uint4 w0 = *reinterpret_cast<const uint4*>(krow + t * 16);
          const uint4 w1 = *reinterpret_cast<const uint4*>(krow + 8 * ROW_BYTES + t * 16);
          const uint8_t* kscb = PAGED ? s_k + (s * 4 + wg * 2 + sub) * PAGE_BYTES + CODE_BYTES / 4 + (wi * 8 + g) * (MX ? 8 : 16)
                                      : s_ks + s * SC_BYTES + (((wg * 2 + sub) * 4 + wi) * 8 + g) * (MX ? 8 : 16);
          const uint32_t x0[4] = {w0.x, w0.y, w0.z, w0.w}, x1[4] = {w1.x, w1.y, w1.z, w1.w};
          uint32_t sv[4];
          if constexpr (MX) {
            const uint2 sw = *reinterpret_cast<const uint2*>(kscb);
            sv[0] = mx_lo(sw.x, negbk), sv[1] = mx_hi(sw.x, negbk), sv[2] = mx_lo(sw.y, negbk), sv[3] = mx_hi(sw.y, negbk);
          } else {
            const uint4 sw = *reinterpret_cast<const uint4*>(kscb);
            sv[0] = sw.x, sv[1] = sw.y, sv[2] = sw.z, sv[3] = sw.w;
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t a = x0[i], c = x1[i];
            // (row g, row g+8) scales for k-steps 2i and 2i+1 (NVFP4: groups 2i, 2i+1; MXFP4: group i for both)
            const uint32_t s0 = MX ? sv[i] : e4m3x2_f16x2(sv[i]), s1 = MX ? sv[i] : e4m3x2_f16x2(sv[i] >> 16);
            if constexpr (DIAG == 1) {
              A[2 * i][0] = a, A[2 * i][1] = c, A[2 * i][2] = a ^ s0, A[2 * i][3] = c ^ s0;
              A[2 * i + 1][0] = a ^ s1, A[2 * i + 1][1] = c ^ s1, A[2 * i + 1][2] = a + c, A[2 * i + 1][3] = c - a;
            } else if constexpr (BITD) {
              A[2 * i][0] = hmul2_lo(fA(a), s0);  // row g
              A[2 * i][1] = hmul2_hi(fA(c), s0);  // row g + 8
              A[2 * i][2] = hmul2_lo(fB(a), s0);
              A[2 * i][3] = hmul2_hi(fB(c), s0);
              A[2 * i + 1][0] = hmul2_lo(fC(a), s1);
              A[2 * i + 1][1] = hmul2_hi(fC(c), s1);
              A[2 * i + 1][2] = hmul2_lo(fD(a), s1);
              A[2 * i + 1][3] = hmul2_hi(fD(c), s1);
            } else {  // P2: same registers from standard fp4x2 bytes (byte k of the word = slot k)
              uint32_t ra[4], rc[4];
              lut4(a, ra);
              lut4(c, rc);
              A[2 * i][0] = hmul2_lo(ra[0], s0), A[2 * i][1] = hmul2_hi(rc[0], s0);
              A[2 * i][2] = hmul2_lo(ra[1], s0), A[2 * i][3] = hmul2_hi(rc[1], s0);
              A[2 * i + 1][0] = hmul2_lo(ra[2], s1), A[2 * i + 1][1] = hmul2_hi(rc[2], s1);
              A[2 * i + 1][2] = hmul2_lo(ra[3], s1), A[2 * i + 1][3] = hmul2_hi(rc[3], s1);
            }
          }
        }  // LAYF
        if constexpr (DIAG == 2) {
          uint32_t xr = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) xr ^= A[j][0] ^ A[j][1] ^ A[j][2] ^ A[j][3];
#pragma unroll
          for (int i = 0; i < 4; ++i) dq[sub][i] = (float)((xr >> i) & 7) * 1e-3f;
        } else if constexpr (AREG) {
          wg_fence();
#pragma unroll
          for (int j = 0; j < 8; ++j) mma_rs(dq[sub], A[j], desc_q + 16 * j, j > 0);
        } else {  // P2: stage the decoded subtile in shared memory, wgmma reads A from there
          named_bar(2 + wg, 128);  // every warp has waited for the last wgmma that read the tile
          if constexpr (LAYF) {
#pragma unroll
            for (int j = 0; j < 8; ++j) stsm4(stsm_lane + j * 2048, A[j]);
          } else {
            const int rs = s * STAGE + wg * HALF + sub * 64;  // first token row of this subtile in the stage buffers
            stage_nat(std::false_type{}, s_k + rs * ROW_BYTES, s_ks + rs * 8);
          }
          fence_proxy_async();
          named_bar(2 + wg, 128);
          wg_fence();
#pragma unroll
          for (int j = 0; j < 8; ++j) mma_ss<0>(dq[sub], desc_tk + (j * 2048 >> 4), desc_q + 16 * j, j > 0);
        }
        wg_commit();
        if constexpr (!ILP) {
          wg_wait<0>();
          qk_scores(sub);
        }
      }
      if constexpr (ILP) {  // 11-11: subtile 1 was reconstructed while subtile 0's wgmmas ran
        wg_wait<1>();
        qk_scores(0);
        wg_wait<0>();
        qk_scores(1);
      }
    }

    // ---- per-warpgroup max per head
    float xa = fmaxf(sc[0][0][0], sc[1][0][0]), xb = fmaxf(sc[0][0][1], sc[1][0][1]);
    if constexpr (G == 8) {
      xa = fmaxf(xa, fmaxf(sc[0][1][0], sc[1][1][0]));
      xb = fmaxf(xb, fmaxf(sc[0][1][1], sc[1][1][1]));
    }
#pragma unroll
    for (int off = RED0; off < 32; off <<= 1) {
      xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, off));
      xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, off));
    }
    float* wm = s_wmax + (((NST % 2 == 0) ? (s & 1) : (it & 1)) * 2 + wg) * (4 * G);
    if (g == 0 && (G == 8 || t < 2)) wm[wi * G + hb] = xa, wm[wi * G + hb + 1] = xb;
    uint2* wg_v_scales = nullptr;
    if constexpr (WARP_PV) {
      // Expand each packed V scale word once per stage. The warpgroup
      // barrier publishes the two FP16x2 values to its PV consumers.
      constexpr int WORDS_PER_PAGE = SCQ / sizeof(uint32_t);
      auto* expanded = reinterpret_cast<uint2*>(empty + NST);
      wg_v_scales = expanded + (s * 2 + wg) * HALF;
      const int word = wi * 32 + lane;
      const int page_in_stage = wg * 2 + word / WORDS_PER_PAGE;
      const int word_in_page = word % WORDS_PER_PAGE;
      const uint8_t* page = s_k + (s * 4 + page_in_stage) * PAGE_BYTES;
      const auto* packed = reinterpret_cast<const uint32_t*>(page + CODE_BYTES / 2 + SCQ);
      uint2 scales{};
      if (!tail || tbase + page_in_stage * 64 < len) {
        const uint32_t bits = packed[word_in_page];
        scales = make_uint2(mx_lo(bits, negbv), mx_hi(bits, negbv));
      }
      wg_v_scales[word] = scales;
    }
    named_bar(2 + wg, 128);
    xa = fmaxf(fmaxf(wm[hb], wm[G + hb]), fmaxf(wm[2 * G + hb], wm[3 * G + hb]));
    xb = fmaxf(fmaxf(wm[hb + 1], wm[G + hb + 1]), fmaxf(wm[2 * G + hb + 1], wm[3 * G + hb + 1]));
    const float mna = fmaxf(ma, xa), mnb = fmaxf(mb, xb);
    float aa = exp2f(ma - mna), ab = exp2f(mb - mnb);
    if constexpr (tail) {  // a warpgroup whose tokens are all masked so far keeps m = -inf (only in the last stage)
      if (mna == -INFINITY) aa = 1.f;
      if (mnb == -INFINITY) ab = 1.f;
    }
    ma = mna, mb = mnb;

    // ---- P (fp16) into shared memory
    float pla = 0.f, plb = 0.f;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub)
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int tw = sub * 64 + wi * 16 + g + (G == 8 ? 8 * r : (hi ? 8 : 0));
      // P is scaled by 2^P_SHIFT (11-11): with a dominant sink most p are ~1e-4, and the INT4 path's P' = p s / 16 fell
      // into FP16 subnormals (real-KV check: 3e-3 error at 8192 tokens per CTA). l and O scale together, so O / l and
      // the split merge are unchanged; P' stays <= 2^10 s (fine for V scales < 64).
      float pa = exp2f(sc[sub][r][0] - ma + P_SHIFT), pb = exp2f(sc[sub][r][1] - mb + P_SHIFT);
      if constexpr (tail) {
        if (sc[sub][r][0] == -INFINITY) pa = 0.f;
        if (sc[sub][r][1] == -INFINITY) pb = 0.f;
      }
      const int o = (tw >> 3) * 64 + (tw & 7);
      Pw[o + hb * 8] = __float2half_rn(pa);
      Pw[o + (hb + 1) * 8] = __float2half_rn(pb);
      pla += pa, plb += pb;
    }
    la = la * aa + pla, lb = lb * ab + plb;
    fence_proxy_async();
    named_bar(2 + wg, 128);

    // ---- PV
    float Os[2][4];
    const uint8_t* vb = s_v + s * CODE_BYTES + wg * (CODE_BYTES / 2);
    const uint8_t* vsb = s_vs + s * SC_BYTES + wg * (SC_BYTES / 2);
    uint32_t AV[ILP ? 2 : 1][4][2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t (&A)[4][2][4] = AV[ILP ? kh : 0];
      if constexpr (LAYF) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        // PAGED: V block (wg, kh) is page 2 wg + kh of the slot
        const uint8_t* vpg = s_k + (s * 4 + wg * 2 + kh) * PAGE_BYTES;
        const uint4 w = *reinterpret_cast<const uint4*>(
            PAGED ? vpg + CODE_BYTES / 4 + SCQ + (((mt * 4 + wi) * 32 + lane) * 16)
                  : vb + ((((kh * 2 + mt) * 4 + wi) * 32 + lane) * 16));
        const int vsi = MX ? ((((kh * 2 + mt) * 2 + wi / 2) * 4 + t) * 16) : ((((kh * 2 + mt) * 4 + wi) * 4 + t) * 16);
        const int vsp = MX ? (((mt * 2 + wi / 2) * 4 + t) * 16) : (((mt * 4 + wi) * 4 + t) * 16);
        uint4 vs{};
        if constexpr (!WARP_PV) {
          vs = *reinterpret_cast<const uint4*>(PAGED ? vpg + CODE_BYTES / 2 + SCQ + vsp : vsb + vsi);
        }
        const uint32_t x[4] = {w.x, w.y, w.z, w.w}, sv[4] = {vs.x, vs.y, vs.z, vs.w};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          // tokens (2t, 2t+1) and (2t+8, 2t+9)
          uint2 scales;
          if constexpr (WARP_PV) {
            scales = wg_v_scales[kh * (SCQ / sizeof(uint32_t)) + vsp / sizeof(uint32_t) + kk];
          } else if constexpr (MX) {
            scales = make_uint2(mx_lo(sv[kk], negbv), mx_hi(sv[kk], negbv));
          } else {
            scales = make_uint2(e4m3x2_f16x2(sv[kk]), e4m3x2_f16x2(sv[kk] >> 16));
          }
          const uint32_t sA = scales.x, sB = scales.y;
          if constexpr (DIAG == 1) {
            A[kk][mt][0] = x[kk], A[kk][mt][1] = x[kk] ^ sA, A[kk][mt][2] = x[kk] ^ sB, A[kk][mt][3] = sA + sB;
          } else if constexpr (BITD) {
          A[kk][mt][0] = hmul2(fA(x[kk]), sA);
          A[kk][mt][1] = hmul2(fB(x[kk]), sA);
          A[kk][mt][2] = hmul2(fC(x[kk]), sB);
          A[kk][mt][3] = hmul2(fD(x[kk]), sB);
          } else {  // P2: generic decode of the same registers
            uint32_t rv[4];
            lut4(x[kk], rv);
            A[kk][mt][0] = hmul2(rv[0], sA), A[kk][mt][1] = hmul2(rv[1], sA);
            A[kk][mt][2] = hmul2(rv[2], sB), A[kk][mt][3] = hmul2(rv[3], sB);
          }
          if constexpr (tail) {  // zero the halves of tokens past the end (their page bytes may be stale or NaN)
            const int tb = tbase + wg * HALF + 16 * (4 * kh + kk) + 2 * t;
            const uint32_t m01 = (tb < len ? 0x0000FFFFu : 0u) | (tb + 1 < len ? 0xFFFF0000u : 0u);
            const uint32_t m23 = (tb + 8 < len ? 0x0000FFFFu : 0u) | (tb + 9 < len ? 0xFFFF0000u : 0u);
            A[kk][mt][0] &= m01, A[kk][mt][1] &= m01, A[kk][mt][2] &= m23, A[kk][mt][3] &= m23;
          }
        }
      }
      }  // LAYF
      if constexpr (DIAG == 2) {
        uint32_t xr = 0;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) xr ^= A[kk][mt][0] ^ A[kk][mt][1] ^ A[kk][mt][2] ^ A[kk][mt][3];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int i = 0; i < 4; ++i) Os[mt][i] = (kh ? Os[mt][i] : 0.f) + (float)((xr >> (i + mt)) & 7) * 1e-3f;
      } else if constexpr (WARP_PV) {
        // Each warp already owns the m16k16 V fragment and corresponding O rows.
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const __half* pp = Pw + 128 * (4 * kh + kk) + 8 * g + 2 * t;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(pp);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(pp + 64);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            if ((kh | kk) == 0) {
#pragma unroll
              for (int i = 0; i < 4; ++i) Os[mt][i] = 0.f;
            }
            mma_pv_sync(Os[mt], A[kk][mt], b0, b1);
          }
        }
      } else if constexpr (AREG) {
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) mma_rs(Os[mt], A[kk][mt], desc_p + 16 * (4 * kh + kk), (kh | kk) != 0);
      } else {  // P2: stage V^T of these 64 tokens in shared memory
        named_bar(2 + wg, 128);
        if constexpr (LAYF) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) stsm4(stsm_lane + (kk * 2 + mt) * 2048, A[kk][mt]);
        } else {
          const int rs = s * STAGE + wg * HALF + kh * 64;
          stage_nat(std::true_type{}, s_v + rs * ROW_BYTES, s_vs + rs * 8);
        }
        fence_proxy_async();
        named_bar(2 + wg, 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            if constexpr (LAYF)
              mma_ss<0>(Os[mt], desc_tk + ((kk * 2 + mt) * 2048 >> 4), desc_p + 16 * (4 * kh + kk), (kh | kk) != 0);
            else
              mma_ss<1>(Os[mt], desc_tv + ((kk * 2 + mt) * 2048 >> 4), desc_p + 16 * (4 * kh + kk), (kh | kk) != 0);
          }
      }
      if constexpr (!WARP_PV) {
        wg_commit();
        if constexpr (!ILP) wg_wait<0>();
      }
    }
    if constexpr (ILP) wg_wait<0>();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if constexpr (!WARP_PV) {
#pragma unroll
        for (int i = 0; i < 4; ++i) fence_operand(Os[mt][i]);
      }
      O[mt][0] = O[mt][0] * aa + Os[mt][0], O[mt][1] = O[mt][1] * ab + Os[mt][1];
      O[mt][2] = O[mt][2] * aa + Os[mt][2], O[mt][3] = O[mt][3] * ab + Os[mt][3];
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    };
  for (int it0 = 0; !uni(it0 >= nfull); it0 += NST) {
    const uint32_t ph = (it0 / NST) & 1;
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      const int it = it0 + s;
      if (uni(it >= nfull)) break;
      mbar_wait(&full[s], ph);
      stage_body(std::false_type{}, s, it);
    }
  }
  if constexpr (PAGED) {
    if (has_tail) {
      const int it = nfull, s = it % NST;
      mbar_wait(&full[s], (it / NST) & 1);
      stage_body(std::true_type{}, s, it);
    }
  }

  // The dependent merge may launch now, but it waits for these partials
  // before reading them.
  if (release_merge) cudaTriggerProgrammaticLaunchCompletion();

  // ---- l per head over the warpgroup; merge the two warpgroups; write
#pragma unroll
  for (int off = RED0; off < 32; off <<= 1) {
    la += __shfl_xor_sync(0xffffffffu, la, off), lb += __shfl_xor_sync(0xffffffffu, lb, off);
  }
  float* lc = s_lc + wg * (8 * G);
  if (g == 0 && (G == 8 || t < 2)) lc[(wi * G + hb) * 2] = la, lc[(wi * G + hb + 1) * 2] = lb;
  named_bar(2 + wg, 128);
  float L[2] = {0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 4; ++w)
#pragma unroll
    for (int j = 0; j < 2; ++j) L[j] += lc[(w * G + hb + j) * 2];
  float M[2] = {ma, mb};

  named_bar(1, NCWARPS * 32);
  float* mrg = reinterpret_cast<float*>(s_k) + (wi * 32 + lane) * 12;
  if (wg == 1) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i) mrg[mt * 4 + i] = O[mt][i];
    mrg[8] = M[0], mrg[9] = M[1], mrg[10] = L[0], mrg[11] = L[1];
  }
  named_bar(1, NCWARPS * 32);
  if (wg == 0 && (G == 8 || t < 2)) {
    float w0[2], w1[2], Lt[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float m1 = mrg[8 + j], l1 = mrg[10 + j], mm = fmaxf(M[j], m1);
      w0[j] = exp2f(M[j] - mm), w1[j] = exp2f(m1 - mm);
      Lt[j] = w0[j] * L[j] + w1[j] * l1;
      M[j] = mm;
    }
    auto* o = out_o + (MERGE_SINGLE ? bh * live_heads : scratch_head * G) * D;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int dim = 64 * mt + 16 * wi + g;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int head = 2 * t + j;
        if (!MERGE_SINGLE || head < live_heads) {
          const float v0 = (w0[j] * O[mt][j] + w1[j] * mrg[mt * 4 + j]) * out_mul / Lt[j];
          const float v1 = (w0[j] * O[mt][2 + j] + w1[j] * mrg[mt * 4 + 2 + j]) * out_mul / Lt[j];
          if constexpr (MERGE_SINGLE) {
            o[head * D + dim] = merge_single(v0, M[j], Lt[j]);
            o[head * D + dim + 8] = merge_single(v1, M[j], Lt[j]);
          } else if constexpr (MIXED_BATCH) {
            if (splits == 1) {
              auto* direct = mixed.output + (bh * G + head) * D + dim;
              direct[0] = merge_single(v0, M[j], Lt[j]);
              direct[8] = merge_single(v1, M[j], Lt[j]);
            } else {
              o[head * D + dim] = v0;
              o[head * D + dim + 8] = v1;
            }
          } else {
            o[head * D + dim] = v0;
            o[head * D + dim + 8] = v1;
          }
        }
      }
    }
    if constexpr (!MERGE_SINGLE) {
      if (wi == 0 && g == 0 && (!MIXED_BATCH || splits > 1)) {
        float* ml = out_ml + (scratch_head * G + 2 * t) * 2;
        ml[0] = M[0], ml[1] = Lt[0], ml[2] = M[1], ml[3] = Lt[1];
      }
    }
  }
}

template <int NST, bool MX, bool ILP, int DIAG = 0, int G = 4>
void launch(const torch::Tensor& kp, const torch::Tensor& ksc, const torch::Tensor& vp, const torch::Tensor& vsc,
            const torch::Tensor& qh, torch::Tensor& out_o, torch::Tensor& out_ml, int splits, float score_mul,
            float out_mul, uint32_t negbk, uint32_t negbv) {
  const int B = kp.size(0), HKV = kp.size(1), S = kp.size(2);
  constexpr size_t smem = smem_bytes<NST, MX, G>();
  auto kern = decode_nvfp4_kernel<NST, MX, ILP, DIAG, false, G>;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess);
    configured = true;
  }
  dim3 grid(splits, HKV, B);
  kern<<<grid, NTHREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(kp.data_ptr()), ksc.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(vp.data_ptr()), vsc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(qh.data_ptr()), out_o.data_ptr<float>(), out_ml.data_ptr<float>(), S, HKV,
      score_mul, out_mul, negbk, negbv, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, {});
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "decode_fp4 launch failed");
}

// P2 ablation variants (dense NVFP4, G = 4, NST = 2, no ILP / DIAG). ABL = 7 is the shipped kernel itself.
template <int ABL>
void launch_abl(const torch::Tensor& kp, const torch::Tensor& ksc, const torch::Tensor& vp, const torch::Tensor& vsc,
                const torch::Tensor& qh, torch::Tensor& out_o, torch::Tensor& out_ml, int splits, float score_mul,
                float out_mul) {
  const int B = kp.size(0), HKV = kp.size(1), S = kp.size(2);
  constexpr size_t smem = (ABL & 2) ? smem_bytes<2, false, 4>() : tile_off<2, false, 4>() + 2 * TILE_BYTES;
  auto kern = decode_nvfp4_kernel<2, false, false, 0, false, 4, ABL>;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess);
    configured = true;
  }
  dim3 grid(splits, HKV, B);
  kern<<<grid, NTHREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(kp.data_ptr()), ksc.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(vp.data_ptr()), vsc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(qh.data_ptr()), out_o.data_ptr<float>(), out_ml.data_ptr<float>(), S, HKV,
      score_mul, out_mul, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, {});
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "decode_fp4_abl launch failed");
}

template <bool MX, int DIAG = 0, int G = 4, bool H20_MX = false, bool H800_MX = false,
          bool MERGE_SINGLE = false, bool PREP_QUERY = false, bool RELEASE_MERGE = false, bool ADAPTIVE_SPLIT = false, bool MIXED_BATCH = false,
          bool ORDER_H800_ROWS = false>
void launch_paged(const torch::Tensor& pages, const torch::Tensor& block_table, const torch::Tensor& seq_lens,
                  const torch::Tensor& qh, torch::Tensor& out_o, torch::Tensor& out_ml, int splits, float score_mul,
                  float out_mul, uint32_t negbk, uint32_t negbv, int live_heads = G, int split_cutoff = 0,
                  MixedDecodeSchedule mixed = {}) {
  constexpr int NST = 2;
  const int B = seq_lens.size(0), max_pages = block_table.size(1);
  const int HKV = DIAG == 5 ? pages.size(0) : pages.size(1), npool = DIAG == 5 ? pages.size(1) : 0;
  constexpr size_t smem = smem_bytes<NST, MX, G>() + (H20_MX || H800_MX ? NST * STAGE * sizeof(uint2) : 0);
  auto kern = decode_nvfp4_kernel<NST, MX, false, DIAG, true, G, 7, H20_MX, H800_MX, MERGE_SINGLE, PREP_QUERY, RELEASE_MERGE, ADAPTIVE_SPLIT, MIXED_BATCH, ORDER_H800_ROWS>;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess);
    configured = true;
  }
  int l2_bytes = 0;
  if constexpr (H800_MX) l2_bytes = at::cuda::getDeviceProperties(pages.get_device())->l2CacheSize;
  const dim3 grid = MIXED_BATCH ? dim3(HKV, mixed.task_capacity) : dim3(splits, HKV, B);
  using Output = std::conditional_t<MERGE_SINGLE, __nv_bfloat16, float>;
  using Query = std::conditional_t<PREP_QUERY, __nv_bfloat16, __half>;
  kern<<<grid, NTHREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
      nullptr, nullptr, nullptr, nullptr, reinterpret_cast<const Query*>(qh.data_ptr()),
      reinterpret_cast<Output*>(out_o.data_ptr()), MERGE_SINGLE ? nullptr : out_ml.data_ptr<float>(),
      npool, HKV, score_mul, out_mul, negbk, negbv, pages.data_ptr<uint8_t>(),
      block_table.data_ptr<int>(), seq_lens.data_ptr<int>(), max_pages, live_heads, l2_bytes,
      PREP_QUERY ? qh.stride(0) : 0, PREP_QUERY ? qh.stride(1) : 0, split_cutoff,
      mixed);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "decode_fp4_paged launch failed");
}

}  // namespace

// kp, vp (B, HKV, S, 16) int32 (permuted codes); ksc, vsc (B, HKV, S, 8 or 4) uint8 (permuted E4M3 / E8M0 scales);
// qh (B, HKV, 8, 128) fp16. score_mul multiplies the raw QK accumulator into base-2 scores, out_mul the PV output
// (decode_fp4.py computes both); negbk, negbv: MXFP4 exponent rebases. Returns out_o (B, HKV, splits, 4, 128)
// (normalized per split) and out_ml (B, HKV, splits, 4, 2).
std::vector<torch::Tensor> decode_fp4(torch::Tensor kp, torch::Tensor ksc, torch::Tensor vp, torch::Tensor vsc,
                                      torch::Tensor qh, double score_mul, double out_mul, int64_t negbk, int64_t negbv,
                                      int64_t splits, int64_t nst, bool mx, bool ilp, int64_t diag, int64_t gqa) {
  for (auto* x : {&kp, &vp}) TORCH_CHECK(x->is_cuda() && x->is_contiguous() && x->dim() == 4 && x->size(3) == 16);
  for (auto* x : {&ksc, &vsc})
    TORCH_CHECK(x->is_contiguous() && x->scalar_type() == torch::kUInt8 && x->size(-1) == (mx ? 4 : 8));
  TORCH_CHECK(qh.is_contiguous() && qh.scalar_type() == torch::kHalf && qh.size(2) == NPAD && qh.size(3) == D);
  const int B = kp.size(0), HKV = kp.size(1), S = kp.size(2);
  TORCH_CHECK(S % (splits * STAGE) == 0, "S must be a multiple of splits * 256");
  TORCH_CHECK(gqa == 4 || (gqa == 8 && diag == 0 && !ilp), "gqa must be 4, or 8 (without ilp / diag)");
  auto out_o = torch::empty({B, HKV, splits, gqa, D}, kp.options().dtype(torch::kFloat));
  auto out_ml = torch::empty({B, HKV, splits, gqa, 2}, kp.options().dtype(torch::kFloat));
  const float sm = (float)score_mul, om = (float)out_mul;
  const uint32_t bk = (uint32_t)negbk, bv = (uint32_t)negbv;
  TORCH_CHECK(nst == 2, "nst must be 2 (nst 3 never won on H200 and fits only one CTA per SM)");
  TORCH_CHECK(diag == 0 || (!mx && !ilp), "diag only for NVFP4 without ILP");
  if (gqa == 8) {
    if (mx) launch<2, true, false, 0, 8>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
    else launch<2, false, false, 0, 8>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  } else if (diag == 1) launch<2, false, false, 1>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  else if (diag == 2) launch<2, false, false, 2>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  else if (mx && ilp) launch<2, true, true>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  else if (mx) launch<2, true, false>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  else if (ilp) launch<2, false, true>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  else launch<2, false, false>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om, bk, bv);
  return {out_o, out_ml};
}

// Paged, variable-length decode (11-11). pages (num_pages, HKV, PAGE_BYTES) uint8, each (page, head) = K codes
// (4096) | K scales (SCQ) | V codes (4096) | V scales (SCQ) in the stage-quarter layout (decode_fp4.py:
// pack_pages); block_table (B, max_pages) int32 (64-token pages); seq_lens (B) int32. Returns as decode_fp4().
std::vector<torch::Tensor> decode_fp4_paged(torch::Tensor pages, torch::Tensor block_table, torch::Tensor seq_lens,
                                            torch::Tensor qh, double score_mul, double out_mul, int64_t negbk,
                                            int64_t negbv, int64_t splits, bool mx, int64_t diag, int64_t gqa) {
  TORCH_CHECK(pages.is_cuda() && pages.is_contiguous() && pages.dim() == 3 && pages.scalar_type() == torch::kUInt8);
  TORCH_CHECK(pages.size(2) == 2 * (CODE_BYTES / 4 + (mx ? sc_bytes<true>() : sc_bytes<false>()) / 4), "page bytes");
  TORCH_CHECK(block_table.is_contiguous() && block_table.scalar_type() == torch::kInt);
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.scalar_type() == torch::kInt);
  TORCH_CHECK(qh.is_contiguous() && qh.scalar_type() == torch::kHalf && qh.size(2) == NPAD && qh.size(3) == D);
  // 11-22: paged DIAG 1 / 2 (no reconstruction / no MMAs; NVFP4, G = 4; wrong outputs by design) for the
  // shared-prefix diagnosis (docs/shared_prefix_log.md). The diag-0 instantiation is unchanged.
  TORCH_CHECK(diag == 0 || diag == 1 || diag == 2 || diag == 3 || diag == 5, "paged diag must be 0, 1, 2, 3 or 5");
  TORCH_CHECK((diag != 1 && diag != 2) || !mx, "paged diag 1 / 2 only for NVFP4");
  const int B = seq_lens.size(0), HKV = diag == 5 ? pages.size(0) : pages.size(1);
  TORCH_CHECK(gqa == 4 || (gqa == 8 && diag == 0), "gqa must be 4, or 8 (without diag)");
  auto out_o = torch::empty({B, HKV, splits, gqa, D}, qh.options().dtype(torch::kFloat));
  auto out_ml = torch::empty({B, HKV, splits, gqa, 2}, qh.options().dtype(torch::kFloat));
  const float sm = (float)score_mul, om = (float)out_mul;
  const uint32_t bk = (uint32_t)negbk, bv = (uint32_t)negbv;
  if (mx && diag == 0) {
    const std::string_view device = at::cuda::getDeviceProperties(pages.get_device())->name;
    // The 8-head specialization wins on short splits. The table width bounds
    // pages per split without reading a sequence length back from the device.
    constexpr int H800_GQA8_MAX_PAGES_PER_SPLIT = 64;  // 16 stages, or 4096 tokens
    if (device == "NVIDIA H800" &&
        (gqa == 4 || block_table.size(1) <= H800_GQA8_MAX_PAGES_PER_SPLIT * splits) &&
        reinterpret_cast<uintptr_t>(qh.data_ptr()) % alignof(uint4) == 0) {
      if (gqa == 8) {
        launch_paged<true, 0, 8, false, true>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv);
      } else {
        launch_paged<true, 0, 4, false, true>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv);
      }
      return {out_o, out_ml};
    }
    // H20's MXFP4 schedule uses the existing KV layout and split boundaries.
    if (device == "NVIDIA H20") {
      if (gqa == 8) {
        launch_paged<true, 0, 8, true>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv);
      } else {
        launch_paged<true, 0, 4, true>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv);
      }
      return {out_o, out_ml};
    }
  }
#define KV4_PAGED(MXV, DG) launch_paged<MXV, DG>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv)
  if (gqa == 8) { if (mx) launch_paged<true, 0, 8>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv);
                  else launch_paged<false, 0, 8>(pages, block_table, seq_lens, qh, out_o, out_ml, splits, sm, om, bk, bv); }
  else if (mx) { if (diag == 3) KV4_PAGED(true, 3); else if (diag == 5) KV4_PAGED(true, 5); else KV4_PAGED(true, 0); }
  else { if (diag == 3) KV4_PAGED(false, 3); else if (diag == 5) KV4_PAGED(false, 5);
         else if (diag == 1) KV4_PAGED(false, 1); else if (diag == 2) KV4_PAGED(false, 2); else KV4_PAGED(false, 0); }
#undef KV4_PAGED
  return {out_o, out_ml};
}

namespace {
constexpr int H800_GQA8_MAX_PAGES_PER_SPLIT = 64;

template <bool PREP_QUERY>
bool check_h800_mxfp4_inputs(const torch::Tensor& pages, const torch::Tensor& block_table,
                            const torch::Tensor& seq_lens, const torch::Tensor& q, int64_t live_heads) {
  TORCH_CHECK(pages.is_cuda() && pages.is_contiguous() && pages.dim() == 3 && pages.scalar_type() == torch::kUInt8);
  if (std::string_view(at::cuda::getDeviceProperties(pages.get_device())->name) != "NVIDIA H800") return false;
  TORCH_CHECK(pages.size(2) == 2 * (CODE_BYTES / 4 + sc_bytes<true>() / 4), "MXFP4 page bytes");
  TORCH_CHECK(seq_lens.device() == pages.device() && seq_lens.is_contiguous() &&
              seq_lens.dim() == 1 && seq_lens.scalar_type() == torch::kInt);
  TORCH_CHECK(block_table.device() == pages.device() && block_table.is_contiguous() &&
              block_table.dim() == 2 && block_table.size(0) >= seq_lens.size(0) &&
              block_table.scalar_type() == torch::kInt);
  TORCH_CHECK(live_heads >= 1 && live_heads <= 8, "1..8 query heads per kv head");
  TORCH_CHECK(q.device() == pages.device());
  if constexpr (PREP_QUERY) {
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.dim() == 3 && q.size(0) >= seq_lens.size(0) &&
                q.size(1) == pages.size(1) * live_heads && q.size(2) == D && q.stride(2) == 1);
  } else {
    TORCH_CHECK(q.is_contiguous() && q.scalar_type() == torch::kHalf && q.dim() == 4 && q.size(0) >= seq_lens.size(0) &&
                q.size(1) == pages.size(1) && q.size(2) == NPAD && q.size(3) == D);
  }
  return true;
}
}  // namespace

// Specialized sink-free path. Returns nullopt so older architectures retain their normal dispatch.
template <bool PREP_QUERY>
std::optional<torch::Tensor> decode_mxfp4_paged_single_out(torch::Tensor pages, torch::Tensor block_table,
                                                      torch::Tensor seq_lens, torch::Tensor qh,
                                                      double score_mul, double out_mul, int64_t negbk,
                                                      int64_t negbv, int64_t live_heads, torch::Tensor out = {}) {
  if (!check_h800_mxfp4_inputs<PREP_QUERY>(pages, block_table, seq_lens, qh, live_heads)) return std::nullopt;

  const int64_t batch = seq_lens.size(0), heads = pages.size(1) * live_heads;
  if (!out.defined()) {
    out = torch::empty({batch, heads, D}, qh.options().dtype(torch::kBFloat16));
  } else {
    TORCH_CHECK(out.device() == qh.device() && out.is_contiguous() && out.dim() == 3 &&
                out.size(0) == batch && out.size(1) == heads && out.size(2) == D &&
                out.scalar_type() == torch::kBFloat16, "invalid H800 MXFP4 output buffer");
    if (out.is_alias_of(qh) || out.is_alias_of(pages) || out.is_alias_of(block_table) ||
        out.is_alias_of(seq_lens)) return std::nullopt;
  }
  if (out.numel() == 0) return out;

  const float sm = static_cast<float>(score_mul), om = static_cast<float>(out_mul);
  const uint32_t bk = static_cast<uint32_t>(negbk), bv = static_cast<uint32_t>(negbv);
  const bool aligned = PREP_QUERY || reinterpret_cast<uintptr_t>(qh.data_ptr()) % alignof(uint4) == 0;
  torch::Tensor unused;
  if constexpr (PREP_QUERY) {
    if (live_heads == 4 && pages.size(1) == MIXED_KV_HEADS &&
        batch >= MIXED_MIN_BATCH && batch <= MIXED_MAX_BATCH && block_table.size(1) >= 64) {
      launch_paged<true, 0, 4, false, true, true, true, false, false, false, true>(
          pages, block_table, seq_lens, qh, out, unused, 1, sm, om, bk, bv, live_heads);
      return out;
    }
  }
  if (live_heads <= 4 && aligned) {
    launch_paged<true, 0, 4, false, true, true, PREP_QUERY>(pages, block_table, seq_lens, qh, out, unused, 1, sm, om, bk, bv, live_heads);
  } else if (live_heads <= 4) {
    launch_paged<true, 0, 4, false, false, true, PREP_QUERY>(pages, block_table, seq_lens, qh, out, unused, 1, sm, om, bk, bv, live_heads);
  } else if (aligned && (PREP_QUERY || block_table.size(1) <= H800_GQA8_MAX_PAGES_PER_SPLIT)) {
    launch_paged<true, 0, 8, false, true, true, PREP_QUERY>(pages, block_table, seq_lens, qh, out, unused, 1, sm, om, bk, bv, live_heads);
  } else {
    launch_paged<true, 0, 8, false, false, true, PREP_QUERY>(pages, block_table, seq_lens, qh, out, unused, 1, sm, om, bk, bv, live_heads);
  }
  return out;
}

template <bool PREP_QUERY>
std::optional<torch::Tensor> decode_mxfp4_paged_single(torch::Tensor pages, torch::Tensor block_table,
                                                      torch::Tensor seq_lens, torch::Tensor qh,
                                                      double score_mul, double out_mul, int64_t negbk,
                                                      int64_t negbv, int64_t live_heads) {
  return decode_mxfp4_paged_single_out<PREP_QUERY>(
      pages, block_table, seq_lens, qh, score_mul, out_mul, negbk, negbv, live_heads);
}

// Optional query fusion for split-KV. The existing merge consumes the same partials.
std::optional<std::vector<torch::Tensor>> decode_mxfp4_paged_q(torch::Tensor pages, torch::Tensor block_table,
                                                               torch::Tensor seq_lens, torch::Tensor q,
                                                               double score_mul, double out_mul, int64_t negbk,
                                                               int64_t negbv, int64_t splits, int64_t live_heads) {
  if (splits <= 1 || !check_h800_mxfp4_inputs<true>(pages, block_table, seq_lens, q, live_heads)) {
    return std::nullopt;
  }

  const int B = seq_lens.size(0), HKV = pages.size(1), G = live_heads <= 4 ? 4 : 8;
  auto out_o = torch::empty({B, HKV, splits, G, D}, q.options().dtype(torch::kFloat));
  auto out_ml = torch::empty({B, HKV, splits, G, 2}, q.options().dtype(torch::kFloat));
  if (out_o.numel() == 0) return std::vector<torch::Tensor>{out_o, out_ml};
  const float sm = static_cast<float>(score_mul), om = static_cast<float>(out_mul);
  const uint32_t bk = static_cast<uint32_t>(negbk), bv = static_cast<uint32_t>(negbv);
  const bool release_merge = B == 1 && HKV <= 4 && splits == 16 && HKV * live_heads <= 64;
  auto launch = [&]<int Heads>() {
    if (release_merge) {
      launch_paged<true, 0, Heads, false, true, false, true, true>(
          pages, block_table, seq_lens, q, out_o, out_ml, splits, sm, om, bk, bv, live_heads);
    } else {
      launch_paged<true, 0, Heads, false, true, false, true>(
          pages, block_table, seq_lens, q, out_o, out_ml, splits, sm, om, bk, bv, live_heads);
    }
  };
  if (G == 4) launch.template operator()<4>();
  else launch.template operator()<8>();
  return std::vector<torch::Tensor>{out_o, out_ml};
}

std::optional<std::vector<torch::Tensor>> decode_mxfp4_paged_adaptive_split_q(
    torch::Tensor pages, torch::Tensor table, torch::Tensor lens, torch::Tensor q,
    double score_mul, double out_mul, int64_t negbk, int64_t negbv,
    int64_t live_heads, int split_cutoff) {
  if ((live_heads != 4 && live_heads != 7) || split_cutoff <= 0 ||
      !check_h800_mxfp4_inputs<true>(pages, table, lens, q, live_heads) ||
      lens.size(0) != 1 || pages.size(1) != 4 || table.size(1) < 512 ||
      split_cutoff > table.size(1) * 64) return std::nullopt;
  constexpr int SPLITS = 32;
  const int G = live_heads == 4 ? 4 : 8;
  auto o = torch::empty({1, 4, SPLITS, G, D}, q.options().dtype(torch::kFloat));
  auto ml = torch::empty({1, 4, SPLITS, G, 2}, q.options().dtype(torch::kFloat));
  if (G == 4)
    launch_paged<true, 0, 4, false, true, false, true, true, true>(
        pages, table, lens, q, o, ml, SPLITS, score_mul, out_mul, negbk, negbv, live_heads, split_cutoff);
  else
    launch_paged<true, 0, 8, false, true, false, true, true, true>(
        pages, table, lens, q, o, ml, SPLITS, score_mul, out_mul, negbk, negbv, live_heads, split_cutoff);
  return std::vector<torch::Tensor>{o, ml};
}


namespace {

__global__ void __launch_bounds__(128) finish_mxfp4_mixed(
    const int* __restrict__ plan, const float* __restrict__ o, const float* __restrict__ ml,
    __nv_bfloat16* __restrict__ out, int kv_heads) {
  constexpr int G = 4;
  const int rank = blockIdx.y;
  if (rank >= plan[MIXED_SPLIT_ROWS]) return;
  const int head = blockIdx.x * G + threadIdx.x / 32, lane = threadIdx.x % 32;
  const auto task = MixedTask::unpack(plan[MIXED_HEADER_SIZE + rank]);
  const int row = task.row, splits = task.splits;
  const int index = (task.first_partial * kv_heads + head / G) * G + head % G;
  const int split_stride = kv_heads * G;
  const float* stats = ml + index * 2;
  constexpr unsigned mask = 0xffffffffu;
  const float m = lane < splits ? stats[lane * 2 * split_stride] : -INFINITY;
  float maximum = m;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, offset));
  const float w = lane < splits ? exp2f(m - maximum) * stats[lane * 2 * split_stride + 1] : 0.0f;
  const float4* values = reinterpret_cast<const float4*>(o + index * D) + lane;
  float4 num{};
  float den = 0.0f;
  for (int i = 0; i < splits; ++i) {
    const float weight = __shfl_sync(mask, w, i);
    const float4 v = values[i * (split_stride * D / 4)];
    num.x += weight * v.x;
    num.y += weight * v.y;
    num.z += weight * v.z;
    num.w += weight * v.w;
    den += weight;
  }
  auto* dst = reinterpret_cast<__nv_bfloat162*>(out + (row * kv_heads * G + head) * D) + lane * 2;
  dst[0] = __floats2bfloat162_rn(num.x / den, num.y / den);
  dst[1] = __floats2bfloat162_rn(num.z / den, num.w / den);
}

}  // namespace

struct Mxfp4MixedPlan {
  torch::Tensor seq_lens;
  torch::Tensor routes;
  torch::Tensor tasks;
  torch::Tensor partials;
  torch::Tensor stats;
  at::cuda::CUDAStream stream;
  int split_cap;
  unsigned long long capture_id;
};

std::shared_ptr<Mxfp4MixedPlan> prepare_mxfp4_mixed(
    torch::Tensor lens, int split_cap, std::shared_ptr<Mxfp4MixedPlan> reusable = nullptr) {
  if (!lens.is_cuda() || lens.scalar_type() != torch::kInt || !lens.is_contiguous() || lens.dim() != 1 ||
      !mixed_shape_supported(lens.size(0), split_cap) ||
      std::string_view(at::cuda::getDeviceProperties(lens.get_device())->name) != "NVIDIA H800") return nullptr;
  constexpr int G = 4, KV = MIXED_KV_HEADS;
  const int batch = lens.size(0), rows = batch / 4;
  const c10::cuda::CUDAGuard guard(lens.device());
  const auto stream = at::cuda::getCurrentCUDAStream(lens.get_device());
  unsigned long long capture_id = 0;
  cudaStreamCaptureStatus capture_status;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &capture_status, &capture_id));
  capture_id = capture_status == cudaStreamCaptureStatusActive ? capture_id : 0;
  if (reusable && capture_id != 0 && reusable->capture_id == capture_id &&
      reusable->stream == stream && reusable->split_cap == split_cap &&
      reusable->seq_lens.data_ptr() == lens.data_ptr() && reusable->seq_lens.size(0) == batch) return reusable;
  auto routes = torch::empty({MIXED_HEADER_SIZE + rows}, lens.options());
  const int extra = mixed_extra_capacity(rows, split_cap);
  const int max_split_tasks = rows + extra;
  auto tasks = torch::empty({batch + extra}, lens.options());
  auto partials = torch::empty({max_split_tasks, KV, G, D}, lens.options().dtype(torch::kFloat));
  auto stats = torch::empty({max_split_tasks, KV, G, 2}, lens.options().dtype(torch::kFloat));
  const int cta_slots = 2 * at::cuda::getDeviceProperties(lens.get_device())->multiProcessorCount;
  plan_mxfp4_mixed<<<1,32,0,stream>>>(lens.data_ptr<int>(), batch, split_cap, cta_slots,
                                     routes.data_ptr<int>(), tasks.data_ptr<int>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "plan_mxfp4_mixed launch failed");
  return std::make_shared<Mxfp4MixedPlan>(
      Mxfp4MixedPlan{lens, routes, tasks, partials, stats, stream, split_cap, capture_id});
}

std::optional<torch::Tensor> decode_mxfp4_mixed_q(
    torch::Tensor pages, torch::Tensor table, torch::Tensor lens, torch::Tensor q,
    double score_mul, double out_mul, int64_t negbk, int64_t negbv, int split_cap,
    std::optional<torch::Tensor> output, std::shared_ptr<Mxfp4MixedPlan> prepared) {
  constexpr int G = 4, KV = MIXED_KV_HEADS;
  if (!check_h800_mxfp4_inputs<true>(pages, table, lens, q, G)) return std::nullopt;
  const int batch = lens.size(0);
  if (!mixed_shape_supported(batch, split_cap) || pages.size(1) != KV ||
      table.size(1) < MIXED_MIN_TABLE_PAGES) return std::nullopt;
  auto out = output.value_or(torch::Tensor());
  if (out.defined()) {
    if (out.device() != q.device() || !out.is_contiguous() || out.dim() != 3 ||
        out.size(0) != batch || out.size(1) != KV * G || out.size(2) != D ||
        out.scalar_type() != torch::kBFloat16 ||
        reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(__nv_bfloat162) != 0 ||
        out.is_alias_of(q) || out.is_alias_of(pages) || out.is_alias_of(table) || out.is_alias_of(lens))
      return std::nullopt;
  } else {
    out = torch::empty({batch, KV * G, D}, q.options());
  }
  const c10::cuda::CUDAGuard guard(lens.device());
  auto plan = prepare_mxfp4_mixed(lens, split_cap, std::move(prepared));
  if (!plan) return std::nullopt;
  const auto stream = at::cuda::getCurrentCUDAStream(lens.get_device());
  const int* plan_ptr = plan->routes.data_ptr<int>();
  auto* dest = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const MixedDecodeSchedule schedule{plan_ptr, plan->tasks.data_ptr<int>(), dest, batch,
                                     static_cast<int>(plan->tasks.numel())};
  launch_paged<true, 0, G, false, true, false, true, false, false, true>(
      pages, table, lens, q, plan->partials, plan->stats, split_cap,
      score_mul, out_mul, negbk, negbv, G, 0, schedule);
  finish_mxfp4_mixed<<<dim3(KV, batch / 4),128,0,stream>>>(
      plan_ptr, plan->partials.data_ptr<float>(), plan->stats.data_ptr<float>(), dest, KV);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "finish_mxfp4_mixed launch failed");
  return out;
}

// P2 cumulative ablation (docs/plan_EN.md "P2"): the dense NVFP4 G = 4 kernel with the ABL switches (see tile_off).
// The cache layout must match abl (decode_fp4.py: prepare_abl). Returns as decode_fp4().
std::vector<torch::Tensor> decode_fp4_abl(torch::Tensor kp, torch::Tensor ksc, torch::Tensor vp, torch::Tensor vsc,
                                          torch::Tensor qh, double score_mul, double out_mul, int64_t splits,
                                          int64_t abl) {
  for (auto* x : {&kp, &vp}) TORCH_CHECK(x->is_cuda() && x->is_contiguous() && x->dim() == 4 && x->size(3) == 16);
  for (auto* x : {&ksc, &vsc}) TORCH_CHECK(x->is_contiguous() && x->scalar_type() == torch::kUInt8 && x->size(-1) == 8);
  TORCH_CHECK(qh.is_contiguous() && qh.scalar_type() == torch::kHalf && qh.size(2) == NPAD && qh.size(3) == D);
  const int B = kp.size(0), HKV = kp.size(1), S = kp.size(2);
  TORCH_CHECK(S % (splits * STAGE) == 0, "S must be a multiple of splits * 256");
  auto out_o = torch::empty({B, HKV, splits, 4, D}, kp.options().dtype(torch::kFloat));
  auto out_ml = torch::empty({B, HKV, splits, 4, 2}, kp.options().dtype(torch::kFloat));
  const float sm = (float)score_mul, om = (float)out_mul;
#define KV4_ABL(A) launch_abl<A>(kp, ksc, vp, vsc, qh, out_o, out_ml, splits, sm, om)
  switch (abl) {
    case 7: KV4_ABL(7); break;
    case 5: KV4_ABL(5); break;
    case 3: KV4_ABL(3); break;
    case 1: KV4_ABL(1); break;
    case 0: KV4_ABL(0); break;
    case 13: KV4_ABL(13); break;
    case 9: KV4_ABL(9); break;
    case 8: KV4_ABL(8); break;
    default: TORCH_CHECK(false, "abl must be one of 7, 5, 3, 1, 0, 13, 9, 8");
  }
#undef KV4_ABL
  return {out_o, out_ml};
}

// NVFP4 convenience: tensor scales ts_k, ts_v.
std::vector<torch::Tensor> decode_nvfp4(torch::Tensor kp, torch::Tensor ksc, torch::Tensor vp, torch::Tensor vsc,
                                        torch::Tensor qh, double softmax_scale, double ts_k, double ts_v,
                                        int64_t splits, int64_t nst) {
  return decode_fp4(kp, ksc, vp, vsc, qh, softmax_scale * 1.4426950408889634 * ts_k * 16384.0, ts_v * 16384.0, 0, 0,
                    splits, nst, false, false, 0, 4);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Mxfp4MixedPlan, std::shared_ptr<Mxfp4MixedPlan>>(m, "Mxfp4MixedPlan", py::module_local());
  m.def("prepare_mxfp4_mixed", &prepare_mxfp4_mixed, py::arg("seq_lens"), py::arg("split_cap"),
        py::arg("reusable") = nullptr);
  m.def("decode_mxfp4_mixed_q", &decode_mxfp4_mixed_q,
        py::arg("pages"), py::arg("table"), py::arg("lens"), py::arg("q"), py::arg("score_mul"),
        py::arg("out_mul"), py::arg("negbk"), py::arg("negbv"),
        py::arg("split_cap") = 8, py::arg("output") = py::none(), py::arg("prepared") = nullptr);
  m.def("decode_mxfp4_paged_adaptive_split_q", &decode_mxfp4_paged_adaptive_split_q);
  m.def("decode_nvfp4", &decode_nvfp4, "Hopper NVFP4 KV decode (E2M1 bit placement, E4M3 scales via HMUL2)");
  m.def("decode_fp4_paged", &decode_fp4_paged, "paged, variable-length NVFP4 / MXFP4 decode", py::arg("pages"),
        py::arg("block_table"), py::arg("seq_lens"), py::arg("qh"), py::arg("score_mul"), py::arg("out_mul"),
        py::arg("negbk"), py::arg("negbv"), py::arg("splits"), py::arg("mx"), py::arg("diag") = 0, py::arg("gqa") = 4);
  m.def("decode_mxfp4_paged_single", &decode_mxfp4_paged_single<false>, "sink-free H800 MXFP4 decode and merge for one split",
        py::arg("pages"), py::arg("block_table"), py::arg("seq_lens"), py::arg("qh"), py::arg("score_mul"),
        py::arg("out_mul"), py::arg("negbk"), py::arg("negbv"), py::arg("live_heads"));
  m.def("decode_mxfp4_paged_single_q", &decode_mxfp4_paged_single<true>,
        "sink-free H800 MXFP4 decode with in-kernel BF16 query rotation and one-split merge", py::arg("pages"),
        py::arg("block_table"), py::arg("seq_lens"), py::arg("q"), py::arg("score_mul"), py::arg("out_mul"),
        py::arg("negbk"), py::arg("negbv"), py::arg("live_heads"));
  m.def("decode_mxfp4_paged_single_q_into",
        [](torch::Tensor pages, torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor qh,
           double score_mul, double out_mul, int64_t negbk, int64_t negbv, int64_t live_heads,
           torch::Tensor output) {
          if (!output.defined()) return false;
          return decode_mxfp4_paged_single_out<true>(
              pages, block_table, seq_lens, qh, score_mul, out_mul, negbk, negbv, live_heads, output).has_value();
        }, "Write one-split H800 MXFP4 decode directly into the output buffer");
  m.def("decode_mxfp4_paged_q", &decode_mxfp4_paged_q,
        "sink-free H800 MXFP4 split-KV decode with in-kernel BF16 query rotation", py::arg("pages"),
        py::arg("block_table"), py::arg("seq_lens"), py::arg("q"), py::arg("score_mul"), py::arg("out_mul"),
        py::arg("negbk"), py::arg("negbv"), py::arg("splits"), py::arg("live_heads"));
  m.def("decode_fp4_abl", &decode_fp4_abl, "P2 cumulative ablation variants of the dense NVFP4 kernel", py::arg("kp"),
        py::arg("ksc"), py::arg("vp"), py::arg("vsc"), py::arg("qh"), py::arg("score_mul"), py::arg("out_mul"),
        py::arg("splits"), py::arg("abl"));
  m.def("decode_fp4", &decode_fp4, "Hopper NVFP4 / MXFP4 KV decode", py::arg("kp"), py::arg("ksc"), py::arg("vp"),
        py::arg("vsc"), py::arg("qh"), py::arg("score_mul"), py::arg("out_mul"), py::arg("negbk"), py::arg("negbv"),
        py::arg("splits"), py::arg("nst"), py::arg("mx"), py::arg("ilp") = false, py::arg("diag") = 0,
        py::arg("gqa") = 4);
}
