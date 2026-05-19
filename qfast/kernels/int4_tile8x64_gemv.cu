#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

extern "C" {

struct qfast_prefill_profile_record {
    int chunk_index;
    int layer;
    int layer_type;
    int op;
    int tokens;
    int seq_start;
    int seq_end;
    float ms;
};

static bool g_qfast_prefill_profile_enabled = false;
static int g_qfast_prefill_profile_chunk_index = -1;
static int g_qfast_prefill_profile_seq_start = 0;
static int g_qfast_prefill_profile_tokens = 0;
static int g_qfast_prefill_profile_current_layer = -1;
static int g_qfast_prefill_profile_current_layer_type = -1;
static std::vector<qfast_prefill_profile_record> g_qfast_prefill_profile_records;
static int g_qfast_full_attention_splitseq_hits = 0;
static int g_qfast_full_attention_splitseq_debug_logs = 0;

static __device__ __forceinline__ float bf16_bits_to_float_device_qfast(uint16_t bits);

static int qfast_qkv_z_grouped_decode_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_QKVZ_GROUPED_DECODE");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
        cached = 0;
    } else if (std::strcmp(value, "1") == 0 || std::strcmp(value, "v1") == 0 || std::strcmp(value, "true") == 0) {
        cached = 1;
    } else if (std::strcmp(value, "2") == 0 || std::strcmp(value, "v2") == 0 || std::strcmp(value, "interleaved") == 0) {
        cached = 2;
    } else {
        cached = 0;
    }
    return cached;
}

static int qfast_linear_proj_decode_profile_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_LINEAR_PROJ_DECODE_PROFILE");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
        cached = 0;
    } else if (std::strcmp(value, "split") == 0 || std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0) {
        cached = 1;
    } else {
        cached = 0;
    }
    return cached;
}

static int qfast_full_attention_warp1_min_seq() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_WARP1_MIN_SEQ");
    if (value == nullptr || value[0] == '\0') {
        cached = 0;
    } else {
        cached = std::atoi(value);
        if (cached < 0) cached = 2048;
    }
    return cached;
}

static int qfast_full_attention_vec2_min_seq() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_VEC2_MIN_SEQ");
    if (value == nullptr || value[0] == '\0') {
        cached = 0;
    } else {
        cached = std::atoi(value);
        if (cached < 0) cached = 2048;
    }
    return cached;
}

static int qfast_mlp_decode_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_MLP_DECODE_MODE");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "fused") == 0 || std::strcmp(value, "1") == 0) {
        cached = 1;
    } else if (std::strcmp(value, "split") == 0 || std::strcmp(value, "0") == 0) {
        cached = 0;
    } else {
        cached = 1;
    }
    return cached;
}

static int qfast_mlp_down_decode_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_MLP_DOWN_MODE");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "fused") == 0 || std::strcmp(value, "1") == 0) {
        cached = 1;
    } else if (std::strcmp(value, "split") == 0 || std::strcmp(value, "0") == 0) {
        cached = 0;
    } else {
        cached = 1;
    }
    return cached;
}

static int qfast_mlp_gate_up_decode_kernel_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_MLP_GATE_UP_DECODE_KERNEL");
    if (value != nullptr && (std::strcmp(value, "sharedx") == 0 || std::strcmp(value, "1") == 0)) {
        cached = 1;
    } else if (value != nullptr && std::strcmp(value, "fastsilu") == 0) {
        cached = 2;
    } else {
        cached = 0;
    }
    return cached;
}

static int qfast_full_attention_threads_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_THREADS_MODE");
    if (value == nullptr || value[0] == '\0') {
        cached = 0;
    } else if (std::strcmp(value, "128") == 0) {
        cached = 128;
    } else if (std::strcmp(value, "64") == 0) {
        cached = 64;
    } else {
        cached = 0;
    }
    return cached;
}

static int qfast_full_attention_threads_min_seq() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_THREADS_MIN_SEQ");
    if (value == nullptr || value[0] == '\0') {
        cached = 0;
    } else {
        cached = std::atoi(value);
        if (cached < 0) cached = 2048;
    }
    return cached;
}

static int qfast_full_attention_splitseq_min_seq() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ");
    if (value == nullptr || value[0] == '\0') {
        cached = 0;
    } else {
        cached = std::atoi(value);
        if (cached < 0) cached = 2048;
    }
    return cached;
}

static int qfast_full_attention_splitseq_tile() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* value = std::getenv("QFAST_FULL_ATTN_SPLITSEQ_TILE");
    if (value == nullptr || value[0] == '\0') {
        cached = 64;
    } else {
        cached = std::atoi(value);
        if (cached != 32 && cached != 64 && cached != 128 && cached != 256) cached = 64;
    }
    return cached;
}

__global__ void qfast_full_attention_qk_only_baseline_profile_kernel(
    const float* query,
    const void* cache_keys,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || i >= head_dim) return;
    float query_i = query[h * head_dim + i];
    float acc = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) acc += head_sum;
        }
        __syncthreads();
    }
    if (i == 0) sink[h] = acc;
}

__global__ void qfast_full_attention_qk_only_warp1_profile_kernel(
    const float* q_raw,
    const float* q_norm_weight,
    const void* cache_keys,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (h >= num_heads || head_dim != 256) return;
    const float* q_pair = q_raw + h * head_dim * 2;
    float q_ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float qv = q_pair[i];
        q_ss += qv * qv;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
    }
    q_ss = __shfl_sync(0xffffffff, q_ss, 0);
    float q_inv = rsqrtf(q_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float acc = 0.0f;
    for (int p = 0; p < seq; ++p) {
        float dot = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            int idx = (p * num_heads + h) * head_dim + i;
            float key = kv_cache_dtype == 1
                ? static_cast<const float*>(cache_keys)[idx]
                : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
            float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
            dot += query_i * key;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) acc += dot;
    }
    if (lane == 0) sink[h] = acc;
}

enum qfast_prefill_profile_op {
    QFAST_PROFILE_EMBEDDING = 0,
    QFAST_PROFILE_LAYER_TOTAL = 1,
    QFAST_PROFILE_INPUT_NORM = 2,
    QFAST_PROFILE_INT4_QKV_Z_PROJ = 3,
    QFAST_PROFILE_INT4_AB_PROJ = 4,
    QFAST_PROFILE_LINEAR_SCAN = 5,
    QFAST_PROFILE_INT4_O_PROJ = 6,
    QFAST_PROFILE_RESIDUAL_NORM = 7,
    QFAST_PROFILE_INT4_GATE_UP_SILU = 8,
    QFAST_PROFILE_INT4_DOWN = 9,
    QFAST_PROFILE_DOWN_RESIDUAL = 10,
    QFAST_PROFILE_FULL_QKV_PROJ = 11,
    QFAST_PROFILE_ROPE_KV_WRITE_ATTENTION = 12,
    QFAST_PROFILE_FULL_INT4_O_PROJ = 13,
    QFAST_PROFILE_COPY_BACK = 14,
    QFAST_PROFILE_FULL_QK_NORM = 15,
    QFAST_PROFILE_FULL_KV_WRITE = 16,
    QFAST_PROFILE_FULL_QK_SCORES = 17,
    QFAST_PROFILE_FULL_SOFTMAX = 18,
    QFAST_PROFILE_FULL_V_ACCUMULATE = 19,
    QFAST_PROFILE_DECODE_FINAL_NORM = 20,
    QFAST_PROFILE_DECODE_LM_HEAD = 21,
    QFAST_PROFILE_DECODE_SAMPLING = 22,
    QFAST_PROFILE_DECODE_TOKEN_EMBED = 23,
    QFAST_PROFILE_DECODE_LAYERS_TOTAL = 24,
    QFAST_PROFILE_INT4_QKV_ONLY_PROJ = 25,
    QFAST_PROFILE_INT4_Z_ONLY_PROJ = 26,
    QFAST_PROFILE_INT4_A_ONLY_PROJ = 27,
    QFAST_PROFILE_INT4_B_ONLY_PROJ = 28
};

static void qfast_prefill_profile_push(int layer, int layer_type, int op, float ms) {
    if (!g_qfast_prefill_profile_enabled) return;
    qfast_prefill_profile_record rec;
    rec.chunk_index = g_qfast_prefill_profile_chunk_index;
    rec.layer = layer;
    rec.layer_type = layer_type;
    rec.op = op;
    rec.tokens = g_qfast_prefill_profile_tokens;
    rec.seq_start = g_qfast_prefill_profile_seq_start;
    rec.seq_end = g_qfast_prefill_profile_seq_start + g_qfast_prefill_profile_tokens;
    rec.ms = ms;
    g_qfast_prefill_profile_records.push_back(rec);
}

static bool qfast_prefill_profile_start(cudaEvent_t* start, cudaEvent_t* stop) {
    if (!g_qfast_prefill_profile_enabled) return false;
    cudaError_t err = cudaEventCreate(start);
    if (err != cudaSuccess) return false;
    err = cudaEventCreate(stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(*start);
        return false;
    }
    cudaEventRecord(*start, 0);
    return true;
}

static void qfast_prefill_profile_stop(cudaEvent_t start, cudaEvent_t stop, int layer, int layer_type, int op) {
    if (!g_qfast_prefill_profile_enabled) return;
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    qfast_prefill_profile_push(layer, layer_type, op, ms);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int qfast_prefill_profile_enable(int enabled) {
    g_qfast_prefill_profile_enabled = enabled != 0;
    return 0;
}

int qfast_prefill_profile_reset() {
    g_qfast_prefill_profile_records.clear();
    g_qfast_prefill_profile_chunk_index = -1;
    g_qfast_prefill_profile_seq_start = 0;
    g_qfast_prefill_profile_tokens = 0;
    g_qfast_prefill_profile_current_layer = -1;
    g_qfast_prefill_profile_current_layer_type = -1;
    return 0;
}

int qfast_prefill_profile_set_chunk(int chunk_index, int seq_start, int tokens) {
    g_qfast_prefill_profile_chunk_index = chunk_index;
    g_qfast_prefill_profile_seq_start = seq_start;
    g_qfast_prefill_profile_tokens = tokens;
    return 0;
}

int qfast_prefill_profile_record_count() {
    return static_cast<int>(g_qfast_prefill_profile_records.size());
}

int qfast_prefill_profile_copy_records(qfast_prefill_profile_record* out, int max_records) {
    if (out == nullptr || max_records < 0) return -1;
    int count = static_cast<int>(g_qfast_prefill_profile_records.size());
    int n = count < max_records ? count : max_records;
    for (int i = 0; i < n; ++i) out[i] = g_qfast_prefill_profile_records[i];
    return n;
}

int qfast_full_attention_splitseq_hit_count() {
    return g_qfast_full_attention_splitseq_hits;
}

int qfast_full_attention_splitseq_reset_hit_count() {
    g_qfast_full_attention_splitseq_hits = 0;
    g_qfast_full_attention_splitseq_debug_logs = 0;
    return 0;
}

static __device__ __forceinline__ float half_bits_to_float_device_qfast(uint16_t bits) {
    uint32_t sign = (bits >> 15) & 0x1;
    uint32_t exp = (bits >> 10) & 0x1f;
    uint32_t mant = bits & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ff;
            uint32_t exp32 = exp + (127 - 15);
            out = (sign << 31) | (exp32 << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        out = (sign << 31) | 0x7f800000 | (mant << 13);
    } else {
        uint32_t exp32 = exp + (127 - 15);
        out = (sign << 31) | (exp32 << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

static __device__ __forceinline__ uint16_t float_to_bf16_bits_device_qfast(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static __device__ __forceinline__ float bf16_bits_to_float_device_qfast(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ int int4_unpack_signed_qfast(uint8_t byte, bool high) {
    int value = high ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
    return (value ^ 8) - 8;
}

static __device__ __forceinline__ uint8_t extract_byte_from_u32_qfast(uint32_t word, int byte_sel) {
    return static_cast<uint8_t>((word >> (byte_sel * 8)) & 0xffu);
}

static __device__ __forceinline__ uint8_t load_u8_ro_qfast(const uint8_t* ptr) {
    return __ldg(ptr);
}

static __device__ __forceinline__ float load_f32_ro_qfast(const float* ptr) {
    return __ldg(ptr);
}

static __device__ __forceinline__ float load_row_scale_ro_qfast(const uint8_t* row_ptr, int lane) {
    uint32_t scale_bits = 0;
    if (lane == 0) {
        scale_bits = static_cast<uint32_t>(load_u8_ro_qfast(row_ptr)) |
                     (static_cast<uint32_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
    }
    scale_bits = __shfl_sync(0xffffffff, scale_bits, 0);
    return half_bits_to_float_device_qfast(static_cast<uint16_t>(scale_bits));
}

static __device__ __forceinline__ uint8_t load_i4_pair_byte_ro_qfast(
    const uint8_t* row_ptr,
    int byte_idx,
    int lane
) {
    uint32_t packed = 0;
    if ((lane & 1) == 0) {
        packed = static_cast<uint32_t>(load_u8_ro_qfast(row_ptr + 2 + byte_idx));
    }
    packed = __shfl_sync(0xffffffff, packed, lane & ~1);
    return static_cast<uint8_t>(packed);
}

static __device__ __forceinline__ void accumulate_tile8x64_pair_qfast(
    const uint8_t* row_ptr,
    int lane,
    float x0,
    float x1,
    float* sum
) {
    float scale = load_row_scale_ro_qfast(row_ptr, lane);
    uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
    int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
    int within1 = lane + 32;
    uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
    int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
    *sum += (static_cast<float>(q0) * scale) * x0;
    *sum += (static_cast<float>(q1) * scale) * x1;
}

static __device__ __forceinline__ uint32_t load_u32_from_u16s_qfast(const uint8_t* ptr) {
    uint32_t lo = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ptr));
    uint32_t hi = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ptr + 2));
    return lo | (hi << 16);
}

__global__ void qfast_int4_tile8x64_gemv_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[row] = sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_notail_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ out,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;

    int row_byte_offset = warp * 34;
    int64_t group_stride = static_cast<int64_t>(tiles_per_group) * 272;
    const uint8_t* row_ptr = packed + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const float* x0_ptr = x + lane;
    const float* x1_ptr = x + lane + 32;
    float sum = 0.0f;
#pragma unroll 8
    for (int group = 0; group < col_groups; ++group) {
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        sum += (static_cast<float>(q0) * scale) * load_f32_ro_qfast(x0_ptr);

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        sum += (static_cast<float>(q1) * scale) * load_f32_ro_qfast(x1_ptr);

        row_ptr += group_stride;
        x0_ptr += 64;
        x1_ptr += 64;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[row] = sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_warpgroup_kernel(
    const uint8_t* packed,
    const float* x,
    float* out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    int row_in_tile = row - row_tile * 8;
    int lane_group = lane >> 3;
    int leader_lane = lane_group << 3;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;

        int scale_bits_local = 0;
        if (lane == leader_lane) {
            scale_bits_local = static_cast<int>(static_cast<uint16_t>(row_ptr[0]) |
                                                (static_cast<uint16_t>(row_ptr[1]) << 8));
        }
        int scale_bits = __shfl_sync(0xffffffff, scale_bits_local, leader_lane);
        float scale = half_bits_to_float_device_qfast(static_cast<uint16_t>(scale_bits));

        int byte_idx0 = lane >> 1;
        int word0 = 0;
        if (lane == leader_lane) {
            word0 = static_cast<int>(load_u32_from_u16s_qfast(row_ptr + 2 + ((byte_idx0 >> 2) * 4)));
        }
        word0 = __shfl_sync(0xffffffff, word0, leader_lane);
        uint8_t packed0 = extract_byte_from_u32_qfast(static_cast<uint32_t>(word0), byte_idx0 & 3);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        int byte_idx1 = within1 >> 1;
        int word1 = 0;
        if (lane == leader_lane) {
            word1 = static_cast<int>(load_u32_from_u16s_qfast(row_ptr + 2 + ((byte_idx1 >> 2) * 4)));
        }
        word1 = __shfl_sync(0xffffffff, word1, leader_lane);
        uint8_t packed1 = extract_byte_from_u32_qfast(static_cast<uint32_t>(word1), byte_idx1 & 3);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[row] = sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_multiwarp_kernel(
    const uint8_t* packed,
    const float* x,
    float* out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int row = blockIdx.x;
    if (row >= rows || warp >= warps_per_block) return;

    int row_tile = row >> 3;
    int row_in_tile = row & 7;
    int row_byte_offset = row_in_tile * 34;
    float sum = 0.0f;
    for (int group = warp; group < col_groups; group += warps_per_block) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
        uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = row_ptr[2 + lane / 2];
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = row_ptr[2 + within1 / 2];
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float total = (lane < warps_per_block) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
        if (lane == 0) out[row] = total;
    }
}

__global__ void qfast_int4_tile8x64_gemv_multirow_kernel(
    const uint8_t* packed,
    const float* x,
    float* out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group,
    int rows_per_block,
    int warps_per_row
) {
    int lane = threadIdx.x & 31;
    int warp_idx = threadIdx.x >> 5;
    int warps_per_block = rows_per_block * warps_per_row;
    int block_row_base = blockIdx.x * rows_per_block;
    int row_in_block = warp_idx / warps_per_row;
    int warp_in_row = warp_idx - row_in_block * warps_per_row;
    if (warp_idx >= warps_per_block) return;

    int row = block_row_base + row_in_block;
    bool valid_row = row < rows;
    float sum = 0.0f;
    if (valid_row) {
        int row_tile = row >> 3;
        int row_in_tile = row & 7;
        int row_byte_offset = row_in_tile * 34;
        for (int group = warp_in_row; group < col_groups; group += warps_per_row) {
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
            const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
            uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
            float scale = half_bits_to_float_device_qfast(scale_bits);

            uint8_t packed0 = row_ptr[2 + lane / 2];
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            int c0 = group * 64 + lane;
            if (c0 < cols) {
                sum += (static_cast<float>(q0) * scale) * x[c0];
            }

            int within1 = lane + 32;
            uint8_t packed1 = row_ptr[2 + within1 / 2];
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            int c1 = group * 64 + within1;
            if (c1 < cols) {
                sum += (static_cast<float>(q1) * scale) * x[c1];
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    __shared__ float row_partials[16];
    if (lane == 0) row_partials[warp_idx] = sum;
    __syncthreads();

    if (warp_in_row == 0) {
        float total = (lane < warps_per_row) ? row_partials[row_in_block * warps_per_row + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
        if (lane == 0 && valid_row) out[row] = total;
    }
}

__global__ void qfast_int4_tile8x64_gemv_splitk_partial_kernel(
    const uint8_t* packed,
    const float* x,
    float* partials,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group,
    int split_k
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int part = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows || part >= split_k) return;

    int groups_per_part = (col_groups + split_k - 1) / split_k;
    int group_begin = part * groups_per_part;
    int group_end = group_begin + groups_per_part;
    if (group_end > col_groups) group_end = col_groups;

    float sum = 0.0f;
    int row_in_tile = row - row_tile * 8;
    for (int group = group_begin; group < group_end; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        partials[static_cast<int64_t>(part) * rows + row] = sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_splitk_reduce_kernel(
    const float* partials,
    float* out,
    int rows,
    int split_k
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    float sum = 0.0f;
    for (int part = lane; part < split_k; part += 32) {
        sum += partials[static_cast<int64_t>(part) * rows + row];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) out[row] = sum;
}

__global__ void qfast_int4_tile8x64_gemv_residual_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * load_f32_ro_qfast(x + c0);
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * load_f32_ro_qfast(x + c1);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[row] = load_f32_ro_qfast(residual + row) + sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_residual_notail_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;

    int row_byte_offset = warp * 34;
    int64_t group_stride = static_cast<int64_t>(tiles_per_group) * 272;
    const uint8_t* row_ptr = packed + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const float* x0_ptr = x + lane;
    const float* x1_ptr = x + lane + 32;
    float sum = 0.0f;
#pragma unroll 8
    for (int group = 0; group < col_groups; ++group) {
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        sum += (static_cast<float>(q0) * scale) * load_f32_ro_qfast(x0_ptr);

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        sum += (static_cast<float>(q1) * scale) * load_f32_ro_qfast(x1_ptr);

        row_ptr += group_stride;
        x0_ptr += 64;
        x1_ptr += 64;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[row] = load_f32_ro_qfast(residual + row) + sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_batch_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row >= rows) return;

    const float* token_x = x + static_cast<int64_t>(token) * cols;
    float* token_out = out + static_cast<int64_t>(token) * rows;
    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * load_f32_ro_qfast(token_x + c0);
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * load_f32_ro_qfast(token_x + c1);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        token_out[row] = sum;
    }
}

__global__ void qfast_int4_tile8x64_gemv_batch4_kernel(
    const uint8_t* packed,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token_base = blockIdx.y * 4;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows || token_base >= batch) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    int row_in_tile = row - row_tile * 8;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float w0 = static_cast<float>(q0) * scale;
            if (token_base + 0 < batch) sum0 += w0 * x[static_cast<int64_t>(token_base + 0) * cols + c0];
            if (token_base + 1 < batch) sum1 += w0 * x[static_cast<int64_t>(token_base + 1) * cols + c0];
            if (token_base + 2 < batch) sum2 += w0 * x[static_cast<int64_t>(token_base + 2) * cols + c0];
            if (token_base + 3 < batch) sum3 += w0 * x[static_cast<int64_t>(token_base + 3) * cols + c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float w1 = static_cast<float>(q1) * scale;
            if (token_base + 0 < batch) sum0 += w1 * x[static_cast<int64_t>(token_base + 0) * cols + c1];
            if (token_base + 1 < batch) sum1 += w1 * x[static_cast<int64_t>(token_base + 1) * cols + c1];
            if (token_base + 2 < batch) sum2 += w1 * x[static_cast<int64_t>(token_base + 2) * cols + c1];
            if (token_base + 3 < batch) sum3 += w1 * x[static_cast<int64_t>(token_base + 3) * cols + c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffff, sum1, offset);
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
        sum3 += __shfl_down_sync(0xffffffff, sum3, offset);
    }
    if (lane == 0) {
        if (token_base + 0 < batch) out[static_cast<int64_t>(token_base + 0) * rows + row] = sum0;
        if (token_base + 1 < batch) out[static_cast<int64_t>(token_base + 1) * rows + row] = sum1;
        if (token_base + 2 < batch) out[static_cast<int64_t>(token_base + 2) * rows + row] = sum2;
        if (token_base + 3 < batch) out[static_cast<int64_t>(token_base + 3) * rows + row] = sum3;
    }
}

__global__ void qfast_int4_tile8x64_gemv_batch8_kernel(
    const uint8_t* packed,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token_base = blockIdx.y * 8;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows || token_base >= batch) return;

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int row_in_tile = row - row_tile * 8;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        uint16_t scale_bits = static_cast<uint16_t>(load_u8_ro_qfast(row_ptr)) |
                              (static_cast<uint16_t>(load_u8_ro_qfast(row_ptr + 1)) << 8);
        float scale = half_bits_to_float_device_qfast(scale_bits);

        uint8_t packed0 = load_u8_ro_qfast(row_ptr + 2 + lane / 2);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float w0 = static_cast<float>(q0) * scale;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) sums[t] += w0 * x[static_cast<int64_t>(token_base + t) * cols + c0];
            }
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_u8_ro_qfast(row_ptr + 2 + within1 / 2);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float w1 = static_cast<float>(q1) * scale;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) sums[t] += w1 * x[static_cast<int64_t>(token_base + t) * cols + c1];
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) sums[t] += __shfl_down_sync(0xffffffff, sums[t], offset);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (token_base + t < batch) out[static_cast<int64_t>(token_base + t) * rows + row] = sums[t];
        }
    }
}

__global__ void qfast_int4_tile8x64_tilemax_kernel(
    const uint8_t* packed,
    const float* x,
    float* block_values,
    int* block_indices,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    __shared__ float tile_values[8];
    __shared__ int tile_indices[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    float sum = -INFINITY;
    if (warp < 8 && row < rows) {
        sum = 0.0f;
        int row_in_tile = row - row_tile * 8;
        int row_byte_offset = row_in_tile * 34;
        for (int group = 0; group < col_groups; ++group) {
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
            const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
            uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
            float scale = half_bits_to_float_device_qfast(scale_bits);

            uint8_t packed0 = row_ptr[2 + lane / 2];
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            int c0 = group * 64 + lane;
            if (c0 < cols) {
                sum += (static_cast<float>(q0) * scale) * x[c0];
            }

            int within1 = lane + 32;
            uint8_t packed1 = row_ptr[2 + within1 / 2];
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            int c1 = group * 64 + within1;
            if (c1 < cols) {
                sum += (static_cast<float>(q1) * scale) * x[c1];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
    }
    if (lane == 0 && warp < 8) {
        tile_values[warp] = sum;
        tile_indices[warp] = row;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = tile_values[0];
        int best_index = tile_indices[0];
        for (int i = 1; i < 8; ++i) {
            if (tile_values[i] > best) {
                best = tile_values[i];
                best_index = tile_indices[i];
            }
        }
        block_values[row_tile] = best;
        block_indices[row_tile] = best_index;
    }
}

__global__ void qfast_int4_tile8x64_tilemax_2560_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ block_values,
    int* __restrict__ block_indices,
    int rows,
    int tiles_per_group
) {
    __shared__ float tile_values[8];
    __shared__ int tile_indices[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    float sum = -INFINITY;
    if (warp < 8 && row < rows) {
        sum = 0.0f;
        int row_byte_offset = warp * 34;
        #pragma unroll
        for (int group = 0; group < 40; ++group) {
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
            const uint8_t* row_ptr = packed + tile_offset + row_byte_offset;
            uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) |
                                  (static_cast<uint16_t>(row_ptr[1]) << 8);
            float scale = half_bits_to_float_device_qfast(scale_bits);

            uint8_t packed0 = row_ptr[2 + lane / 2];
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            int c0 = group * 64 + lane;
            sum += (static_cast<float>(q0) * scale) * x[c0];

            int within1 = lane + 32;
            uint8_t packed1 = row_ptr[2 + within1 / 2];
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            int c1 = group * 64 + within1;
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
    }
    if (lane == 0 && warp < 8) {
        tile_values[warp] = sum;
        tile_indices[warp] = row;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = tile_values[0];
        int best_index = tile_indices[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (tile_values[i] > best) {
                best = tile_values[i];
                best_index = tile_indices[i];
            }
        }
        block_values[row_tile] = best;
        block_indices[row_tile] = best_index;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_kernel(
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ packed_b,
    const float* __restrict__ x,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    float sum_a = 0.0f;
    float sum_b = 0.0f;
    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_a = packed_a + tile_offset + row_byte_offset;
        const uint8_t* row_b = packed_b + tile_offset + row_byte_offset;
        uint16_t scale_bits_a = static_cast<uint16_t>(load_u8_ro_qfast(row_a)) |
                                (static_cast<uint16_t>(load_u8_ro_qfast(row_a + 1)) << 8);
        uint16_t scale_bits_b = static_cast<uint16_t>(load_u8_ro_qfast(row_b)) |
                                (static_cast<uint16_t>(load_u8_ro_qfast(row_b + 1)) << 8);
        float scale_a = half_bits_to_float_device_qfast(scale_bits_a);
        float scale_b = half_bits_to_float_device_qfast(scale_bits_b);

        uint8_t packed_a0 = load_u8_ro_qfast(row_a + 2 + lane / 2);
        uint8_t packed_b0 = load_u8_ro_qfast(row_b + 2 + lane / 2);
        int qa0 = int4_unpack_signed_qfast(packed_a0, (lane & 1) != 0);
        int qb0 = int4_unpack_signed_qfast(packed_b0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float xv0 = load_f32_ro_qfast(x + c0);
            sum_a += (static_cast<float>(qa0) * scale_a) * xv0;
            sum_b += (static_cast<float>(qb0) * scale_b) * xv0;
        }

        int within1 = lane + 32;
        uint8_t packed_a1 = load_u8_ro_qfast(row_a + 2 + within1 / 2);
        uint8_t packed_b1 = load_u8_ro_qfast(row_b + 2 + within1 / 2);
        int qa1 = int4_unpack_signed_qfast(packed_a1, (within1 & 1) != 0);
        int qb1 = int4_unpack_signed_qfast(packed_b1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float xv1 = load_f32_ro_qfast(x + c1);
            sum_a += (static_cast<float>(qa1) * scale_a) * xv1;
            sum_b += (static_cast<float>(qb1) * scale_b) * xv1;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_a += __shfl_down_sync(0xffffffff, sum_a, offset);
        sum_b += __shfl_down_sync(0xffffffff, sum_b, offset);
    }
    if (lane == 0) {
        out_a[row] = sum_a;
        out_b[row] = sum_b;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_batch_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row >= rows) return;

    const float* token_x = x + static_cast<int64_t>(token) * cols;
    float* token_out_a = out_a + static_cast<int64_t>(token) * rows;
    float* token_out_b = out_b + static_cast<int64_t>(token) * rows;
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_a = packed_a + tile_offset + row_byte_offset;
        const uint8_t* row_b = packed_b + tile_offset + row_byte_offset;
        uint16_t scale_bits_a = static_cast<uint16_t>(row_a[0]) | (static_cast<uint16_t>(row_a[1]) << 8);
        uint16_t scale_bits_b = static_cast<uint16_t>(row_b[0]) | (static_cast<uint16_t>(row_b[1]) << 8);
        float scale_a = half_bits_to_float_device_qfast(scale_bits_a);
        float scale_b = half_bits_to_float_device_qfast(scale_bits_b);

        uint8_t packed_a0 = row_a[2 + lane / 2];
        uint8_t packed_b0 = row_b[2 + lane / 2];
        int qa0 = int4_unpack_signed_qfast(packed_a0, (lane & 1) != 0);
        int qb0 = int4_unpack_signed_qfast(packed_b0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float xv0 = token_x[c0];
            sum_a += (static_cast<float>(qa0) * scale_a) * xv0;
            sum_b += (static_cast<float>(qb0) * scale_b) * xv0;
        }

        int within1 = lane + 32;
        uint8_t packed_a1 = row_a[2 + within1 / 2];
        uint8_t packed_b1 = row_b[2 + within1 / 2];
        int qa1 = int4_unpack_signed_qfast(packed_a1, (within1 & 1) != 0);
        int qb1 = int4_unpack_signed_qfast(packed_b1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float xv1 = token_x[c1];
            sum_a += (static_cast<float>(qa1) * scale_a) * xv1;
            sum_b += (static_cast<float>(qb1) * scale_b) * xv1;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_a += __shfl_down_sync(0xffffffff, sum_a, offset);
        sum_b += __shfl_down_sync(0xffffffff, sum_b, offset);
    }
    if (lane == 0) {
        token_out_a[row] = sum_a;
        token_out_b[row] = sum_b;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_kernel(
    const uint8_t* __restrict__ packed_gate,
    const uint8_t* __restrict__ packed_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int row_in_tile = row - row_tile * 8;
    int row_byte_offset = row_in_tile * 34;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_gate = packed_gate + tile_offset + row_byte_offset;
        const uint8_t* row_up = packed_up + tile_offset + row_byte_offset;
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float xv0 = load_f32_ro_qfast(x + c0);
            gate_sum += (static_cast<float>(qg0) * scale_gate) * xv0;
            up_sum += (static_cast<float>(qu0) * scale_up) * xv0;
        }

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float xv1 = load_f32_ro_qfast(x + c1);
            gate_sum += (static_cast<float>(qg1) * scale_gate) * xv1;
            up_sum += (static_cast<float>(qu1) * scale_up) * xv1;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, offset);
    }
    if (lane == 0) {
        out[row] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_notail_kernel(
    const uint8_t* __restrict__ packed_gate,
    const uint8_t* __restrict__ packed_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int row_byte_offset = warp * 34;
    int64_t group_stride = static_cast<int64_t>(tiles_per_group) * 272;
    const uint8_t* row_gate = packed_gate + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const uint8_t* row_up = packed_up + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const float* x0_ptr = x + lane;
    const float* x1_ptr = x + lane + 32;
#pragma unroll 4
    for (int group = 0; group < col_groups; ++group) {
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        float xv0 = load_f32_ro_qfast(x0_ptr);
        gate_sum += (static_cast<float>(qg0) * scale_gate) * xv0;
        up_sum += (static_cast<float>(qu0) * scale_up) * xv0;

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        float xv1 = load_f32_ro_qfast(x1_ptr);
        gate_sum += (static_cast<float>(qg1) * scale_gate) * xv1;
        up_sum += (static_cast<float>(qu1) * scale_up) * xv1;

        row_gate += group_stride;
        row_up += group_stride;
        x0_ptr += 64;
        x1_ptr += 64;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, offset);
    }
    if (lane == 0) {
        out[row] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_fast_silu_notail_kernel(
    const uint8_t* __restrict__ packed_gate,
    const uint8_t* __restrict__ packed_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int row_byte_offset = warp * 34;
    int64_t group_stride = static_cast<int64_t>(tiles_per_group) * 272;
    const uint8_t* row_gate = packed_gate + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const uint8_t* row_up = packed_up + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const float* x0_ptr = x + lane;
    const float* x1_ptr = x + lane + 32;
#pragma unroll 4
    for (int group = 0; group < col_groups; ++group) {
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        float xv0 = load_f32_ro_qfast(x0_ptr);
        gate_sum += (static_cast<float>(qg0) * scale_gate) * xv0;
        up_sum += (static_cast<float>(qu0) * scale_up) * xv0;

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        float xv1 = load_f32_ro_qfast(x1_ptr);
        gate_sum += (static_cast<float>(qg1) * scale_gate) * xv1;
        up_sum += (static_cast<float>(qu1) * scale_up) * xv1;

        row_gate += group_stride;
        row_up += group_stride;
        x0_ptr += 64;
        x1_ptr += 64;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, offset);
    }
    if (lane == 0) {
        out[row] = (gate_sum / (1.0f + __expf(-gate_sum))) * up_sum;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_notail_sharedx_kernel(
    const uint8_t* __restrict__ packed_gate,
    const uint8_t* __restrict__ packed_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int col_groups,
    int tiles_per_group
) {
    __shared__ float x_shared[64];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int row = row_tile * 8 + warp;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int row_byte_offset = warp * 34;
    int64_t group_stride = static_cast<int64_t>(tiles_per_group) * 272;
    const uint8_t* row_gate = packed_gate + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const uint8_t* row_up = packed_up + static_cast<int64_t>(row_tile) * 272 + row_byte_offset;
    const float* x_group = x;
#pragma unroll 4
    for (int group = 0; group < col_groups; ++group) {
        if (threadIdx.x < 64) {
            x_shared[threadIdx.x] = load_f32_ro_qfast(x_group + threadIdx.x);
        }
        __syncthreads();

        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        float xv0 = x_shared[lane];
        gate_sum += (static_cast<float>(qg0) * scale_gate) * xv0;
        up_sum += (static_cast<float>(qu0) * scale_up) * xv0;

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        float xv1 = x_shared[within1];
        gate_sum += (static_cast<float>(qg1) * scale_gate) * xv1;
        up_sum += (static_cast<float>(qu1) * scale_up) * xv1;

        __syncthreads();
        row_gate += group_stride;
        row_up += group_stride;
        x_group += 64;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, offset);
    }
    if (lane == 0) {
        out[row] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_batch_kernel(
    const uint8_t* packed_gate,
    const uint8_t* packed_up,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row >= rows) return;

    const float* token_x = x + static_cast<int64_t>(token) * cols;
    float* token_out = out + static_cast<int64_t>(token) * rows;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int row_in_tile = row - row_tile * 8;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_gate = packed_gate + tile_offset + row_in_tile * 34;
        const uint8_t* row_up = packed_up + tile_offset + row_in_tile * 34;
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float xv = token_x[c0];
            gate_sum += (static_cast<float>(qg0) * scale_gate) * xv;
            up_sum += (static_cast<float>(qu0) * scale_up) * xv;
        }

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float xv = token_x[c1];
            gate_sum += (static_cast<float>(qg1) * scale_gate) * xv;
            up_sum += (static_cast<float>(qu1) * scale_up) * xv;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, offset);
    }
    if (lane == 0) {
        token_out[row] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_batch4_kernel(
    const uint8_t* packed_gate,
    const uint8_t* packed_up,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token_base = blockIdx.y * 4;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows || token_base >= batch) return;

    float gate0 = 0.0f, gate1 = 0.0f, gate2 = 0.0f, gate3 = 0.0f;
    float up0 = 0.0f, up1 = 0.0f, up2 = 0.0f, up3 = 0.0f;
    int row_in_tile = row - row_tile * 8;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_gate = packed_gate + tile_offset + row_in_tile * 34;
        const uint8_t* row_up = packed_up + tile_offset + row_in_tile * 34;
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float wg = static_cast<float>(qg0) * scale_gate;
            float wu = static_cast<float>(qu0) * scale_up;
            if (token_base + 0 < batch) { float xv = x[static_cast<int64_t>(token_base + 0) * cols + c0]; gate0 += wg * xv; up0 += wu * xv; }
            if (token_base + 1 < batch) { float xv = x[static_cast<int64_t>(token_base + 1) * cols + c0]; gate1 += wg * xv; up1 += wu * xv; }
            if (token_base + 2 < batch) { float xv = x[static_cast<int64_t>(token_base + 2) * cols + c0]; gate2 += wg * xv; up2 += wu * xv; }
            if (token_base + 3 < batch) { float xv = x[static_cast<int64_t>(token_base + 3) * cols + c0]; gate3 += wg * xv; up3 += wu * xv; }
        }

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float wg = static_cast<float>(qg1) * scale_gate;
            float wu = static_cast<float>(qu1) * scale_up;
            if (token_base + 0 < batch) { float xv = x[static_cast<int64_t>(token_base + 0) * cols + c1]; gate0 += wg * xv; up0 += wu * xv; }
            if (token_base + 1 < batch) { float xv = x[static_cast<int64_t>(token_base + 1) * cols + c1]; gate1 += wg * xv; up1 += wu * xv; }
            if (token_base + 2 < batch) { float xv = x[static_cast<int64_t>(token_base + 2) * cols + c1]; gate2 += wg * xv; up2 += wu * xv; }
            if (token_base + 3 < batch) { float xv = x[static_cast<int64_t>(token_base + 3) * cols + c1]; gate3 += wg * xv; up3 += wu * xv; }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate0 += __shfl_down_sync(0xffffffff, gate0, offset);
        gate1 += __shfl_down_sync(0xffffffff, gate1, offset);
        gate2 += __shfl_down_sync(0xffffffff, gate2, offset);
        gate3 += __shfl_down_sync(0xffffffff, gate3, offset);
        up0 += __shfl_down_sync(0xffffffff, up0, offset);
        up1 += __shfl_down_sync(0xffffffff, up1, offset);
        up2 += __shfl_down_sync(0xffffffff, up2, offset);
        up3 += __shfl_down_sync(0xffffffff, up3, offset);
    }
    if (lane == 0) {
        if (token_base + 0 < batch) out[static_cast<int64_t>(token_base + 0) * rows + row] = (gate0 / (1.0f + expf(-gate0))) * up0;
        if (token_base + 1 < batch) out[static_cast<int64_t>(token_base + 1) * rows + row] = (gate1 / (1.0f + expf(-gate1))) * up1;
        if (token_base + 2 < batch) out[static_cast<int64_t>(token_base + 2) * rows + row] = (gate2 / (1.0f + expf(-gate2))) * up2;
        if (token_base + 3 < batch) out[static_cast<int64_t>(token_base + 3) * rows + row] = (gate3 / (1.0f + expf(-gate3))) * up3;
    }
}

__global__ void qfast_int4_tile8x64_dual_gemv_silu_batch8_kernel(
    const uint8_t* packed_gate,
    const uint8_t* packed_up,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token_base = blockIdx.y * 8;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows || token_base >= batch) return;

    float gate[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float up[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int row_in_tile = row - row_tile * 8;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_gate = packed_gate + tile_offset + row_in_tile * 34;
        const uint8_t* row_up = packed_up + tile_offset + row_in_tile * 34;
        float scale_gate = load_row_scale_ro_qfast(row_gate, lane);
        float scale_up = load_row_scale_ro_qfast(row_up, lane);

        uint8_t packed_gate0 = load_i4_pair_byte_ro_qfast(row_gate, lane / 2, lane);
        uint8_t packed_up0 = load_i4_pair_byte_ro_qfast(row_up, lane / 2, lane);
        int qg0 = int4_unpack_signed_qfast(packed_gate0, (lane & 1) != 0);
        int qu0 = int4_unpack_signed_qfast(packed_up0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float wg = static_cast<float>(qg0) * scale_gate;
            float wu = static_cast<float>(qu0) * scale_up;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) {
                    float xv = x[static_cast<int64_t>(token_base + t) * cols + c0];
                    gate[t] += wg * xv;
                    up[t] += wu * xv;
                }
            }
        }

        int within1 = lane + 32;
        uint8_t packed_gate1 = load_i4_pair_byte_ro_qfast(row_gate, within1 / 2, lane);
        uint8_t packed_up1 = load_i4_pair_byte_ro_qfast(row_up, within1 / 2, lane);
        int qg1 = int4_unpack_signed_qfast(packed_gate1, (within1 & 1) != 0);
        int qu1 = int4_unpack_signed_qfast(packed_up1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float wg = static_cast<float>(qg1) * scale_gate;
            float wu = static_cast<float>(qu1) * scale_up;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) {
                    float xv = x[static_cast<int64_t>(token_base + t) * cols + c1];
                    gate[t] += wg * xv;
                    up[t] += wu * xv;
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            gate[t] += __shfl_down_sync(0xffffffff, gate[t], offset);
            up[t] += __shfl_down_sync(0xffffffff, up[t], offset);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (token_base + t < batch) {
                float g = gate[t];
                out[static_cast<int64_t>(token_base + t) * rows + row] = (g / (1.0f + expf(-g))) * up[t];
            }
        }
    }
}

__global__ void qfast_int4_tile8x64_two_gemv_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int rows_a,
    int rows_b,
    int cols,
    int col_groups,
    int tiles_a,
    int tiles_b
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    bool use_a = global_tile < tiles_a;
    int row_tile = use_a ? global_tile : global_tile - tiles_a;
    int rows = use_a ? rows_a : rows_b;
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    const uint8_t* packed = use_a ? packed_a : packed_b;
    float* out = use_a ? out_a : out_b;
    int tiles_per_group = use_a ? tiles_a : tiles_b;
    int row_in_tile = row - row_tile * 8;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        float scale = load_row_scale_ro_qfast(row_ptr, lane);

        uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) out[row] = sum;
}

__global__ void qfast_int4_tile8x64_two_gemv_batch_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int batch,
    int rows_a,
    int rows_b,
    int cols,
    int col_groups,
    int tiles_a,
    int tiles_b
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    int token = blockIdx.y;
    bool use_a = global_tile < tiles_a;
    int row_tile = use_a ? global_tile : global_tile - tiles_a;
    int rows = use_a ? rows_a : rows_b;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row >= rows) return;

    const uint8_t* packed = use_a ? packed_a : packed_b;
    float* out = (use_a ? out_a : out_b) + static_cast<int64_t>(token) * rows;
    const float* token_x = x + static_cast<int64_t>(token) * cols;
    int tiles_per_group = use_a ? tiles_a : tiles_b;
    int row_in_tile = row - row_tile * 8;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        float scale = load_row_scale_ro_qfast(row_ptr, lane);

        uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * token_x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * token_x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) out[row] = sum;
}

__global__ void qfast_int4_tile8x64_two_gemv_batch4_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int batch,
    int rows_a,
    int rows_b,
    int cols,
    int col_groups,
    int tiles_a,
    int tiles_b
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    int token_base = blockIdx.y * 4;
    bool use_a = global_tile < tiles_a;
    int row_tile = use_a ? global_tile : global_tile - tiles_a;
    int rows = use_a ? rows_a : rows_b;
    int row = row_tile * 8 + warp;
    if (token_base >= batch || warp >= 8 || row >= rows) return;

    const uint8_t* packed = use_a ? packed_a : packed_b;
    float* out = use_a ? out_a : out_b;
    int tiles_per_group = use_a ? tiles_a : tiles_b;
    int row_in_tile = row - row_tile * 8;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        float scale = load_row_scale_ro_qfast(row_ptr, lane);

        uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float w0 = static_cast<float>(q0) * scale;
            if (token_base + 0 < batch) sum0 += w0 * x[static_cast<int64_t>(token_base + 0) * cols + c0];
            if (token_base + 1 < batch) sum1 += w0 * x[static_cast<int64_t>(token_base + 1) * cols + c0];
            if (token_base + 2 < batch) sum2 += w0 * x[static_cast<int64_t>(token_base + 2) * cols + c0];
            if (token_base + 3 < batch) sum3 += w0 * x[static_cast<int64_t>(token_base + 3) * cols + c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float w1 = static_cast<float>(q1) * scale;
            if (token_base + 0 < batch) sum0 += w1 * x[static_cast<int64_t>(token_base + 0) * cols + c1];
            if (token_base + 1 < batch) sum1 += w1 * x[static_cast<int64_t>(token_base + 1) * cols + c1];
            if (token_base + 2 < batch) sum2 += w1 * x[static_cast<int64_t>(token_base + 2) * cols + c1];
            if (token_base + 3 < batch) sum3 += w1 * x[static_cast<int64_t>(token_base + 3) * cols + c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffff, sum1, offset);
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
        sum3 += __shfl_down_sync(0xffffffff, sum3, offset);
    }
    if (lane == 0) {
        if (token_base + 0 < batch) out[static_cast<int64_t>(token_base + 0) * rows + row] = sum0;
        if (token_base + 1 < batch) out[static_cast<int64_t>(token_base + 1) * rows + row] = sum1;
        if (token_base + 2 < batch) out[static_cast<int64_t>(token_base + 2) * rows + row] = sum2;
        if (token_base + 3 < batch) out[static_cast<int64_t>(token_base + 3) * rows + row] = sum3;
    }
}

__global__ void qfast_int4_tile8x64_two_gemv_batch8_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int batch,
    int rows_a,
    int rows_b,
    int cols,
    int col_groups,
    int tiles_a,
    int tiles_b
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    int token_base = blockIdx.y * 8;
    bool use_a = global_tile < tiles_a;
    int row_tile = use_a ? global_tile : global_tile - tiles_a;
    int rows = use_a ? rows_a : rows_b;
    int row = row_tile * 8 + warp;
    if (token_base >= batch || warp >= 8 || row >= rows) return;

    const uint8_t* packed = use_a ? packed_a : packed_b;
    float* out = use_a ? out_a : out_b;
    int tiles_per_group = use_a ? tiles_a : tiles_b;
    int row_in_tile = row - row_tile * 8;
    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        float scale = load_row_scale_ro_qfast(row_ptr, lane);

        uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            float w0 = static_cast<float>(q0) * scale;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) sums[t] += w0 * x[static_cast<int64_t>(token_base + t) * cols + c0];
            }
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            float w1 = static_cast<float>(q1) * scale;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (token_base + t < batch) sums[t] += w1 * x[static_cast<int64_t>(token_base + t) * cols + c1];
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) sums[t] += __shfl_down_sync(0xffffffff, sums[t], offset);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (token_base + t < batch) out[static_cast<int64_t>(token_base + t) * rows + row] = sums[t];
        }
    }
}

__global__ void qfast_int4_tile8x64_qkv_z_grouped_batch_kernel(
    const uint8_t* packed_qkv,
    const uint8_t* packed_z,
    const float* x,
    float* out_qkv,
    float* out_z,
    int batch,
    int rows_qkv,
    int rows_z,
    int cols,
    int col_groups,
    int tiles_qkv,
    int tiles_z,
    int tiles_grouped
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row_tile >= tiles_grouped) return;

    bool valid_qkv = row_tile < tiles_qkv && row < rows_qkv;
    bool valid_z = row_tile < tiles_z && row < rows_z;
    if (!valid_qkv && !valid_z) return;

    const float* token_x = x + static_cast<int64_t>(token) * cols;
    int row_in_tile = warp;
    float sum_qkv = 0.0f;
    float sum_z = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int c0 = group * 64 + lane;
        int c1 = group * 64 + lane + 32;
        float x0 = c0 < cols ? token_x[c0] : 0.0f;
        float x1 = c1 < cols ? token_x[c1] : 0.0f;

        if (valid_qkv) {
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_qkv + row_tile) * 272;
            const uint8_t* row_ptr = packed_qkv + tile_offset + row_in_tile * 34;
            float scale = load_row_scale_ro_qfast(row_ptr, lane);
            uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            sum_qkv += (static_cast<float>(q0) * scale) * x0;
            int within1 = lane + 32;
            uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            sum_qkv += (static_cast<float>(q1) * scale) * x1;
        }

        if (valid_z) {
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_z + row_tile) * 272;
            const uint8_t* row_ptr = packed_z + tile_offset + row_in_tile * 34;
            float scale = load_row_scale_ro_qfast(row_ptr, lane);
            uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            sum_z += (static_cast<float>(q0) * scale) * x0;
            int within1 = lane + 32;
            uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            sum_z += (static_cast<float>(q1) * scale) * x1;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_qkv += __shfl_down_sync(0xffffffff, sum_qkv, offset);
        sum_z += __shfl_down_sync(0xffffffff, sum_z, offset);
    }
    if (lane == 0) {
        if (valid_qkv) out_qkv[static_cast<int64_t>(token) * rows_qkv + row] = sum_qkv;
        if (valid_z) out_z[static_cast<int64_t>(token) * rows_z + row] = sum_z;
    }
}

__global__ void qfast_int4_tile8x64_qkv_z_interleaved_batch_kernel(
    const uint8_t* grouped_qkv_z,
    const float* x,
    float* out_qkv,
    float* out_z,
    int batch,
    int rows_qkv,
    int rows_z,
    int cols,
    int col_groups,
    int tiles_qkv,
    int tiles_z,
    int tiles_grouped
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_tile = blockIdx.x;
    int token = blockIdx.y;
    int row = row_tile * 8 + warp;
    if (token >= batch || warp >= 8 || row_tile >= tiles_grouped) return;

    bool valid_qkv = row_tile < tiles_qkv && row < rows_qkv;
    bool valid_z = row_tile < tiles_z && row < rows_z;
    if (!valid_qkv && !valid_z) return;

    const float* token_x = x + static_cast<int64_t>(token) * cols;
    int row_in_tile = warp;
    float sum_qkv = 0.0f;
    float sum_z = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        const uint8_t* slot = grouped_qkv_z + (static_cast<int64_t>(group) * tiles_grouped + row_tile) * 544;
        int c0 = group * 64 + lane;
        int c1 = group * 64 + lane + 32;
        float x0 = c0 < cols ? token_x[c0] : 0.0f;
        float x1 = c1 < cols ? token_x[c1] : 0.0f;

        if (valid_qkv) {
            const uint8_t* row_ptr = slot + row_in_tile * 34;
            float scale = load_row_scale_ro_qfast(row_ptr, lane);
            uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            sum_qkv += (static_cast<float>(q0) * scale) * x0;
            int within1 = lane + 32;
            uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            sum_qkv += (static_cast<float>(q1) * scale) * x1;
        }

        if (valid_z) {
            const uint8_t* row_ptr = slot + 272 + row_in_tile * 34;
            float scale = load_row_scale_ro_qfast(row_ptr, lane);
            uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
            int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
            sum_z += (static_cast<float>(q0) * scale) * x0;
            int within1 = lane + 32;
            uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
            int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
            sum_z += (static_cast<float>(q1) * scale) * x1;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_qkv += __shfl_down_sync(0xffffffff, sum_qkv, offset);
        sum_z += __shfl_down_sync(0xffffffff, sum_z, offset);
    }
    if (lane == 0) {
        if (valid_qkv) out_qkv[static_cast<int64_t>(token) * rows_qkv + row] = sum_qkv;
        if (valid_z) out_z[static_cast<int64_t>(token) * rows_z + row] = sum_z;
    }
}

__global__ void qfast_int4_tile8x64_qkv_z_ab_grouped_kernel(
    const uint8_t* packed_qkv,
    const uint8_t* packed_z,
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    int rows_qkv,
    int rows_z,
    int rows_heads,
    int cols,
    int col_groups,
    int tiles_qkv,
    int tiles_z,
    int tiles_heads,
    int tiles_grouped
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    if (warp >= 8) return;

    if (global_tile < tiles_grouped) {
        int row_tile = global_tile;
        int row = row_tile * 8 + warp;
        bool valid_qkv = row_tile < tiles_qkv && row < rows_qkv;
        bool valid_z = row_tile < tiles_z && row < rows_z;
        if (!valid_qkv && !valid_z) return;

        int row_in_tile = warp;
        float sum_qkv = 0.0f;
        float sum_z = 0.0f;
        for (int group = 0; group < col_groups; ++group) {
            int c0 = group * 64 + lane;
            int c1 = group * 64 + lane + 32;
            float x0 = c0 < cols ? x[c0] : 0.0f;
            float x1 = c1 < cols ? x[c1] : 0.0f;

            if (valid_qkv) {
                int64_t tile_offset = (static_cast<int64_t>(group) * tiles_qkv + row_tile) * 272;
                const uint8_t* row_ptr = packed_qkv + tile_offset + row_in_tile * 34;
                accumulate_tile8x64_pair_qfast(row_ptr, lane, x0, x1, &sum_qkv);
            }
            if (valid_z) {
                int64_t tile_offset = (static_cast<int64_t>(group) * tiles_z + row_tile) * 272;
                const uint8_t* row_ptr = packed_z + tile_offset + row_in_tile * 34;
                accumulate_tile8x64_pair_qfast(row_ptr, lane, x0, x1, &sum_z);
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_qkv += __shfl_down_sync(0xffffffff, sum_qkv, offset);
            sum_z += __shfl_down_sync(0xffffffff, sum_z, offset);
        }
        if (lane == 0) {
            if (valid_qkv) out_qkv[row] = sum_qkv;
            if (valid_z) out_z[row] = sum_z;
        }
        return;
    }

    int row_tile = global_tile - tiles_grouped;
    if (row_tile >= tiles_heads) return;
    int row = row_tile * 8 + warp;
    if (row >= rows_heads) return;

    int row_in_tile = warp;
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int c0 = group * 64 + lane;
        int c1 = group * 64 + lane + 32;
        float x0 = c0 < cols ? x[c0] : 0.0f;
        float x1 = c1 < cols ? x[c1] : 0.0f;
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_heads + row_tile) * 272;
        const uint8_t* row_a = packed_a + tile_offset + row_in_tile * 34;
        const uint8_t* row_b = packed_b + tile_offset + row_in_tile * 34;
        accumulate_tile8x64_pair_qfast(row_a, lane, x0, x1, &sum_a);
        accumulate_tile8x64_pair_qfast(row_b, lane, x0, x1, &sum_b);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_a += __shfl_down_sync(0xffffffff, sum_a, offset);
        sum_b += __shfl_down_sync(0xffffffff, sum_b, offset);
    }
    if (lane == 0) {
        out_a[row] = sum_a;
        out_b[row] = sum_b;
    }
}

__global__ void qfast_int4_tile8x64_qkv_z_interleaved_ab_kernel(
    const uint8_t* grouped_qkv_z,
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    int rows_qkv,
    int rows_z,
    int rows_heads,
    int cols,
    int col_groups,
    int tiles_qkv,
    int tiles_z,
    int tiles_heads,
    int tiles_grouped
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    if (warp >= 8) return;

    if (global_tile < tiles_grouped) {
        int row_tile = global_tile;
        int row = row_tile * 8 + warp;
        bool valid_qkv = row_tile < tiles_qkv && row < rows_qkv;
        bool valid_z = row_tile < tiles_z && row < rows_z;
        if (!valid_qkv && !valid_z) return;

        int row_in_tile = warp;
        float sum_qkv = 0.0f;
        float sum_z = 0.0f;
        for (int group = 0; group < col_groups; ++group) {
            const uint8_t* slot = grouped_qkv_z + (static_cast<int64_t>(group) * tiles_grouped + row_tile) * 544;
            int c0 = group * 64 + lane;
            int c1 = group * 64 + lane + 32;
            float x0 = c0 < cols ? x[c0] : 0.0f;
            float x1 = c1 < cols ? x[c1] : 0.0f;

            if (valid_qkv) {
                const uint8_t* row_ptr = slot + row_in_tile * 34;
                accumulate_tile8x64_pair_qfast(row_ptr, lane, x0, x1, &sum_qkv);
            }
            if (valid_z) {
                const uint8_t* row_ptr = slot + 272 + row_in_tile * 34;
                accumulate_tile8x64_pair_qfast(row_ptr, lane, x0, x1, &sum_z);
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_qkv += __shfl_down_sync(0xffffffff, sum_qkv, offset);
            sum_z += __shfl_down_sync(0xffffffff, sum_z, offset);
        }
        if (lane == 0) {
            if (valid_qkv) out_qkv[row] = sum_qkv;
            if (valid_z) out_z[row] = sum_z;
        }
        return;
    }

    int row_tile = global_tile - tiles_grouped;
    if (row_tile >= tiles_heads) return;
    int row = row_tile * 8 + warp;
    if (row >= rows_heads) return;

    int row_in_tile = warp;
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int c0 = group * 64 + lane;
        int c1 = group * 64 + lane + 32;
        float x0 = c0 < cols ? x[c0] : 0.0f;
        float x1 = c1 < cols ? x[c1] : 0.0f;
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_heads + row_tile) * 272;
        const uint8_t* row_a = packed_a + tile_offset + row_in_tile * 34;
        const uint8_t* row_b = packed_b + tile_offset + row_in_tile * 34;
        accumulate_tile8x64_pair_qfast(row_a, lane, x0, x1, &sum_a);
        accumulate_tile8x64_pair_qfast(row_b, lane, x0, x1, &sum_b);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_a += __shfl_down_sync(0xffffffff, sum_a, offset);
        sum_b += __shfl_down_sync(0xffffffff, sum_b, offset);
    }
    if (lane == 0) {
        out_a[row] = sum_a;
        out_b[row] = sum_b;
    }
}

__global__ void qfast_int4_tile8x64_four_gemv_kernel(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const uint8_t* packed_c,
    const uint8_t* packed_d,
    const float* x,
    float* out_a,
    float* out_b,
    float* out_c,
    float* out_d,
    int rows_a,
    int rows_b,
    int rows_c,
    int rows_d,
    int cols,
    int col_groups,
    int tiles_a,
    int tiles_b,
    int tiles_c,
    int tiles_d
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int global_tile = blockIdx.x;
    const uint8_t* packed = packed_a;
    float* out = out_a;
    int rows = rows_a;
    int row_tile = global_tile;
    int tiles_per_group = tiles_a;
    if (global_tile >= tiles_a) {
        int t = global_tile - tiles_a;
        if (t < tiles_b) {
            packed = packed_b;
            out = out_b;
            rows = rows_b;
            row_tile = t;
            tiles_per_group = tiles_b;
        } else {
            t -= tiles_b;
            if (t < tiles_c) {
                packed = packed_c;
                out = out_c;
                rows = rows_c;
                row_tile = t;
                tiles_per_group = tiles_c;
            } else {
                t -= tiles_c;
                packed = packed_d;
                out = out_d;
                rows = rows_d;
                row_tile = t;
                tiles_per_group = tiles_d;
            }
        }
    }
    int row = row_tile * 8 + warp;
    if (warp >= 8 || row >= rows) return;

    int row_in_tile = row - row_tile * 8;
    float sum = 0.0f;
    for (int group = 0; group < col_groups; ++group) {
        int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
        const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
        float scale = load_row_scale_ro_qfast(row_ptr, lane);

        uint8_t packed0 = load_i4_pair_byte_ro_qfast(row_ptr, lane / 2, lane);
        int q0 = int4_unpack_signed_qfast(packed0, (lane & 1) != 0);
        int c0 = group * 64 + lane;
        if (c0 < cols) {
            sum += (static_cast<float>(q0) * scale) * x[c0];
        }

        int within1 = lane + 32;
        uint8_t packed1 = load_i4_pair_byte_ro_qfast(row_ptr, within1 / 2, lane);
        int q1 = int4_unpack_signed_qfast(packed1, (within1 & 1) != 0);
        int c1 = group * 64 + within1;
        if (c1 < cols) {
            sum += (static_cast<float>(q1) * scale) * x[c1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) out[row] = sum;
}

__global__ void qfast_int4_tile8x64_row_to_f32_kernel(
    const uint8_t* packed,
    float* out,
    int row,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 0 || row >= rows || idx >= cols) return;
    int row_tile = row / 8;
    int row_in_tile = row - row_tile * 8;
    int group = idx / 64;
    int within = idx - group * 64;
    int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
    const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
    uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
    float scale = half_bits_to_float_device_qfast(scale_bits);
    uint8_t packed_value = row_ptr[2 + within / 2];
    int q = int4_unpack_signed_qfast(packed_value, (within & 1) != 0);
    out[idx] = static_cast<float>(q) * scale;
}

__global__ void qfast_int4_tile8x64_blockmax_kernel(
    const uint8_t* packed,
    const float* x,
    float* block_values,
    int* block_indices,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int tid = threadIdx.x;
    extern __shared__ unsigned char shared_raw[];
    float* partial = reinterpret_cast<float*>(shared_raw);
    int* partial_indices = reinterpret_cast<int*>(partial + blockDim.x);
    float local_best = -INFINITY;
    int local_index = -1;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        int row_tile = row / 8;
        int row_in_tile = row - row_tile * 8;
        float sum = 0.0f;
        for (int c = tid; c < cols; c += blockDim.x) {
            int group = c / 64;
            int within = c - group * 64;
            int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
            const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
            uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
            float scale = half_bits_to_float_device_qfast(scale_bits);
            uint8_t packed_value = row_ptr[2 + within / 2];
            int q = int4_unpack_signed_qfast(packed_value, (within & 1) != 0);
            sum += (static_cast<float>(q) * scale) * x[c];
        }
        partial[tid] = sum;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (tid < offset) partial[tid] += partial[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && partial[0] > local_best) {
            local_best = partial[0];
            local_index = row;
        }
        __syncthreads();
    }
    partial[tid] = local_best;
    partial_indices[tid] = local_index;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset && partial[tid + offset] > partial[tid]) {
            partial[tid] = partial[tid + offset];
            partial_indices[tid] = partial_indices[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_values[blockIdx.x] = partial[0];
        block_indices[blockIdx.x] = partial_indices[0];
    }
}

__global__ void qfast_silu_mul_kernel(const float* gate, const float* up, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    out[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

__global__ void qfast_sum_squares_kernel(const float* x, float* partial, int n) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    float sum = 0.0f;
    while (idx < n) {
        float v = x[idx];
        sum += v * v;
        idx += stride;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) partial[blockIdx.x] = total;
}

__global__ void qfast_sum_squares_rows_kernel(const float* x, float* partial, int rows, int cols) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    int row = blockIdx.y;
    int block_in_row = blockIdx.x;
    int idx = block_in_row * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    const float* row_ptr = x + static_cast<int64_t>(row) * cols;
    float sum = 0.0f;
    while (idx < cols) {
        float v = row_ptr[idx];
        sum += v * v;
        idx += stride;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) partial[static_cast<int64_t>(row) * gridDim.x + block_in_row] = total;
}

__global__ void qfast_rms_norm_kernel(
    const float* x,
    const float* weight,
    const float* partial,
    float* out,
    int n,
    float eps,
    int partial_count
) {
    float sum = 0.0f;
    for (int i = 0; i < partial_count; ++i) {
        sum += partial[i];
    }
    float inv_rms = rsqrtf(sum / static_cast<float>(n) + eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] * inv_rms * (1.0f + weight[idx]);
    }
}

__global__ void qfast_rms_norm_rows_kernel(
    const float* x,
    const float* weight,
    const float* partial,
    float* out,
    int rows,
    int cols,
    float eps,
    int partial_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows || idx >= cols) return;
    float sum = 0.0f;
    const float* row_partial = partial + static_cast<int64_t>(row) * partial_count;
    for (int i = 0; i < partial_count; ++i) {
        sum += row_partial[i];
    }
    float inv_rms = rsqrtf(sum / static_cast<float>(cols) + eps);
    int64_t offset = static_cast<int64_t>(row) * cols + idx;
    out[offset] = x[offset] * inv_rms * (1.0f + weight[idx]);
}

__global__ void qfast_add_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void qfast_add_sum_squares_kernel(
    const float* a,
    const float* b,
    float* out,
    float* partial,
    int n
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    float sum = 0.0f;
    while (idx < n) {
        float v = a[idx] + b[idx];
        out[idx] = v;
        sum += v * v;
        idx += stride;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) partial[blockIdx.x] = total;
}

__global__ void qfast_bf16_embedding_batch_kernel(
    const uint16_t* embed,
    const int* token_ids,
    float* out,
    int batch,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (token >= batch || idx >= cols) return;
    int token_id = token_ids[token];
    if (token_id < 0 || token_id >= rows) return;
    uint16_t raw = embed[static_cast<int64_t>(token_id) * cols + idx];
    out[static_cast<int64_t>(token) * cols + idx] = bf16_bits_to_float_device_qfast(raw);
}

__global__ void qfast_linear_conv_state_kernel(
    const float* mixed,
    const float* conv_weight,
    float* conv_state,
    float* conv_out,
    int channels,
    int kernel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= channels) return;
    float* state = conv_state + static_cast<int64_t>(idx) * kernel;
    for (int k = 0; k + 1 < kernel; ++k) {
        state[k] = state[k + 1];
    }
    state[kernel - 1] = mixed[idx];
    float total = 0.0f;
    const float* weight = conv_weight + static_cast<int64_t>(idx) * kernel;
    for (int k = 0; k < kernel; ++k) {
        total += weight[k] * state[k];
    }
    conv_out[idx] = total / (1.0f + expf(-total));
}

__global__ void qfast_linear_delta_state_kernel(
    const float* conv_out,
    const float* a,
    const float* b,
    const float* z,
    const float* a_log,
    const float* dt_bias,
    const float* norm_weight,
    float* recurrent_state,
    float* core,
    int heads,
    int key_dim,
    int value_dim
) {
    extern __shared__ float shared[];
    int h = blockIdx.x;
    int vi = threadIdx.x;
    int lane = vi & 31;
    int warp = vi >> 5;
    if (h >= heads || vi >= value_dim) return;

    int key_heads = heads / 2;
    int repeat = heads / key_heads;
    int kh = h / repeat;
    int qk_flat = key_heads * key_dim;
    const float* qh = conv_out + kh * key_dim;
    const float* khv = conv_out + qk_flat + kh * key_dim;
    const float* vh = conv_out + qk_flat * 2 + h * value_dim;
    const float* zh = z + h * value_dim;
    float* state = recurrent_state + static_cast<int64_t>(h) * key_dim * value_dim;

    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int ki = 0; ki < key_dim; ++ki) {
        float qv = qh[ki];
        float kv = khv[ki];
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    float q_inv = rsqrtf(static_cast<float>(key_dim)) * rsqrtf(q_ss + 1.0e-6f);
    float k_inv = rsqrtf(k_ss + 1.0e-6f);
    float beta = 1.0f / (1.0f + expf(-b[h]));
    float dt = log1pf(expf(a[h] + dt_bias[h]));
    float decay = expf(-expf(a_log[h]) * dt);

    float kv_mem = 0.0f;
    for (int ki = 0; ki < key_dim; ++ki) {
        float k_norm = khv[ki] * k_inv;
        float* row = state + static_cast<int64_t>(ki) * value_dim;
        row[vi] *= decay;
        kv_mem += row[vi] * k_norm;
    }
    float delta = (vh[vi] - kv_mem) * beta;
    for (int ki = 0; ki < key_dim; ++ki) {
        float k_norm = khv[ki] * k_inv;
        float* row = state + static_cast<int64_t>(ki) * value_dim;
        row[vi] += k_norm * delta;
    }

    float raw = 0.0f;
    for (int ki = 0; ki < key_dim; ++ki) {
        float q_norm = qh[ki] * q_inv;
        raw += state[static_cast<int64_t>(ki) * value_dim + vi] * q_norm;
    }
    float raw_ss = raw * raw;
    for (int offset = 16; offset > 0; offset >>= 1) {
        raw_ss += __shfl_down_sync(0xffffffff, raw_ss, offset);
    }
    if (lane == 0) shared[warp] = raw_ss;
    __syncthreads();
    float total_ss = 0.0f;
    if (warp == 0) {
        total_ss = lane < (value_dim >> 5) ? shared[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_ss += __shfl_down_sync(0xffffffff, total_ss, offset);
        }
        if (lane == 0) shared[0] = total_ss;
    }
    __syncthreads();
    float inv_rms = rsqrtf(shared[0] / static_cast<float>(value_dim) + 1.0e-6f);
    float zg = zh[vi];
    float silu_z = zg / (1.0f + expf(-zg));
    core[h * value_dim + vi] = raw * inv_rms * norm_weight[vi] * silu_z;
}

static inline int qfast_launch_tile8x64_gemv(
    const uint8_t* packed,
    const float* x,
    float* out,
    int rows,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    if (((rows & 7) == 0) && ((cols & 63) == 0)) {
        qfast_int4_tile8x64_gemv_notail_kernel<<<tiles, 256>>>(
            packed, x, out, col_groups, tiles
        );
    } else {
        qfast_int4_tile8x64_gemv_kernel<<<tiles, 256>>>(
            packed, x, out, rows, cols, col_groups, tiles
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_gemv_residual(
    const uint8_t* packed,
    const float* x,
    const float* residual,
    float* out,
    int rows,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    if (((rows & 7) == 0) && ((cols & 63) == 0)) {
        qfast_int4_tile8x64_gemv_residual_notail_kernel<<<tiles, 256>>>(
            packed, x, residual, out, col_groups, tiles
        );
    } else {
        qfast_int4_tile8x64_gemv_residual_kernel<<<tiles, 256>>>(
            packed, x, residual, out, rows, cols, col_groups, tiles
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_dual_gemv(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int rows,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    qfast_int4_tile8x64_dual_gemv_kernel<<<tiles, 256>>>(
        packed_a, packed_b, x, out_a, out_b, rows, cols, col_groups, tiles
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_gemv_batch_shape(
    const uint8_t* packed,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols,
    bool prefer_batch8
) {
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    if (prefer_batch8 && batch >= 8) {
        qfast_int4_tile8x64_gemv_batch8_kernel<<<dim3(tiles, (batch + 7) / 8), 256>>>(
            packed, x, out, batch, rows, cols, col_groups, tiles
        );
    } else if (batch >= 4) {
        qfast_int4_tile8x64_gemv_batch4_kernel<<<dim3(tiles, (batch + 3) / 4), 256>>>(
            packed, x, out, batch, rows, cols, col_groups, tiles
        );
    } else {
        qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(tiles, batch), 256>>>(
            packed, x, out, batch, rows, cols, col_groups, tiles
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_dual_gemv_silu(
    const uint8_t* packed_gate,
    const uint8_t* packed_up,
    const float* x,
    float* out,
    int rows,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    if (((rows & 7) == 0) && ((cols & 63) == 0)) {
        int gate_up_kernel_mode = qfast_mlp_gate_up_decode_kernel_mode();
        if (gate_up_kernel_mode == 1) {
            qfast_int4_tile8x64_dual_gemv_silu_notail_sharedx_kernel<<<tiles, 256>>>(
                packed_gate, packed_up, x, out, col_groups, tiles
            );
        } else if (gate_up_kernel_mode == 2) {
            qfast_int4_tile8x64_dual_gemv_fast_silu_notail_kernel<<<tiles, 256>>>(
                packed_gate, packed_up, x, out, col_groups, tiles
            );
        } else {
            qfast_int4_tile8x64_dual_gemv_silu_notail_kernel<<<tiles, 256>>>(
                packed_gate, packed_up, x, out, col_groups, tiles
            );
        }
    } else {
        qfast_int4_tile8x64_dual_gemv_silu_kernel<<<tiles, 256>>>(
            packed_gate, packed_up, x, out, rows, cols, col_groups, tiles
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_mlp_gate_up_decode(
    const uint8_t* packed_gate,
    const uint8_t* packed_up,
    const float* x,
    float* gate_buf,
    float* up_buf,
    float* mid,
    int rows,
    int cols
) {
    if (qfast_mlp_decode_mode() == 0) {
        int code = qfast_launch_tile8x64_dual_gemv(packed_gate, packed_up, x, gate_buf, up_buf, rows, cols);
        if (code != 0) return code;
        qfast_silu_mul_kernel<<<(rows + 255) / 256, 256>>>(gate_buf, up_buf, mid, rows);
        cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : static_cast<int>(err);
    }
    return qfast_launch_tile8x64_dual_gemv_silu(packed_gate, packed_up, x, mid, rows, cols);
}

static inline int qfast_launch_tile8x64_two_gemv_batch(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_a,
    float* out_b,
    int batch,
    int rows_a,
    int rows_b,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_a = (rows_a + 7) / 8;
    int tiles_b = (rows_b + 7) / 8;
    if (batch >= 8) {
        qfast_int4_tile8x64_two_gemv_batch8_kernel<<<dim3(tiles_a + tiles_b, (batch + 7) / 8), 256>>>(
            packed_a,
            packed_b,
            x,
            out_a,
            out_b,
            batch,
            rows_a,
            rows_b,
            cols,
            col_groups,
            tiles_a,
            tiles_b
        );
    } else if (batch >= 4) {
        qfast_int4_tile8x64_two_gemv_batch4_kernel<<<dim3(tiles_a + tiles_b, (batch + 3) / 4), 256>>>(
            packed_a,
            packed_b,
            x,
            out_a,
            out_b,
            batch,
            rows_a,
            rows_b,
            cols,
            col_groups,
            tiles_a,
            tiles_b
        );
    } else {
        qfast_int4_tile8x64_two_gemv_batch_kernel<<<dim3(tiles_a + tiles_b, batch), 256>>>(
            packed_a,
            packed_b,
            x,
            out_a,
            out_b,
            batch,
            rows_a,
            rows_b,
            cols,
            col_groups,
            tiles_a,
            tiles_b
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_qkv_z_grouped_batch(
    const uint8_t* packed_qkv,
    const uint8_t* packed_z,
    const float* x,
    float* out_qkv,
    float* out_z,
    int batch,
    int rows_qkv,
    int rows_z,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_qkv = (rows_qkv + 7) / 8;
    int tiles_z = (rows_z + 7) / 8;
    int tiles_grouped = tiles_qkv > tiles_z ? tiles_qkv : tiles_z;
    qfast_int4_tile8x64_qkv_z_grouped_batch_kernel<<<dim3(tiles_grouped, batch), 256>>>(
        packed_qkv,
        packed_z,
        x,
        out_qkv,
        out_z,
        batch,
        rows_qkv,
        rows_z,
        cols,
        col_groups,
        tiles_qkv,
        tiles_z,
        tiles_grouped
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_qkv_z_interleaved_batch(
    const uint8_t* grouped_qkv_z,
    const float* x,
    float* out_qkv,
    float* out_z,
    int batch,
    int rows_qkv,
    int rows_z,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_qkv = (rows_qkv + 7) / 8;
    int tiles_z = (rows_z + 7) / 8;
    int tiles_grouped = tiles_qkv > tiles_z ? tiles_qkv : tiles_z;
    qfast_int4_tile8x64_qkv_z_interleaved_batch_kernel<<<dim3(tiles_grouped, batch), 256>>>(
        grouped_qkv_z,
        x,
        out_qkv,
        out_z,
        batch,
        rows_qkv,
        rows_z,
        cols,
        col_groups,
        tiles_qkv,
        tiles_z,
        tiles_grouped
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_qkv_z_ab_grouped(
    const uint8_t* packed_qkv,
    const uint8_t* packed_z,
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    int rows_qkv,
    int rows_z,
    int rows_heads,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_qkv = (rows_qkv + 7) / 8;
    int tiles_z = (rows_z + 7) / 8;
    int tiles_heads = (rows_heads + 7) / 8;
    int tiles_grouped = tiles_qkv;
    if (tiles_z > tiles_grouped) tiles_grouped = tiles_z;
    qfast_int4_tile8x64_qkv_z_ab_grouped_kernel<<<tiles_grouped + tiles_heads, 256>>>(
        packed_qkv,
        packed_z,
        packed_a,
        packed_b,
        x,
        out_qkv,
        out_z,
        out_a,
        out_b,
        rows_qkv,
        rows_z,
        rows_heads,
        cols,
        col_groups,
        tiles_qkv,
        tiles_z,
        tiles_heads,
        tiles_grouped
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_qkv_z_interleaved_ab(
    const uint8_t* grouped_qkv_z,
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const float* x,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    int rows_qkv,
    int rows_z,
    int rows_heads,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_qkv = (rows_qkv + 7) / 8;
    int tiles_z = (rows_z + 7) / 8;
    int tiles_heads = (rows_heads + 7) / 8;
    int tiles_grouped = tiles_qkv;
    if (tiles_z > tiles_grouped) tiles_grouped = tiles_z;
    qfast_int4_tile8x64_qkv_z_interleaved_ab_kernel<<<tiles_grouped + tiles_heads, 256>>>(
        grouped_qkv_z,
        packed_a,
        packed_b,
        x,
        out_qkv,
        out_z,
        out_a,
        out_b,
        rows_qkv,
        rows_z,
        rows_heads,
        cols,
        col_groups,
        tiles_qkv,
        tiles_z,
        tiles_heads,
        tiles_grouped
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_tile8x64_four_gemv(
    const uint8_t* packed_a,
    const uint8_t* packed_b,
    const uint8_t* packed_c,
    const uint8_t* packed_d,
    const float* x,
    float* out_a,
    float* out_b,
    float* out_c,
    float* out_d,
    int rows_a,
    int rows_b,
    int rows_c,
    int rows_d,
    int cols
) {
    int col_groups = (cols + 63) / 64;
    int tiles_a = (rows_a + 7) / 8;
    int tiles_b = (rows_b + 7) / 8;
    int tiles_c = (rows_c + 7) / 8;
    int tiles_d = (rows_d + 7) / 8;
    qfast_int4_tile8x64_four_gemv_kernel<<<tiles_a + tiles_b + tiles_c + tiles_d, 256>>>(
        packed_a,
        packed_b,
        packed_c,
        packed_d,
        x,
        out_a,
        out_b,
        out_c,
        out_d,
        rows_a,
        rows_b,
        rows_c,
        rows_d,
        cols,
        col_groups,
        tiles_a,
        tiles_b,
        tiles_c,
        tiles_d
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

__global__ void qfast_bf16_gemv_kernel(
    const uint16_t* weight,
    const float* x,
    float* out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    float sum = 0.0f;
    const uint16_t* row_ptr = weight + static_cast<int64_t>(row) * cols;
    for (int c = tid; c < cols; c += blockDim.x) {
        uint32_t bits = static_cast<uint32_t>(row_ptr[c]) << 16;
        float w = __uint_as_float(bits);
        sum += w * x[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) out[row] = total;
}

__global__ void qfast_bf16_gemv_batch_kernel(
    const uint16_t* weight,
    const float* x,
    float* out,
    int batch,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int tid = threadIdx.x;
    if (token >= batch || row >= rows) return;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    float sum = 0.0f;
    const uint16_t* row_ptr = weight + static_cast<int64_t>(row) * cols;
    const float* x_ptr = x + static_cast<int64_t>(token) * cols;
    for (int c = tid; c < cols; c += blockDim.x) {
        uint32_t bits = static_cast<uint32_t>(row_ptr[c]) << 16;
        float w = __uint_as_float(bits);
        sum += w * x_ptr[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) {
        out[static_cast<int64_t>(token) * rows + row] = total;
    }
}

__global__ void qfast_bf16_three_gemv_kernel(
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    const uint16_t* weight_c,
    const float* x,
    float* out_a,
    float* out_b,
    float* out_c,
    int rows_a,
    int rows_b,
    int rows_c,
    int cols
) {
    int global_row = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* weight = weight_a;
    float* out = out_a;
    int row = global_row;
    if (global_row >= rows_a) {
        int offset = global_row - rows_a;
        if (offset < rows_b) {
            weight = weight_b;
            out = out_b;
            row = offset;
        } else {
            weight = weight_c;
            out = out_c;
            row = offset - rows_b;
        }
    }
    if (row < 0 || row >= (global_row < rows_a ? rows_a : (global_row < rows_a + rows_b ? rows_b : rows_c))) {
        return;
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    float sum = 0.0f;
    const uint16_t* row_ptr = weight + static_cast<int64_t>(row) * cols;
    for (int col = tid; col < cols; col += blockDim.x) {
        uint32_t bits = static_cast<uint32_t>(row_ptr[col]) << 16;
        float w = __uint_as_float(bits);
        sum += w * x[col];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
    }
    if (tid == 0) out[row] = total;
}

__global__ void qfast_bf16_row_to_f32_kernel(
    const uint16_t* weight,
    float* out,
    int row,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cols) return;
    uint16_t raw = weight[static_cast<int64_t>(row) * cols + idx];
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    out[idx] = __uint_as_float(bits);
}

__global__ void qfast_bf16_index_row_to_f32_kernel(
    const uint16_t* weight,
    const int* token_id_ptr,
    float* out,
    int rows,
    int cols
) {
    int token_id = *token_id_ptr;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_id < 0 || token_id >= rows || idx >= cols) return;
    uint16_t raw = weight[static_cast<int64_t>(token_id) * cols + idx];
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    out[idx] = __uint_as_float(bits);
}

__global__ void qfast_int4_tile8x64_index_row_to_f32_kernel(
    const uint8_t* packed,
    const int* token_id_ptr,
    float* out,
    int rows,
    int cols,
    int col_groups,
    int tiles_per_group
) {
    int row = *token_id_ptr;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 0 || row >= rows || idx >= cols) return;
    int row_tile = row / 8;
    int row_in_tile = row - row_tile * 8;
    int group = idx / 64;
    int within = idx - group * 64;
    int64_t tile_offset = (static_cast<int64_t>(group) * tiles_per_group + row_tile) * 272;
    const uint8_t* row_ptr = packed + tile_offset + row_in_tile * 34;
    uint16_t scale_bits = static_cast<uint16_t>(row_ptr[0]) | (static_cast<uint16_t>(row_ptr[1]) << 8);
    float scale = half_bits_to_float_device_qfast(scale_bits);
    uint8_t packed_value = row_ptr[2 + within / 2];
    int q = int4_unpack_signed_qfast(packed_value, (within & 1) != 0);
    out[idx] = static_cast<float>(q) * scale;
}

__global__ void qfast_store_token_kernel(const int* token_id_ptr, int* out_tokens, int pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_tokens[pos] = *token_id_ptr;
    }
}

__global__ void qfast_bf16_blockmax_kernel(
    const uint16_t* weight,
    const float* x,
    float* block_values,
    int* block_indices,
    int rows,
    int cols
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float warp_sums[8];
    float local_best = -INFINITY;
    int local_index = -1;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        float sum = 0.0f;
        const uint16_t* row_ptr = weight + static_cast<int64_t>(row) * cols;
        for (int c = tid; c < cols; c += blockDim.x) {
            uint32_t bits = static_cast<uint32_t>(row_ptr[c]) << 16;
            float w = __uint_as_float(bits);
            sum += w * x[c];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) {
            warp_sums[warp] = sum;
        }
        __syncthreads();
        float row_sum = -INFINITY;
        if (warp == 0) {
            row_sum = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                row_sum += __shfl_down_sync(0xffffffff, row_sum, offset);
            }
        }
        if (tid == 0 && row_sum > local_best) {
            local_best = row_sum;
            local_index = row;
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_values[blockIdx.x] = local_best;
        block_indices[blockIdx.x] = local_index;
    }
}

__global__ void qfast_reduce_blockmax_kernel(
    const float* block_values,
    const int* block_indices,
    float* best_value,
    int* best_index,
    int n
) {
    int tid = threadIdx.x;
    extern __shared__ unsigned char shared_raw[];
    float* values = reinterpret_cast<float*>(shared_raw);
    int* indices = reinterpret_cast<int*>(values + blockDim.x);
    float v = -INFINITY;
    int idx = -1;
    for (int i = tid; i < n; i += blockDim.x) {
        float candidate = block_values[i];
        if (candidate > v) {
            v = candidate;
            idx = block_indices[i];
        }
    }
    values[tid] = v;
    indices[tid] = idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && values[tid + stride] > values[tid]) {
            values[tid] = values[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *best_value = values[0];
        *best_index = indices[0];
    }
}

__global__ void qfast_reduce_values_argmax_kernel(
    const float* values_in,
    float* best_value,
    int* best_index,
    int n
) {
    int tid = threadIdx.x;
    extern __shared__ unsigned char shared_raw[];
    float* values = reinterpret_cast<float*>(shared_raw);
    int* indices = reinterpret_cast<int*>(values + blockDim.x);
    float v = -INFINITY;
    int idx = -1;
    for (int i = tid; i < n; i += blockDim.x) {
        float candidate = values_in[i];
        if (candidate > v) {
            v = candidate;
            idx = i;
        }
    }
    values[tid] = v;
    indices[tid] = idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && values[tid + stride] > values[tid]) {
            values[tid] = values[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *best_value = values[0];
        *best_index = indices[0];
    }
}

__global__ void qfast_select_topk_kernel(
    const float* values,
    const int* indices,
    float* top_values,
    int* top_indices,
    int n,
    int k
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (k <= 0) return;
    for (int j = 0; j < k; ++j) {
        top_values[j] = -INFINITY;
        top_indices[j] = -1;
    }
    for (int i = 0; i < n; ++i) {
        float v = values[i];
        int idx = indices[i];
        if (idx < 0 || v <= top_values[k - 1]) continue;
        int pos = k - 1;
        while (pos > 0 && v > top_values[pos - 1]) {
            top_values[pos] = top_values[pos - 1];
            top_indices[pos] = top_indices[pos - 1];
            --pos;
        }
        top_values[pos] = v;
        top_indices[pos] = idx;
    }
}

__global__ void qfast_full_attention_store_cache_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    float* query,
    float* gate,
    void* cache_keys,
    void* cache_values,
    int pos,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int flat = num_heads * head_dim;
    if (idx >= flat) return;
    int h = idx / head_dim;
    int i = idx - h * head_dim;
    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;

    const float* q_pair = q_raw + h * head_dim * 2;
    float q_ss = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        float qv = q_pair[j];
        q_ss += qv * qv;
    }
    float q_inv = rsqrtf(q_ss / static_cast<float>(head_dim) + 1.0e-6f);
    query[idx] = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    gate[idx] = q_pair[head_dim + i];

    const float* kh = k_raw + kv_h * head_dim;
    float k_ss = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        float kv = kh[j];
        k_ss += kv * kv;
    }
    float k_inv = rsqrtf(k_ss / static_cast<float>(head_dim) + 1.0e-6f);
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
}

__global__ void qfast_full_attention_cache_kernel(
    const float* query,
    const float* gate,
    const void* cache_keys,
    const void* cache_values,
    float* gated,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scores[];
    if (h >= num_heads || i >= head_dim) return;

    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int pos = 0; pos < seq; ++pos) {
        int cache_idx = (pos * num_heads + h) * head_dim + i;
        float key_value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[cache_idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[cache_idx]);
        float dot = query[h * head_dim + i] * key_value;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scores[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[head_dim + pos] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int pos = i; pos < seq; pos += head_dim) {
        float s = scores[head_dim + pos];
        if (s > local_max) local_max = s;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) scores[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < (head_dim >> 5) ? scores[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) scores[0] = max_score;
    }
    __syncthreads();
    float max_score = scores[0];
    float local_denom = 0.0f;
    for (int pos = i; pos < seq; pos += head_dim) {
        float e = expf(scores[head_dim + pos] - max_score);
        scores[head_dim + pos] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) scores[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) scores[1] = denom;
    }
    __syncthreads();
    float inv_denom = 1.0f / scores[1];
    float out = 0.0f;
    for (int pos = 0; pos < seq; ++pos) {
        float p = scores[head_dim + pos] * inv_denom;
        int cache_idx = (pos * num_heads + h) * head_dim + i;
        float value_value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[cache_idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[cache_idx]);
        out += p * value_value;
    }
    float g = gate[h * head_dim + i];
    gated[h * head_dim + i] = out / (1.0f + expf(-g));
}

__global__ void qfast_full_attention_store_cache_gated_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scores[];
    if (h >= num_heads || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scores[warp] = q_ss;
        scores[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? scores[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scores[0] = q_sum;
            scores[1] = k_sum;
        }
    }
    __syncthreads();
    q_ss = scores[0];
    k_ss = scores[1];
    float q_inv = rsqrtf(q_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(k_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float gate_i = q_pair[head_dim + i];
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scores[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[head_dim + p] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int p = i; p < seq; p += head_dim) {
        float s = scores[head_dim + p];
        if (s > local_max) local_max = s;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) scores[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < (head_dim >> 5) ? scores[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) scores[0] = max_score;
    }
    __syncthreads();
    float max_score = scores[0];
    float local_denom = 0.0f;
    for (int p = i; p < seq; p += head_dim) {
        float e = expf(scores[head_dim + p] - max_score);
        scores[head_dim + p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) scores[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) scores[1] = denom;
    }
    __syncthreads();
    float inv_denom = 1.0f / scores[1];
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        float prob = scores[head_dim + p] * inv_denom;
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += prob * value;
    }
    gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
}

__global__ void qfast_full_attention_store_cache_gated_warp1_profile_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int lane = threadIdx.x & 31;
    extern __shared__ float scores[];
    if (h >= num_heads || head_dim != 256) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float qv = q_pair[i];
        float kv = kh[i];
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    q_ss = __shfl_sync(0xffffffff, q_ss, 0);
    k_ss = __shfl_sync(0xffffffff, k_ss, 0);
    float q_inv = rsqrtf(q_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(k_ss / static_cast<float>(head_dim) + 1.0e-6f);

    for (int i = lane; i < head_dim; i += 32) {
        int cache_idx = (pos * num_heads + h) * head_dim + i;
        float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
        float value_value = v_raw[kv_h * head_dim + i];
        if (kv_cache_dtype == 1) {
            static_cast<float*>(cache_keys)[cache_idx] = key_value;
            static_cast<float*>(cache_values)[cache_idx] = value_value;
        } else {
            static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
            static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
        }
    }
    __syncwarp();

    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        float dot = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            int idx = (p * num_heads + h) * head_dim + i;
            float key = kv_cache_dtype == 1
                ? static_cast<const float*>(cache_keys)[idx]
                : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
            float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
            dot += query_i * key;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scores[p] = dot * scale;
    }
    __syncwarp();

    float local_max = -INFINITY;
    for (int p = lane; p < seq; p += 32) {
        local_max = fmaxf(local_max, scores[p]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    float max_score = __shfl_sync(0xffffffff, local_max, 0);

    float local_denom = 0.0f;
    for (int p = lane; p < seq; p += 32) {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    float inv_denom = 1.0f / __shfl_sync(0xffffffff, local_denom, 0);
    __syncwarp();

    for (int i = lane; i < head_dim; i += 32) {
        float out = 0.0f;
        for (int p = 0; p < seq; ++p) {
            float prob = scores[p] * inv_denom;
            int idx = (p * num_heads + h) * head_dim + i;
            float value = kv_cache_dtype == 1
                ? static_cast<const float*>(cache_values)[idx]
                : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
            out += prob * value;
        }
        float gate_i = q_pair[head_dim + i];
        gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
    }
}

__global__ void qfast_full_attention_store_cache_gated_recompute_scores_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scratch[];
    if (h >= num_heads || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scratch[warp] = q_ss;
        scratch[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? scratch[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? scratch[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scratch[0] = q_sum;
            scratch[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(scratch[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(scratch[1] / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float gate_i = q_pair[head_dim + i];
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(head_dim));
    float max_score = -INFINITY;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scratch[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scratch[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) max_score = fmaxf(max_score, head_sum * scale);
        }
        __syncthreads();
    }
    if (i == 0) scratch[0] = max_score;
    __syncthreads();
    max_score = scratch[0];

    float denom = 0.0f;
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scratch[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scratch[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scratch[0] = expf(head_sum * scale - max_score);
        }
        __syncthreads();
        float prob = scratch[0];
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += prob * value;
        if (i == 0) denom += prob;
        __syncthreads();
    }
    if (i == 0) scratch[1] = denom;
    __syncthreads();
    gated[h * head_dim + i] = (out / scratch[1]) / (1.0f + expf(-gate_i));
}

__global__ void qfast_full_attention_store_cache_gated_online_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scratch[];
    if (h >= num_heads || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scratch[warp] = q_ss;
        scratch[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? scratch[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? scratch[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scratch[0] = q_sum;
            scratch[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(scratch[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(scratch[1] / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float gate_i = q_pair[head_dim + i];
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(head_dim));
    float max_score = -INFINITY;
    float denom = 0.0f;
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scratch[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scratch[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scratch[0] = head_sum * scale;
        }
        __syncthreads();
        float score = scratch[0];
        float new_max = fmaxf(max_score, score);
        float old_scale = isfinite(max_score) ? expf(max_score - new_max) : 0.0f;
        float score_scale = expf(score - new_max);
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out = out * old_scale + value * score_scale;
        denom = denom * old_scale + score_scale;
        max_score = new_max;
        __syncthreads();
    }
    gated[h * head_dim + i] = (out / denom) / (1.0f + expf(-gate_i));
}

__global__ void qfast_full_attention_store_cache_gated_threads_per_key_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warps = blockDim.x >> 5;
    extern __shared__ float scratch[];
    if (h >= num_heads || tid >= blockDim.x || head_dim != 256) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float qv = q_pair[d];
        float kv = kh[d];
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scratch[warp] = q_ss;
        scratch[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < warps ? scratch[lane] : 0.0f;
        float k_sum = lane < warps ? scratch[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scratch[0] = q_sum;
            scratch[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(scratch[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(scratch[1] / static_cast<float>(head_dim) + 1.0e-6f);
    for (int d = tid; d < head_dim; d += blockDim.x) {
        int cache_idx = (pos * num_heads + h) * head_dim + d;
        float key_value = kh[d] * k_inv * (1.0f + k_norm_weight[d]);
        float value_value = v_raw[kv_h * head_dim + d];
        if (kv_cache_dtype == 1) {
            static_cast<float*>(cache_keys)[cache_idx] = key_value;
            static_cast<float*>(cache_values)[cache_idx] = value_value;
        } else {
            static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
            static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
        }
    }
    __syncthreads();

    float* scores = scratch + 16;
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            int idx = (p * num_heads + h) * head_dim + d;
            float key = kv_cache_dtype == 1
                ? static_cast<const float*>(cache_keys)[idx]
                : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
            float query_d = q_pair[d] * q_inv * (1.0f + q_norm_weight[d]);
            dot += query_d * key;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scratch[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < warps ? scratch[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[p] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int p = tid; p < seq; p += blockDim.x) local_max = fmaxf(local_max, scores[p]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) scratch[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < warps ? scratch[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) scratch[0] = max_score;
    }
    __syncthreads();
    float max_score = scratch[0];
    float local_denom = 0.0f;
    for (int p = tid; p < seq; p += blockDim.x) {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) scratch[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < warps ? scratch[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) scratch[1] = 1.0f / denom;
    }
    __syncthreads();
    float inv_denom = scratch[1];

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float out = 0.0f;
        for (int p = 0; p < seq; ++p) {
            float prob = scores[p] * inv_denom;
            int idx = (p * num_heads + h) * head_dim + d;
            float value = kv_cache_dtype == 1
                ? static_cast<const float*>(cache_values)[idx]
                : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
            out += prob * value;
        }
        float gate_i = q_pair[head_dim + d];
        gated[h * head_dim + d] = out / (1.0f + expf(-gate_i));
    }
}

__global__ void qfast_full_attention_store_cache_gated_vec2_bf16_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    extern __shared__ float scratch[];
    if (h >= num_heads || head_dim != 256 || tid >= 128) return;

    int d0 = tid * 2;
    int d1 = d0 + 1;
    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q0 = q_pair[d0];
    float q1 = q_pair[d1];
    float k0 = kh[d0];
    float k1 = kh[d1];
    float q_ss = q0 * q0 + q1 * q1;
    float k_ss = k0 * k0 + k1 * k1;
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scratch[warp] = q_ss;
        scratch[4 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < 4 ? scratch[lane] : 0.0f;
        float k_sum = lane < 4 ? scratch[4 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scratch[0] = q_sum;
            scratch[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(scratch[0] / 256.0f + 1.0e-6f);
    float k_inv = rsqrtf(scratch[1] / 256.0f + 1.0e-6f);
    float query0 = q0 * q_inv * (1.0f + q_norm_weight[d0]);
    float query1 = q1 * q_inv * (1.0f + q_norm_weight[d1]);
    float gate0 = q_pair[head_dim + d0];
    float gate1 = q_pair[head_dim + d1];

    uint16_t* key_bf16 = static_cast<uint16_t*>(cache_keys);
    uint16_t* value_bf16 = static_cast<uint16_t*>(cache_values);
    int cache_idx = (pos * num_heads + h) * head_dim + d0;
    uint32_t packed_key =
        static_cast<uint32_t>(float_to_bf16_bits_device_qfast(k0 * k_inv * (1.0f + k_norm_weight[d0]))) |
        (static_cast<uint32_t>(float_to_bf16_bits_device_qfast(k1 * k_inv * (1.0f + k_norm_weight[d1]))) << 16);
    uint32_t packed_value =
        static_cast<uint32_t>(float_to_bf16_bits_device_qfast(v_raw[kv_h * head_dim + d0])) |
        (static_cast<uint32_t>(float_to_bf16_bits_device_qfast(v_raw[kv_h * head_dim + d1])) << 16);
    *reinterpret_cast<uint32_t*>(key_bf16 + cache_idx) = packed_key;
    *reinterpret_cast<uint32_t*>(value_bf16 + cache_idx) = packed_value;
    __syncthreads();

    float* scores = scratch + 8;
    float scale = rsqrtf(256.0f);
    const uint16_t* key_cache = static_cast<const uint16_t*>(cache_keys);
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + d0;
        uint32_t packed = *reinterpret_cast<const uint32_t*>(key_cache + idx);
        float key0 = bf16_bits_to_float_device_qfast(static_cast<uint16_t>(packed & 0xffffu));
        float key1 = bf16_bits_to_float_device_qfast(static_cast<uint16_t>(packed >> 16));
        float dot = query0 * key0 + query1 * key1;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scratch[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < 4 ? scratch[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[p] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int p = tid; p < seq; p += 128) local_max = fmaxf(local_max, scores[p]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) scratch[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < 4 ? scratch[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) scratch[0] = max_score;
    }
    __syncthreads();
    float max_score = scratch[0];
    float local_denom = 0.0f;
    for (int p = tid; p < seq; p += 128) {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) scratch[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < 4 ? scratch[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) scratch[1] = 1.0f / denom;
    }
    __syncthreads();
    float inv_denom = scratch[1];

    const uint16_t* value_cache = static_cast<const uint16_t*>(cache_values);
    float out0 = 0.0f;
    float out1 = 0.0f;
    for (int p = 0; p < seq; ++p) {
        float prob = scores[p] * inv_denom;
        int idx = (p * num_heads + h) * head_dim + d0;
        uint32_t packed = *reinterpret_cast<const uint32_t*>(value_cache + idx);
        float value0 = bf16_bits_to_float_device_qfast(static_cast<uint16_t>(packed & 0xffffu));
        float value1 = bf16_bits_to_float_device_qfast(static_cast<uint16_t>(packed >> 16));
        out0 += prob * value0;
        out1 += prob * value1;
    }
    gated[h * head_dim + d0] = out0 / (1.0f + expf(-gate0));
    gated[h * head_dim + d1] = out1 / (1.0f + expf(-gate1));
}

__global__ void qfast_full_attention_profile_qk_norm_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    float* query,
    float* norm_key,
    int num_heads,
    int kv_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    __shared__ float partial[16];
    if (h >= num_heads || i >= head_dim) return;
    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;
    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        partial[warp] = q_ss;
        partial[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? partial[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            partial[0] = q_sum;
            partial[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(partial[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(partial[1] / static_cast<float>(head_dim) + 1.0e-6f);
    query[h * head_dim + i] = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    if (h < kv_heads) {
        norm_key[h * head_dim + i] = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    }
}

__global__ void qfast_full_attention_store_cache_query_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* query,
    int pos,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scores[];
    if (h >= num_heads || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scores[warp] = q_ss;
        scores[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? scores[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scores[0] = q_sum;
            scores[1] = k_sum;
        }
    }
    __syncthreads();
    float q_inv = rsqrtf(scores[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(scores[1] / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    query[h * head_dim + i] = query_i;
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
}

__global__ void qfast_full_attention_profile_kv_write_kernel(
    const float* norm_key,
    const float* v_raw,
    void* cache_keys,
    void* cache_values,
    int pos,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = norm_key[kv_h * head_dim + i];
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
}

__global__ void qfast_full_attention_profile_qk_scores_kernel(
    const float* query,
    const void* cache_keys,
    float* scratch,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || i >= head_dim) return;
    float query_i = query[h * head_dim + i];
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scratch[h * seq + p] = head_sum * scale;
        }
        __syncthreads();
    }
}

__global__ void qfast_full_attention_profile_qk_scores_splitseq_kernel(
    const float* query,
    const void* cache_keys,
    float* scratch,
    int seq,
    int tile_size,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int tile = blockIdx.y;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || i >= head_dim || tile_size <= 0) return;
    int start = tile * tile_size;
    int end = start + tile_size;
    if (end > seq) end = seq;
    if (start >= end) return;

    float query_i = query[h * head_dim + i];
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = start; p < end; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scratch[static_cast<int64_t>(h) * seq + p] = head_sum * scale;
        }
        __syncthreads();
    }
}

__global__ void qfast_full_attention_splitseq_tile_partial_kernel(
    const float* query,
    const void* cache_keys,
    const void* cache_values,
    float* tile_stats,
    float* tile_partial,
    int seq,
    int tile_size,
    int tiles,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int tile = blockIdx.y;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float shared[];
    float* partial = shared;
    float* scores = shared + 8;
    if (h >= num_heads || tile >= tiles || i >= head_dim || tile_size <= 0) return;

    int start = tile * tile_size;
    int end = start + tile_size;
    if (end > seq) end = seq;
    if (start >= end) return;
    int tile_len = end - start;

    float query_i = query[h * head_dim + i];
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int rel = 0; rel < tile_len; ++rel) {
        int p = start + rel;
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[rel] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int rel = i; rel < tile_len; rel += blockDim.x) {
        local_max = fmaxf(local_max, scores[rel]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) partial[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float tile_max = lane < (head_dim >> 5) ? partial[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
        }
        if (lane == 0) partial[0] = tile_max;
    }
    __syncthreads();
    float tile_max = partial[0];

    float local_denom = 0.0f;
    for (int rel = i; rel < tile_len; rel += blockDim.x) {
        float e = expf(scores[rel] - tile_max);
        scores[rel] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) partial[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) partial[1] = denom;
    }
    __syncthreads();

    if (i == 0) {
        int stat_idx = h * tiles + tile;
        tile_stats[stat_idx] = tile_max;
        tile_stats[num_heads * tiles + stat_idx] = partial[1];
    }

    float out = 0.0f;
    for (int rel = 0; rel < tile_len; ++rel) {
        int p = start + rel;
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += scores[rel] * value;
    }
    tile_partial[(static_cast<int64_t>(tile) * num_heads + h) * head_dim + i] = out;
}

__global__ void qfast_full_attention_splitseq_merge_kernel(
    const float* q_raw,
    const float* tile_stats,
    const float* tile_partial,
    float* gated,
    int tiles,
    int num_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || i >= head_dim || tiles <= 0) return;

    const float* tile_maxes = tile_stats + h * tiles;
    const float* tile_denoms = tile_stats + num_heads * tiles + h * tiles;
    float local_max = -INFINITY;
    for (int t = i; t < tiles; t += blockDim.x) {
        local_max = fmaxf(local_max, tile_maxes[t]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) partial[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float global_max = lane < (head_dim >> 5) ? partial[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            global_max = fmaxf(global_max, __shfl_down_sync(0xffffffff, global_max, offset));
        }
        if (lane == 0) partial[0] = global_max;
    }
    __syncthreads();
    float global_max = partial[0];

    float local_denom = 0.0f;
    for (int t = i; t < tiles; t += blockDim.x) {
        local_denom += expf(tile_maxes[t] - global_max) * tile_denoms[t];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) partial[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) partial[1] = denom;
    }
    __syncthreads();
    float inv_denom = 1.0f / partial[1];

    float out = 0.0f;
    for (int t = 0; t < tiles; ++t) {
        float scale = expf(tile_maxes[t] - global_max);
        out += scale * tile_partial[(static_cast<int64_t>(t) * num_heads + h) * head_dim + i];
    }
    const float* q_pair = q_raw + h * head_dim * 2;
    float gate_i = q_pair[head_dim + i];
    gated[h * head_dim + i] = (out * inv_denom) / (1.0f + expf(-gate_i));
}

int qfast_full_qk_scores_profile_f32(
    void* query,
    void* cache_keys,
    void* scratch,
    int chunk,
    int seq_start,
    int num_heads,
    int head_dim,
    int repeat
) {
    if (query == nullptr || cache_keys == nullptr || scratch == nullptr) return 1;
    if (chunk <= 0 || seq_start < 0 || num_heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    cudaError_t err;
    int kv_cache_dtype = 1;
    for (int r = 0; r < repeat; ++r) {
        for (int t = 0; t < chunk; ++t) {
            int seq = seq_start + t + 1;
            const float* q_t = static_cast<const float*>(query) + static_cast<int64_t>(t) * num_heads * head_dim;
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                q_t,
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return 10 + static_cast<int>(err);
        }
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return 20 + static_cast<int>(err);
    return 0;
}

__global__ void qfast_full_attention_profile_qk_scores_chunk_kernel(
    const float* query,
    const void* cache_keys,
    float* scratch,
    int chunk,
    int seq_start,
    int score_stride,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || t >= chunk || i >= head_dim) return;
    int seq = seq_start + t + 1;
    const float* q_t = query + static_cast<int64_t>(t) * num_heads * head_dim;
    float* scores = scratch + (static_cast<int64_t>(t) * num_heads + h) * score_stride;
    float query_i = q_t[h * head_dim + i];
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[p] = head_sum * scale;
        }
        __syncthreads();
    }
}

int qfast_full_qk_scores_profile_chunk_f32(
    void* query,
    void* cache_keys,
    void* scratch,
    int chunk,
    int seq_start,
    int num_heads,
    int head_dim,
    int repeat
) {
    if (query == nullptr || cache_keys == nullptr || scratch == nullptr) return 1;
    if (chunk <= 0 || seq_start < 0 || num_heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    cudaError_t err;
    int kv_cache_dtype = 1;
    int score_stride = seq_start + chunk;
    for (int r = 0; r < repeat; ++r) {
        qfast_full_attention_profile_qk_scores_chunk_kernel<<<
            dim3(num_heads, chunk),
            head_dim,
            8 * sizeof(float)
        >>>(
            static_cast<const float*>(query),
            cache_keys,
            static_cast<float*>(scratch),
            chunk,
            seq_start,
            score_stride,
            num_heads,
            head_dim,
            kv_cache_dtype
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_full_attention_gated_scan_profile_f32(
    void* q_raw,
    void* k_raw,
    void* v_raw,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* gated,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int variant,
    int repeat
) {
    if (
        q_raw == nullptr || k_raw == nullptr || v_raw == nullptr ||
        q_norm_weight == nullptr || k_norm_weight == nullptr ||
        cache_keys == nullptr || cache_values == nullptr || gated == nullptr
    ) {
        return 1;
    }
    if (seq <= 0 || num_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    if (num_heads % kv_heads != 0) return 3;
    int kv_cache_dtype = 1;
    int pos = seq - 1;
    cudaError_t err;
    for (int r = 0; r < repeat; ++r) {
        if (variant == 1) {
            if (head_dim != 256) return 4;
            qfast_full_attention_store_cache_gated_warp1_profile_kernel<<<
                num_heads,
                32,
                static_cast<size_t>(seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(gated),
                pos,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else {
            qfast_full_attention_store_cache_gated_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(gated),
                pos,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

__global__ void qfast_full_attention_profile_softmax_kernel(float* scratch, int seq);
__global__ void qfast_full_attention_profile_v_accumulate_kernel(
    const float* q_raw,
    const float* scratch,
    const void* cache_values,
    float* gated,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_store_cache_gated_online_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_profile_v_accumulate_nowrite_kernel(
    const float* scratch,
    const void* cache_values,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_profile_v_read_kernel(
    const void* cache_values,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_v_accumulate_split_kernel(
    const float* scratch,
    const void* cache_values,
    float* partial,
    int seq,
    int score_stride,
    int chunks,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_v_accumulate_split_finish_kernel(
    const float* q_raw,
    const float* partial,
    float* gated,
    int chunks,
    int num_heads,
    int head_dim
);
__global__ void qfast_full_attention_store_cache_gated_recompute_scores_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_profile_qk_scores_splitseq_kernel(
    const float* query,
    const void* cache_keys,
    float* scratch,
    int seq,
    int tile_size,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_splitseq_tile_partial_kernel(
    const float* query,
    const void* cache_keys,
    const void* cache_values,
    float* tile_stats,
    float* tile_partial,
    int seq,
    int tile_size,
    int tiles,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
);
__global__ void qfast_full_attention_splitseq_merge_kernel(
    const float* q_raw,
    const float* tile_stats,
    const float* tile_partial,
    float* gated,
    int tiles,
    int num_heads,
    int head_dim
);
__global__ void qfast_full_attention_store_cache_gated_vec2_bf16_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    int pos,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim
);

int qfast_full_attention_attribution_profile_f32(
    void* q_raw,
    void* k_raw,
    void* v_raw,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* query,
    void* scratch,
    void* gated,
    void* sink,
    int seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype,
    int mode,
    int repeat
) {
    if (
        q_raw == nullptr || k_raw == nullptr || v_raw == nullptr ||
        q_norm_weight == nullptr || k_norm_weight == nullptr ||
        cache_keys == nullptr || cache_values == nullptr || query == nullptr ||
        scratch == nullptr || gated == nullptr || sink == nullptr
    ) {
        return 1;
    }
    if (seq <= 0 || num_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    if (num_heads % kv_heads != 0) return 3;
    int pos = seq - 1;
    cudaError_t err;
    for (int r = 0; r < repeat; ++r) {
        if (mode == 0) {
            qfast_full_attention_store_cache_query_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(query),
                pos,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 1) {
            qfast_full_attention_qk_only_baseline_profile_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(sink),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 2) {
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 3) {
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
        } else if (mode == 4) {
            qfast_full_attention_profile_v_accumulate_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(gated),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 5) {
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
        } else if (mode == 6) {
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
            qfast_full_attention_profile_v_accumulate_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(gated),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 23 || mode == 24 || mode == 25 || mode == 26) {
            int tile_size = mode == 23 ? 32 : (mode == 24 ? 64 : (mode == 25 ? 128 : 256));
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_profile_qk_scores_splitseq_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                tile_size,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 27 || mode == 28 || mode == 29 || mode == 30) {
            int tile_size = mode == 27 ? 32 : (mode == 28 ? 64 : (mode == 29 ? 128 : 256));
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_profile_qk_scores_splitseq_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                tile_size,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 150 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
        } else if (mode == 31 || mode == 32 || mode == 33 || mode == 34) {
            int tile_size = mode == 31 ? 32 : (mode == 32 ? 64 : (mode == 33 ? 128 : 256));
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_profile_qk_scores_splitseq_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                tile_size,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 170 + static_cast<int>(err);
            qfast_full_attention_profile_v_accumulate_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(gated),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 35 || mode == 36 || mode == 37 || mode == 38) {
            int tile_size = mode == 35 ? 32 : (mode == 36 ? 64 : (mode == 37 ? 128 : 256));
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_splitseq_tile_partial_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                static_cast<size_t>(8 + tile_size) * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                cache_values,
                static_cast<float*>(scratch),
                static_cast<float*>(sink),
                seq,
                tile_size,
                tiles,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 39 || mode == 40 || mode == 41 || mode == 42) {
            int tile_size = mode == 39 ? 32 : (mode == 40 ? 64 : (mode == 41 ? 128 : 256));
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_splitseq_tile_partial_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                static_cast<size_t>(8 + tile_size) * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                cache_values,
                static_cast<float*>(scratch),
                static_cast<float*>(sink),
                seq,
                tile_size,
                tiles,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 180 + static_cast<int>(err);
            qfast_full_attention_splitseq_merge_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                static_cast<const float*>(sink),
                static_cast<float*>(gated),
                tiles,
                num_heads,
                head_dim
            );
        } else if (mode == 43 || mode == 44) {
            int tile_size = mode == 43 ? 32 : 64;
            int tiles = (seq + tile_size - 1) / tile_size;
            qfast_full_attention_store_cache_query_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(query),
                pos,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
            qfast_full_attention_splitseq_tile_partial_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                static_cast<size_t>(8 + tile_size) * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                cache_values,
                static_cast<float*>(scratch),
                static_cast<float*>(sink),
                seq,
                tile_size,
                tiles,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
            qfast_full_attention_splitseq_merge_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                static_cast<const float*>(sink),
                static_cast<float*>(gated),
                tiles,
                num_heads,
                head_dim
            );
        } else if (mode == 7) {
            qfast_full_attention_store_cache_query_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(query),
                pos,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
            qfast_full_attention_profile_v_accumulate_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(gated),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 8 || mode == 9 || mode == 20 || mode == 21 || mode == 22) {
            if (mode == 9 && head_dim != 256) return 4;
            if (mode == 20 && (head_dim != 256 || kv_cache_dtype != 0)) return 4;
            if ((mode == 21 || mode == 22) && head_dim != 256) return 4;
            if (mode == 9) {
                qfast_full_attention_store_cache_gated_warp1_profile_kernel<<<
                    num_heads,
                    32,
                    static_cast<size_t>(seq) * sizeof(float)
                >>>(
                    static_cast<const float*>(q_raw),
                    static_cast<const float*>(k_raw),
                    static_cast<const float*>(v_raw),
                    static_cast<const float*>(q_norm_weight),
                    static_cast<const float*>(k_norm_weight),
                    cache_keys,
                    cache_values,
                    static_cast<float*>(gated),
                    pos,
                    seq,
                    num_heads,
                    kv_heads,
                    head_dim,
                    kv_cache_dtype
                );
            } else if (mode == 20) {
                qfast_full_attention_store_cache_gated_vec2_bf16_kernel<<<
                    num_heads,
                    128,
                    static_cast<size_t>(seq + 8) * sizeof(float)
                >>>(
                    static_cast<const float*>(q_raw),
                    static_cast<const float*>(k_raw),
                    static_cast<const float*>(v_raw),
                    static_cast<const float*>(q_norm_weight),
                    static_cast<const float*>(k_norm_weight),
                    cache_keys,
                    cache_values,
                    static_cast<float*>(gated),
                    pos,
                    seq,
                    num_heads,
                    kv_heads,
                    head_dim
                );
            } else if (mode == 21 || mode == 22) {
                int threads = mode == 21 ? 128 : 64;
                qfast_full_attention_store_cache_gated_threads_per_key_kernel<<<
                    num_heads,
                    threads,
                    static_cast<size_t>(seq + 16) * sizeof(float)
                >>>(
                    static_cast<const float*>(q_raw),
                    static_cast<const float*>(k_raw),
                    static_cast<const float*>(v_raw),
                    static_cast<const float*>(q_norm_weight),
                    static_cast<const float*>(k_norm_weight),
                    cache_keys,
                    cache_values,
                    static_cast<float*>(gated),
                    pos,
                    seq,
                    num_heads,
                    kv_heads,
                    head_dim,
                    kv_cache_dtype
                );
            } else {
                qfast_full_attention_store_cache_gated_kernel<<<
                    num_heads,
                    head_dim,
                    static_cast<size_t>(head_dim + seq) * sizeof(float)
                >>>(
                    static_cast<const float*>(q_raw),
                    static_cast<const float*>(k_raw),
                    static_cast<const float*>(v_raw),
                    static_cast<const float*>(q_norm_weight),
                    static_cast<const float*>(k_norm_weight),
                    cache_keys,
                    cache_values,
                    static_cast<float*>(gated),
                    pos,
                    seq,
                    num_heads,
                    kv_heads,
                    head_dim,
                    kv_cache_dtype
                );
            }
        } else if (mode == 10) {
            if (head_dim != 256) return 4;
            qfast_full_attention_qk_only_warp1_profile_kernel<<<
                num_heads,
                32
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(q_norm_weight),
                cache_keys,
                static_cast<float*>(sink),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 11) {
            qfast_full_attention_store_cache_gated_recompute_scores_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + 16) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(gated),
                pos,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 12) {
            qfast_full_attention_profile_v_accumulate_nowrite_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(sink),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 13) {
            qfast_full_attention_profile_v_read_kernel<<<num_heads, head_dim>>>(
                cache_values,
                static_cast<float*>(sink),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (mode == 14 || mode == 15) {
            int chunks = mode == 14 ? 4 : 8;
            qfast_full_attention_v_accumulate_split_kernel<<<
                dim3(num_heads, chunks),
                head_dim
            >>>(
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(sink),
                seq,
                seq,
                chunks,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 60 + static_cast<int>(err);
            qfast_full_attention_v_accumulate_split_finish_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(sink),
                static_cast<float*>(gated),
                chunks,
                num_heads,
                head_dim
            );
        } else if (mode == 16 || mode == 17) {
            int chunks = mode == 16 ? 4 : 8;
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 70 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 80 + static_cast<int>(err);
            qfast_full_attention_v_accumulate_split_kernel<<<
                dim3(num_heads, chunks),
                head_dim
            >>>(
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(sink),
                seq,
                seq,
                chunks,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 90 + static_cast<int>(err);
            qfast_full_attention_v_accumulate_split_finish_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(sink),
                static_cast<float*>(gated),
                chunks,
                num_heads,
                head_dim
            );
        } else if (mode == 18) {
            int chunks = 4;
            qfast_full_attention_store_cache_query_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(query),
                pos,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);
            qfast_full_attention_profile_qk_scores_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                static_cast<const float*>(query),
                cache_keys,
                static_cast<float*>(scratch),
                seq,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 120 + static_cast<int>(err);
            qfast_full_attention_profile_softmax_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(
                static_cast<float*>(scratch),
                seq
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 130 + static_cast<int>(err);
            qfast_full_attention_v_accumulate_split_kernel<<<
                dim3(num_heads, chunks),
                head_dim
            >>>(
                static_cast<const float*>(scratch),
                cache_values,
                static_cast<float*>(sink),
                seq,
                seq,
                chunks,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 140 + static_cast<int>(err);
            qfast_full_attention_v_accumulate_split_finish_kernel<<<num_heads, head_dim>>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(sink),
                static_cast<float*>(gated),
                chunks,
                num_heads,
                head_dim
            );
        } else if (mode == 19) {
            qfast_full_attention_store_cache_gated_online_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + 16) * sizeof(float)
            >>>(
                static_cast<const float*>(q_raw),
                static_cast<const float*>(k_raw),
                static_cast<const float*>(v_raw),
                static_cast<const float*>(q_norm_weight),
                static_cast<const float*>(k_norm_weight),
                cache_keys,
                cache_values,
                static_cast<float*>(gated),
                pos,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else {
            return 5;
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return 100 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 200 + static_cast<int>(err);
}

__global__ void qfast_full_attention_norm_store_chunk_kernel(
    float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* query_out,
    int batch,
    int seq_start,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    __shared__ float partial[16];
    if (h >= num_heads || t >= batch || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + (static_cast<int64_t>(t) * num_heads + h) * head_dim * 2;
    const float* kh = k_raw + (static_cast<int64_t>(t) * kv_heads + kv_h) * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        partial[warp] = q_ss;
        partial[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? partial[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            partial[0] = q_sum;
            partial[1] = k_sum;
        }
    }
    __syncthreads();

    float q_inv = rsqrtf(partial[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(partial[1] / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[(static_cast<int64_t>(t) * kv_heads + kv_h) * head_dim + i];
    int cache_idx = ((seq_start + t) * num_heads + h) * head_dim + i;
    query_out[(static_cast<int64_t>(t) * num_heads + h) * head_dim + i] = query_i;
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
}

__global__ void qfast_full_attention_qk_scores_chunk_from_qkv_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* scratch,
    int batch,
    int seq_start,
    int score_stride,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    if (h >= num_heads || t >= batch || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    int seq = seq_start + t + 1;
    const float* q_pair = q_raw + (static_cast<int64_t>(t) * num_heads + h) * head_dim * 2;
    const float* kh = k_raw + (static_cast<int64_t>(t) * kv_heads + kv_h) * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        partial[warp] = q_ss;
        partial[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? partial[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            partial[0] = q_sum;
            partial[1] = k_sum;
        }
    }
    __syncthreads();

    float q_inv = rsqrtf(partial[0] / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(partial[1] / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[(static_cast<int64_t>(t) * kv_heads + kv_h) * head_dim + i];
    int cache_idx = ((seq - 1) * num_heads + h) * head_dim + i;
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
    __syncthreads();

    float* scores = scratch + (static_cast<int64_t>(t) * num_heads + h) * score_stride;
    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? partial[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[p] = head_sum * scale;
        }
        __syncthreads();
    }
}

__global__ void qfast_full_attention_profile_softmax_kernel(
    float* scratch,
    int seq
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    float* row = scratch + static_cast<int64_t>(h) * seq;
    float local_max = -INFINITY;
    for (int p = i; p < seq; p += blockDim.x) local_max = fmaxf(local_max, row[p]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) partial[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < (blockDim.x >> 5) ? partial[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) partial[0] = max_score;
    }
    __syncthreads();
    float max_score = partial[0];
    float local_denom = 0.0f;
    for (int p = i; p < seq; p += blockDim.x) {
        float e = expf(row[p] - max_score);
        row[p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) partial[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (blockDim.x >> 5) ? partial[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) partial[1] = 1.0f / denom;
    }
    __syncthreads();
    float inv_denom = partial[1];
    for (int p = i; p < seq; p += blockDim.x) row[p] *= inv_denom;
}

__global__ void qfast_full_attention_profile_v_accumulate_kernel(
    const float* q_raw,
    const float* scratch,
    const void* cache_values,
    float* gated,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    const float* probs = scratch + static_cast<int64_t>(h) * seq;
    const float* q_pair = q_raw + h * head_dim * 2;
    float gate_i = q_pair[head_dim + i];
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += probs[p] * value;
    }
    gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
}

__global__ void qfast_full_attention_profile_v_accumulate_nowrite_kernel(
    const float* scratch,
    const void* cache_values,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    const float* probs = scratch + static_cast<int64_t>(h) * seq;
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += probs[p] * value;
    }
    if (i == 0) sink[h] = out;
}

__global__ void qfast_full_attention_profile_v_read_kernel(
    const void* cache_values,
    float* sink,
    int seq,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += value;
    }
    if (i == 0) sink[h] = out;
}

__global__ void qfast_full_attention_v_accumulate_split_kernel(
    const float* scratch,
    const void* cache_values,
    float* partial,
    int seq,
    int score_stride,
    int chunks,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    int i = threadIdx.x;
    if (h >= num_heads || c >= chunks || i >= head_dim) return;
    int start = (seq * c) / chunks;
    int end = (seq * (c + 1)) / chunks;
    const float* probs = scratch + static_cast<int64_t>(h) * score_stride;
    float out = 0.0f;
    for (int p = start; p < end; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += probs[p] * value;
    }
    partial[(static_cast<int64_t>(c) * num_heads + h) * head_dim + i] = out;
}

__global__ void qfast_full_attention_v_accumulate_split_finish_kernel(
    const float* q_raw,
    const float* partial,
    float* gated,
    int chunks,
    int num_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    float out = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        out += partial[(static_cast<int64_t>(c) * num_heads + h) * head_dim + i];
    }
    const float* q_pair = q_raw + h * head_dim * 2;
    float gate_i = q_pair[head_dim + i];
    gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
}

__global__ void qfast_full_attention_softmax_stride_kernel(
    float* scratch,
    int seq,
    int score_stride
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float partial[];
    float* row = scratch + static_cast<int64_t>(h) * score_stride;
    float local_max = -INFINITY;
    for (int p = i; p < seq; p += blockDim.x) local_max = fmaxf(local_max, row[p]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) partial[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < (blockDim.x >> 5) ? partial[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) partial[0] = max_score;
    }
    __syncthreads();
    float max_score = partial[0];
    float local_denom = 0.0f;
    for (int p = i; p < seq; p += blockDim.x) {
        float e = expf(row[p] - max_score);
        row[p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) partial[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (blockDim.x >> 5) ? partial[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) partial[1] = 1.0f / denom;
    }
    __syncthreads();
    float inv_denom = partial[1];
    for (int p = i; p < seq; p += blockDim.x) row[p] *= inv_denom;
}

__global__ void qfast_full_attention_v_accumulate_stride_kernel(
    const float* q_raw,
    const float* scratch,
    const void* cache_values,
    float* gated,
    int seq,
    int score_stride,
    int num_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= num_heads || i >= head_dim) return;
    const float* probs = scratch + static_cast<int64_t>(h) * score_stride;
    const float* q_pair = q_raw + h * head_dim * 2;
    float gate_i = q_pair[head_dim + i];
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += probs[p] * value;
    }
    gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
}

__global__ void qfast_increment_seq_kernel(int* seq_ptr, int max_seq, int* error) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int old_seq = *seq_ptr;
    if (old_seq >= max_seq) {
        *error = 1;
        return;
    }
    *seq_ptr = old_seq + 1;
}

__global__ void qfast_full_attention_store_cache_gated_device_seq_kernel(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_weight,
    const float* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    float* gated,
    const int* seq_ptr,
    int max_seq,
    int num_heads,
    int kv_heads,
    int head_dim,
    int kv_cache_dtype
) {
    int seq = *seq_ptr;
    int pos = seq - 1;
    if (seq <= 0 || seq > max_seq) return;

    int h = blockIdx.x;
    int i = threadIdx.x;
    int lane = i & 31;
    int warp = i >> 5;
    extern __shared__ float scores[];
    if (h >= num_heads || i >= head_dim) return;

    int repeat = num_heads / kv_heads;
    int kv_h = h / repeat;
    const float* q_pair = q_raw + h * head_dim * 2;
    const float* kh = k_raw + kv_h * head_dim;

    float q_ss = q_pair[i] * q_pair[i];
    float k_ss = kh[i] * kh[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_ss += __shfl_down_sync(0xffffffff, q_ss, offset);
        k_ss += __shfl_down_sync(0xffffffff, k_ss, offset);
    }
    if (lane == 0) {
        scores[warp] = q_ss;
        scores[8 + warp] = k_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float q_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        float k_sum = lane < (head_dim >> 5) ? scores[8 + lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum += __shfl_down_sync(0xffffffff, q_sum, offset);
            k_sum += __shfl_down_sync(0xffffffff, k_sum, offset);
        }
        if (lane == 0) {
            scores[0] = q_sum;
            scores[1] = k_sum;
        }
    }
    __syncthreads();
    q_ss = scores[0];
    k_ss = scores[1];
    float q_inv = rsqrtf(q_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float k_inv = rsqrtf(k_ss / static_cast<float>(head_dim) + 1.0e-6f);
    float query_i = q_pair[i] * q_inv * (1.0f + q_norm_weight[i]);
    float gate_i = q_pair[head_dim + i];
    int cache_idx = (pos * num_heads + h) * head_dim + i;
    float key_value = kh[i] * k_inv * (1.0f + k_norm_weight[i]);
    float value_value = v_raw[kv_h * head_dim + i];
    if (kv_cache_dtype == 1) {
        static_cast<float*>(cache_keys)[cache_idx] = key_value;
        static_cast<float*>(cache_values)[cache_idx] = value_value;
    } else {
        static_cast<uint16_t*>(cache_keys)[cache_idx] = float_to_bf16_bits_device_qfast(key_value);
        static_cast<uint16_t*>(cache_values)[cache_idx] = float_to_bf16_bits_device_qfast(value_value);
    }
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(head_dim));
    for (int p = 0; p < seq; ++p) {
        int idx = (p * num_heads + h) * head_dim + i;
        float key = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_keys)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_keys)[idx]);
        float dot = query_i * key;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) scores[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float head_sum = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                head_sum += __shfl_down_sync(0xffffffff, head_sum, offset);
            }
            if (lane == 0) scores[head_dim + p] = head_sum * scale;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int p = i; p < seq; p += head_dim) {
        float s = scores[head_dim + p];
        if (s > local_max) local_max = s;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) scores[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float max_score = lane < (head_dim >> 5) ? scores[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
        if (lane == 0) scores[0] = max_score;
    }
    __syncthreads();
    float max_score = scores[0];
    float local_denom = 0.0f;
    for (int p = i; p < seq; p += head_dim) {
        float e = expf(scores[head_dim + p] - max_score);
        scores[head_dim + p] = e;
        local_denom += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_denom += __shfl_down_sync(0xffffffff, local_denom, offset);
    }
    if (lane == 0) scores[warp] = local_denom;
    __syncthreads();
    if (warp == 0) {
        float denom = lane < (head_dim >> 5) ? scores[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            denom += __shfl_down_sync(0xffffffff, denom, offset);
        }
        if (lane == 0) scores[1] = denom;
    }
    __syncthreads();
    float inv_denom = 1.0f / scores[1];
    float out = 0.0f;
    for (int p = 0; p < seq; ++p) {
        float prob = scores[head_dim + p] * inv_denom;
        int idx = (p * num_heads + h) * head_dim + i;
        float value = kv_cache_dtype == 1
            ? static_cast<const float*>(cache_values)[idx]
            : bf16_bits_to_float_device_qfast(static_cast<const uint16_t*>(cache_values)[idx]);
        out += prob * value;
    }
    gated[h * head_dim + i] = out / (1.0f + expf(-gate_i));
}

static inline int qfast_launch_bf16_gemv(
    const uint16_t* weight,
    const float* x,
    float* out,
    int rows,
    int cols
) {
    qfast_bf16_gemv_kernel<<<rows, 256, 256 * sizeof(float)>>>(weight, x, out, rows, cols);
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

static inline int qfast_launch_bf16_three_gemv(
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    const uint16_t* weight_c,
    const float* x,
    float* out_a,
    float* out_b,
    float* out_c,
    int rows_a,
    int rows_b,
    int rows_c,
    int cols
) {
    qfast_bf16_three_gemv_kernel<<<rows_a + rows_b + rows_c, 256, 256 * sizeof(float)>>>(
        weight_a,
        weight_b,
        weight_c,
        x,
        out_a,
        out_b,
        out_c,
        rows_a,
        rows_b,
        rows_c,
        cols
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

void* qfast_cuda_malloc_bytes(uint64_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    if (err != cudaSuccess) return nullptr;
    return ptr;
}

void qfast_cuda_free(void* ptr) {
    if (ptr != nullptr) cudaFree(ptr);
}

int qfast_cuda_copy_host_to_device(void* dst, const void* src, uint64_t bytes) {
    if (dst == nullptr || src == nullptr) return 1;
    cudaError_t err = cudaMemcpy(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice);
    return err == cudaSuccess ? 0 : 10 + static_cast<int>(err);
}

int qfast_cuda_copy_device_to_host(void* dst, const void* src, uint64_t bytes) {
    if (dst == nullptr || src == nullptr) return 1;
    cudaError_t err = cudaMemcpy(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? 0 : 10 + static_cast<int>(err);
}

int qfast_cuda_copy_device_to_device(void* dst, const void* src, uint64_t bytes) {
    if (dst == nullptr || src == nullptr) return 1;
    cudaError_t err = cudaMemcpy(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice);
    return err == cudaSuccess ? 0 : 10 + static_cast<int>(err);
}

int qfast_cuda_memset_zero(void* ptr, uint64_t bytes) {
    if (ptr == nullptr) return 1;
    cudaError_t err = cudaMemset(ptr, 0, static_cast<size_t>(bytes));
    return err == cudaSuccess ? 0 : 10 + static_cast<int>(err);
}

__global__ void qfast_selected_old_kv_scratch_gather_int8_bf16_kernel(
    const int8_t* old_k_values,
    const int8_t* old_v_values,
    const float* old_k_scales,
    const float* old_v_scales,
    const uint16_t* recent_k_values,
    const uint16_t* recent_v_values,
    uint16_t* scratch_k_values,
    uint16_t* scratch_v_values,
    int old_tokens,
    int recent_tokens,
    int heads,
    int head_dim
) {
    int64_t total_tokens = static_cast<int64_t>(old_tokens) + static_cast<int64_t>(recent_tokens);
    int64_t total_values = total_tokens * static_cast<int64_t>(heads) * static_cast<int64_t>(head_dim);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; idx < total_values; idx += stride) {
        int64_t token = idx / (static_cast<int64_t>(heads) * static_cast<int64_t>(head_dim));
        int64_t token_offset = idx % (static_cast<int64_t>(heads) * static_cast<int64_t>(head_dim));
        int64_t head = token_offset / static_cast<int64_t>(head_dim);
        int64_t dim = token_offset % static_cast<int64_t>(head_dim);
        int64_t dst_idx = idx;
        if (token < static_cast<int64_t>(old_tokens)) {
            int64_t old_token = token;
            int64_t old_linear = ((old_token * static_cast<int64_t>(heads) + head) * static_cast<int64_t>(head_dim)) + dim;
            int64_t scale_idx = old_token * static_cast<int64_t>(heads) + head;
            float k_value = static_cast<float>(old_k_values[old_linear]) * old_k_scales[scale_idx];
            float v_value = static_cast<float>(old_v_values[old_linear]) * old_v_scales[scale_idx];
            scratch_k_values[dst_idx] = float_to_bf16_bits_device_qfast(k_value);
            scratch_v_values[dst_idx] = float_to_bf16_bits_device_qfast(v_value);
        } else {
            int64_t recent_token = token - static_cast<int64_t>(old_tokens);
            int64_t recent_linear = ((recent_token * static_cast<int64_t>(heads) + head) * static_cast<int64_t>(head_dim)) + dim;
            scratch_k_values[dst_idx] = recent_k_values[recent_linear];
            scratch_v_values[dst_idx] = recent_v_values[recent_linear];
        }
    }
}

int qfast_selected_old_kv_scratch_gather_int8_bf16(
    void* old_k_values,
    void* old_v_values,
    void* old_k_scales,
    void* old_v_scales,
    void* recent_k_values,
    void* recent_v_values,
    void* scratch_k_values,
    void* scratch_v_values,
    int old_tokens,
    int recent_tokens,
    int heads,
    int head_dim,
    int repeat
) {
    if (
        old_k_values == nullptr ||
        old_v_values == nullptr ||
        old_k_scales == nullptr ||
        old_v_scales == nullptr ||
        recent_k_values == nullptr ||
        recent_v_values == nullptr ||
        scratch_k_values == nullptr ||
        scratch_v_values == nullptr
    ) {
        return 1;
    }
    if (old_tokens < 0 || recent_tokens < 0 || heads <= 0 || head_dim <= 0 || repeat <= 0) {
        return 2;
    }
    int64_t total_values = (static_cast<int64_t>(old_tokens) + static_cast<int64_t>(recent_tokens)) *
                           static_cast<int64_t>(heads) *
                           static_cast<int64_t>(head_dim);
    if (total_values <= 0) {
        return 3;
    }
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((total_values + block.x - 1) / block.x));
    grid.x = grid.x == 0 ? 1 : grid.x;
    for (int i = 0; i < repeat; ++i) {
        qfast_selected_old_kv_scratch_gather_int8_bf16_kernel<<<grid, block>>>(
            static_cast<const int8_t*>(old_k_values),
            static_cast<const int8_t*>(old_v_values),
            static_cast<const float*>(old_k_scales),
            static_cast<const float*>(old_v_scales),
            static_cast<const uint16_t*>(recent_k_values),
            static_cast<const uint16_t*>(recent_v_values),
            static_cast<uint16_t*>(scratch_k_values),
            static_cast<uint16_t*>(scratch_v_values),
            old_tokens,
            recent_tokens,
            heads,
            head_dim
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return 10 + static_cast<int>(err);
        }
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

__global__ void qfast_bf16_kv_attention_f32_kernel(
    const float* query,
    const uint16_t* key_values,
    const uint16_t* value_values,
    float* output,
    int tokens,
    int heads,
    int head_dim
) {
    extern __shared__ float shared[];
    float* scores = shared;
    float* reduce = shared + tokens;
    int head = blockIdx.x;
    int lane = threadIdx.x;
    if (head >= heads) return;
    const float inv_sqrt = rsqrtf(static_cast<float>(head_dim));
    const int q_base = head * head_dim;

    float local_max = -3.4028234663852886e38f;
    for (int t = lane; t < tokens; t += blockDim.x) {
        float score = 0.0f;
        int kv_base = (t * heads + head) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            score += query[q_base + d] * bf16_bits_to_float_device_qfast(key_values[kv_base + d]);
        }
        score *= inv_sqrt;
        scores[t] = score;
        local_max = fmaxf(local_max, score);
    }
    reduce[lane] = local_max;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset) reduce[lane] = fmaxf(reduce[lane], reduce[lane + offset]);
        __syncthreads();
    }
    float max_score = reduce[0];

    float local_sum = 0.0f;
    for (int t = lane; t < tokens; t += blockDim.x) {
        float value = expf(scores[t] - max_score);
        scores[t] = value;
        local_sum += value;
    }
    reduce[lane] = local_sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    float denom = fmaxf(reduce[0], 1.0e-20f);

    for (int d = lane; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < tokens; ++t) {
            int kv_idx = (t * heads + head) * head_dim + d;
            acc += (scores[t] / denom) * bf16_bits_to_float_device_qfast(value_values[kv_idx]);
        }
        output[q_base + d] = acc;
    }
}

int qfast_bf16_kv_attention_f32(
    void* query,
    void* key_values,
    void* value_values,
    void* output,
    int tokens,
    int heads,
    int head_dim,
    int repeat
) {
    if (query == nullptr || key_values == nullptr || value_values == nullptr || output == nullptr) return 1;
    if (tokens <= 0 || heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    size_t shared_bytes = (static_cast<size_t>(tokens) + 256u) * sizeof(float);
    dim3 grid(heads);
    dim3 block(256);
    for (int i = 0; i < repeat; ++i) {
        qfast_bf16_kv_attention_f32_kernel<<<grid, block, shared_bytes>>>(
            static_cast<const float*>(query),
            static_cast<const uint16_t*>(key_values),
            static_cast<const uint16_t*>(value_values),
            static_cast<float*>(output),
            tokens,
            heads,
            head_dim
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return 10 + static_cast<int>(err);
        }
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

__global__ void qfast_selected_old_kv_direct_attention_int8_bf16_kernel(
    const float* query,
    const int8_t* old_k_values,
    const int8_t* old_v_values,
    const float* old_k_scales,
    const float* old_v_scales,
    const uint16_t* recent_k_values,
    const uint16_t* recent_v_values,
    float* output,
    int old_tokens,
    int recent_tokens,
    int heads,
    int head_dim
) {
    extern __shared__ float shared[];
    float* scores = shared;
    float* reduce = shared + old_tokens + recent_tokens;
    int head = blockIdx.x;
    int lane = threadIdx.x;
    if (head >= heads) return;

    int total_tokens = old_tokens + recent_tokens;
    int q_base = head * head_dim;
    float inv_sqrt = rsqrtf(static_cast<float>(head_dim));
    float local_max = -3.4028234663852886e38f;

    for (int t = lane; t < total_tokens; t += blockDim.x) {
        float score = 0.0f;
        if (t < old_tokens) {
            int old_base = (t * heads + head) * head_dim;
            int scale_idx = t * heads + head;
            float scale = old_k_scales[scale_idx];
            for (int d = 0; d < head_dim; ++d) {
                score += query[q_base + d] * (static_cast<float>(old_k_values[old_base + d]) * scale);
            }
        } else {
            int recent_t = t - old_tokens;
            int recent_base = (recent_t * heads + head) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                score += query[q_base + d] * bf16_bits_to_float_device_qfast(recent_k_values[recent_base + d]);
            }
        }
        score *= inv_sqrt;
        scores[t] = score;
        local_max = fmaxf(local_max, score);
    }
    reduce[lane] = local_max;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset) reduce[lane] = fmaxf(reduce[lane], reduce[lane + offset]);
        __syncthreads();
    }
    float max_score = reduce[0];

    float local_sum = 0.0f;
    for (int t = lane; t < total_tokens; t += blockDim.x) {
        float value = expf(scores[t] - max_score);
        scores[t] = value;
        local_sum += value;
    }
    reduce[lane] = local_sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    float denom = fmaxf(reduce[0], 1.0e-20f);

    for (int d = lane; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < total_tokens; ++t) {
            float prob = scores[t] / denom;
            if (t < old_tokens) {
                int old_idx = (t * heads + head) * head_dim + d;
                int scale_idx = t * heads + head;
                acc += prob * (static_cast<float>(old_v_values[old_idx]) * old_v_scales[scale_idx]);
            } else {
                int recent_t = t - old_tokens;
                int recent_idx = (recent_t * heads + head) * head_dim + d;
                acc += prob * bf16_bits_to_float_device_qfast(recent_v_values[recent_idx]);
            }
        }
        output[q_base + d] = acc;
    }
}

int qfast_selected_old_kv_direct_attention_int8_bf16_f32(
    void* query,
    void* old_k_values,
    void* old_v_values,
    void* old_k_scales,
    void* old_v_scales,
    void* recent_k_values,
    void* recent_v_values,
    void* output,
    int old_tokens,
    int recent_tokens,
    int heads,
    int head_dim,
    int repeat
) {
    if (
        query == nullptr || old_k_values == nullptr || old_v_values == nullptr ||
        old_k_scales == nullptr || old_v_scales == nullptr ||
        recent_k_values == nullptr || recent_v_values == nullptr || output == nullptr
    ) {
        return 1;
    }
    if (old_tokens < 0 || recent_tokens < 0 || heads <= 0 || head_dim <= 0 || repeat <= 0) return 2;
    int total_tokens = old_tokens + recent_tokens;
    if (total_tokens <= 0) return 3;
    size_t shared_bytes = (static_cast<size_t>(total_tokens) + 256u) * sizeof(float);
    dim3 grid(heads);
    dim3 block(256);
    for (int i = 0; i < repeat; ++i) {
        qfast_selected_old_kv_direct_attention_int8_bf16_kernel<<<grid, block, shared_bytes>>>(
            static_cast<const float*>(query),
            static_cast<const int8_t*>(old_k_values),
            static_cast<const int8_t*>(old_v_values),
            static_cast<const float*>(old_k_scales),
            static_cast<const float*>(old_v_scales),
            static_cast<const uint16_t*>(recent_k_values),
            static_cast<const uint16_t*>(recent_v_values),
            static_cast<float*>(output),
            old_tokens,
            recent_tokens,
            heads,
            head_dim
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return 10 + static_cast<int>(err);
        }
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_f32(
    void* packed,
    void* x,
    void* out,
    int rows,
    int cols,
    int repeat
) {
    if (packed == nullptr || x == nullptr || out == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    dim3 grid(tiles_per_group);
    dim3 block(256);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_kernel<<<grid, block>>>(
            static_cast<const uint8_t*>(packed),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            rows,
            cols,
            col_groups,
            tiles_per_group
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_silu_mul_f32(
    void* gate,
    void* up,
    void* out,
    int n,
    int repeat
) {
    if (gate == nullptr || up == nullptr || out == nullptr) return 1;
    if (n <= 0 || repeat <= 0) return 2;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_silu_mul_kernel<<<(n + 255) / 256, 256>>>(
            static_cast<const float*>(gate),
            static_cast<const float*>(up),
            static_cast<float*>(out),
            n
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_dual_gemv_f32(
    void* packed_a,
    void* packed_b,
    void* x,
    void* out_a,
    void* out_b,
    int rows,
    int cols,
    int repeat
) {
    if (packed_a == nullptr || packed_b == nullptr || x == nullptr || out_a == nullptr || out_b == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    dim3 grid(tiles_per_group);
    dim3 block(256);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_kernel<<<grid, block>>>(
            static_cast<const uint8_t*>(packed_a),
            static_cast<const uint8_t*>(packed_b),
            static_cast<const float*>(x),
            static_cast<float*>(out_a),
            static_cast<float*>(out_b),
            rows,
            cols,
            col_groups,
            tiles_per_group
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_warpgroup_f32(
    void* packed,
    void* x,
    void* out,
    int rows,
    int cols,
    int repeat
) {
    if (packed == nullptr || x == nullptr || out == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    dim3 grid(tiles_per_group);
    dim3 block(256);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_warpgroup_kernel<<<grid, block>>>(
            static_cast<const uint8_t*>(packed),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            rows,
            cols,
            col_groups,
            tiles_per_group
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_multirow_f32(
    void* packed,
    void* x,
    void* out,
    int rows,
    int cols,
    int rows_per_block,
    int warps_per_row,
    int repeat
) {
    if (packed == nullptr || x == nullptr || out == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || rows_per_block <= 0 || warps_per_row <= 0 || repeat <= 0) return 2;
    if (rows_per_block * warps_per_row > 16) return 3;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    dim3 grid((rows + rows_per_block - 1) / rows_per_block);
    dim3 block(rows_per_block * warps_per_row * 32);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_multirow_kernel<<<grid, block>>>(
            static_cast<const uint8_t*>(packed),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            rows,
            cols,
            col_groups,
            tiles_per_group,
            rows_per_block,
            warps_per_row
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_multiwarp_f32(
    void* packed,
    void* x,
    void* out,
    int rows,
    int cols,
    int warps_per_block,
    int repeat
) {
    if (packed == nullptr || x == nullptr || out == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || warps_per_block <= 0 || repeat <= 0) return 2;
    if (warps_per_block > 8) return 3;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    dim3 grid(rows);
    dim3 block(warps_per_block * 32);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_multiwarp_kernel<<<grid, block>>>(
            static_cast<const uint8_t*>(packed),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            rows,
            cols,
            col_groups,
            tiles_per_group
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_splitk_f32(
    void* packed,
    void* x,
    void* out,
    void* partials,
    int rows,
    int cols,
    int split_k,
    int repeat
) {
    if (packed == nullptr || x == nullptr || out == nullptr || partials == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || split_k <= 1 || repeat <= 0) return 2;
    if (split_k > 64) return 3;
    int col_groups = (cols + 63) / 64;
    int tiles_per_group = (rows + 7) / 8;
    if (split_k > col_groups) split_k = col_groups;
    dim3 grid_partial(tiles_per_group, split_k);
    dim3 grid_reduce(tiles_per_group);
    dim3 block(256);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_splitk_partial_kernel<<<grid_partial, block>>>(
            static_cast<const uint8_t*>(packed),
            static_cast<const float*>(x),
            static_cast<float*>(partials),
            rows,
            cols,
            col_groups,
            tiles_per_group,
            split_k
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
        qfast_int4_tile8x64_gemv_splitk_reduce_kernel<<<grid_reduce, block>>>(
            static_cast<const float*>(partials),
            static_cast<float*>(out),
            rows,
            split_k
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_bf16_gemv_batch_f32(
    void* weight,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (weight == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_bf16_gemv_batch_kernel<<<dim3(rows, batch), 256, 256 * sizeof(float)>>>(
            static_cast<const uint16_t*>(weight),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_bf16_gemv_f32(
    void* weight,
    void* x,
    void* out,
    int rows,
    int cols,
    int repeat
) {
    if (weight == nullptr || x == nullptr || out == nullptr) return 1;
    if (rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_bf16_gemv_kernel<<<rows, 256, 256 * sizeof(float)>>>(
            static_cast<const uint16_t*>(weight),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            rows,
            cols
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_embedding_lookup_bf16_batch_f32(
    void* embed,
    void* token_ids,
    void* out,
    int batch,
    int rows,
    int cols
) {
    if (embed == nullptr || token_ids == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0) return 2;
    qfast_bf16_embedding_batch_kernel<<<dim3((cols + 255) / 256, batch), 256>>>(
        static_cast<const uint16_t*>(embed),
        static_cast<const int*>(token_ids),
        static_cast<float*>(out),
        batch,
        rows,
        cols
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_rms_norm_rows_f32(
    void* x,
    void* weight,
    void* partial,
    void* out,
    int batch,
    int cols,
    float eps,
    int partial_count
) {
    if (x == nullptr || weight == nullptr || partial == nullptr || out == nullptr) return 1;
    if (batch <= 0 || cols <= 0 || partial_count <= 0) return 2;
    int threads = 256;
    qfast_sum_squares_rows_kernel<<<dim3(partial_count, batch), threads>>>(
        static_cast<const float*>(x), static_cast<float*>(partial), batch, cols
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_rows_kernel<<<dim3((cols + threads - 1) / threads, batch), threads>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(partial),
        static_cast<float*>(out),
        batch,
        cols,
        eps,
        partial_count
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return 20 + static_cast<int>(err);
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_add_rows_f32(
    void* a,
    void* b,
    void* out,
    int batch,
    int cols,
    int repeat
) {
    if (a == nullptr || b == nullptr || out == nullptr) return 1;
    if (batch <= 0 || cols <= 0 || repeat <= 0) return 2;
    int n = batch * cols;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_add_kernel<<<blocks, threads>>>(
            static_cast<const float*>(a),
            static_cast<const float*>(b),
            static_cast<float*>(out),
            n
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_mlp_batch_f32(
    void* gate,
    void* up,
    void* down,
    void* x,
    void* scratch_mid,
    void* out,
    int batch,
    int hidden,
    int intermediate,
    int repeat
) {
    if (
        gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
        scratch_mid == nullptr || out == nullptr
    ) {
        return 1;
    }
    if (batch <= 0 || hidden <= 0 || intermediate <= 0 || repeat <= 0) return 2;
    int gate_col_groups = (hidden + 63) / 64;
    int gate_tiles = (intermediate + 7) / 8;
    int down_col_groups = (intermediate + 63) / 64;
    int down_tiles = (hidden + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_silu_batch_kernel<<<dim3(gate_tiles, batch), 256>>>(
            static_cast<const uint8_t*>(gate),
            static_cast<const uint8_t*>(up),
            static_cast<const float*>(x),
            static_cast<float*>(scratch_mid),
            batch,
            intermediate,
            hidden,
            gate_col_groups,
            gate_tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
        qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(down_tiles, batch), 256>>>(
            static_cast<const uint8_t*>(down),
            static_cast<const float*>(scratch_mid),
            static_cast<float*>(out),
            batch,
            hidden,
            intermediate,
            down_col_groups,
            down_tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_int4_qkv_z_proj_batch_baseline_f32(
    void* qkv,
    void* z_proj,
    void* x,
    void* out_qkv,
    void* out_z,
    int batch,
    int hidden,
    int channels,
    int v_flat,
    int repeat
) {
    if (qkv == nullptr || z_proj == nullptr || x == nullptr || out_qkv == nullptr || out_z == nullptr) {
        return 1;
    }
    if (batch <= 0 || hidden <= 0 || channels <= 0 || v_flat <= 0 || repeat <= 0) return 2;
    for (int i = 0; i < repeat; ++i) {
        int code = qfast_launch_tile8x64_two_gemv_batch(
            static_cast<const uint8_t*>(qkv),
            static_cast<const uint8_t*>(z_proj),
            static_cast<const float*>(x),
            static_cast<float*>(out_qkv),
            static_cast<float*>(out_z),
            batch,
            channels,
            v_flat,
            hidden
        );
        if (code != 0) return 10 + code;
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_int4_qkv_z_proj_batch_grouped_v1_f32(
    void* qkv,
    void* z_proj,
    void* x,
    void* out_qkv,
    void* out_z,
    int batch,
    int hidden,
    int channels,
    int v_flat,
    int repeat
) {
    if (qkv == nullptr || z_proj == nullptr || x == nullptr || out_qkv == nullptr || out_z == nullptr) {
        return 1;
    }
    if (batch <= 0 || hidden <= 0 || channels <= 0 || v_flat <= 0 || repeat <= 0) return 2;
    for (int i = 0; i < repeat; ++i) {
        int code = qfast_launch_tile8x64_qkv_z_grouped_batch(
            static_cast<const uint8_t*>(qkv),
            static_cast<const uint8_t*>(z_proj),
            static_cast<const float*>(x),
            static_cast<float*>(out_qkv),
            static_cast<float*>(out_z),
            batch,
            channels,
            v_flat,
            hidden
        );
        if (code != 0) return 10 + code;
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_int4_qkv_z_proj_batch_grouped_v2_f32(
    void* grouped_qkv_z,
    void* x,
    void* out_qkv,
    void* out_z,
    int batch,
    int hidden,
    int channels,
    int v_flat,
    int repeat
) {
    if (grouped_qkv_z == nullptr || x == nullptr || out_qkv == nullptr || out_z == nullptr) {
        return 1;
    }
    if (batch <= 0 || hidden <= 0 || channels <= 0 || v_flat <= 0 || repeat <= 0) return 2;
    for (int i = 0; i < repeat; ++i) {
        int code = qfast_launch_tile8x64_qkv_z_interleaved_batch(
            static_cast<const uint8_t*>(grouped_qkv_z),
            static_cast<const float*>(x),
            static_cast<float*>(out_qkv),
            static_cast<float*>(out_z),
            batch,
            channels,
            v_flat,
            hidden
        );
        if (code != 0) return 10 + code;
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_linear_attention_proj_batch_f32(
    void* qkv,
    void* a_proj,
    void* b_proj,
    void* z_proj,
    void* x,
    void* out_qkv,
    void* out_a,
    void* out_b,
    void* out_z,
    int batch,
    int hidden,
    int channels,
    int v_flat,
    int heads,
    int repeat
) {
    if (
        qkv == nullptr || a_proj == nullptr || b_proj == nullptr || z_proj == nullptr ||
        x == nullptr || out_qkv == nullptr || out_a == nullptr || out_b == nullptr || out_z == nullptr
    ) {
        return 1;
    }
    if (batch <= 0 || hidden <= 0 || channels <= 0 || v_flat <= 0 || heads <= 0 || repeat <= 0) return 2;
    int col_groups = (hidden + 63) / 64;
    int head_tiles = (heads + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        int code = qfast_launch_tile8x64_two_gemv_batch(
            static_cast<const uint8_t*>(qkv),
            static_cast<const uint8_t*>(z_proj),
            static_cast<const float*>(x),
            static_cast<float*>(out_qkv),
            static_cast<float*>(out_z),
            batch,
            channels,
            v_flat,
            hidden
        );
        if (code != 0) return 10 + code;
        qfast_int4_tile8x64_dual_gemv_batch_kernel<<<dim3(head_tiles, batch), 256>>>(
            static_cast<const uint8_t*>(a_proj),
            static_cast<const uint8_t*>(b_proj),
            static_cast<const float*>(x),
            static_cast<float*>(out_a),
            static_cast<float*>(out_b),
            batch,
            heads,
            hidden,
            col_groups,
            head_tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_linear_attention_scan_batch_f32(
    void* mixed,
    void* a,
    void* b,
    void* z,
    void* conv_weight,
    void* a_log,
    void* dt_bias,
    void* norm_weight,
    void* conv_state,
    void* recurrent_state,
    void* conv_out,
    void* core,
    int batch,
    int channels,
    int heads,
    int key_dim,
    int value_dim,
    int conv_kernel,
    int repeat
) {
    if (
        mixed == nullptr || a == nullptr || b == nullptr || z == nullptr ||
        conv_weight == nullptr || a_log == nullptr || dt_bias == nullptr ||
        norm_weight == nullptr || conv_state == nullptr || recurrent_state == nullptr ||
        conv_out == nullptr || core == nullptr
    ) {
        return 1;
    }
    if (
        batch <= 0 || channels <= 0 || heads <= 0 || key_dim <= 0 ||
        value_dim <= 0 || conv_kernel <= 0 || repeat <= 0
    ) {
        return 2;
    }
    int v_flat = heads * value_dim;
    int threads = 256;
    int channels_blocks = (channels + threads - 1) / threads;
    cudaError_t err;
    for (int r = 0; r < repeat; ++r) {
        for (int t = 0; t < batch; ++t) {
            const float* mixed_t = static_cast<const float*>(mixed) + static_cast<int64_t>(t) * channels;
            const float* a_t = static_cast<const float*>(a) + static_cast<int64_t>(t) * heads;
            const float* b_t = static_cast<const float*>(b) + static_cast<int64_t>(t) * heads;
            const float* z_t = static_cast<const float*>(z) + static_cast<int64_t>(t) * v_flat;
            float* conv_out_t = static_cast<float*>(conv_out) + static_cast<int64_t>(t) * channels;
            float* core_t = static_cast<float*>(core) + static_cast<int64_t>(t) * v_flat;
            qfast_linear_conv_state_kernel<<<channels_blocks, threads>>>(
                mixed_t,
                static_cast<const float*>(conv_weight),
                static_cast<float*>(conv_state),
                conv_out_t,
                channels,
                conv_kernel
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return 10 + static_cast<int>(err);
            qfast_linear_delta_state_kernel<<<heads, value_dim, value_dim * sizeof(float)>>>(
                conv_out_t,
                a_t,
                b_t,
                z_t,
                static_cast<const float*>(a_log),
                static_cast<const float*>(dt_bias),
                static_cast<const float*>(norm_weight),
                static_cast<float*>(recurrent_state),
                core_t,
                heads,
                key_dim,
                value_dim
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return 20 + static_cast<int>(err);
        }
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 30 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_batch_f32(
    void* weight,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (weight == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(tiles, batch), 256>>>(
            static_cast<const uint8_t*>(weight),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_batch4_f32(
    void* weight,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (weight == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    int token_tiles = (batch + 3) / 4;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_batch4_kernel<<<dim3(tiles, token_tiles), 256>>>(
            static_cast<const uint8_t*>(weight),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_gemv_batch8_f32(
    void* weight,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (weight == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    int token_tiles = (batch + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_gemv_batch8_kernel<<<dim3(tiles, token_tiles), 256>>>(
            static_cast<const uint8_t*>(weight),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_dual_gemv_silu_batch_f32(
    void* gate,
    void* up,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (gate == nullptr || up == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_silu_batch_kernel<<<dim3(tiles, batch), 256>>>(
            static_cast<const uint8_t*>(gate),
            static_cast<const uint8_t*>(up),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_dual_gemv_silu_batch4_f32(
    void* gate,
    void* up,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (gate == nullptr || up == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    int token_tiles = (batch + 3) / 4;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_silu_batch4_kernel<<<dim3(tiles, token_tiles), 256>>>(
            static_cast<const uint8_t*>(gate),
            static_cast<const uint8_t*>(up),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_int4_tile8x64_dual_gemv_silu_batch8_f32(
    void* gate,
    void* up,
    void* x,
    void* out,
    int batch,
    int rows,
    int cols,
    int repeat
) {
    if (gate == nullptr || up == nullptr || x == nullptr || out == nullptr) return 1;
    if (batch <= 0 || rows <= 0 || cols <= 0 || repeat <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    int token_tiles = (batch + 7) / 8;
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_silu_batch8_kernel<<<dim3(tiles, token_tiles), 256>>>(
            static_cast<const uint8_t*>(gate),
            static_cast<const uint8_t*>(up),
            static_cast<const float*>(x),
            static_cast<float*>(out),
            batch,
            rows,
            cols,
            col_groups,
            tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_linear_layer_chunk_int4_tile8x64_f32(
    void* qkv,
    void* a_proj,
    void* b_proj,
    void* z_proj,
    void* attn_out_proj,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* conv_weight,
    void* a_log,
    void* dt_bias,
    void* linear_norm_weight,
    void* conv_state,
    void* recurrent_state,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int batch,
    int hidden,
    int intermediate,
    int channels,
    int heads,
    int key_dim,
    int value_dim,
    int conv_kernel,
    float eps,
    int partial_count,
    int repeat
) {
    if (
        qkv == nullptr || a_proj == nullptr || b_proj == nullptr || z_proj == nullptr ||
        attn_out_proj == nullptr || gate == nullptr || up == nullptr || down == nullptr ||
        x == nullptr || input_norm_weight == nullptr || post_norm_weight == nullptr ||
        conv_weight == nullptr || a_log == nullptr || dt_bias == nullptr ||
        linear_norm_weight == nullptr || conv_state == nullptr || recurrent_state == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr || scratch_mixed == nullptr ||
        scratch_a == nullptr || scratch_b == nullptr || scratch_z == nullptr ||
        scratch_conv_out == nullptr || scratch_core == nullptr || scratch_attn_out == nullptr ||
        scratch_residual == nullptr || scratch_post == nullptr || scratch_mid == nullptr ||
        scratch_mlp == nullptr || out == nullptr
    ) {
        return 1;
    }
    if (
        batch <= 0 || hidden <= 0 || intermediate <= 0 || channels <= 0 ||
        heads <= 0 || key_dim <= 0 || value_dim <= 0 || conv_kernel <= 0 ||
        partial_count <= 0 || repeat <= 0
    ) {
        return 2;
    }
    int v_flat = heads * value_dim;
    if (channels != (heads / 2) * key_dim * 2 + v_flat) return 3;

    const uint8_t* qkv_w = static_cast<const uint8_t*>(qkv);
    const uint8_t* a_w = static_cast<const uint8_t*>(a_proj);
    const uint8_t* b_w = static_cast<const uint8_t*>(b_proj);
    const uint8_t* z_w = static_cast<const uint8_t*>(z_proj);
    const uint8_t* out_w = static_cast<const uint8_t*>(attn_out_proj);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    const float* x_f = static_cast<const float*>(x);
    const float* in_norm = static_cast<const float*>(input_norm_weight);
    const float* post_norm = static_cast<const float*>(post_norm_weight);
    const float* conv_w = static_cast<const float*>(conv_weight);
    const float* a_log_f = static_cast<const float*>(a_log);
    const float* dt_bias_f = static_cast<const float*>(dt_bias);
    const float* linear_norm = static_cast<const float*>(linear_norm_weight);
    float* conv_state_f = static_cast<float*>(conv_state);
    float* recurrent_state_f = static_cast<float*>(recurrent_state);
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* mixed = static_cast<float*>(scratch_mixed);
    float* a_buf = static_cast<float*>(scratch_a);
    float* b_buf = static_cast<float*>(scratch_b);
    float* z_buf = static_cast<float*>(scratch_z);
    float* conv_out = static_cast<float*>(scratch_conv_out);
    float* core = static_cast<float*>(scratch_core);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* out_f = static_cast<float*>(out);

    int threads = 256;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int channels_blocks = (channels + threads - 1) / threads;
    int gate_col_groups = (hidden + 63) / 64;
    int gate_tiles = (intermediate + 7) / 8;
    int down_col_groups = (intermediate + 63) / 64;
    int down_tiles = (hidden + 7) / 8;
    int out_col_groups = (v_flat + 63) / 64;
    int out_tiles = (hidden + 7) / 8;
    cudaError_t err;

    for (int r = 0; r < repeat; ++r) {
        cudaEvent_t profile_start;
        cudaEvent_t profile_stop;
        bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_sum_squares_rows_kernel<<<dim3(partial_count, batch), threads>>>(
            x_f, partial, batch, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 100 + static_cast<int>(err);
        qfast_rms_norm_rows_kernel<<<dim3(hidden_blocks, batch), threads>>>(
            x_f, in_norm, partial, norm, batch, hidden, eps, partial_count
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INPUT_NORM
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        int code = qfast_launch_tile8x64_two_gemv_batch(
            qkv_w, z_w, norm, mixed, z_buf, batch, channels, v_flat, hidden
        );
        if (code != 0) return 120 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_QKV_Z_PROJ
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        int head_col_groups = (hidden + 63) / 64;
        int head_tiles = (heads + 7) / 8;
        qfast_int4_tile8x64_dual_gemv_batch_kernel<<<dim3(head_tiles, batch), 256>>>(
            a_w, b_w, norm, a_buf, b_buf, batch, heads, hidden, head_col_groups, head_tiles
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 130 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_AB_PROJ
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        for (int t = 0; t < batch; ++t) {
            const float* mixed_t = mixed + static_cast<int64_t>(t) * channels;
            const float* a_t = a_buf + static_cast<int64_t>(t) * heads;
            const float* b_t = b_buf + static_cast<int64_t>(t) * heads;
            const float* z_t = z_buf + static_cast<int64_t>(t) * v_flat;
            float* conv_out_t = conv_out + static_cast<int64_t>(t) * channels;
            float* core_t = core + static_cast<int64_t>(t) * v_flat;
            qfast_linear_conv_state_kernel<<<channels_blocks, threads>>>(
                mixed_t, conv_w, conv_state_f, conv_out_t, channels, conv_kernel
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
            qfast_linear_delta_state_kernel<<<heads, value_dim, value_dim * sizeof(float)>>>(
                conv_out_t, a_t, b_t, z_t, a_log_f, dt_bias_f, linear_norm,
                recurrent_state_f, core_t, heads, key_dim, value_dim
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 170 + static_cast<int>(err);
        }
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_LINEAR_SCAN
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (batch >= 8) {
            qfast_int4_tile8x64_gemv_batch8_kernel<<<dim3(out_tiles, (batch + 7) / 8), 256>>>(
                out_w, core, attn_out, batch, hidden, v_flat, out_col_groups, out_tiles
            );
        } else if (batch >= 4) {
            qfast_int4_tile8x64_gemv_batch4_kernel<<<dim3(out_tiles, (batch + 3) / 4), 256>>>(
                out_w, core, attn_out, batch, hidden, v_flat, out_col_groups, out_tiles
            );
        } else {
            qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(out_tiles, batch), 256>>>(
                out_w, core, attn_out, batch, hidden, v_flat, out_col_groups, out_tiles
            );
        }
        err = cudaGetLastError(); if (err != cudaSuccess) return 180 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_O_PROJ
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_add_kernel<<<(batch * hidden + threads - 1) / threads, threads>>>(
            x_f, attn_out, residual, batch * hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
        qfast_sum_squares_rows_kernel<<<dim3(partial_count, batch), threads>>>(
            residual, partial, batch, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
        qfast_rms_norm_rows_kernel<<<dim3(hidden_blocks, batch), threads>>>(
            residual, post_norm, partial, post, batch, hidden, eps, partial_count
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 210 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_RESIDUAL_NORM
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (batch >= 8) {
            qfast_int4_tile8x64_dual_gemv_silu_batch8_kernel<<<dim3(gate_tiles, (batch + 7) / 8), 256>>>(
                gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
            );
        } else if (batch >= 4) {
            qfast_int4_tile8x64_dual_gemv_silu_batch4_kernel<<<dim3(gate_tiles, (batch + 3) / 4), 256>>>(
                gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
            );
        } else {
            qfast_int4_tile8x64_dual_gemv_silu_batch_kernel<<<dim3(gate_tiles, batch), 256>>>(
                gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
            );
        }
        err = cudaGetLastError(); if (err != cudaSuccess) return 220 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_GATE_UP_SILU
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (batch >= 4) {
            qfast_int4_tile8x64_gemv_batch4_kernel<<<dim3(down_tiles, (batch + 3) / 4), 256>>>(
                down_w, mid, mlp, batch, hidden, intermediate, down_col_groups, down_tiles
            );
        } else {
            qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(down_tiles, batch), 256>>>(
                down_w, mid, mlp, batch, hidden, intermediate, down_col_groups, down_tiles
            );
        }
        err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_add_kernel<<<(batch * hidden + threads - 1) / threads, threads>>>(
            residual, mlp, out_f, batch * hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 260 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_DOWN_RESIDUAL
            );
        }
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 300 + static_cast<int>(err);
}

int qfast_int4_tile8x64_mlp_f32(
    void* gate,
    void* up,
    void* down,
    void* x,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* out,
    int hidden,
    int intermediate,
    int repeat
) {
    if (
        gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
        scratch_gate == nullptr || scratch_up == nullptr || scratch_mid == nullptr ||
        out == nullptr
    ) {
        return 1;
    }
    if (hidden <= 0 || intermediate <= 0 || repeat <= 0) return 2;
    int gate_col_groups = (hidden + 63) / 64;
    int gate_tiles = (intermediate + 7) / 8;
    int down_col_groups = (intermediate + 63) / 64;
    int down_tiles = (hidden + 7) / 8;
    dim3 block(256);
    cudaError_t err;
    for (int i = 0; i < repeat; ++i) {
        qfast_int4_tile8x64_dual_gemv_kernel<<<gate_tiles, block>>>(
            static_cast<const uint8_t*>(gate),
            static_cast<const uint8_t*>(up),
            static_cast<const float*>(x),
            static_cast<float*>(scratch_gate),
            static_cast<float*>(scratch_up),
            intermediate,
            hidden,
            gate_col_groups,
            gate_tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20 + static_cast<int>(err);
        qfast_silu_mul_kernel<<<(intermediate + 255) / 256, 256>>>(
            static_cast<const float*>(scratch_gate),
            static_cast<const float*>(scratch_up),
            static_cast<float*>(scratch_mid),
            intermediate
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 30 + static_cast<int>(err);
        qfast_int4_tile8x64_gemv_kernel<<<down_tiles, block>>>(
            static_cast<const uint8_t*>(down),
            static_cast<const float*>(scratch_mid),
            static_cast<float*>(out),
            hidden,
            intermediate,
            down_col_groups,
            down_tiles
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return 40 + static_cast<int>(err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_linear_layer_int4_tile8x64_f32(
    void* qkv,
    void* a_proj,
    void* b_proj,
    void* z_proj,
    void* attn_out_proj,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* conv_weight,
    void* a_log,
    void* dt_bias,
    void* linear_norm_weight,
    void* conv_state,
    void* recurrent_state,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int hidden,
    int intermediate,
    int channels,
    int heads,
    int key_dim,
    int value_dim,
    int conv_kernel,
    float eps,
    int mlp_weight_dtype,
    int repeat
) {
    if (
        qkv == nullptr || a_proj == nullptr || b_proj == nullptr || z_proj == nullptr ||
        attn_out_proj == nullptr || gate == nullptr || up == nullptr || down == nullptr ||
        x == nullptr || input_norm_weight == nullptr || post_norm_weight == nullptr ||
        conv_weight == nullptr || a_log == nullptr || dt_bias == nullptr ||
        linear_norm_weight == nullptr || conv_state == nullptr || recurrent_state == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr || scratch_mixed == nullptr ||
        scratch_a == nullptr || scratch_b == nullptr || scratch_z == nullptr ||
        scratch_conv_out == nullptr || scratch_core == nullptr || scratch_attn_out == nullptr ||
        scratch_residual == nullptr || scratch_post == nullptr || scratch_gate == nullptr ||
        scratch_up == nullptr || scratch_mid == nullptr || scratch_mlp == nullptr ||
        out == nullptr
    ) {
        return 1;
    }
    if (
        hidden <= 0 || intermediate <= 0 || channels <= 0 || heads <= 0 ||
        key_dim <= 0 || value_dim <= 0 || conv_kernel <= 0 || repeat == 0
    ) {
        return 2;
    }
    int v_flat = heads * value_dim;
    if (channels != (heads / 2) * key_dim * 2 + v_flat) return 3;

    const uint8_t* qkv_w = static_cast<const uint8_t*>(qkv);
    const uint8_t* a_w = static_cast<const uint8_t*>(a_proj);
    const uint8_t* b_w = static_cast<const uint8_t*>(b_proj);
    const uint8_t* z_w = static_cast<const uint8_t*>(z_proj);
    const uint8_t* out_w = static_cast<const uint8_t*>(attn_out_proj);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    const uint16_t* gate_bf16_w = static_cast<const uint16_t*>(gate);
    const uint16_t* up_bf16_w = static_cast<const uint16_t*>(up);
    const uint16_t* down_bf16_w = static_cast<const uint16_t*>(down);
    const float* x_f = static_cast<const float*>(x);
    const float* in_norm = static_cast<const float*>(input_norm_weight);
    const float* post_norm = static_cast<const float*>(post_norm_weight);
    const float* conv_w = static_cast<const float*>(conv_weight);
    const float* a_log_f = static_cast<const float*>(a_log);
    const float* dt_bias_f = static_cast<const float*>(dt_bias);
    const float* linear_norm = static_cast<const float*>(linear_norm_weight);
    float* conv_state_f = static_cast<float*>(conv_state);
    float* recurrent_state_f = static_cast<float*>(recurrent_state);
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* mixed = static_cast<float*>(scratch_mixed);
    float* a_buf = static_cast<float*>(scratch_a);
    float* b_buf = static_cast<float*>(scratch_b);
    float* z_buf = static_cast<float*>(scratch_z);
    float* conv_out = static_cast<float*>(scratch_conv_out);
    float* core = static_cast<float*>(scratch_core);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* gate_buf = static_cast<float*>(scratch_gate);
    float* up_buf = static_cast<float*>(scratch_up);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* out_f = static_cast<float*>(out);

    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int channels_blocks = (channels + threads - 1) / threads;
    int intermediate_blocks = (intermediate + threads - 1) / threads;
    cudaError_t err;

    int run_count = repeat < 0 ? -repeat : repeat;
    for (int i = 0; i < run_count; ++i) {
        cudaEvent_t profile_start;
        cudaEvent_t profile_stop;
        bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(x_f, partial, hidden);
        err = cudaGetLastError(); if (err != cudaSuccess) return 100 + static_cast<int>(err);
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(x_f, in_norm, partial, norm, hidden, eps, norm_blocks);
        err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INPUT_NORM
            );
        }

        int code = 0;
        if (qfast_linear_proj_decode_profile_mode() == 1) {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_tile8x64_gemv(qkv_w, norm, mixed, channels, hidden);
            if (code != 0) return 120 + code;
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_QKV_ONLY_PROJ
                );
            }

            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_tile8x64_gemv(z_w, norm, z_buf, v_flat, hidden);
            if (code != 0) return 125 + code;
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_Z_ONLY_PROJ
                );
            }

            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_tile8x64_gemv(a_w, norm, a_buf, heads, hidden);
            if (code != 0) return 130 + code;
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_A_ONLY_PROJ
                );
            }

            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_tile8x64_gemv(b_w, norm, b_buf, heads, hidden);
            if (code != 0) return 135 + code;
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_B_ONLY_PROJ
                );
            }
        } else {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            int qkv_z_decode_mode = qfast_qkv_z_grouped_decode_mode();
            if (qkv_z_decode_mode == 2) {
                code = qfast_launch_tile8x64_qkv_z_interleaved_ab(
                    qkv_w, a_w, b_w, norm, mixed, z_buf, a_buf, b_buf,
                    channels, v_flat, heads, hidden
                );
                if (code != 0) return 120 + code;
            } else if (qkv_z_decode_mode == 1) {
                code = qfast_launch_tile8x64_qkv_z_ab_grouped(
                    qkv_w, z_w, a_w, b_w, norm, mixed, z_buf, a_buf, b_buf,
                    channels, v_flat, heads, hidden
                );
                if (code != 0) return 120 + code;
            } else {
                code = qfast_launch_tile8x64_four_gemv(
                    qkv_w, z_w, a_w, b_w, norm, mixed, z_buf, a_buf, b_buf,
                    channels, v_flat, heads, heads, hidden
                );
                if (code != 0) return 120 + code;
            }
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_QKV_Z_PROJ
                );
            }
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_linear_conv_state_kernel<<<channels_blocks, threads>>>(
            mixed, conv_w, conv_state_f, conv_out, channels, conv_kernel
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
        qfast_linear_delta_state_kernel<<<heads, value_dim, value_dim * sizeof(float)>>>(
            conv_out, a_buf, b_buf, z_buf, a_log_f, dt_bias_f, linear_norm,
            recurrent_state_f, core, heads, key_dim, value_dim
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 170 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_LINEAR_SCAN
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        code = qfast_launch_tile8x64_gemv(out_w, core, attn_out, hidden, v_flat);
        if (code != 0) return 180 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_O_PROJ
            );
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_add_sum_squares_kernel<<<norm_blocks, threads>>>(
            x_f, attn_out, residual, partial, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(residual, post_norm, partial, post, hidden, eps, norm_blocks);
        err = cudaGetLastError(); if (err != cudaSuccess) return 210 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_RESIDUAL_NORM
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (mlp_weight_dtype == 1) {
            code = qfast_launch_bf16_gemv(gate_bf16_w, post, gate_buf, intermediate, hidden);
            if (code != 0) return 220 + code;
            code = qfast_launch_bf16_gemv(up_bf16_w, post, up_buf, intermediate, hidden);
            if (code != 0) return 225 + code;
            qfast_silu_mul_kernel<<<intermediate_blocks, threads>>>(gate_buf, up_buf, mid, intermediate);
            err = cudaGetLastError(); if (err != cudaSuccess) return 240 + static_cast<int>(err);
        } else {
            code = qfast_launch_tile8x64_mlp_gate_up_decode(
                gate_w, up_w, post, gate_buf, up_buf, mid, intermediate, hidden
            );
            if (code != 0) return 220 + code;
        }
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_GATE_UP_SILU
            );
        }
        if (mlp_weight_dtype == 1) {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_bf16_gemv(down_bf16_w, mid, mlp, hidden, intermediate);
            if (code != 0) return 250 + code;
            qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
            err = cudaGetLastError(); if (err != cudaSuccess) return 260 + static_cast<int>(err);
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                );
            }
        } else {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            if (qfast_mlp_down_decode_mode() == 0) {
                code = qfast_launch_tile8x64_gemv(down_w, mid, mlp, hidden, intermediate);
                if (code != 0) return 250 + code;
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                    );
                }
                profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
                qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
                err = cudaGetLastError(); if (err != cudaSuccess) return 260 + static_cast<int>(err);
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_DOWN_RESIDUAL
                    );
                }
            } else {
                code = qfast_launch_tile8x64_gemv_residual(down_w, mid, residual, out_f, hidden, intermediate);
                if (code != 0) return 250 + code;
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                    );
                }
            }
        }
    }
    if (repeat < 0) return 0;
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 300 + static_cast<int>(err);
}

int qfast_full_layer_bf16_attn_int4_mlp_f32(
    void* q,
    void* k,
    void* v,
    void* o,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_split_stats,
    void* scratch_split_partial,
    void* out,
    int* seq_ptr,
    int max_seq,
    int hidden,
    int intermediate,
    int num_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int repeat,
    int kv_cache_dtype,
    int mlp_weight_dtype
) {
    if (
        q == nullptr || k == nullptr || v == nullptr || o == nullptr ||
        gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
        input_norm_weight == nullptr || post_norm_weight == nullptr ||
        q_norm_weight == nullptr || k_norm_weight == nullptr ||
        cache_keys == nullptr || cache_values == nullptr || scratch_norm == nullptr ||
        scratch_partial == nullptr || scratch_q_raw == nullptr || scratch_k_raw == nullptr ||
        scratch_v_raw == nullptr || scratch_query == nullptr || scratch_q_gate == nullptr ||
        scratch_gated == nullptr || scratch_attn_out == nullptr || scratch_residual == nullptr ||
        scratch_post == nullptr || scratch_gate == nullptr || scratch_up == nullptr ||
        scratch_mid == nullptr || scratch_mlp == nullptr || out == nullptr || seq_ptr == nullptr
    ) {
        return 1;
    }
    if (
        max_seq <= 0 || hidden <= 0 || intermediate <= 0 || num_heads <= 0 ||
        kv_heads <= 0 || head_dim <= 0 || repeat == 0
    ) {
        return 2;
    }
    int flat = num_heads * head_dim;
    int kv_flat = kv_heads * head_dim;
    if (num_heads % kv_heads != 0) return 3;

    const uint16_t* q_bf16_w = static_cast<const uint16_t*>(q);
    const uint16_t* k_bf16_w = static_cast<const uint16_t*>(k);
    const uint16_t* v_bf16_w = static_cast<const uint16_t*>(v);
    const uint16_t* o_bf16_w = static_cast<const uint16_t*>(o);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    const uint16_t* gate_bf16_w = static_cast<const uint16_t*>(gate);
    const uint16_t* up_bf16_w = static_cast<const uint16_t*>(up);
    const uint16_t* down_bf16_w = static_cast<const uint16_t*>(down);
    const float* x_f = static_cast<const float*>(x);
    const float* in_norm = static_cast<const float*>(input_norm_weight);
    const float* post_norm = static_cast<const float*>(post_norm_weight);
    const float* q_norm = static_cast<const float*>(q_norm_weight);
    const float* k_norm = static_cast<const float*>(k_norm_weight);
    void* keys = cache_keys;
    void* values = cache_values;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* q_raw = static_cast<float*>(scratch_q_raw);
    float* k_raw = static_cast<float*>(scratch_k_raw);
    float* v_raw = static_cast<float*>(scratch_v_raw);
    float* gated = static_cast<float*>(scratch_gated);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* gate_buf = static_cast<float*>(scratch_gate);
    float* up_buf = static_cast<float*>(scratch_up);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* split_stats = static_cast<float*>(scratch_split_stats);
    float* split_partial = static_cast<float*>(scratch_split_partial);
    float* out_f = static_cast<float*>(out);

    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int intermediate_blocks = (intermediate + threads - 1) / threads;
    cudaError_t err;

    int run_count = repeat < 0 ? -repeat : repeat;
    for (int i = 0; i < run_count; ++i) {
        int kv_len = *seq_ptr;
        if (kv_len >= max_seq) return 4;
        cudaEvent_t profile_start;
        cudaEvent_t profile_stop;
        bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(x_f, partial, hidden);
        err = cudaGetLastError(); if (err != cudaSuccess) return 100 + static_cast<int>(err);
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(x_f, in_norm, partial, norm, hidden, eps, norm_blocks);
        err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INPUT_NORM
            );
        }

        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        int code = qfast_launch_bf16_gemv(q_bf16_w, norm, q_raw, flat * 2, hidden);
        if (code != 0) return 120 + code;
        code = qfast_launch_bf16_gemv(k_bf16_w, norm, k_raw, kv_flat, hidden);
        if (code != 0) return 130 + code;
        code = qfast_launch_bf16_gemv(v_bf16_w, norm, v_raw, kv_flat, hidden);
        if (code != 0) return 140 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_FULL_QKV_PROJ
            );
        }
        int seq = kv_len + 1;
        *seq_ptr = seq;
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        int splitseq_min_seq = qfast_full_attention_splitseq_min_seq();
        int threads_mode = qfast_full_attention_threads_mode();
        int threads_min_seq = qfast_full_attention_threads_min_seq();
        int vec2_min_seq = qfast_full_attention_vec2_min_seq();
        int warp1_min_seq = qfast_full_attention_warp1_min_seq();
        if (
            repeat < 0 && splitseq_min_seq > 0 && kv_len >= splitseq_min_seq &&
            head_dim == 256 && kv_cache_dtype == 0 && split_stats != nullptr && split_partial != nullptr
        ) {
            int tile_size = qfast_full_attention_splitseq_tile();
            int tiles = (seq + tile_size - 1) / tile_size;
            ++g_qfast_full_attention_splitseq_hits;
            const char* debug = std::getenv("QFAST_FULL_ATTN_SPLITSEQ_DEBUG");
            if (debug != nullptr && debug[0] != '\0' && debug[0] != '0' && g_qfast_full_attention_splitseq_debug_logs < 8) {
                ++g_qfast_full_attention_splitseq_debug_logs;
                std::fprintf(
                    stderr,
                    "qfast splitseq hit=%d layer=%d seq=%d kv_len=%d tile=%d tiles=%d\n",
                    g_qfast_full_attention_splitseq_hits,
                    g_qfast_prefill_profile_current_layer,
                    seq,
                    kv_len,
                    tile_size,
                    tiles
                );
            }
            qfast_full_attention_store_cache_query_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                q_raw,
                k_raw,
                v_raw,
                q_norm,
                k_norm,
                keys,
                values,
                static_cast<float*>(scratch_query),
                seq - 1,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 150 + static_cast<int>(err);
            qfast_full_attention_splitseq_tile_partial_kernel<<<
                dim3(num_heads, tiles),
                head_dim,
                static_cast<size_t>(8 + tile_size) * sizeof(float)
            >>>(
                static_cast<const float*>(scratch_query),
                keys,
                values,
                split_stats,
                split_partial,
                seq,
                tile_size,
                tiles,
                num_heads,
                head_dim,
                kv_cache_dtype
            );
            err = cudaGetLastError(); if (err != cudaSuccess) return 151 + static_cast<int>(err);
            qfast_full_attention_splitseq_merge_kernel<<<
                num_heads,
                head_dim,
                8 * sizeof(float)
            >>>(
                q_raw,
                split_stats,
                split_partial,
                gated,
                tiles,
                num_heads,
                head_dim
            );
        } else if (repeat < 0 && threads_mode > 0 && threads_min_seq > 0 && kv_len >= threads_min_seq && head_dim == 256) {
            qfast_full_attention_store_cache_gated_threads_per_key_kernel<<<
                num_heads,
                threads_mode,
                static_cast<size_t>(seq + 16) * sizeof(float)
            >>>(
                q_raw,
                k_raw,
                v_raw,
                q_norm,
                k_norm,
                keys,
                values,
                gated,
                seq - 1,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else if (repeat < 0 && vec2_min_seq > 0 && kv_len >= vec2_min_seq && head_dim == 256 && kv_cache_dtype == 0) {
            qfast_full_attention_store_cache_gated_vec2_bf16_kernel<<<
                num_heads,
                128,
                static_cast<size_t>(seq + 8) * sizeof(float)
            >>>(
                q_raw,
                k_raw,
                v_raw,
                q_norm,
                k_norm,
                keys,
                values,
                gated,
                seq - 1,
                seq,
                num_heads,
                kv_heads,
                head_dim
            );
        } else if (repeat < 0 && warp1_min_seq > 0 && kv_len >= warp1_min_seq && head_dim == 256) {
            qfast_full_attention_store_cache_gated_warp1_profile_kernel<<<
                num_heads,
                32,
                static_cast<size_t>(seq) * sizeof(float)
            >>>(
                q_raw,
                k_raw,
                v_raw,
                q_norm,
                k_norm,
                keys,
                values,
                gated,
                seq - 1,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        } else {
            qfast_full_attention_store_cache_gated_kernel<<<
                num_heads,
                head_dim,
                static_cast<size_t>(head_dim + seq) * sizeof(float)
            >>>(
                q_raw,
                k_raw,
                v_raw,
                q_norm,
                k_norm,
                keys,
                values,
                gated,
                seq - 1,
                seq,
                num_heads,
                kv_heads,
                head_dim,
                kv_cache_dtype
            );
        }
        err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_ROPE_KV_WRITE_ATTENTION
            );
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        code = qfast_launch_bf16_gemv(o_bf16_w, gated, attn_out, hidden, flat);
        if (code != 0) return 170 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_FULL_INT4_O_PROJ
            );
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_add_sum_squares_kernel<<<norm_blocks, threads>>>(
            x_f, attn_out, residual, partial, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(residual, post_norm, partial, post, hidden, eps, norm_blocks);
        err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_RESIDUAL_NORM
            );
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (mlp_weight_dtype == 1) {
            code = qfast_launch_bf16_gemv(gate_bf16_w, post, gate_buf, intermediate, hidden);
            if (code != 0) return 210 + code;
            code = qfast_launch_bf16_gemv(up_bf16_w, post, up_buf, intermediate, hidden);
            if (code != 0) return 215 + code;
            qfast_silu_mul_kernel<<<intermediate_blocks, threads>>>(gate_buf, up_buf, mid, intermediate);
            err = cudaGetLastError(); if (err != cudaSuccess) return 230 + static_cast<int>(err);
        } else {
            code = qfast_launch_tile8x64_mlp_gate_up_decode(
                gate_w, up_w, post, gate_buf, up_buf, mid, intermediate, hidden
            );
            if (code != 0) return 210 + code;
        }
        if (profile_active) {
            qfast_prefill_profile_stop(
                profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_GATE_UP_SILU
            );
        }
        if (mlp_weight_dtype == 1) {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            code = qfast_launch_bf16_gemv(down_bf16_w, mid, mlp, hidden, intermediate);
            if (code != 0) return 240 + code;
            qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
            err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
            if (profile_active) {
                qfast_prefill_profile_stop(
                    profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                    g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                );
            }
        } else {
            profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
            if (qfast_mlp_down_decode_mode() == 0) {
                code = qfast_launch_tile8x64_gemv(down_w, mid, mlp, hidden, intermediate);
                if (code != 0) return 240 + code;
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                    );
                }
                profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
                qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
                err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_DOWN_RESIDUAL
                    );
                }
            } else {
                code = qfast_launch_tile8x64_gemv_residual(down_w, mid, residual, out_f, hidden, intermediate);
                if (code != 0) return 240 + code;
                if (profile_active) {
                    qfast_prefill_profile_stop(
                        profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
                        g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
                    );
                }
            }
        }
    }
    if (repeat < 0) return 0;
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 300 + static_cast<int>(err);
}

static int qfast_full_layer_bf16_attn_int4_mlp_device_seq_f32(
    void* q,
    void* k,
    void* v,
    void* o,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_gated,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int* seq_device,
    int* error_device,
    int max_seq,
    int hidden,
    int intermediate,
    int num_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int kv_cache_dtype,
    int mlp_weight_dtype
) {
    int flat = num_heads * head_dim;
    int kv_flat = kv_heads * head_dim;
    const uint16_t* q_bf16_w = static_cast<const uint16_t*>(q);
    const uint16_t* k_bf16_w = static_cast<const uint16_t*>(k);
    const uint16_t* v_bf16_w = static_cast<const uint16_t*>(v);
    const uint16_t* o_bf16_w = static_cast<const uint16_t*>(o);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    const uint16_t* gate_bf16_w = static_cast<const uint16_t*>(gate);
    const uint16_t* up_bf16_w = static_cast<const uint16_t*>(up);
    const uint16_t* down_bf16_w = static_cast<const uint16_t*>(down);
    const float* x_f = static_cast<const float*>(x);
    const float* in_norm = static_cast<const float*>(input_norm_weight);
    const float* post_norm = static_cast<const float*>(post_norm_weight);
    const float* q_norm = static_cast<const float*>(q_norm_weight);
    const float* k_norm = static_cast<const float*>(k_norm_weight);
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* q_raw = static_cast<float*>(scratch_q_raw);
    float* k_raw = static_cast<float*>(scratch_k_raw);
    float* v_raw = static_cast<float*>(scratch_v_raw);
    float* gated = static_cast<float*>(scratch_gated);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* gate_buf = static_cast<float*>(scratch_gate);
    float* up_buf = static_cast<float*>(scratch_up);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* out_f = static_cast<float*>(out);

    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int intermediate_blocks = (intermediate + threads - 1) / threads;
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(x_f, partial, hidden);
    err = cudaGetLastError(); if (err != cudaSuccess) return 100 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(x_f, in_norm, partial, norm, hidden, eps, norm_blocks);
    err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);

    int code = qfast_launch_bf16_gemv(q_bf16_w, norm, q_raw, flat * 2, hidden);
    if (code != 0) return 120 + code;
    code = qfast_launch_bf16_gemv(k_bf16_w, norm, k_raw, kv_flat, hidden);
    if (code != 0) return 130 + code;
    code = qfast_launch_bf16_gemv(v_bf16_w, norm, v_raw, kv_flat, hidden);
    if (code != 0) return 140 + code;
    qfast_increment_seq_kernel<<<1, 1>>>(seq_device, max_seq, error_device);
    err = cudaGetLastError(); if (err != cudaSuccess) return 150 + static_cast<int>(err);
    qfast_full_attention_store_cache_gated_device_seq_kernel<<<
        num_heads,
        head_dim,
        static_cast<size_t>(head_dim + max_seq) * sizeof(float)
    >>>(
        q_raw, k_raw, v_raw, q_norm, k_norm, cache_keys, cache_values, gated,
        seq_device, max_seq, num_heads, kv_heads, head_dim, kv_cache_dtype
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
    code = qfast_launch_bf16_gemv(o_bf16_w, gated, attn_out, hidden, flat);
    if (code != 0) return 170 + code;
    qfast_add_sum_squares_kernel<<<norm_blocks, threads>>>(
        x_f, attn_out, residual, partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(residual, post_norm, partial, post, hidden, eps, norm_blocks);
    err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
    if (mlp_weight_dtype == 1) {
        code = qfast_launch_bf16_gemv(gate_bf16_w, post, gate_buf, intermediate, hidden);
        if (code != 0) return 210 + code;
        code = qfast_launch_bf16_gemv(up_bf16_w, post, up_buf, intermediate, hidden);
        if (code != 0) return 215 + code;
        qfast_silu_mul_kernel<<<intermediate_blocks, threads>>>(gate_buf, up_buf, mid, intermediate);
        err = cudaGetLastError(); if (err != cudaSuccess) return 230 + static_cast<int>(err);
    } else {
        code = qfast_launch_tile8x64_mlp_gate_up_decode(
            gate_w, up_w, post, gate_buf, up_buf, mid, intermediate, hidden
        );
        if (code != 0) return 210 + code;
    }
    if (mlp_weight_dtype == 1) {
        code = qfast_launch_bf16_gemv(down_bf16_w, mid, mlp, hidden, intermediate);
        if (code != 0) return 240 + code;
        qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
        err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
    } else {
        if (qfast_mlp_down_decode_mode() == 0) {
            code = qfast_launch_tile8x64_gemv(down_w, mid, mlp, hidden, intermediate);
            if (code != 0) return 240 + code;
            qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
            err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
        } else {
            code = qfast_launch_tile8x64_gemv_residual(down_w, mid, residual, out_f, hidden, intermediate);
            if (code != 0) return 240 + code;
        }
    }
    return 0;
}

static int qfast_full_layer_bf16_attn_int4_mlp_from_qkv_f32(
    void* o,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* post_norm_weight,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* q_raw_in,
    void* k_raw_in,
    void* v_raw_in,
    void* scratch_partial,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int* seq_ptr,
    int max_seq,
    int hidden,
    int intermediate,
    int num_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int kv_cache_dtype,
    int mlp_weight_dtype
) {
    if (
        o == nullptr || gate == nullptr || up == nullptr || down == nullptr ||
        x == nullptr || post_norm_weight == nullptr || q_norm_weight == nullptr ||
        k_norm_weight == nullptr || cache_keys == nullptr || cache_values == nullptr ||
        q_raw_in == nullptr || k_raw_in == nullptr || v_raw_in == nullptr ||
        scratch_partial == nullptr || scratch_query == nullptr || scratch_q_gate == nullptr || scratch_gated == nullptr ||
        scratch_attn_out == nullptr || scratch_residual == nullptr || scratch_post == nullptr ||
        scratch_mid == nullptr || scratch_mlp == nullptr || out == nullptr || seq_ptr == nullptr
    ) {
        return 1;
    }
    int flat = num_heads * head_dim;
    int threads = 256;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int norm_blocks = 8;
    int intermediate_blocks = (intermediate + threads - 1) / threads;
    const uint16_t* o_bf16_w = static_cast<const uint16_t*>(o);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    const uint16_t* gate_bf16_w = static_cast<const uint16_t*>(gate);
    const uint16_t* up_bf16_w = static_cast<const uint16_t*>(up);
    const uint16_t* down_bf16_w = static_cast<const uint16_t*>(down);
    const float* x_f = static_cast<const float*>(x);
    const float* post_norm = static_cast<const float*>(post_norm_weight);
    const float* q_norm = static_cast<const float*>(q_norm_weight);
    const float* k_norm = static_cast<const float*>(k_norm_weight);
    void* keys = cache_keys;
    void* values = cache_values;
    const float* q_raw = static_cast<const float*>(q_raw_in);
    const float* k_raw = static_cast<const float*>(k_raw_in);
    const float* v_raw = static_cast<const float*>(v_raw_in);
    float* partial = static_cast<float*>(scratch_partial);
    float* query = static_cast<float*>(scratch_query);
    float* q_gate = static_cast<float*>(scratch_q_gate);
    float* gated = static_cast<float*>(scratch_gated);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* gate_buf = static_cast<float*>(scratch_gate);
    float* up_buf = static_cast<float*>(scratch_up);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* out_f = static_cast<float*>(out);
    cudaError_t err;

    int seq = *seq_ptr;
    if (seq >= max_seq) return 4;
    qfast_full_attention_store_cache_kernel<<<(flat + threads - 1) / threads, threads>>>(
        q_raw, k_raw, v_raw, q_norm, k_norm, query, q_gate, keys, values,
        seq, num_heads, kv_heads, head_dim, kv_cache_dtype
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 150 + static_cast<int>(err);
    seq += 1;
    *seq_ptr = seq;
    qfast_full_attention_cache_kernel<<<num_heads, head_dim, static_cast<size_t>(head_dim + seq) * sizeof(float)>>>(
        query, q_gate, keys, values, gated, seq, num_heads, head_dim, kv_cache_dtype
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
    int code = qfast_launch_bf16_gemv(o_bf16_w, gated, attn_out, hidden, flat);
    if (code != 0) return 170 + code;
    qfast_add_sum_squares_kernel<<<norm_blocks, threads>>>(
        x_f, attn_out, residual, partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        residual, post_norm, partial, post, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
    if (mlp_weight_dtype == 1) {
        code = qfast_launch_bf16_gemv(gate_bf16_w, post, gate_buf, intermediate, hidden);
        if (code != 0) return 210 + code;
        code = qfast_launch_bf16_gemv(up_bf16_w, post, up_buf, intermediate, hidden);
        if (code != 0) return 215 + code;
        qfast_silu_mul_kernel<<<intermediate_blocks, threads>>>(gate_buf, up_buf, mid, intermediate);
        err = cudaGetLastError(); if (err != cudaSuccess) return 230 + static_cast<int>(err);
    } else {
        code = qfast_launch_tile8x64_mlp_gate_up_decode(
            gate_w, up_w, post, gate_buf, up_buf, mid, intermediate, hidden
        );
        if (code != 0) return 210 + code;
    }
    if (mlp_weight_dtype == 1) {
        code = qfast_launch_bf16_gemv(down_bf16_w, mid, mlp, hidden, intermediate);
        if (code != 0) return 240 + code;
        qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
        err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
    } else {
        if (qfast_mlp_down_decode_mode() == 0) {
            code = qfast_launch_tile8x64_gemv(down_w, mid, mlp, hidden, intermediate);
            if (code != 0) return 240 + code;
            qfast_add_kernel<<<hidden_blocks, threads>>>(residual, mlp, out_f, hidden);
            err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
        } else {
            code = qfast_launch_tile8x64_gemv_residual(down_w, mid, residual, out_f, hidden, intermediate);
            if (code != 0) return 240 + code;
        }
    }
    return 0;
}

int qfast_full_layer_chunk_bf16_attn_int4_mlp_f32(
    void* q,
    void* k,
    void* v,
    void* o,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_scores,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int* seq_ptr,
    int batch,
    int max_seq,
    int hidden,
    int intermediate,
    int num_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int kv_cache_dtype,
    int mlp_weight_dtype
) {
    (void)scratch_scores;
    if (x == nullptr || out == nullptr || seq_ptr == nullptr) return 1;
    if (batch <= 0 || hidden <= 0) return 2;
    for (int t = 0; t < batch; ++t) {
        void* x_t = static_cast<float*>(x) + static_cast<int64_t>(t) * hidden;
        void* out_t = static_cast<float*>(out) + static_cast<int64_t>(t) * hidden;
        int code = qfast_full_layer_bf16_attn_int4_mlp_f32(
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            x_t,
            input_norm_weight,
            post_norm_weight,
            q_norm_weight,
            k_norm_weight,
            cache_keys,
            cache_values,
            scratch_norm,
            scratch_partial,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            static_cast<float*>(scratch_query),
            static_cast<float*>(scratch_q_gate),
            scratch_gated,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            nullptr,
            nullptr,
            out_t,
            seq_ptr,
            max_seq,
            hidden,
            intermediate,
            num_heads,
            kv_heads,
            head_dim,
            eps,
            -1,
            kv_cache_dtype,
            mlp_weight_dtype
        );
        if (code != 0) return 1000 + t * 10 + code;
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 2000 + static_cast<int>(err);
}

int qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32(
    void* q,
    void* k,
    void* v,
    void* o,
    void* gate,
    void* up,
    void* down,
    void* x,
    void* input_norm_weight,
    void* post_norm_weight,
    void* q_norm_weight,
    void* k_norm_weight,
    void* cache_keys,
    void* cache_values,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_scores,
    void* scratch_mid,
    void* scratch_mlp,
    void* out,
    int* seq_ptr,
    int batch,
    int max_seq,
    int hidden,
    int intermediate,
    int num_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int kv_cache_dtype,
    int mlp_weight_dtype
) {
    if (
        q == nullptr || k == nullptr || v == nullptr || o == nullptr ||
        x == nullptr || input_norm_weight == nullptr || scratch_norm == nullptr ||
        scratch_partial == nullptr || scratch_q_raw == nullptr || scratch_k_raw == nullptr ||
        scratch_v_raw == nullptr || out == nullptr || seq_ptr == nullptr
    ) {
        return 1;
    }
    if (batch <= 0 || max_seq <= 0 || hidden <= 0 || num_heads <= 0 || kv_heads <= 0 || head_dim <= 0) {
        return 2;
    }
    int flat = num_heads * head_dim;
    int kv_flat = kv_heads * head_dim;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int gate_col_groups = (hidden + 63) / 64;
    int gate_tiles = (intermediate + 7) / 8;
    int down_col_groups = (intermediate + 63) / 64;
    int down_tiles = (hidden + 7) / 8;
    const uint16_t* q_bf16_w = static_cast<const uint16_t*>(q);
    const uint16_t* k_bf16_w = static_cast<const uint16_t*>(k);
    const uint16_t* v_bf16_w = static_cast<const uint16_t*>(v);
    const uint16_t* o_bf16_w = static_cast<const uint16_t*>(o);
    const uint8_t* gate_w = static_cast<const uint8_t*>(gate);
    const uint8_t* up_w = static_cast<const uint8_t*>(up);
    const uint8_t* down_w = static_cast<const uint8_t*>(down);
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* q_raw = static_cast<float*>(scratch_q_raw);
    float* k_raw = static_cast<float*>(scratch_k_raw);
    float* v_raw = static_cast<float*>(scratch_v_raw);
    float* gated_batch = static_cast<float*>(scratch_gated);
    float* attn_out = static_cast<float*>(scratch_attn_out);
    float* residual = static_cast<float*>(scratch_residual);
    float* post = static_cast<float*>(scratch_post);
    float* score_scratch = static_cast<float*>(scratch_scores);
    float* mid = static_cast<float*>(scratch_mid);
    float* mlp = static_cast<float*>(scratch_mlp);
    float* out_f = static_cast<float*>(out);
    cudaError_t err;

    cudaEvent_t profile_start;
    cudaEvent_t profile_stop;
    bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_sum_squares_rows_kernel<<<dim3(norm_blocks, batch), threads>>>(
        static_cast<const float*>(x), partial, batch, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 100 + static_cast<int>(err);
    qfast_rms_norm_rows_kernel<<<dim3(hidden_blocks, batch), threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(input_norm_weight),
        partial, norm, batch, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 110 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INPUT_NORM
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_bf16_gemv_batch_kernel<<<dim3(flat * 2, batch), 256, 256 * sizeof(float)>>>(
        q_bf16_w,
        norm,
        q_raw,
        batch,
        flat * 2,
        hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 120 + static_cast<int>(err);
    int code = 0;
    qfast_bf16_gemv_batch_kernel<<<dim3(kv_flat, batch), 256, 256 * sizeof(float)>>>(
        k_bf16_w,
        norm,
        k_raw,
        batch,
        kv_flat,
        hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 130 + static_cast<int>(err);
    qfast_bf16_gemv_batch_kernel<<<dim3(kv_flat, batch), 256, 256 * sizeof(float)>>>(
        v_bf16_w,
        norm,
        v_raw,
        batch,
        kv_flat,
        hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 140 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_FULL_QKV_PROJ
        );
    }

    if (mlp_weight_dtype != 0 || scratch_scores == nullptr) {
        for (int t = 0; t < batch; ++t) {
            void* x_t = static_cast<float*>(x) + static_cast<int64_t>(t) * hidden;
            void* out_t = static_cast<float*>(out) + static_cast<int64_t>(t) * hidden;
            void* q_t = q_raw + static_cast<int64_t>(t) * flat * 2;
            void* k_t = k_raw + static_cast<int64_t>(t) * kv_flat;
            void* v_t = v_raw + static_cast<int64_t>(t) * kv_flat;
            code = qfast_full_layer_bf16_attn_int4_mlp_from_qkv_f32(
                o,
                gate,
                up,
                down,
                x_t,
                post_norm_weight,
                q_norm_weight,
                k_norm_weight,
                cache_keys,
                cache_values,
                q_t,
                k_t,
                v_t,
                partial + static_cast<int64_t>(t) * norm_blocks,
                scratch_query,
                scratch_q_gate,
                static_cast<float*>(scratch_gated) + static_cast<int64_t>(t) * flat,
                scratch_attn_out,
                scratch_residual,
                scratch_post,
                scratch_gate,
                scratch_up,
                scratch_mid,
                scratch_mlp,
                out_t,
                seq_ptr,
                max_seq,
                hidden,
                intermediate,
                num_heads,
                kv_heads,
                head_dim,
                eps,
                kv_cache_dtype,
                mlp_weight_dtype
            );
            if (code != 0) return 1000 + t * 10 + code;
        }
        err = cudaDeviceSynchronize();
        return err == cudaSuccess ? 0 : 2000 + static_cast<int>(err);
    }

    int seq_start = *seq_ptr;
    if (seq_start + batch > max_seq) return 4;
    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    for (int t = 0; t < batch; ++t) {
        float* q_t = q_raw + static_cast<int64_t>(t) * flat * 2;
        float* k_t = k_raw + static_cast<int64_t>(t) * kv_flat;
        float* v_t = v_raw + static_cast<int64_t>(t) * kv_flat;
        float* query_t = gated_batch + static_cast<int64_t>(t) * flat;
        qfast_full_attention_store_cache_query_kernel<<<
            num_heads,
            head_dim,
            static_cast<size_t>(head_dim + seq_start + t + 1) * sizeof(float)
        >>>(
            q_t,
            k_t,
            v_t,
            static_cast<const float*>(q_norm_weight),
            static_cast<const float*>(k_norm_weight),
            cache_keys,
            cache_values,
            query_t,
            seq_start + t,
            num_heads,
            kv_heads,
            head_dim,
            kv_cache_dtype
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 160 + static_cast<int>(err);
    }
    qfast_full_attention_profile_qk_scores_chunk_kernel<<<
        dim3(num_heads, batch),
        head_dim,
        8 * sizeof(float)
    >>>(
        gated_batch,
        cache_keys,
        score_scratch,
        batch,
        seq_start,
        max_seq,
        num_heads,
        head_dim,
        kv_cache_dtype
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 162 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_FULL_QK_SCORES
        );
    }
    for (int t = 0; t < batch; ++t) {
        float* q_t = q_raw + static_cast<int64_t>(t) * flat * 2;
        float* gated_t = gated_batch + static_cast<int64_t>(t) * flat;
        int seq = seq_start + t + 1;
        float* token_scores = score_scratch + static_cast<int64_t>(t) * num_heads * max_seq;
        qfast_full_attention_softmax_stride_kernel<<<num_heads, 256, 8 * sizeof(float)>>>(token_scores, seq, max_seq);
        err = cudaGetLastError(); if (err != cudaSuccess) return 164 + static_cast<int>(err);
        qfast_full_attention_v_accumulate_stride_kernel<<<num_heads, head_dim>>>(
            q_t,
            token_scores,
            cache_values,
            gated_t,
            seq,
            max_seq,
            num_heads,
            head_dim,
            kv_cache_dtype
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 165 + static_cast<int>(err);
    }
    *seq_ptr = seq_start + batch;
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_ROPE_KV_WRITE_ATTENTION
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_bf16_gemv_batch_kernel<<<dim3(hidden, batch), 256, 256 * sizeof(float)>>>(
        o_bf16_w,
        gated_batch,
        attn_out,
        batch,
        hidden,
        flat
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 340 + static_cast<int>(err);
    if (code != 0) return 170 + code;
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_FULL_INT4_O_PROJ
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_add_kernel<<<(batch * hidden + threads - 1) / threads, threads>>>(
        static_cast<const float*>(x), attn_out, residual, batch * hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 180 + static_cast<int>(err);
    qfast_sum_squares_rows_kernel<<<dim3(norm_blocks, batch), threads>>>(
        residual, partial, batch, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 190 + static_cast<int>(err);
    qfast_rms_norm_rows_kernel<<<dim3(hidden_blocks, batch), threads>>>(
        residual, static_cast<const float*>(post_norm_weight), partial, post, batch, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 200 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_RESIDUAL_NORM
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    if (batch >= 8) {
        qfast_int4_tile8x64_dual_gemv_silu_batch8_kernel<<<dim3(gate_tiles, (batch + 7) / 8), 256>>>(
            gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
        );
    } else if (batch >= 4) {
        qfast_int4_tile8x64_dual_gemv_silu_batch4_kernel<<<dim3(gate_tiles, (batch + 3) / 4), 256>>>(
            gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
        );
    } else {
        qfast_int4_tile8x64_dual_gemv_silu_batch_kernel<<<dim3(gate_tiles, batch), 256>>>(
            gate_w, up_w, post, mid, batch, intermediate, hidden, gate_col_groups, gate_tiles
        );
    }
    err = cudaGetLastError(); if (err != cudaSuccess) return 210 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_GATE_UP_SILU
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    if (batch >= 4) {
        qfast_int4_tile8x64_gemv_batch4_kernel<<<dim3(down_tiles, (batch + 3) / 4), 256>>>(
            down_w, mid, mlp, batch, hidden, intermediate, down_col_groups, down_tiles
        );
    } else {
        qfast_int4_tile8x64_gemv_batch_kernel<<<dim3(down_tiles, batch), 256>>>(
            down_w, mid, mlp, batch, hidden, intermediate, down_col_groups, down_tiles
        );
    }
    err = cudaGetLastError(); if (err != cudaSuccess) return 240 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_INT4_DOWN
        );
    }

    profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_add_kernel<<<(batch * hidden + threads - 1) / threads, threads>>>(residual, mlp, out_f, batch * hidden);
    err = cudaGetLastError(); if (err != cudaSuccess) return 250 + static_cast<int>(err);
    if (profile_active) {
        qfast_prefill_profile_stop(
            profile_start, profile_stop, g_qfast_prefill_profile_current_layer,
            g_qfast_prefill_profile_current_layer_type, QFAST_PROFILE_DOWN_RESIDUAL
        );
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 2000 + static_cast<int>(err);
}

int qfast_embedding_lookup_bf16_f32(
    void* embed,
    int token_id,
    void* out,
    int rows,
    int cols
) {
    if (embed == nullptr || out == nullptr) return 1;
    if (token_id < 0 || token_id >= rows || cols <= 0) return 2;
    qfast_bf16_row_to_f32_kernel<<<(cols + 255) / 256, 256>>>(
        static_cast<const uint16_t*>(embed),
        static_cast<float*>(out),
        token_id,
        cols
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_embedding_lookup_int4_tile8x64_f32(
    void* embed,
    int token_id,
    void* out,
    int rows,
    int cols
) {
    if (embed == nullptr || out == nullptr) return 1;
    if (token_id < 0 || token_id >= rows || cols <= 0) return 2;
    int col_groups = (cols + 63) / 64;
    int tiles = (rows + 7) / 8;
    qfast_int4_tile8x64_row_to_f32_kernel<<<(cols + 255) / 256, 256>>>(
        static_cast<const uint8_t*>(embed),
        static_cast<float*>(out),
        token_id,
        rows,
        cols,
        col_groups,
        tiles
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 20 + static_cast<int>(err);
}

int qfast_final_norm_logits_argmax_bf16_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        host_index == nullptr || host_value == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
        static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, rows, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 40 + static_cast<int>(err);

    float* values = new float[static_cast<size_t>(logits_blocks)];
    int* indices = new int[static_cast<size_t>(logits_blocks)];
    err = cudaMemcpy(values, dev_values, static_cast<size_t>(logits_blocks) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        delete[] values;
        delete[] indices;
        return 50 + static_cast<int>(err);
    }
    err = cudaMemcpy(indices, dev_indices, static_cast<size_t>(logits_blocks) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        delete[] values;
        delete[] indices;
        return 60 + static_cast<int>(err);
    }
    int best_i = indices[0];
    float best_v = values[0];
    for (int i = 1; i < logits_blocks; ++i) {
        if (values[i] > best_v) {
            best_v = values[i];
            best_i = indices[i];
        }
    }
    delete[] values;
    delete[] indices;
    *host_index = best_i;
    *host_value = best_v;
    return 0;
}

int qfast_final_norm_logits_argmax_bf16_gpu_reduce_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* best_value,
    void* best_index,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        best_value == nullptr || best_index == nullptr ||
        host_index == nullptr || host_value == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_best_value = static_cast<float*>(best_value);
    int* dev_best_index = static_cast<int*>(best_index);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
        static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, rows, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
        dev_values, dev_indices, dev_best_value, dev_best_index, logits_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    return 0;
}

int qfast_final_norm_logits_argmax_int4_tile8x64_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* best_value,
    void* best_index,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        best_value == nullptr || best_index == nullptr ||
        host_index == nullptr || host_value == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_best_value = static_cast<float*>(best_value);
    int* dev_best_index = static_cast<int*>(best_index);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    if (hidden == 2560 && logits_blocks >= ((rows + 7) / 8)) {
        int tiles = (rows + 7) / 8;
        qfast_int4_tile8x64_tilemax_2560_kernel<<<tiles, threads>>>(
            static_cast<const uint8_t*>(embed),
            norm,
            dev_values,
            dev_indices,
            rows,
            tiles
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
        qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
            dev_values, dev_indices, dev_best_value, dev_best_index, tiles
        );
        err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
        err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
        err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return 60 + static_cast<int>(err);
        err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return 70 + static_cast<int>(err);
        return 0;
    }
    int code = qfast_launch_tile8x64_gemv(
        static_cast<const uint8_t*>(embed),
        norm,
        dev_values,
        rows,
        hidden
    );
    if (code != 0) return 30 + code;
    qfast_reduce_values_argmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
        dev_values, dev_best_value, dev_best_index, rows
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    return 0;
}

int qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* best_value,
    void* best_index,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        best_value == nullptr || best_index == nullptr ||
        host_index == nullptr || host_value == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int tiles = (rows + 7) / 8;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_best_value = static_cast<float*>(best_value);
    int* dev_best_index = static_cast<int*>(best_index);
    cudaError_t err;

    if (logits_blocks < tiles) return 3;
    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    if (hidden == 2560) {
        qfast_int4_tile8x64_tilemax_2560_kernel<<<tiles, threads>>>(
            static_cast<const uint8_t*>(embed),
            norm,
            dev_values,
            dev_indices,
            rows,
            tiles
        );
    } else {
        qfast_int4_tile8x64_tilemax_kernel<<<tiles, threads>>>(
            static_cast<const uint8_t*>(embed),
            norm,
            dev_values,
            dev_indices,
            rows,
            hidden,
            (hidden + 63) / 64,
            tiles
        );
    }
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
        dev_values, dev_indices, dev_best_value, dev_best_index, tiles
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    return 0;
}

int qfast_profile_final_norm_logits_argmax_int4_tile8x64_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* best_value,
    void* best_index,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps,
    float* host_stage_ms,
    int stage_count
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        best_value == nullptr || best_index == nullptr ||
        host_index == nullptr || host_value == nullptr ||
        host_stage_ms == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0 || stage_count < 5) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    float* dev_best_value = static_cast<float*>(best_value);
    int* dev_best_index = static_cast<int*>(best_index);
    cudaError_t err;
    cudaEvent_t start;
    cudaEvent_t stop;

    for (int i = 0; i < stage_count; ++i) host_stage_ms[i] = 0.0f;

    err = cudaEventCreate(&start);
    if (err != cudaSuccess) return 80 + static_cast<int>(err);
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return 90 + static_cast<int>(err);
    }

    cudaEventRecord(start, 0);
    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[0], start, stop);

    cudaEventRecord(start, 0);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[1], start, stop);

    cudaEventRecord(start, 0);
    qfast_int4_tile8x64_gemv_kernel<<<(rows + 7) / 8, threads>>>(
        static_cast<const uint8_t*>(embed),
        norm,
        dev_values,
        rows,
        hidden,
        (hidden + 63) / 64,
        (rows + 7) / 8
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[2], start, stop);

    cudaEventRecord(start, 0);
    qfast_reduce_values_argmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
        dev_values, dev_best_value, dev_best_index, rows
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[3], start, stop);

    cudaEventRecord(start, 0);
    err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) goto cleanup;
    err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[4], start, stop);

cleanup:
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_profile_final_norm_logits_argmax_int4_tile8x64_fused_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* best_value,
    void* best_index,
    int rows,
    int hidden,
    int logits_blocks,
    int* host_index,
    float* host_value,
    float eps,
    float* host_stage_ms,
    int stage_count
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        best_value == nullptr || best_index == nullptr ||
        host_index == nullptr || host_value == nullptr ||
        host_stage_ms == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0 || stage_count < 5) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int tiles = (rows + 7) / 8;
    if (logits_blocks < tiles) return 3;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_best_value = static_cast<float*>(best_value);
    int* dev_best_index = static_cast<int*>(best_index);
    cudaError_t err;
    cudaEvent_t start;
    cudaEvent_t stop;

    for (int i = 0; i < stage_count; ++i) host_stage_ms[i] = 0.0f;

    err = cudaEventCreate(&start);
    if (err != cudaSuccess) return 80 + static_cast<int>(err);
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return 90 + static_cast<int>(err);
    }

    cudaEventRecord(start, 0);
    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[0], start, stop);

    cudaEventRecord(start, 0);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[1], start, stop);

    cudaEventRecord(start, 0);
    if (hidden == 2560) {
        qfast_int4_tile8x64_tilemax_2560_kernel<<<tiles, threads>>>(
            static_cast<const uint8_t*>(embed),
            norm,
            dev_values,
            dev_indices,
            rows,
            tiles
        );
    } else {
        qfast_int4_tile8x64_tilemax_kernel<<<tiles, threads>>>(
            static_cast<const uint8_t*>(embed),
            norm,
            dev_values,
            dev_indices,
            rows,
            hidden,
            (hidden + 63) / 64,
            tiles
        );
    }
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[2], start, stop);

    cudaEventRecord(start, 0);
    qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
        dev_values, dev_indices, dev_best_value, dev_best_index, tiles
    );
    err = cudaGetLastError(); if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[3], start, stop);

    cudaEventRecord(start, 0);
    err = cudaMemcpy(host_value, dev_best_value, sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) goto cleanup;
    err = cudaMemcpy(host_index, dev_best_index, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) goto cleanup;
    cudaEventRecord(stop, 0);
    err = cudaEventSynchronize(stop); if (err != cudaSuccess) goto cleanup;
    cudaEventElapsedTime(&host_stage_ms[4], start, stop);

cleanup:
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return err == cudaSuccess ? 0 : 100 + static_cast<int>(err);
}

int qfast_final_norm_logits_candidates_bf16_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    int rows,
    int hidden,
    int logits_blocks,
    float* host_values,
    int* host_indices,
    int* host_count,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        host_values == nullptr || host_indices == nullptr || host_count == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
        static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, rows, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaMemcpy(host_values, dev_values, static_cast<size_t>(logits_blocks) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_indices, dev_indices, static_cast<size_t>(logits_blocks) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    *host_count = logits_blocks;
    return 0;
}

int qfast_final_norm_logits_topk_candidates_bf16_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* top_values,
    void* top_indices,
    int rows,
    int hidden,
    int logits_blocks,
    int top_k,
    float* host_values,
    int* host_indices,
    int* host_count,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        top_values == nullptr || top_indices == nullptr ||
        host_values == nullptr || host_indices == nullptr || host_count == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0 || top_k <= 0) return 2;
    if (top_k > logits_blocks) top_k = logits_blocks;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_top_values = static_cast<float*>(top_values);
    int* dev_top_indices = static_cast<int*>(top_indices);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
        static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, rows, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    qfast_select_topk_kernel<<<1, 1>>>(dev_values, dev_indices, dev_top_values, dev_top_indices, logits_blocks, top_k);
    err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_values, dev_top_values, static_cast<size_t>(top_k) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    err = cudaMemcpy(host_indices, dev_top_indices, static_cast<size_t>(top_k) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    *host_count = top_k;
    return 0;
}

int qfast_final_norm_logits_candidates_int4_tile8x64_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    int rows,
    int hidden,
    int logits_blocks,
    float* host_values,
    int* host_indices,
    int* host_count,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        host_values == nullptr || host_indices == nullptr || host_count == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0) return 2;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int col_groups = (hidden + 63) / 64;
    int tiles = (rows + 7) / 8;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_int4_tile8x64_blockmax_kernel<<<logits_blocks, threads, threads * (sizeof(float) + sizeof(int))>>>(
        static_cast<const uint8_t*>(embed),
        norm,
        dev_values,
        dev_indices,
        rows,
        hidden,
        col_groups,
        tiles
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaMemcpy(host_values, dev_values, static_cast<size_t>(logits_blocks) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_indices, dev_indices, static_cast<size_t>(logits_blocks) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    *host_count = logits_blocks;
    return 0;
}

int qfast_final_norm_logits_topk_candidates_int4_tile8x64_f32(
    void* embed,
    void* norm_weight,
    void* x,
    void* scratch_norm,
    void* scratch_partial,
    void* block_values,
    void* block_indices,
    void* top_values,
    void* top_indices,
    int rows,
    int hidden,
    int logits_blocks,
    int top_k,
    float* host_values,
    int* host_indices,
    int* host_count,
    float eps
) {
    if (
        embed == nullptr || norm_weight == nullptr || x == nullptr ||
        scratch_norm == nullptr || scratch_partial == nullptr ||
        block_values == nullptr || block_indices == nullptr ||
        top_values == nullptr || top_indices == nullptr ||
        host_values == nullptr || host_indices == nullptr || host_count == nullptr
    ) {
        return 1;
    }
    if (rows <= 0 || hidden <= 0 || logits_blocks <= 0 || top_k <= 0) return 2;
    if (top_k > logits_blocks) top_k = logits_blocks;
    int threads = 256;
    int norm_blocks = 8;
    int hidden_blocks = (hidden + threads - 1) / threads;
    int col_groups = (hidden + 63) / 64;
    int tiles = (rows + 7) / 8;
    float* norm = static_cast<float*>(scratch_norm);
    float* partial = static_cast<float*>(scratch_partial);
    float* dev_values = static_cast<float*>(block_values);
    int* dev_indices = static_cast<int*>(block_indices);
    float* dev_top_values = static_cast<float*>(top_values);
    int* dev_top_indices = static_cast<int*>(top_indices);
    cudaError_t err;

    qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
        static_cast<const float*>(x), partial, hidden
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 10 + static_cast<int>(err);
    qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
        static_cast<const float*>(x), static_cast<const float*>(norm_weight),
        partial, norm, hidden, eps, norm_blocks
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 20 + static_cast<int>(err);
    qfast_int4_tile8x64_blockmax_kernel<<<logits_blocks, threads, threads * (sizeof(float) + sizeof(int))>>>(
        static_cast<const uint8_t*>(embed),
        norm,
        dev_values,
        dev_indices,
        rows,
        hidden,
        col_groups,
        tiles
    );
    err = cudaGetLastError(); if (err != cudaSuccess) return 30 + static_cast<int>(err);
    qfast_select_topk_kernel<<<1, 1>>>(dev_values, dev_indices, dev_top_values, dev_top_indices, logits_blocks, top_k);
    err = cudaGetLastError(); if (err != cudaSuccess) return 40 + static_cast<int>(err);
    err = cudaDeviceSynchronize(); if (err != cudaSuccess) return 50 + static_cast<int>(err);
    err = cudaMemcpy(host_values, dev_top_values, static_cast<size_t>(top_k) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 60 + static_cast<int>(err);
    err = cudaMemcpy(host_indices, dev_top_indices, static_cast<size_t>(top_k) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    *host_count = top_k;
    return 0;
}

int qfast_decoder_layers_f32(
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (
        layers <= 0 || layer_types == nullptr || input_norm == nullptr ||
        post_norm == nullptr || gate == nullptr || up == nullptr || down == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr
    ) {
        return 1;
    }
    void* current = hidden_a;
    void* next = hidden_b;
    for (int layer = 0; layer < layers; ++layer) {
        int code = 0;
        g_qfast_prefill_profile_current_layer = layer;
        g_qfast_prefill_profile_current_layer_type = layer_types[layer] == 0 ? 0 : 1;
        cudaEvent_t layer_profile_start;
        cudaEvent_t layer_profile_stop;
        bool layer_profile_active = qfast_prefill_profile_start(&layer_profile_start, &layer_profile_stop);
        if (layer_types[layer] == 0) {
            code = qfast_linear_layer_int4_tile8x64_f32(
                linear_qkv_decode[layer],
                linear_a[layer],
                linear_b[layer],
                linear_z[layer],
                linear_attn_out[layer],
                gate[layer],
                up[layer],
                down[layer],
                current,
                input_norm[layer],
                post_norm[layer],
                linear_conv_weight[layer],
                linear_a_log[layer],
                linear_dt_bias[layer],
                linear_norm[layer],
                linear_conv_state[layer],
                linear_recurrent_state[layer],
                scratch_norm,
                scratch_partial,
                scratch_mixed,
                scratch_a,
                scratch_b,
                scratch_z,
                scratch_conv_out,
                scratch_core,
                scratch_attn_out,
                scratch_residual,
                scratch_post,
                scratch_gate,
                scratch_up,
                scratch_mid,
                scratch_mlp,
                next,
                hidden,
                intermediate,
                linear_channels,
                linear_heads,
                linear_key_dim,
                linear_value_dim,
                linear_conv_kernel,
                eps,
                mlp_weight_dtype == nullptr ? 0 : mlp_weight_dtype[layer],
                -1
            );
        } else {
            code = qfast_full_layer_bf16_attn_int4_mlp_f32(
                full_q[layer],
                full_k[layer],
                full_v[layer],
                full_o[layer],
                gate[layer],
                up[layer],
                down[layer],
                current,
                input_norm[layer],
                post_norm[layer],
                full_q_norm[layer],
                full_k_norm[layer],
                full_cache_keys[layer],
                full_cache_values[layer],
                scratch_norm,
                scratch_partial,
                scratch_q_raw,
                scratch_k_raw,
                scratch_v_raw,
                scratch_query,
                scratch_q_gate,
                scratch_gated,
                scratch_attn_out,
                scratch_residual,
                scratch_post,
                scratch_gate,
                scratch_up,
                scratch_mid,
                scratch_mlp,
                scratch_split_stats,
                scratch_split_partial,
                next,
                &full_seq[layer],
                max_seq,
                hidden,
                intermediate,
                full_num_heads,
                full_kv_heads,
                full_head_dim,
                eps,
                -1,
                kv_cache_dtype,
                mlp_weight_dtype == nullptr ? 0 : mlp_weight_dtype[layer]
            );
        }
        if (code != 0) {
            const char* debug = std::getenv("QFAST_DECODE_DISPATCH_DEBUG");
            if (debug != nullptr && debug[0] != '\0' && debug[0] != '0') {
                std::fprintf(
                    stderr,
                    "qfast decoder dispatch failed: layer=%d layer_type=%d inner=%d\n",
                    layer,
                    layer_types[layer],
                    code
                );
            }
            return 1000 + layer * 10 + code;
        }
        if (layer_profile_active) {
            qfast_prefill_profile_stop(
                layer_profile_start, layer_profile_stop, layer,
                layer_types[layer] == 0 ? 0 : 1, QFAST_PROFILE_LAYER_TOTAL
            );
        }
        void* tmp = current;
        current = next;
        next = tmp;
    }
    return 0;
}

static int qfast_decoder_layers_device_seq_f32(
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq_device,
    int* error_device,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_gated,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    void* current = hidden_a;
    void* next = hidden_b;
    for (int layer = 0; layer < layers; ++layer) {
        int code = 0;
        if (layer_types[layer] == 0) {
            code = qfast_linear_layer_int4_tile8x64_f32(
                linear_qkv_decode[layer], linear_a[layer], linear_b[layer], linear_z[layer],
                linear_attn_out[layer], gate[layer], up[layer], down[layer], current,
                input_norm[layer], post_norm[layer], linear_conv_weight[layer],
                linear_a_log[layer], linear_dt_bias[layer], linear_norm[layer],
                linear_conv_state[layer], linear_recurrent_state[layer], scratch_norm,
                scratch_partial, scratch_mixed, scratch_a, scratch_b, scratch_z,
                scratch_conv_out, scratch_core, scratch_attn_out, scratch_residual,
                scratch_post, scratch_gate, scratch_up, scratch_mid, scratch_mlp, next,
                hidden, intermediate, linear_channels, linear_heads, linear_key_dim,
                linear_value_dim, linear_conv_kernel, eps,
                mlp_weight_dtype == nullptr ? 0 : mlp_weight_dtype[layer], -1
            );
        } else {
            code = qfast_full_layer_bf16_attn_int4_mlp_device_seq_f32(
                full_q[layer], full_k[layer], full_v[layer], full_o[layer],
                gate[layer], up[layer], down[layer], current, input_norm[layer],
                post_norm[layer], full_q_norm[layer], full_k_norm[layer],
                full_cache_keys[layer], full_cache_values[layer], scratch_norm,
                scratch_partial, scratch_q_raw, scratch_k_raw, scratch_v_raw,
                scratch_gated, scratch_attn_out, scratch_residual, scratch_post,
                scratch_gate, scratch_up, scratch_mid, scratch_mlp, next,
                &full_seq_device[layer], error_device, max_seq, hidden, intermediate,
                full_num_heads, full_kv_heads, full_head_dim, eps, kv_cache_dtype,
                mlp_weight_dtype == nullptr ? 0 : mlp_weight_dtype[layer]
            );
        }
        if (code != 0) return 1000 + layer * 10 + code;
        void* tmp = current;
        current = next;
        next = tmp;
    }
    return 0;
}

int qfast_prefill_ids_bf16_f32(
    int count,
    const int* token_ids,
    void* embed,
    int vocab_rows,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (
        count < 0 || token_ids == nullptr || embed == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr
    ) {
        return 1;
    }
    for (int i = 0; i < count; ++i) {
        int token_id = token_ids[i];
        if (token_id < 0 || token_id >= vocab_rows) return 2;
        qfast_bf16_row_to_f32_kernel<<<(hidden + 255) / 256, 256>>>(
            static_cast<const uint16_t*>(embed),
            static_cast<float*>(hidden_a),
            token_id,
            hidden
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return 10 + static_cast<int>(err);
        int code = qfast_decoder_layers_f32(
            layers,
            layer_types,
            input_norm,
            post_norm,
            gate,
            up,
            down,
            linear_qkv_decode,
            linear_a,
            linear_b,
            linear_z,
            linear_attn_out,
            linear_conv_weight,
            linear_a_log,
            linear_dt_bias,
            linear_norm,
            linear_conv_state,
            linear_recurrent_state,
            full_q,
            full_k,
            full_v,
            full_o,
            full_q_norm,
            full_k_norm,
            full_cache_keys,
            full_cache_values,
            full_seq,
            mlp_weight_dtype,
            hidden_a,
            hidden_b,
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            scratch_query,
            scratch_q_gate,
            scratch_gated,
            scratch_split_stats,
            scratch_split_partial,
            max_seq,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            full_num_heads,
            full_kv_heads,
            full_head_dim,
            eps,
            kv_cache_dtype
        );
        if (code != 0) return 100 + code;
    }
    cudaError_t err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 200 + static_cast<int>(err);
}

int qfast_prefill_linear_prefix_chunk_bf16_f32(
    int count,
    const int* token_ids,
    void* embed,
    int vocab_rows,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_mid,
    void* scratch_mlp,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    float eps
) {
    if (
        count <= 0 || token_ids == nullptr || embed == nullptr || layer_types == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr || scratch_norm == nullptr ||
        scratch_partial == nullptr || scratch_mixed == nullptr || scratch_a == nullptr ||
        scratch_b == nullptr || scratch_z == nullptr || scratch_conv_out == nullptr ||
        scratch_core == nullptr || scratch_attn_out == nullptr || scratch_residual == nullptr ||
        scratch_post == nullptr || scratch_mid == nullptr || scratch_mlp == nullptr
    ) {
        return 1;
    }
    if (
        vocab_rows <= 0 || layers <= 0 || hidden <= 0 || intermediate <= 0 ||
        linear_channels <= 0 || linear_heads <= 0 || linear_key_dim <= 0 ||
        linear_value_dim <= 0 || linear_conv_kernel <= 0
    ) {
        return 2;
    }
    for (int i = 0; i < count; ++i) {
        int token_id = token_ids[i];
        if (token_id < 0 || token_id >= vocab_rows) return 3;
    }
    cudaError_t err;
    int* dev_token_ids = nullptr;
    err = cudaMalloc(&dev_token_ids, static_cast<size_t>(count) * sizeof(int));
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaMemcpy(dev_token_ids, token_ids, static_cast<size_t>(count) * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(dev_token_ids);
        return 20 + static_cast<int>(err);
    }
    cudaEvent_t profile_start;
    cudaEvent_t profile_stop;
    bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_bf16_embedding_batch_kernel<<<dim3((hidden + 255) / 256, count), 256>>>(
        static_cast<const uint16_t*>(embed),
        dev_token_ids,
        static_cast<float*>(hidden_a),
        count,
        vocab_rows,
        hidden
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(dev_token_ids);
        return 30 + static_cast<int>(err);
    }
    if (profile_active) {
        qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_EMBEDDING);
    }
    err = cudaDeviceSynchronize();
    cudaFree(dev_token_ids);
    if (err != cudaSuccess) return 40 + static_cast<int>(err);

    void* current = hidden_a;
    void* next = hidden_b;
    for (int layer = 0; layer < layers; ++layer) {
        if (layer_types[layer] != 0) return 20 + layer;
        if (mlp_weight_dtype != nullptr && mlp_weight_dtype[layer] != 0) return 100 + layer;
        g_qfast_prefill_profile_current_layer = layer;
        g_qfast_prefill_profile_current_layer_type = 0;
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        int code = qfast_linear_layer_chunk_int4_tile8x64_f32(
            linear_qkv[layer],
            linear_a[layer],
            linear_b[layer],
            linear_z[layer],
            linear_attn_out[layer],
            gate[layer],
            up[layer],
            down[layer],
            current,
            input_norm[layer],
            post_norm[layer],
            linear_conv_weight[layer],
            linear_a_log[layer],
            linear_dt_bias[layer],
            linear_norm[layer],
            linear_conv_state[layer],
            linear_recurrent_state[layer],
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_mid,
            scratch_mlp,
            next,
            count,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            eps,
            8,
            1
        );
        if (code != 0) return 1000 + layer * 10 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, layer, 0, QFAST_PROFILE_LAYER_TOTAL);
        }
        void* tmp = current;
        current = next;
        next = tmp;
    }
    if (current != hidden_a) {
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        err = cudaMemcpy(
            hidden_a,
            current,
            static_cast<size_t>(count) * static_cast<size_t>(hidden) * sizeof(float),
            cudaMemcpyDeviceToDevice
        );
        if (err != cudaSuccess) return 200 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_COPY_BACK);
        }
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 300 + static_cast<int>(err);
}

int qfast_prefill_prefix_chunk_bf16_f32(
    int count,
    const int* token_ids,
    void* embed,
    int vocab_rows,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_scores,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (count <= 0 || token_ids == nullptr || embed == nullptr || hidden_a == nullptr || hidden_b == nullptr) {
        return 1;
    }
    int* dev_token_ids = nullptr;
    cudaError_t err = cudaMalloc(&dev_token_ids, static_cast<size_t>(count) * sizeof(int));
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaMemcpy(dev_token_ids, token_ids, static_cast<size_t>(count) * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(dev_token_ids);
        return 20 + static_cast<int>(err);
    }
    cudaEvent_t profile_start;
    cudaEvent_t profile_stop;
    bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
    qfast_bf16_embedding_batch_kernel<<<dim3((hidden + 255) / 256, count), 256>>>(
        static_cast<const uint16_t*>(embed), dev_token_ids, static_cast<float*>(hidden_a), count, vocab_rows, hidden
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(dev_token_ids);
        return 30 + static_cast<int>(err);
    }
    if (profile_active) {
        qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_EMBEDDING);
    }
    err = cudaDeviceSynchronize();
    cudaFree(dev_token_ids);
    if (err != cudaSuccess) return 40 + static_cast<int>(err);

    void* current = hidden_a;
    void* next = hidden_b;
    for (int layer = 0; layer < layers; ++layer) {
        int code = 0;
        int layer_type = layer_types[layer] == 0 ? 0 : 1;
        g_qfast_prefill_profile_current_layer = layer;
        g_qfast_prefill_profile_current_layer_type = layer_type;
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (layer_types[layer] == 0) {
            if (mlp_weight_dtype != nullptr && mlp_weight_dtype[layer] != 0) return 100 + layer;
            code = qfast_linear_layer_chunk_int4_tile8x64_f32(
                linear_qkv[layer], linear_a[layer], linear_b[layer], linear_z[layer],
                linear_attn_out[layer], gate[layer], up[layer], down[layer], current,
                input_norm[layer], post_norm[layer], linear_conv_weight[layer],
                linear_a_log[layer], linear_dt_bias[layer], linear_norm[layer],
                linear_conv_state[layer], linear_recurrent_state[layer], scratch_norm,
                scratch_partial, scratch_mixed, scratch_a, scratch_b, scratch_z,
                scratch_conv_out, scratch_core, scratch_attn_out, scratch_residual,
                scratch_post, scratch_mid, scratch_mlp, next, count, hidden, intermediate,
                linear_channels, linear_heads, linear_key_dim, linear_value_dim,
                linear_conv_kernel, eps, 8, 1
            );
        } else {
            code = qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32(
                full_q[layer], full_k[layer], full_v[layer], full_o[layer],
                gate[layer], up[layer], down[layer], current, input_norm[layer],
                post_norm[layer], full_q_norm[layer], full_k_norm[layer],
                full_cache_keys[layer], full_cache_values[layer], scratch_norm,
                scratch_partial, scratch_q_raw, scratch_k_raw, scratch_v_raw,
                scratch_query, scratch_q_gate, scratch_gated, scratch_attn_out,
                scratch_residual, scratch_post, scratch_gate, scratch_up, scratch_scores, scratch_mid,
                scratch_mlp, next, &full_seq[layer], count, max_seq, hidden, intermediate,
                full_num_heads, full_kv_heads, full_head_dim, eps, kv_cache_dtype,
                mlp_weight_dtype == nullptr ? 0 : mlp_weight_dtype[layer]
            );
        }
        if (code != 0) return 1000 + layer * 10 + code;
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, layer, layer_type, QFAST_PROFILE_LAYER_TOTAL);
        }
        void* tmp = current;
        current = next;
        next = tmp;
    }
    if (current != hidden_a) {
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        err = cudaMemcpy(
            hidden_a, current, static_cast<size_t>(count) * static_cast<size_t>(hidden) * sizeof(float),
            cudaMemcpyDeviceToDevice
        );
        if (err != cudaSuccess) return 200 + static_cast<int>(err);
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_COPY_BACK);
        }
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 300 + static_cast<int>(err);
}

int qfast_generate_argmax_bf16_f32(
    int steps,
    int* out_tokens,
    void* embed,
    void* final_norm,
    void* logit_block_values,
    void* logit_block_indices,
    void* logit_best_value,
    void* logit_best_index,
    int vocab_rows,
    int logits_blocks,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (
        steps < 0 || out_tokens == nullptr || embed == nullptr || final_norm == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr
    ) {
        return 1;
    }
    int* dev_out_tokens = nullptr;
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dev_out_tokens), static_cast<size_t>(steps) * sizeof(int));
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    for (int i = 0; i < steps; ++i) {
        int seq_start = (full_seq != nullptr && full_seq[0] > 0) ? full_seq[0] : i;
        g_qfast_prefill_profile_chunk_index = i;
        g_qfast_prefill_profile_seq_start = seq_start;
        g_qfast_prefill_profile_tokens = 1;
        int threads = 256;
        int norm_blocks = 8;
        int hidden_blocks = (hidden + threads - 1) / threads;
        float* norm = static_cast<float*>(scratch_norm);
        float* partial = static_cast<float*>(scratch_partial);
        float* dev_values = static_cast<float*>(logit_block_values);
        int* dev_indices = static_cast<int*>(logit_block_indices);
        float* dev_best_value = static_cast<float*>(logit_best_value);
        int* dev_best_index = static_cast<int*>(logit_best_index);
        cudaEvent_t profile_start;
        cudaEvent_t profile_stop;
        bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
            static_cast<const float*>(hidden_a), partial, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 100 + static_cast<int>(err); }
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
            static_cast<const float*>(hidden_a), static_cast<const float*>(final_norm),
            partial, norm, hidden, eps, norm_blocks
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 110 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_FINAL_NORM);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
            static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, vocab_rows, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 120 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_LM_HEAD);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
            dev_values, dev_indices, dev_best_value, dev_best_index, logits_blocks
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 130 + static_cast<int>(err); }
        qfast_store_token_kernel<<<1, 1>>>(dev_best_index, dev_out_tokens, i);
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 140 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_SAMPLING);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_bf16_index_row_to_f32_kernel<<<(hidden + 255) / 256, 256>>>(
            static_cast<const uint16_t*>(embed), dev_best_index, static_cast<float*>(hidden_a), vocab_rows, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 150 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_TOKEN_EMBED);
        }
        int code = 0;
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        code = qfast_decoder_layers_f32(
            layers,
            layer_types,
            input_norm,
            post_norm,
            gate,
            up,
            down,
            linear_qkv_decode,
            linear_a,
            linear_b,
            linear_z,
            linear_attn_out,
            linear_conv_weight,
            linear_a_log,
            linear_dt_bias,
            linear_norm,
            linear_conv_state,
            linear_recurrent_state,
            full_q,
            full_k,
            full_v,
            full_o,
            full_q_norm,
            full_k_norm,
            full_cache_keys,
            full_cache_values,
            full_seq,
            mlp_weight_dtype,
            hidden_a,
            hidden_b,
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            scratch_query,
            scratch_q_gate,
            scratch_gated,
            scratch_split_stats,
            scratch_split_partial,
            max_seq,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            full_num_heads,
            full_kv_heads,
            full_head_dim,
            eps,
            kv_cache_dtype
        );
        if (code != 0) { cudaFree(dev_out_tokens); return 300 + code; }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_LAYERS_TOTAL);
        }
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 400 + static_cast<int>(err); }
    err = cudaMemcpy(out_tokens, dev_out_tokens, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(dev_out_tokens);
    if (err != cudaSuccess) return 500 + static_cast<int>(err);
    return 0;
}

int qfast_generate_argmax_bf16_graph_f32(
    int steps,
    int* out_tokens,
    void* embed,
    void* final_norm,
    void* logit_block_values,
    void* logit_block_indices,
    void* logit_best_value,
    void* logit_best_index,
    int vocab_rows,
    int logits_blocks,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (
        steps < 0 || out_tokens == nullptr || embed == nullptr || final_norm == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr || full_seq == nullptr
    ) {
        return 1;
    }
    (void)scratch_query;
    (void)scratch_q_gate;
    int* dev_out_tokens = nullptr;
    int* dev_full_seq = nullptr;
    int* dev_error = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dev_out_tokens), static_cast<size_t>(steps) * sizeof(int));
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaMalloc(reinterpret_cast<void**>(&dev_full_seq), static_cast<size_t>(layers) * sizeof(int));
    if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 20 + static_cast<int>(err); }
    err = cudaMalloc(reinterpret_cast<void**>(&dev_error), sizeof(int));
    if (err != cudaSuccess) { cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 30 + static_cast<int>(err); }
    err = cudaMemcpy(dev_full_seq, full_seq, static_cast<size_t>(layers) * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 40 + static_cast<int>(err); }
    err = cudaMemset(dev_error, 0, sizeof(int));
    if (err != cudaSuccess) { cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 50 + static_cast<int>(err); }

    cudaStream_t stream = 0;
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) { cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 60 + static_cast<int>(err); }
    for (int i = 0; i < steps; ++i) {
        int threads = 256;
        int norm_blocks = 8;
        int hidden_blocks = (hidden + threads - 1) / threads;
        float* norm = static_cast<float*>(scratch_norm);
        float* partial = static_cast<float*>(scratch_partial);
        float* dev_values = static_cast<float*>(logit_block_values);
        int* dev_indices = static_cast<int*>(logit_block_indices);
        float* dev_best_value = static_cast<float*>(logit_best_value);
        int* dev_best_index = static_cast<int*>(logit_best_index);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
            static_cast<const float*>(hidden_a), partial, hidden
        );
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
            static_cast<const float*>(hidden_a), static_cast<const float*>(final_norm),
            partial, norm, hidden, eps, norm_blocks
        );
        qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
            static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, vocab_rows, hidden
        );
        qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
            dev_values, dev_indices, dev_best_value, dev_best_index, logits_blocks
        );
        qfast_store_token_kernel<<<1, 1>>>(dev_best_index, dev_out_tokens, i);
        qfast_bf16_index_row_to_f32_kernel<<<(hidden + 255) / 256, 256>>>(
            static_cast<const uint16_t*>(embed), dev_best_index, static_cast<float*>(hidden_a), vocab_rows, hidden
        );
        int code = qfast_decoder_layers_device_seq_f32(
            layers,
            layer_types,
            input_norm,
            post_norm,
            gate,
            up,
            down,
            linear_qkv_decode,
            linear_a,
            linear_b,
            linear_z,
            linear_attn_out,
            linear_conv_weight,
            linear_a_log,
            linear_dt_bias,
            linear_norm,
            linear_conv_state,
            linear_recurrent_state,
            full_q,
            full_k,
            full_v,
            full_o,
            full_q_norm,
            full_k_norm,
            full_cache_keys,
            full_cache_values,
            dev_full_seq,
            dev_error,
            mlp_weight_dtype,
            hidden_a,
            hidden_b,
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            scratch_gated,
            max_seq,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            full_num_heads,
            full_kv_heads,
            full_head_dim,
            eps,
            kv_cache_dtype
        );
        if (code != 0) {
            cudaStreamEndCapture(stream, &graph);
            cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens);
            return 200 + code;
        }
    }
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) { cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 300 + static_cast<int>(err); }
    err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) { cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 310 + static_cast<int>(err); }
    err = cudaGraphLaunch(graph_exec, stream);
    if (err != cudaSuccess) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 320 + static_cast<int>(err); }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 330 + static_cast<int>(err); }
    int host_error = 0;
    err = cudaMemcpy(&host_error, dev_error, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 340 + static_cast<int>(err); }
    if (host_error != 0) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 350 + host_error; }
    err = cudaMemcpy(out_tokens, dev_out_tokens, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 360 + static_cast<int>(err); }
    err = cudaMemcpy(full_seq, dev_full_seq, static_cast<size_t>(layers) * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaFree(dev_error); cudaFree(dev_full_seq); cudaFree(dev_out_tokens); return 370 + static_cast<int>(err); }
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaFree(dev_error);
    cudaFree(dev_full_seq);
    cudaFree(dev_out_tokens);
    return 0;
}

struct QFastBf16ArgmaxGraph {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    int* dev_out_tokens;
    int* dev_full_seq;
    int* dev_error;
    int steps;
    int layers;
};

void* qfast_create_argmax_bf16_graph_f32(
    int steps,
    int* out_tokens,
    void* embed,
    void* final_norm,
    void* logit_block_values,
    void* logit_block_indices,
    void* logit_best_value,
    void* logit_best_index,
    int vocab_rows,
    int logits_blocks,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    (void)out_tokens;
    (void)full_seq;
    (void)scratch_query;
    (void)scratch_q_gate;
    if (
        steps <= 0 || embed == nullptr || final_norm == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr || layers <= 0
    ) {
        return nullptr;
    }
    QFastBf16ArgmaxGraph* handle = new QFastBf16ArgmaxGraph{};
    handle->steps = steps;
    handle->layers = layers;
    cudaError_t err = cudaMalloc(
        reinterpret_cast<void**>(&handle->dev_out_tokens),
        static_cast<size_t>(steps) * sizeof(int)
    );
    if (err != cudaSuccess) { delete handle; return nullptr; }
    err = cudaMalloc(
        reinterpret_cast<void**>(&handle->dev_full_seq),
        static_cast<size_t>(layers) * sizeof(int)
    );
    if (err != cudaSuccess) {
        cudaFree(handle->dev_out_tokens);
        delete handle;
        return nullptr;
    }
    err = cudaMalloc(reinterpret_cast<void**>(&handle->dev_error), sizeof(int));
    if (err != cudaSuccess) {
        cudaFree(handle->dev_full_seq);
        cudaFree(handle->dev_out_tokens);
        delete handle;
        return nullptr;
    }

    cudaStream_t stream = 0;
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        cudaFree(handle->dev_error);
        cudaFree(handle->dev_full_seq);
        cudaFree(handle->dev_out_tokens);
        delete handle;
        return nullptr;
    }
    for (int i = 0; i < steps; ++i) {
        int threads = 256;
        int norm_blocks = 8;
        int hidden_blocks = (hidden + threads - 1) / threads;
        float* norm = static_cast<float*>(scratch_norm);
        float* partial = static_cast<float*>(scratch_partial);
        float* dev_values = static_cast<float*>(logit_block_values);
        int* dev_indices = static_cast<int*>(logit_block_indices);
        float* dev_best_value = static_cast<float*>(logit_best_value);
        int* dev_best_index = static_cast<int*>(logit_best_index);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
            static_cast<const float*>(hidden_a), partial, hidden
        );
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
            static_cast<const float*>(hidden_a), static_cast<const float*>(final_norm),
            partial, norm, hidden, eps, norm_blocks
        );
        qfast_bf16_blockmax_kernel<<<logits_blocks, threads>>>(
            static_cast<const uint16_t*>(embed), norm, dev_values, dev_indices, vocab_rows, hidden
        );
        qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
            dev_values, dev_indices, dev_best_value, dev_best_index, logits_blocks
        );
        qfast_store_token_kernel<<<1, 1>>>(dev_best_index, handle->dev_out_tokens, i);
        qfast_bf16_index_row_to_f32_kernel<<<(hidden + 255) / 256, 256>>>(
            static_cast<const uint16_t*>(embed), dev_best_index, static_cast<float*>(hidden_a), vocab_rows, hidden
        );
        int code = qfast_decoder_layers_device_seq_f32(
            layers,
            layer_types,
            input_norm,
            post_norm,
            gate,
            up,
            down,
            linear_qkv_decode,
            linear_a,
            linear_b,
            linear_z,
            linear_attn_out,
            linear_conv_weight,
            linear_a_log,
            linear_dt_bias,
            linear_norm,
            linear_conv_state,
            linear_recurrent_state,
            full_q,
            full_k,
            full_v,
            full_o,
            full_q_norm,
            full_k_norm,
            full_cache_keys,
            full_cache_values,
            handle->dev_full_seq,
            handle->dev_error,
            mlp_weight_dtype,
            hidden_a,
            hidden_b,
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            scratch_gated,
            max_seq,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            full_num_heads,
            full_kv_heads,
            full_head_dim,
            eps,
            kv_cache_dtype
        );
        if (code != 0) {
            cudaStreamEndCapture(stream, &handle->graph);
            cudaFree(handle->dev_error);
            cudaFree(handle->dev_full_seq);
            cudaFree(handle->dev_out_tokens);
            delete handle;
            return nullptr;
        }
    }
    err = cudaStreamEndCapture(stream, &handle->graph);
    if (err != cudaSuccess) {
        cudaFree(handle->dev_error);
        cudaFree(handle->dev_full_seq);
        cudaFree(handle->dev_out_tokens);
        delete handle;
        return nullptr;
    }
    err = cudaGraphInstantiate(&handle->exec, handle->graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(handle->graph);
        cudaFree(handle->dev_error);
        cudaFree(handle->dev_full_seq);
        cudaFree(handle->dev_out_tokens);
        delete handle;
        return nullptr;
    }
    return handle;
}

int qfast_launch_argmax_bf16_graph_f32(void* graph_handle, int* out_tokens, int* full_seq) {
    if (graph_handle == nullptr || out_tokens == nullptr || full_seq == nullptr) return 1;
    QFastBf16ArgmaxGraph* handle = static_cast<QFastBf16ArgmaxGraph*>(graph_handle);
    cudaError_t err = cudaMemcpy(
        handle->dev_full_seq,
        full_seq,
        static_cast<size_t>(handle->layers) * sizeof(int),
        cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    err = cudaMemset(handle->dev_error, 0, sizeof(int));
    if (err != cudaSuccess) return 20 + static_cast<int>(err);
    err = cudaGraphLaunch(handle->exec, 0);
    if (err != cudaSuccess) return 30 + static_cast<int>(err);
    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) return 40 + static_cast<int>(err);
    int host_error = 0;
    err = cudaMemcpy(&host_error, handle->dev_error, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return 50 + static_cast<int>(err);
    if (host_error != 0) return 60 + host_error;
    err = cudaMemcpy(
        out_tokens,
        handle->dev_out_tokens,
        static_cast<size_t>(handle->steps) * sizeof(int),
        cudaMemcpyDeviceToHost
    );
    if (err != cudaSuccess) return 70 + static_cast<int>(err);
    err = cudaMemcpy(
        full_seq,
        handle->dev_full_seq,
        static_cast<size_t>(handle->layers) * sizeof(int),
        cudaMemcpyDeviceToHost
    );
    if (err != cudaSuccess) return 80 + static_cast<int>(err);
    return 0;
}

int qfast_destroy_argmax_bf16_graph(void* graph_handle) {
    if (graph_handle == nullptr) return 0;
    QFastBf16ArgmaxGraph* handle = static_cast<QFastBf16ArgmaxGraph*>(graph_handle);
    if (handle->exec != nullptr) cudaGraphExecDestroy(handle->exec);
    if (handle->graph != nullptr) cudaGraphDestroy(handle->graph);
    if (handle->dev_error != nullptr) cudaFree(handle->dev_error);
    if (handle->dev_full_seq != nullptr) cudaFree(handle->dev_full_seq);
    if (handle->dev_out_tokens != nullptr) cudaFree(handle->dev_out_tokens);
    delete handle;
    return 0;
}

int qfast_generate_argmax_int4_tile8x64_f32(
    int steps,
    int* out_tokens,
    void* embed,
    void* final_norm,
    void* logit_values,
    void* logit_indices,
    void* logit_best_value,
    void* logit_best_index,
    int vocab_rows,
    int logits_blocks,
    int layers,
    const int* layer_types,
    void** input_norm,
    void** post_norm,
    void** gate,
    void** up,
    void** down,
    void** linear_qkv_decode,
    void** linear_a,
    void** linear_b,
    void** linear_z,
    void** linear_attn_out,
    void** linear_conv_weight,
    void** linear_a_log,
    void** linear_dt_bias,
    void** linear_norm,
    void** linear_conv_state,
    void** linear_recurrent_state,
    void** full_q,
    void** full_k,
    void** full_v,
    void** full_o,
    void** full_q_norm,
    void** full_k_norm,
    void** full_cache_keys,
    void** full_cache_values,
    int* full_seq,
    const int* mlp_weight_dtype,
    void* hidden_a,
    void* hidden_b,
    void* scratch_norm,
    void* scratch_partial,
    void* scratch_mixed,
    void* scratch_a,
    void* scratch_b,
    void* scratch_z,
    void* scratch_conv_out,
    void* scratch_core,
    void* scratch_attn_out,
    void* scratch_residual,
    void* scratch_post,
    void* scratch_gate,
    void* scratch_up,
    void* scratch_mid,
    void* scratch_mlp,
    void* scratch_q_raw,
    void* scratch_k_raw,
    void* scratch_v_raw,
    void* scratch_query,
    void* scratch_q_gate,
    void* scratch_gated,
    void* scratch_split_stats,
    void* scratch_split_partial,
    int max_seq,
    int hidden,
    int intermediate,
    int linear_channels,
    int linear_heads,
    int linear_key_dim,
    int linear_value_dim,
    int linear_conv_kernel,
    int full_num_heads,
    int full_kv_heads,
    int full_head_dim,
    float eps,
    int kv_cache_dtype
) {
    if (
        steps < 0 || out_tokens == nullptr || embed == nullptr || final_norm == nullptr ||
        hidden_a == nullptr || hidden_b == nullptr || logit_values == nullptr ||
        logit_indices == nullptr ||
        logit_best_value == nullptr || logit_best_index == nullptr
    ) {
        return 1;
    }
    int* dev_out_tokens = nullptr;
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dev_out_tokens), static_cast<size_t>(steps) * sizeof(int));
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    int col_groups = (hidden + 63) / 64;
    int tiles_per_group = (vocab_rows + 7) / 8;
    if (logits_blocks < tiles_per_group) {
        cudaFree(dev_out_tokens);
        return 2;
    }
    for (int i = 0; i < steps; ++i) {
        int code = 0;
        int seq_start = (full_seq != nullptr && full_seq[0] > 0) ? full_seq[0] : i;
        g_qfast_prefill_profile_chunk_index = i;
        g_qfast_prefill_profile_seq_start = seq_start;
        g_qfast_prefill_profile_tokens = 1;
        int threads = 256;
        int norm_blocks = 8;
        int hidden_blocks = (hidden + threads - 1) / threads;
        float* norm = static_cast<float*>(scratch_norm);
        float* partial = static_cast<float*>(scratch_partial);
        float* dev_values = static_cast<float*>(logit_values);
        int* dev_indices = static_cast<int*>(logit_indices);
        float* dev_best_value = static_cast<float*>(logit_best_value);
        int* dev_best_index = static_cast<int*>(logit_best_index);
        cudaEvent_t profile_start;
        cudaEvent_t profile_stop;
        bool profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_sum_squares_kernel<<<norm_blocks, threads>>>(
            static_cast<const float*>(hidden_a), partial, hidden
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 100 + static_cast<int>(err); }
        qfast_rms_norm_kernel<<<hidden_blocks, threads>>>(
            static_cast<const float*>(hidden_a), static_cast<const float*>(final_norm),
            partial, norm, hidden, eps, norm_blocks
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 110 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_FINAL_NORM);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        if (hidden == 2560) {
            qfast_int4_tile8x64_tilemax_2560_kernel<<<tiles_per_group, threads>>>(
                static_cast<const uint8_t*>(embed),
                norm,
                dev_values,
                dev_indices,
                vocab_rows,
                tiles_per_group
            );
        } else {
            qfast_int4_tile8x64_tilemax_kernel<<<tiles_per_group, threads>>>(
                static_cast<const uint8_t*>(embed),
                norm,
                dev_values,
                dev_indices,
                vocab_rows,
                hidden,
                col_groups,
                tiles_per_group
            );
        }
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 120 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_LM_HEAD);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_reduce_blockmax_kernel<<<1, threads, threads * (sizeof(float) + sizeof(int))>>>(
            dev_values, dev_indices, dev_best_value, dev_best_index, tiles_per_group
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 130 + static_cast<int>(err); }
        qfast_store_token_kernel<<<1, 1>>>(dev_best_index, dev_out_tokens, i);
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 140 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_SAMPLING);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        qfast_int4_tile8x64_index_row_to_f32_kernel<<<(hidden + 255) / 256, 256>>>(
            static_cast<const uint8_t*>(embed),
            dev_best_index,
            static_cast<float*>(hidden_a),
            vocab_rows,
            hidden,
            col_groups,
            tiles_per_group
        );
        err = cudaGetLastError(); if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 150 + static_cast<int>(err); }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_TOKEN_EMBED);
        }
        profile_active = qfast_prefill_profile_start(&profile_start, &profile_stop);
        code = qfast_decoder_layers_f32(
            layers,
            layer_types,
            input_norm,
            post_norm,
            gate,
            up,
            down,
            linear_qkv_decode,
            linear_a,
            linear_b,
            linear_z,
            linear_attn_out,
            linear_conv_weight,
            linear_a_log,
            linear_dt_bias,
            linear_norm,
            linear_conv_state,
            linear_recurrent_state,
            full_q,
            full_k,
            full_v,
            full_o,
            full_q_norm,
            full_k_norm,
            full_cache_keys,
            full_cache_values,
            full_seq,
            mlp_weight_dtype,
            hidden_a,
            hidden_b,
            scratch_norm,
            scratch_partial,
            scratch_mixed,
            scratch_a,
            scratch_b,
            scratch_z,
            scratch_conv_out,
            scratch_core,
            scratch_attn_out,
            scratch_residual,
            scratch_post,
            scratch_gate,
            scratch_up,
            scratch_mid,
            scratch_mlp,
            scratch_q_raw,
            scratch_k_raw,
            scratch_v_raw,
            scratch_query,
            scratch_q_gate,
            scratch_gated,
            scratch_split_stats,
            scratch_split_partial,
            max_seq,
            hidden,
            intermediate,
            linear_channels,
            linear_heads,
            linear_key_dim,
            linear_value_dim,
            linear_conv_kernel,
            full_num_heads,
            full_kv_heads,
            full_head_dim,
            eps,
            kv_cache_dtype
        );
        if (code != 0) { cudaFree(dev_out_tokens); return 300 + code; }
        if (profile_active) {
            qfast_prefill_profile_stop(profile_start, profile_stop, -1, -1, QFAST_PROFILE_DECODE_LAYERS_TOTAL);
        }
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { cudaFree(dev_out_tokens); return 400 + static_cast<int>(err); }
    err = cudaMemcpy(out_tokens, dev_out_tokens, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(dev_out_tokens);
    if (err != cudaSuccess) return 500 + static_cast<int>(err);
    return 0;
}

}
