// One decode step of Chandra's recurrent layers on a B200.
//
// Each page keeps, per value head, a state S[128][128] and the last few updates to it. A step
// runs up to 8 new tokens through S' = decay * S + key^T (beta * (value - decay * key S)) and
// returns query S'. Reading S is most of the work, so this kernel projects S onto all queries
// and keys in one pass over memory and then runs the recurrence on the projections alone.
//
// A warp handles ROWS of the 128 value rows of one head. Products use mma.sync on bf16 operands
// with fp32 sums. Queries and keys are bf16 already. Each fp32 operand is the sum of two bf16
// parts, which keeps about 17 bits.
//
// Lane l has r = l / 4 and c = l % 4. In a 16x8x16 product a lane owns rows r and r + 8 and
// columns 2c and 2c + 1 of the result. Key columns may come in any order, so a lane loads four
// neighbours k = 16m + 4c + 0..3 at once.

typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;

#define HEADS 16        // key heads
#define VALUE_HEADS 32  // value heads, two per key head
#define SIZE 128        // of a key and of a value
#define GROUPS ((WINDOW + 15) / 16)
#define TILES (ROWS / 16)

struct Mma { float v[4]; };
struct Split { u32 hi, lo; };

__device__ __forceinline__ u32 bits(float x) { return __float_as_uint(x); }
__device__ __forceinline__ float value(u32 x) { return __uint_as_float(x); }

// Two floats as two bf16 pairs whose sum is close to them.
__device__ __forceinline__ Split split(float a, float b) {
    u32 ra = bits(a) + 0x8000u, rb = bits(b) + 0x8000u;
    float la = a - value(ra & 0xffff0000u), lb = b - value(rb & 0xffff0000u);
    return {__byte_perm(ra, rb, 0x7632), __byte_perm(bits(la), bits(lb), 0x7632)};
}

// c += a[16 rows][16] * b[16][8 columns]
__device__ __forceinline__ void mma(Mma& c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Rounds to nearest, ties to even.
__device__ __forceinline__ u16 to_bf16(float x) {
    u32 b = bits(x);
    return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float from_bf16(u16 x) { return value((u32)x << 16); }

// Sum over the four lanes that share r.
__device__ __forceinline__ float sum4(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

extern "C" __global__ void verify(
    const u16* qkv, const u16* decay_gate, const u16* beta_gate, const float* log_a, const u16* decay_bias,
    float* states, float* d_ring, float* k_ring, float* g_ring,
    const int* ring_start, const int* ring_used, const int* slots, const int* offsets, u16* out,
    int qkv_step, int decay_step, int beta_step, int state_step, int d_step, int k_step, int g_step,
    int start_step, int used_step, int slot_step, double query_scale) {
    const int part = blockIdx.x % (SIZE / ROWS);
    const int head = blockIdx.x / (SIZE / ROWS) % VALUE_HEADS;
    const int page = blockIdx.x / (SIZE / ROWS) / VALUE_HEADS;
    const int lane = threadIdx.x, r = lane >> 2, c = lane & 3;
    const int key_head = head / (VALUE_HEADS / HEADS);

    const i64 first = offsets[page];
    const int count = offsets[page + 1] - (int)first;
    if (count <= 0) return;
    const int slot = slots[(i64)page * slot_step];
    u16* output = out + (first * VALUE_HEADS + head) * SIZE + part * ROWS;
    if (slot == 0) {  // no state behind this row
        for (int t = 0; t < count; t++)
            for (int v = lane; v < ROWS; v += 32) output[(i64)t * VALUE_HEADS * SIZE + v] = 0;
        return;
    }
    const int start = ring_start[(i64)slot * start_step], used = ring_used[(i64)slot * used_step];
    const bool fold = used + count > WINDOW;
    float* state = states + (i64)slot * state_step + (head * SIZE + part * ROWS) * SIZE;
    float* d_rows = d_ring + (i64)slot * d_step + head * RING * SIZE + part * ROWS;
    float* k_rows = k_ring + (i64)slot * k_step + key_head * RING * SIZE;
    float* g_rows = g_ring + (i64)slot * g_step + head * RING;
    const u16* tokens = qkv + first * qkv_step;
#define ROW(j) ((start + (j)) % RING)

    // New queries and keys, token r in lanes 4r..4r+3.
    u32 q0[8], q1[8], k0[8], k1[8];
    float q_norm = 0, k_norm = 0;
    for (int m = 0; m < 8; m++) {
        uint2 q = {0, 0}, k = {0, 0};
        if (r < count) {
            const u16* at = tokens + (i64)r * qkv_step + 16 * m + 4 * c;
            q = *(const uint2*)(at + key_head * SIZE);
            k = *(const uint2*)(at + (HEADS + key_head) * SIZE);
        }
        q0[m] = q.x, q1[m] = q.y, k0[m] = k.x, k1[m] = k.y;
        float a = value(q.x << 16), b = value(q.x & 0xffff0000u), e = value(q.y << 16), f = value(q.y & 0xffff0000u);
        q_norm += a * a + b * b + e * e + f * f;
        a = value(k.x << 16), b = value(k.x & 0xffff0000u), e = value(k.y << 16), f = value(k.y & 0xffff0000u);
        k_norm += a * a + b * b + e * e + f * f;
    }
    q_norm = rsqrtf(sum4(q_norm) + 1e-6f) * (float)query_scale;
    k_norm = rsqrtf(sum4(k_norm) + 1e-6f);

    // Gates of token r, and every query and key against the new keys.
    __shared__ __align__(16) float gates[8 * 4];        // log decay, beta, query norm, key norm
    __shared__ __align__(16) float cross[16 * 8];       // 8 queries then 8 keys, by key
    __shared__ __align__(16) float project[ROWS * 16];  // state rows by 8 queries then 8 keys
    Mma x = {};
    for (int m = 0; m < 8; m++) mma(x, q0[m], k0[m], q1[m], k1[m], k0[m], k1[m]);
    *(float2*)(cross + 8 * r + 2 * c) = make_float2(x.v[0], x.v[1]);
    *(float2*)(cross + 8 * (r + 8) + 2 * c) = make_float2(x.v[2], x.v[3]);
    if (c == 0) {
        float4 gate = {0, 0, 0, 0};
        if (r < count) {
            float a = from_bf16(decay_gate[(first + r) * decay_step + head]) + from_bf16(decay_bias[head]);
            float b = from_bf16(beta_gate[(first + r) * beta_step + head]);
            float softplus = a <= 20.0f ? logf(1.0f + expf(a)) : a;
            gate = make_float4(-expf(log_a[head]) * softplus, 1.0f / (1.0f + expf(-b)), q_norm, k_norm);
        }
        *(float4*)(gates + 4 * r) = gate;
    }

    // The live state is now * S + sum over used rows j of weight_j * key_j^T d_j.
    const float g_now = used ? g_rows[ROW(used - 1)] : 0.0f;
    const float now = expf(g_now);
    const int near[4] = {2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9};
    float weight[GROUPS][4];
    for (int u = 0; u < GROUPS; u++)
        for (int i = 0; i < 4; i++) {
            int j = 16 * u + near[i];
            weight[u][i] = j < used ? expf(g_now - g_rows[ROW(j)]) : 0.0f;
        }

    // Used keys against the new queries and keys, already laid out as the next product's operand.
    Split by_q[GROUPS][2], by_k[GROUPS][2];
    if (!fold)
        for (int u = 0; u < GROUPS; u++)
            for (int half = 0; half < 2; half++) {
                Mma h = {};
                int j = 16 * u + 8 * half + r;
                if (16 * u + 8 * half < used)
                    for (int m = 0; m < 8; m++) {
                        float4 k = {0, 0, 0, 0};
                        if (j < used) k = *(const float4*)(k_rows + ROW(j) * SIZE + 16 * m + 4 * c);
                        Split a = split(k.x, k.y), b = split(k.z, k.w);
                        mma(h, q0[m], k0[m], q1[m], k1[m], a.hi, b.hi);
                        mma(h, q0[m], k0[m], q1[m], k1[m], a.lo, b.lo);
                    }
                by_q[u][half] = split(h.v[0], h.v[1]);
                by_k[u][half] = split(h.v[2], h.v[3]);
            }

    for (int tile = 0; tile < TILES; tile++) {
        float* above = state + (16 * tile + r) * SIZE + 4 * c;
        float* below = above + 8 * SIZE;
        float4 a[8], b[8];
        for (int m = 0; m < 8; m++) a[m] = *(const float4*)(above + 16 * m), b[m] = *(const float4*)(below + 16 * m);

        // The used updates of these 16 rows: a0 and a2 for row r, a1 and a3 for row r + 8.
        Split d[GROUPS][4];
        for (int u = 0; u < GROUPS; u++) {
            float top[4], low[4];
            for (int i = 0; i < 4; i++) {
                int j = 16 * u + near[i];
                top[i] = low[i] = 0;
                if (j < used) {
                    const float* row = d_rows + ROW(j) * SIZE + 16 * tile + r;
                    top[i] = row[0] * weight[u][i], low[i] = row[8] * weight[u][i];
                }
            }
            d[u][0] = split(top[0], top[1]), d[u][1] = split(low[0], low[1]);
            d[u][2] = split(top[2], top[3]), d[u][3] = split(low[2], low[3]);
        }

        Mma on_q = {}, on_k = {};
        for (int m = 0; m < 8; m++) {
            if (fold) {  // Write the live state back and read from it instead.
                Mma s0 = {{a[m].x * now, a[m].y * now, b[m].x * now, b[m].y * now}};
                Mma s1 = {{a[m].z * now, a[m].w * now, b[m].z * now, b[m].w * now}};
                for (int u = 0; u < GROUPS; u++) {
                    if (16 * u >= used) break;
                    for (int half = 0; half < 2; half++) {
                        float k[4];
                        const float* column = k_rows + 16 * m + 4 * (r / 2) + r % 2 + 2 * half;
                        for (int i = 0; i < 4; i++) {
                            int j = 16 * u + near[i];
                            k[i] = j < used ? column[ROW(j) * SIZE] : 0.0f;
                        }
                        Split x0 = split(k[0], k[1]), x1 = split(k[2], k[3]);
                        Mma& s = half ? s1 : s0;
                        mma(s, d[u][0].hi, d[u][1].hi, d[u][2].hi, d[u][3].hi, x0.hi, x1.hi);
                        mma(s, d[u][0].hi, d[u][1].hi, d[u][2].hi, d[u][3].hi, x0.lo, x1.lo);
                        mma(s, d[u][0].lo, d[u][1].lo, d[u][2].lo, d[u][3].lo, x0.hi, x1.hi);
                    }
                }
                a[m] = make_float4(s0.v[0], s0.v[1], s1.v[0], s1.v[1]);
                b[m] = make_float4(s0.v[2], s0.v[3], s1.v[2], s1.v[3]);
                *(float4*)(above + 16 * m) = a[m], *(float4*)(below + 16 * m) = b[m];
            }
            Split a0 = split(a[m].x, a[m].y), a2 = split(a[m].z, a[m].w);
            Split a1 = split(b[m].x, b[m].y), a3 = split(b[m].z, b[m].w);
            mma(on_q, a0.hi, a1.hi, a2.hi, a3.hi, q0[m], q1[m]);
            mma(on_q, a0.lo, a1.lo, a2.lo, a3.lo, q0[m], q1[m]);
            mma(on_k, a0.hi, a1.hi, a2.hi, a3.hi, k0[m], k1[m]);
            mma(on_k, a0.lo, a1.lo, a2.lo, a3.lo, k0[m], k1[m]);
        }
        if (!fold) {
            for (int i = 0; i < 4; i++) on_q.v[i] *= now, on_k.v[i] *= now;
            for (int u = 0; u < GROUPS; u++) {
                if (16 * u >= used) break;
                const Split* y[2] = {by_q[u], by_k[u]};
                Mma* z[2] = {&on_q, &on_k};
                for (int i = 0; i < 2; i++) {
                    mma(*z[i], d[u][0].hi, d[u][1].hi, d[u][2].hi, d[u][3].hi, y[i][0].hi, y[i][1].hi);
                    mma(*z[i], d[u][0].hi, d[u][1].hi, d[u][2].hi, d[u][3].hi, y[i][0].lo, y[i][1].lo);
                    mma(*z[i], d[u][0].lo, d[u][1].lo, d[u][2].lo, d[u][3].lo, y[i][0].hi, y[i][1].hi);
                }
            }
        }
        float* rows = project + 16 * (16 * tile + r) + 2 * c;
        *(float2*)rows = make_float2(on_q.v[0], on_q.v[1]);
        *(float2*)(rows + 8) = make_float2(on_k.v[0], on_k.v[1]);
        *(float2*)(rows + 128) = make_float2(on_q.v[2], on_q.v[3]);
        *(float2*)(rows + 136) = make_float2(on_k.v[2], on_k.v[3]);
    }
    __syncwarp();

    // The recurrence on the projections, one value column per lane.
    float4 gate[TOKENS];
    for (int t = 0; t < TOKENS; t++) gate[t] = *(const float4*)(gates + 4 * t);
    for (int v = lane; v < ROWS; v += 32) {
        float q[8], k[8];
        for (int i = 0; i < 2; i++) {
            *(float4*)(q + 4 * i) = *(const float4*)(project + 16 * v + 4 * i);
            *(float4*)(k + 4 * i) = *(const float4*)(project + 16 * v + 8 + 4 * i);
        }
        for (int t = 0; t < TOKENS; t++) {
            if (t >= count) break;
            float decay = expf(gate[t].x);
            float target = from_bf16(tokens[(i64)t * qkv_step + 2 * HEADS * SIZE + head * SIZE + part * ROWS + v]);
            float d = gate[t].y * (target - decay * gate[t].w * k[t]);
            d_rows[ROW(used + t) * SIZE + v] = d;
            d *= gate[t].w;
            for (int s = t; s < TOKENS; s++) {
                q[s] = decay * q[s] + cross[8 * s + t] * d;
                if (s > t) k[s] = decay * k[s] + cross[8 * (s + 8) + t] * d;
            }
            output[(i64)t * VALUE_HEADS * SIZE + v] = to_bf16(gate[t].z * q[t]);
        }
    }

    // The new rows of the ring: d above, the log decays and the keys here.
    if (part == 0 && lane < count) {
        float g = fold ? 0.0f : g_now;
        for (int t = 0; t <= lane; t++) g += gates[4 * t];
        g_rows[ROW(used + lane)] = g;
    }
    if (part == 0 && head % (VALUE_HEADS / HEADS) == 0 && r < count)
        for (int m = 0; m < 8; m++) {
            float4 k = {value(k0[m] << 16), value(k0[m] & 0xffff0000u), value(k1[m] << 16), value(k1[m] & 0xffff0000u)};
            k.x *= k_norm, k.y *= k_norm, k.z *= k_norm, k.w *= k_norm;
            *(float4*)(k_rows + ROW(used + r) * SIZE + 16 * m + 4 * c) = k;
        }
}
