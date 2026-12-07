#extension GL_KHR_shader_subgroup_ballot : require
// Matvecs for GPUs without cooperative matrices that run 16-lane subgroups (Intel), where 32 lanes spill registers.
// A workgroup computes 16 rows for up to TM tokens: lane i takes row row0 + i, subgroup s the K quarter s. Each
// weight is decoded once for all tokens; x is read in one coalesced float4 per lane and shared by broadcast.
// K is a multiple of 256.
layout(local_size_x = 64) in;
shared float red[4u * TM * 16u];

void qmvj_rows(PTR W, PTR S, PTR X, uint K, uint row0, uint T) {
    uint kw = K / 16u, kg = K / 128u, row = row0 + LANE;
    uint w0 = SID * (kw / 4u), w1 = w0 + kw / 4u;
    float acc[TM];
    [[unroll]] for (uint t = 0u; t < TM; t++) acc[t] = 0.0;
    for (uint w = w0; w < w1; w += 4u) {
        uvec4 wv = U4p(W).v[(row * kw + w) >> 2];
        float sc = half_at(S, row * kg + w / 8u);
        vec4 xl[TM];
        [[unroll]] for (uint t = 0u; t < TM; t++) xl[t] = t < T ? f4(X, t * K + w * 16u + LANE * 4u) : vec4(0.0);
        [[unroll]] for (uint ww = 0u; ww < 4u; ww++) {
            uint wd = wv[ww];
            [[unroll]] for (uint t = 0u; t < TM; t++) {
                if (t < T) {
                    float lo[8], hi[8];
                    [[unroll]] for (uint j = 0u; j < 8u; j++) {
                        lo[j] = subgroupBroadcast(xl[t][j % 4u], ww * 4u + j / 4u);
                        hi[j] = subgroupBroadcast(xl[t][j % 4u], ww * 4u + 2u + j / 4u);
                    }
                    float xs = 0.0, d = 0.0;
                    [[unroll]] for (uint j = 0u; j < 8u; j++) xs += lo[j] + hi[j];
                    [[unroll]] for (uint j = 0u; j < 8u; j++)
                        d += lo[j] * float((wd >> (2u * j)) & 3u) + hi[j] * float((wd >> (16u + 2u * j)) & 3u);
                    acc[t] += sc * (d - xs);
                }
            }
        }
    }
    [[unroll]] for (uint t = 0u; t < TM; t++) red[(SID * TM + t) * 16u + LANE] = acc[t];
    barrier();
}

// Row row0 + r of token t, after qmvj_rows.
float qmvj_sum(uint t, uint r) {
    return red[t * 16u + r] + red[(TM + t) * 16u + r] + red[(2u * TM + t) * 16u + r] + red[(3u * TM + t) * 16u + r];
}

#ifdef QMVJR
// qmvr and qmvx: T <= TM tokens, LoRA up projection in the store. Grid O / 16.
layout(push_constant) uniform P { PTR W; PTR S; PTR X; PTR Y; uint K; uint O; uint add; uint T; PTR Bm; PTR u; uint lr; uint UR; } pc;
void main() {
    uint row0 = gl_WorkGroupID.x * 16u;
    qmvj_rows(pc.W, pc.S, pc.X, pc.K, row0, pc.T);
    for (uint i = gl_LocalInvocationIndex; i < pc.T * 16u; i += 64u) {
        uint t = i / 16u, r = i % 16u, n = row0 + r;
        store_post(pc.Y, t * pc.O + n, qmvj_sum(t, r), pc.add, pc.Bm, n * pc.lr, pc.u, t * pc.UR, pc.lr);
    }
}
#endif
