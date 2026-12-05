# Generates mock_q8_scale_spv.h from a clean-room synthetic test shader using glslc.
if(NOT DEFINED GLSLC OR NOT DEFINED OUT_HEADER OR NOT DEFINED WORK_DIR)
    message(FATAL_ERROR "gen_mock_spv.cmake requires GLSLC, OUT_HEADER, and WORK_DIR")
endif()

set(_comp "${WORK_DIR}/mock_q8_scale.comp")
set(_spv  "${WORK_DIR}/mock_q8_scale.spv")

file(WRITE "${_comp}" [=[#version 450
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly  buffer Buf0 { uint data[]; } buf0;
layout(std430, binding = 1) readonly  buffer Buf1 { uint data[]; } buf1;
layout(std430, binding = 2) readonly  buffer Buf2 { uint data[]; } buf2;
layout(std430, binding = 3) writeonly buffer Buf3 { uint data[]; } buf3;

layout(push_constant) uniform PushConstants {
    uint  op_mode;
    uint  ne00;
    uint  ne01;
    uint  ne02;
    uint  ne11;
    uint  ne12;
    uint  n_expert_used;
    uint  nb01_words;
    uint  nb02_words;
    uint  nb11_bytes;
    uint  nb12_bytes;
    uint  ids_nb0_words;
    uint  ids_nb1_words;
    uint  dst_nb1_words;
    uint  dst_nb2_words;
    uint  vx_word_off;
    uint  vy_byte_off;
    uint  ids_word_off;
    uint  dst_word_off;
    int   first_zero;
    uint  vy_is_fp16;
    uint  dst_is_fp16;
    float aux_scale;
} pc;

shared float s_vals[32];
shared int   s_eid;

float read_vy(uint byte_base, uint col_bytes, uint col_idx, uint k_idx) {
    if (pc.vy_is_fp16 == 0u) {
        uint byte_off = byte_base + col_idx * col_bytes + k_idx * 4u;
        return uintBitsToFloat(buf1.data[byte_off >> 2]);
    } else {
        uint byte_off = byte_base + col_idx * col_bytes + k_idx * 2u;
        uint w = buf1.data[byte_off >> 2];
        uint h = ((byte_off & 2u) != 0u) ? (w >> 16) : (w & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
}

int read_qs(uint blk_word, uint j) {
    uint w = buf0.data[blk_word + 1u + (j >> 2)];
    return bitfieldExtract(int(w), int((j & 3u) * 8u), 8);
}

void reduce_sum(uint tid) {
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_vals[tid] += s_vals[tid + s];
        }
        barrier();
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    if (pc.op_mode == 0u) {
        uint wg = gl_WorkGroupID.x;
        uint nb = pc.ne00 / 32u;
        uint row = wg / nb;
        uint b = wg % nb;
        uint blk_word = pc.vx_word_off + row * pc.nb01_words + b * 9u;
        float d = uintBitsToFloat(buf0.data[blk_word]) * pc.aux_scale;
        s_vals[tid] = d * float(read_qs(blk_word, tid));
        barrier();
        if (pc.dst_is_fp16 == 0u) {
            uint dst_word = (pc.dst_word_off >> 2) + row * pc.ne00 + b * 32u + tid;
            buf3.data[dst_word] = floatBitsToUint(s_vals[tid]);
        } else if (tid < 16u) {
            uint p = packHalf2x16(vec2(s_vals[2u * tid], s_vals[2u * tid + 1u]));
            uint dst_word = (pc.dst_word_off >> 2) + row * (pc.ne00 >> 1) + b * 16u + tid;
            buf3.data[dst_word] = p;
        }
        return;
    }

    if (pc.op_mode == 1u) {
        uint row = gl_WorkGroupID.x;
        uint col = gl_WorkGroupID.y;
        uint nb = pc.ne00 / 32u;
        float acc = 0.0;
        for (uint b = 0u; b < nb; ++b) {
            uint blk_word = pc.vx_word_off + row * pc.nb01_words + b * 9u;
            float d = uintBitsToFloat(buf0.data[blk_word]) * pc.aux_scale;
            float x = read_vy(pc.vy_byte_off, pc.nb11_bytes, col, b * 32u + tid);
            acc += d * float(read_qs(blk_word, tid)) * x;
        }
        s_vals[tid] = acc;
        barrier();
        reduce_sum(tid);
        if (tid == 0u) {
            buf3.data[pc.dst_word_off + col * pc.dst_nb1_words + row] = floatBitsToUint(s_vals[0]);
        }
        return;
    }

    uint row = gl_WorkGroupID.x;
    uint j   = gl_WorkGroupID.y;
    uint t   = gl_WorkGroupID.z;
    if (tid == 0u) {
        s_eid = int(buf2.data[pc.ids_word_off + j * pc.ids_nb0_words + t * pc.ids_nb1_words]);
    }
    barrier();
    int eid = s_eid;
    if ((pc.first_zero >= 0 && eid >= pc.first_zero) || eid < 0 || eid >= int(pc.ne02)) {
        if (tid == 0u) {
            buf3.data[pc.dst_word_off + j * pc.dst_nb1_words + t * pc.dst_nb2_words + row] = floatBitsToUint(0.0);
        }
        return;
    }
    uint vy_col = (pc.ne11 == 1u) ? 0u : j;
    uint vy_t_base = pc.vy_byte_off + t * pc.nb12_bytes;
    uint nb = pc.ne00 / 32u;
    float acc = 0.0;
    for (uint b = 0u; b < nb; ++b) {
        uint blk_word = pc.vx_word_off + uint(eid) * pc.nb02_words + row * pc.nb01_words + b * 9u;
        float d = uintBitsToFloat(buf0.data[blk_word]) * pc.aux_scale;
        float x = read_vy(vy_t_base, pc.nb11_bytes, vy_col, b * 32u + tid);
        acc += d * float(read_qs(blk_word, tid)) * x;
    }
    s_vals[tid] = acc;
    barrier();
    reduce_sum(tid);
    if (tid == 0u) {
        buf3.data[pc.dst_word_off + j * pc.dst_nb1_words + t * pc.dst_nb2_words + row] = floatBitsToUint(s_vals[0]);
    }
}
]=])

execute_process(
    COMMAND "${GLSLC}" -fshader-stage=compute --target-env=vulkan1.1 -O "${_comp}" -o "${_spv}"
    RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "glslc failed with exit code ${_rc}")
endif()

file(READ "${_spv}" _hex HEX)
string(LENGTH "${_hex}" _hex_len)
math(EXPR _n_words "${_hex_len} / 8")

set(_lines "#pragma once\n#include <stdint.h>\nstatic const uint32_t mock_q8_scale_spv_words[${_n_words}] = {\n")
set(_i 0)
while(_i LESS _hex_len)
    string(SUBSTRING "${_hex}" ${_i} 8 _w)
    # Little-endian 4 bytes -> big-endian uint32 hex literal
    string(SUBSTRING "${_w}" 0 2 _b0)
    string(SUBSTRING "${_w}" 2 2 _b1)
    string(SUBSTRING "${_w}" 4 2 _b2)
    string(SUBSTRING "${_w}" 6 2 _b3)
    string(APPEND _lines "    0x${_b3}${_b2}${_b1}${_b0}u,\n")
    math(EXPR _i "${_i} + 8")
endwhile()
string(APPEND _lines "};\n")
file(WRITE "${OUT_HEADER}" "${_lines}")
