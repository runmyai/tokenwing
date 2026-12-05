// Clean-room synthetic ABI v3 quant plugin for TokenWing CTests.
// Implements a trivial non-proprietary mock format ("mock_q8_scale": float d + int8_t qs[32])
// to verify CPU, Vulkan, aux_blob, span registry, and --moe-stream slot plumbing end-to-end.

#include "ggml.h"
#include "ggml-quant-plugin.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef MOCK_WV_PLUGIN_VULKAN
#include <vulkan/vulkan.h>
#include "mock_q8_scale_spv.h"
#endif

#if defined(_WIN32)
#define MOCK_WV_EXPORT __declspec(dllexport)
#else
#define MOCK_WV_EXPORT __attribute__((visibility("default")))
#endif

namespace {

constexpr int64_t MOCK_BLCK_SIZE = 32;
constexpr size_t  MOCK_TYPE_SIZE = 36; // sizeof(float) + 32 * sizeof(int8_t)

struct mock_q8_block {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(mock_q8_block) == MOCK_TYPE_SIZE, "mock_q8_block size mismatch");

struct mock_aux_entry {
    char     name[48];
    uint32_t aux_id;
    float    scale_mult;
};

struct mock_aux_header {
    uint32_t magic; // 0x4B434F4Du ("MOCK")
    uint32_t n_entries;
};

struct mock_span {
    uintptr_t base;
    uintptr_t end;
    uint32_t  aux_id;
    uint32_t  base_expert;
};

struct mock_slot {
    uintptr_t base;
    uintptr_t end;
    uint32_t  aux_id;
    uint32_t  expert_id;
};

std::mutex g_mu;
std::string g_last_err;
std::unordered_map<std::string, uint32_t> g_name_to_aux;
std::unordered_map<uint32_t, float> g_aux_scale;
std::vector<mock_span> g_spans;
std::vector<mock_slot> g_slots;

float lookup_aux_scale_for_ptr(const void * ptr) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lk(g_mu);
    for (const auto & s : g_slots) {
        if (addr >= s.base && addr < s.end) {
            auto it = g_aux_scale.find(s.aux_id);
            return it != g_aux_scale.end() ? it->second : 1.0f;
        }
    }
    for (const auto & s : g_spans) {
        if (addr >= s.base && addr < s.end) {
            auto it = g_aux_scale.find(s.aux_id);
            return it != g_aux_scale.end() ? it->second : 1.0f;
        }
    }
    return 1.0f;
}

float lookup_aux_scale_by_id(uint32_t aux_id) {
    if (aux_id == 0) {
        return 1.0f;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_aux_scale.find(aux_id);
    return it != g_aux_scale.end() ? it->second : 1.0f;
}

int32_t plug_init(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_last_err.clear();
    return 0;
}

void plug_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_name_to_aux.clear();
    g_aux_scale.clear();
    g_spans.clear();
    g_slots.clear();
}

const char * plug_last_error(void) {
    return g_last_err.c_str();
}

void plug_to_float(const void * vx, float * y, int64_t k) {
    const auto * blk = reinterpret_cast<const mock_q8_block *>(vx);
    const int64_t nb = k / MOCK_BLCK_SIZE;
    const float aux_scale = lookup_aux_scale_for_ptr(vx);
    for (int64_t b = 0; b < nb; ++b) {
        const float d = blk[b].d * aux_scale;
        for (int64_t j = 0; j < MOCK_BLCK_SIZE; ++j) {
            y[b * MOCK_BLCK_SIZE + j] = d * static_cast<float>(blk[b].qs[j]);
        }
    }
}

void plug_from_float_ref(const float * x, void * vy, int64_t k) {
    auto * blk = reinterpret_cast<mock_q8_block *>(vy);
    const int64_t nb = k / MOCK_BLCK_SIZE;
    for (int64_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int64_t j = 0; j < MOCK_BLCK_SIZE; ++j) {
            const float a = std::fabs(x[b * MOCK_BLCK_SIZE + j]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        blk[b].d = d;
        for (int64_t j = 0; j < MOCK_BLCK_SIZE; ++j) {
            int q = static_cast<int>(std::lround(x[b * MOCK_BLCK_SIZE + j] * id));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            blk[b].qs[j] = static_cast<int8_t>(q);
        }
    }
}

void plug_vec_dot(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    const int64_t nb = n / MOCK_BLCK_SIZE;
    for (int r = 0; r < nrc; ++r) {
        const auto * row_x = reinterpret_cast<const uint8_t *>(vx) + static_cast<size_t>(r) * bx;
        const auto * row_y = reinterpret_cast<const uint8_t *>(vy) + static_cast<size_t>(r) * by;
        const auto * blk = reinterpret_cast<const mock_q8_block *>(row_x);
        const float * yf = reinterpret_cast<const float *>(row_y);
        const float aux_scale = lookup_aux_scale_for_ptr(row_x);
        float acc = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = blk[b].d * aux_scale;
            float bsum = 0.0f;
            for (int64_t j = 0; j < MOCK_BLCK_SIZE; ++j) {
                bsum += static_cast<float>(blk[b].qs[j]) * yf[b * MOCK_BLCK_SIZE + j];
            }
            acc += d * bsum;
        }
        *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(s) + static_cast<size_t>(r) * bs) = acc;
    }
}

void plug_vec_dot_x4(int n, float * s, const void * vx, size_t bx, const void * vy, int width, int pf) {
    (void) width;
    (void) pf;
    for (int r = 0; r < 4; ++r) {
        plug_vec_dot(n, &s[r], 0, reinterpret_cast<const uint8_t *>(vx) + static_cast<size_t>(r) * bx, 0, vy, 0, 1);
    }
}

int32_t plug_type_info(int32_t ext_idx, struct ggml_quant_plugin_type_info * out_info) {
    std::memset(out_info, 0, sizeof(*out_info));
    if (ext_idx != 0) {
        return 0;
    }
    out_info->enabled        = 1;
    out_info->type_name      = "mock_q8_scale";
    out_info->blck_size      = MOCK_BLCK_SIZE;
    out_info->type_size      = MOCK_TYPE_SIZE;
    out_info->vec_dot_type   = GGML_TYPE_F32;
    out_info->has_cuda       = 0;
    out_info->to_float       = plug_to_float;
    out_info->from_float_ref = plug_from_float_ref;
    out_info->vec_dot        = plug_vec_dot;
    out_info->vec_dot_x4     = plug_vec_dot_x4;
#ifdef MOCK_WV_PLUGIN_VULKAN
    out_info->has_vulkan     = 1;
#else
    out_info->has_vulkan     = 0;
#endif
    return 0;
}

int32_t plug_load_aux_blob(const void * data, size_t size) {
    if (!data || size == 0) {
        return 0;
    }
    if (size < sizeof(mock_aux_header)) {
        g_last_err = "mock aux blob too small";
        return 1;
    }
    mock_aux_header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != 0x4B434F4Du) {
        g_last_err = "bad mock aux magic";
        return 2;
    }
    const size_t expected = sizeof(mock_aux_header) + static_cast<size_t>(hdr.n_entries) * sizeof(mock_aux_entry);
    if (size != expected) {
        g_last_err = "mock aux blob size mismatch";
        return 3;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_name_to_aux.clear();
    g_aux_scale.clear();
    const auto * entries = reinterpret_cast<const mock_aux_entry *>(
        reinterpret_cast<const uint8_t *>(data) + sizeof(mock_aux_header));
    for (uint32_t i = 0; i < hdr.n_entries; ++i) {
        std::string nm(entries[i].name, strnlen(entries[i].name, sizeof(entries[i].name)));
        g_name_to_aux[nm] = entries[i].aux_id;
        g_aux_scale[entries[i].aux_id] = entries[i].scale_mult;
    }
    return 0;
}

uint32_t plug_resolve_tensor_aux_id(const char * tensor_name) {
    if (!tensor_name) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_name_to_aux.find(tensor_name);
    return it != g_name_to_aux.end() ? it->second : 0;
}

int32_t plug_register_tensor_span(const void * base_ptr, size_t nbytes, uint32_t aux_id, uint32_t base_expert) {
    if (!base_ptr || nbytes == 0 || aux_id == 0) {
        return 0;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base_ptr);
    std::lock_guard<std::mutex> lk(g_mu);
    g_spans.push_back(mock_span{ lo, lo + nbytes, aux_id, base_expert });
    return 0;
}

int32_t plug_set_stream_slot_aux(const void * slot_ptr, size_t slot_nbytes, uint32_t aux_id, uint32_t expert_id) {
    if (!slot_ptr || slot_nbytes == 0) {
        return 1;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(slot_ptr);
    const uintptr_t hi = lo + slot_nbytes;
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto & s : g_slots) {
        if (s.base == lo && s.end == hi) {
            s.aux_id = aux_id;
            s.expert_id = expert_id;
            return 0;
        }
    }
    g_slots.push_back(mock_slot{ lo, hi, aux_id, expert_id });
    return 0;
}

int32_t plug_repack_expert_slot(int32_t ggml_type_id, void * dst_slot, const void * src_plain, int64_t ne0, int64_t ne1) {
    if (ggml_type_id != GGML_QUANT_PLUGIN_TYPE_FIRST || ne0 <= 0 || (ne0 % MOCK_BLCK_SIZE) != 0 || ne1 <= 0) {
        return 1;
    }
    if (dst_slot == nullptr && src_plain == nullptr) {
        return 0;
    }
    if (dst_slot == nullptr || src_plain == nullptr) {
        return 1;
    }
    const size_t nbytes = static_cast<size_t>(ne0 / MOCK_BLCK_SIZE) * MOCK_TYPE_SIZE * static_cast<size_t>(ne1);
    std::memcpy(dst_slot, src_plain, nbytes);
    return 0;
}

#ifdef MOCK_WV_PLUGIN_VULKAN

struct vk_push_constants {
    uint32_t op_mode;      // 0 = dequant, 1 = mul_mat, 2 = mul_mat_id
    uint32_t ne00;
    uint32_t ne01;
    uint32_t ne02;
    uint32_t ne11;
    uint32_t ne12;
    uint32_t n_expert_used;
    uint32_t nb01_words;
    uint32_t nb02_words;
    uint32_t nb11_bytes;
    uint32_t nb12_bytes;
    uint32_t ids_nb0_words;
    uint32_t ids_nb1_words;
    uint32_t dst_nb1_words;
    uint32_t dst_nb2_words;
    uint32_t vx_word_off;
    uint32_t vy_byte_off;
    uint32_t ids_word_off;
    uint32_t dst_word_off;
    int32_t  first_zero;
    uint32_t vy_is_fp16;
    uint32_t dst_is_fp16;
    float    aux_scale;
};

struct vk_dev_state {
    VkDevice              device = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout = VK_NULL_HANDLE;
    VkShaderModule        shader = VK_NULL_HANDLE;
    VkPipeline            pipeline = VK_NULL_HANDLE;
    VkDescriptorPool      desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> desc_sets;
    size_t                next_set = 0;
    bool                  aux_loaded = false;
    std::unordered_map<uint32_t, float> vk_aux_scale;
};

constexpr size_t VK_RING_SETS = 256;
std::mutex g_vk_mu;
std::unordered_map<int32_t, vk_dev_state> g_vk_devs;

VkDescriptorSet alloc_ring_set(vk_dev_state & st) {
    VkDescriptorSet ds = st.desc_sets[st.next_set];
    st.next_set = (st.next_set + 1) % st.desc_sets.size();
    return ds;
}

void bind_four_buffers(
        vk_dev_state & st, VkDescriptorSet ds,
        VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3) {
    VkDescriptorBufferInfo infos[4] = {
        { b0, 0, VK_WHOLE_SIZE },
        { b1, 0, VK_WHOLE_SIZE },
        { b2, 0, VK_WHOLE_SIZE },
        { b3, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(st.device, 4, writes, 0, nullptr);
}

int32_t plug_vk_init(
        void * vk_instance, void * vk_physical_device, void * vk_device_ptr,
        uint32_t compute_queue_family, void * vk_compute_queue, int32_t device_idx) {
    (void) vk_instance;
    (void) vk_physical_device;
    (void) compute_queue_family;
    (void) vk_compute_queue;

    VkDevice dev = reinterpret_cast<VkDevice>(vk_device_ptr);
    if (!dev) {
        g_last_err = "null VkDevice";
        return 1;
    }

    std::lock_guard<std::mutex> lk(g_vk_mu);
    if (g_vk_devs.count(device_idx)) {
        return 0;
    }

    vk_dev_state st;
    st.device = dev;

    VkDescriptorSetLayoutBinding bindings[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 4;
    dsl_ci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &st.dsl) != VK_SUCCESS) {
        g_last_err = "vkCreateDescriptorSetLayout failed";
        return 2;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(vk_push_constants);

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &st.dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &st.pipe_layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        g_last_err = "vkCreatePipelineLayout failed";
        return 3;
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = sizeof(mock_q8_scale_spv_words);
    sm_ci.pCode = mock_q8_scale_spv_words;
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &st.shader) != VK_SUCCESS) {
        vkDestroyPipelineLayout(dev, st.pipe_layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        g_last_err = "vkCreateShaderModule failed";
        return 4;
    }

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = st.shader;
    cp_ci.stage.pName = "main";
    cp_ci.layout = st.pipe_layout;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &st.pipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(dev, st.shader, nullptr);
        vkDestroyPipelineLayout(dev, st.pipe_layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        g_last_err = "vkCreateComputePipelines failed";
        return 5;
    }

    VkDescriptorPoolSize pool_size{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<uint32_t>(4 * VK_RING_SETS) };
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = static_cast<uint32_t>(VK_RING_SETS);
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(dev, &dp_ci, nullptr, &st.desc_pool) != VK_SUCCESS) {
        vkDestroyPipeline(dev, st.pipeline, nullptr);
        vkDestroyShaderModule(dev, st.shader, nullptr);
        vkDestroyPipelineLayout(dev, st.pipe_layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        g_last_err = "vkCreateDescriptorPool failed";
        return 6;
    }

    std::vector<VkDescriptorSetLayout> layouts(VK_RING_SETS, st.dsl);
    st.desc_sets.resize(VK_RING_SETS);
    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = st.desc_pool;
    ds_ai.descriptorSetCount = static_cast<uint32_t>(VK_RING_SETS);
    ds_ai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(dev, &ds_ai, st.desc_sets.data()) != VK_SUCCESS) {
        vkDestroyDescriptorPool(dev, st.desc_pool, nullptr);
        vkDestroyPipeline(dev, st.pipeline, nullptr);
        vkDestroyShaderModule(dev, st.shader, nullptr);
        vkDestroyPipelineLayout(dev, st.pipe_layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        g_last_err = "vkAllocateDescriptorSets failed";
        return 7;
    }

    g_vk_devs.emplace(device_idx, std::move(st));
    return 0;
}

void plug_vk_shutdown(int32_t device_idx) {
    std::lock_guard<std::mutex> lk(g_vk_mu);
    auto it = g_vk_devs.find(device_idx);
    if (it == g_vk_devs.end()) {
        return;
    }
    vk_dev_state & st = it->second;
    if (st.desc_pool)   vkDestroyDescriptorPool(st.device, st.desc_pool, nullptr);
    if (st.pipeline)    vkDestroyPipeline(st.device, st.pipeline, nullptr);
    if (st.shader)      vkDestroyShaderModule(st.device, st.shader, nullptr);
    if (st.pipe_layout) vkDestroyPipelineLayout(st.device, st.pipe_layout, nullptr);
    if (st.dsl)         vkDestroyDescriptorSetLayout(st.device, st.dsl, nullptr);
    g_vk_devs.erase(it);
}

int32_t plug_vk_load_aux_blob(int32_t device_idx, const void * data, size_t size) {
    if (!data || size == 0) {
        return 0;
    }
    if (size < sizeof(mock_aux_header)) {
        return 1;
    }
    mock_aux_header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != 0x4B434F4Du || size != sizeof(mock_aux_header) + static_cast<size_t>(hdr.n_entries) * sizeof(mock_aux_entry)) {
        return 2;
    }
    std::lock_guard<std::mutex> lk(g_vk_mu);
    auto it = g_vk_devs.find(device_idx);
    if (it == g_vk_devs.end()) {
        return 3;
    }
    it->second.vk_aux_scale.clear();
    const auto * entries = reinterpret_cast<const mock_aux_entry *>(
        reinterpret_cast<const uint8_t *>(data) + sizeof(mock_aux_header));
    for (uint32_t i = 0; i < hdr.n_entries; ++i) {
        it->second.vk_aux_scale[entries[i].aux_id] = entries[i].scale_mult;
    }
    it->second.aux_loaded = true;
    return 0;
}

int32_t plug_vk_supports_op(
        int32_t device_idx, int32_t op_kind, int32_t ggml_type_id,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne11, int64_t ne12) {
    (void) ne01;
    (void) ne02;
    (void) ne11;
    (void) ne12;
    if (ggml_type_id != GGML_QUANT_PLUGIN_TYPE_FIRST) {
        return 0;
    }
    if (ne00 <= 0 || (ne00 % MOCK_BLCK_SIZE) != 0) {
        return 0;
    }
    if (op_kind != GGML_QUANT_PLUGIN_VK_OP_DEQUANT &&
        op_kind != GGML_QUANT_PLUGIN_VK_OP_MUL_MAT &&
        op_kind != GGML_QUANT_PLUGIN_VK_OP_MUL_MAT_ID) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_vk_mu);
    return g_vk_devs.count(device_idx) ? 1 : 0;
}

float vk_aux_scale_for(const vk_dev_state & st, uint32_t aux_id) {
    if (aux_id == 0) {
        return 1.0f;
    }
    auto it = st.vk_aux_scale.find(aux_id);
    return it != st.vk_aux_scale.end() ? it->second : lookup_aux_scale_by_id(aux_id);
}

int32_t plug_vk_dequant(
        int32_t device_idx, void * vk_cmd_buf,
        int32_t ggml_type_id, uint32_t aux_id,
        uint64_t src_vk_buf, uint64_t src_offset,
        uint64_t dst_vk_buf, uint64_t dst_offset,
        int64_t ne00, int64_t ne01, uint64_t src_nb01,
        int32_t dst_is_fp16) {
    if (ggml_type_id != GGML_QUANT_PLUGIN_TYPE_FIRST || !vk_cmd_buf || !src_vk_buf || !dst_vk_buf) {
        return 1;
    }
    std::lock_guard<std::mutex> lk(g_vk_mu);
    auto it = g_vk_devs.find(device_idx);
    if (it == g_vk_devs.end()) {
        return 2;
    }
    vk_dev_state & st = it->second;
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(vk_cmd_buf);
    VkBuffer b_src = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(src_vk_buf));
    VkBuffer b_dst = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(dst_vk_buf));

    VkDescriptorSet ds = alloc_ring_set(st);
    bind_four_buffers(st, ds, b_src, b_src, b_src, b_dst);

    vk_push_constants pc{};
    pc.op_mode      = 0;
    pc.ne00         = static_cast<uint32_t>(ne00);
    pc.ne01         = static_cast<uint32_t>(ne01);
    pc.ne02         = 1;
    pc.ne11         = 1;
    pc.ne12         = 1;
    pc.nb01_words   = static_cast<uint32_t>(src_nb01 >> 2);
    pc.dst_nb1_words = static_cast<uint32_t>(dst_is_fp16 ? (ne00 * 2) : (ne00 * 4));
    pc.vx_word_off  = static_cast<uint32_t>(src_offset >> 2);
    pc.dst_word_off = static_cast<uint32_t>(dst_offset); // byte offset for dequant dst (supports fp16 or fp32)
    pc.dst_is_fp16  = static_cast<uint32_t>(dst_is_fp16 != 0 ? 1 : 0);
    pc.aux_scale    = vk_aux_scale_for(st, aux_id);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipe_layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, st.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    const uint32_t total_blocks = static_cast<uint32_t>((ne00 / MOCK_BLCK_SIZE) * ne01);
    vkCmdDispatch(cmd, total_blocks, 1, 1);
    return 0;
}

int32_t plug_vk_mul_mat(
        int32_t device_idx, void * vk_cmd_buf,
        int32_t ggml_type_id, uint32_t aux_id,
        uint64_t vx_vk_buf, uint64_t vx_offset,
        uint64_t vy_vk_buf, uint64_t vy_offset,
        uint64_t dst_vk_buf, uint64_t dst_offset,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        uint64_t nb01, uint64_t nb02, uint64_t nb03,
        int64_t ne11, int64_t ne12, int64_t ne13,
        uint64_t nb11, uint64_t nb12, uint64_t nb13,
        uint64_t nb1,  uint64_t nb2,  uint64_t nb3,
        int32_t vy_is_fp16) {
    (void) ne03; (void) nb03; (void) ne13; (void) nb13; (void) nb3;
    if (ggml_type_id != GGML_QUANT_PLUGIN_TYPE_FIRST || !vk_cmd_buf || !vx_vk_buf || !vy_vk_buf || !dst_vk_buf) {
        return 1;
    }
    if (ne02 != 1 || ne12 != 1) {
        g_last_err = "mock vk_mul_mat expects ne02==1 && ne12==1";
        return 2;
    }
    std::lock_guard<std::mutex> lk(g_vk_mu);
    auto it = g_vk_devs.find(device_idx);
    if (it == g_vk_devs.end()) {
        return 3;
    }
    vk_dev_state & st = it->second;
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(vk_cmd_buf);
    VkBuffer b_vx  = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(vx_vk_buf));
    VkBuffer b_vy  = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(vy_vk_buf));
    VkBuffer b_dst = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(dst_vk_buf));

    VkDescriptorSet ds = alloc_ring_set(st);
    bind_four_buffers(st, ds, b_vx, b_vy, b_vx, b_dst);

    vk_push_constants pc{};
    pc.op_mode       = 1;
    pc.ne00          = static_cast<uint32_t>(ne00);
    pc.ne01          = static_cast<uint32_t>(ne01);
    pc.ne02          = static_cast<uint32_t>(ne02);
    pc.ne11          = static_cast<uint32_t>(ne11);
    pc.ne12          = static_cast<uint32_t>(ne12);
    pc.nb01_words    = static_cast<uint32_t>(nb01 >> 2);
    pc.nb02_words    = static_cast<uint32_t>(nb02 >> 2);
    pc.nb11_bytes    = static_cast<uint32_t>(nb11);
    pc.nb12_bytes    = static_cast<uint32_t>(nb12);
    pc.dst_nb1_words = static_cast<uint32_t>(nb1 >> 2);
    pc.dst_nb2_words = static_cast<uint32_t>(nb2 >> 2);
    pc.vx_word_off   = static_cast<uint32_t>(vx_offset >> 2);
    pc.vy_byte_off   = static_cast<uint32_t>(vy_offset);
    pc.dst_word_off  = static_cast<uint32_t>(dst_offset >> 2);
    pc.vy_is_fp16    = static_cast<uint32_t>(vy_is_fp16 != 0 ? 1 : 0);
    pc.aux_scale     = vk_aux_scale_for(st, aux_id);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipe_layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, st.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, static_cast<uint32_t>(ne01), static_cast<uint32_t>(ne11), 1);
    return 0;
}

int32_t plug_vk_mul_mat_id(
        int32_t device_idx, void * vk_cmd_buf,
        int32_t ggml_type_id, uint32_t aux_id,
        uint64_t vx_vk_buf, uint64_t vx_offset,
        uint64_t vy_vk_buf, uint64_t vy_offset,
        uint64_t ids_vk_buf, uint64_t ids_offset,
        uint64_t dst_vk_buf, uint64_t dst_offset,
        int64_t ne00, int64_t ne01, int64_t ne02,
        uint64_t nb01, uint64_t nb02,
        int64_t ne11, int64_t ne12,
        uint64_t nb11, uint64_t nb12,
        int64_t n_expert_used,
        uint64_t ids_nb0, uint64_t ids_nb1,
        uint64_t nb1,     uint64_t nb2,
        int32_t first_zero,
        int32_t vy_is_fp16) {
    if (ggml_type_id != GGML_QUANT_PLUGIN_TYPE_FIRST || !vk_cmd_buf || !vx_vk_buf || !vy_vk_buf || !ids_vk_buf || !dst_vk_buf) {
        return 1;
    }
    std::lock_guard<std::mutex> lk(g_vk_mu);
    auto it = g_vk_devs.find(device_idx);
    if (it == g_vk_devs.end()) {
        return 2;
    }
    vk_dev_state & st = it->second;
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(vk_cmd_buf);
    VkBuffer b_vx  = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(vx_vk_buf));
    VkBuffer b_vy  = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(vy_vk_buf));
    VkBuffer b_ids = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(ids_vk_buf));
    VkBuffer b_dst = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(dst_vk_buf));

    VkDescriptorSet ds = alloc_ring_set(st);
    bind_four_buffers(st, ds, b_vx, b_vy, b_ids, b_dst);

    vk_push_constants pc{};
    pc.op_mode       = 2;
    pc.ne00          = static_cast<uint32_t>(ne00);
    pc.ne01          = static_cast<uint32_t>(ne01);
    pc.ne02          = static_cast<uint32_t>(ne02);
    pc.ne11          = static_cast<uint32_t>(ne11);
    pc.ne12          = static_cast<uint32_t>(ne12);
    pc.n_expert_used = static_cast<uint32_t>(n_expert_used);
    pc.nb01_words    = static_cast<uint32_t>(nb01 >> 2);
    pc.nb02_words    = static_cast<uint32_t>(nb02 >> 2);
    pc.nb11_bytes    = static_cast<uint32_t>(nb11);
    pc.nb12_bytes    = static_cast<uint32_t>(nb12);
    pc.ids_nb0_words = static_cast<uint32_t>(ids_nb0 >> 2);
    pc.ids_nb1_words = static_cast<uint32_t>(ids_nb1 >> 2);
    pc.dst_nb1_words = static_cast<uint32_t>(nb1 >> 2);
    pc.dst_nb2_words = static_cast<uint32_t>(nb2 >> 2);
    pc.vx_word_off   = static_cast<uint32_t>(vx_offset >> 2);
    pc.vy_byte_off   = static_cast<uint32_t>(vy_offset);
    pc.ids_word_off  = static_cast<uint32_t>(ids_offset >> 2);
    pc.dst_word_off  = static_cast<uint32_t>(dst_offset >> 2);
    pc.first_zero    = first_zero;
    pc.vy_is_fp16    = static_cast<uint32_t>(vy_is_fp16 != 0 ? 1 : 0);
    pc.aux_scale     = vk_aux_scale_for(st, aux_id);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipe_layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, st.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, static_cast<uint32_t>(ne01), static_cast<uint32_t>(n_expert_used), static_cast<uint32_t>(ne12));
    return 0;
}

#endif // MOCK_WV_PLUGIN_VULKAN

const struct ggml_quant_plugin_api g_api = {
    /* .abi_version                = */ GGML_QUANT_PLUGIN_ABI_VERSION,
    /* .plugin_name                = */ "mock-wv-plugin-v3",
    /* .plugin_version             = */ "3.0.0",
    /* .init                       = */ plug_init,
    /* .shutdown                   = */ plug_shutdown,
    /* .last_error                 = */ plug_last_error,
    /* .get_type_info              = */ plug_type_info,
    /* .load_aux_blob              = */ plug_load_aux_blob,
    /* .mul_mat_cuda               = */ nullptr,
    /* .mul_mat_id_cuda            = */ nullptr,
    /* .converter_create           = */ nullptr,
    /* .converter_destroy          = */ nullptr,
    /* .converter_probe_tensor     = */ nullptr,
    /* .converter_planned_aux_size = */ nullptr,
    /* .converter_transcode_tensor = */ nullptr,
    /* .converter_finalize_aux     = */ nullptr,
    /* .repack_expert_slot         = */ plug_repack_expert_slot,
#ifdef MOCK_WV_PLUGIN_VULKAN
    /* .vk_init                    = */ plug_vk_init,
    /* .vk_shutdown                = */ plug_vk_shutdown,
    /* .vk_load_aux_blob           = */ plug_vk_load_aux_blob,
    /* .vk_supports_op             = */ plug_vk_supports_op,
    /* .vk_dequant                 = */ plug_vk_dequant,
    /* .vk_mul_mat                 = */ plug_vk_mul_mat,
    /* .vk_mul_mat_id              = */ plug_vk_mul_mat_id,
#else
    /* .vk_init                    = */ nullptr,
    /* .vk_shutdown                = */ nullptr,
    /* .vk_load_aux_blob           = */ nullptr,
    /* .vk_supports_op             = */ nullptr,
    /* .vk_dequant                 = */ nullptr,
    /* .vk_mul_mat                 = */ nullptr,
    /* .vk_mul_mat_id              = */ nullptr,
#endif
    /* .resolve_tensor_aux_id      = */ plug_resolve_tensor_aux_id,
    /* .register_tensor_span       = */ plug_register_tensor_span,
    /* .set_stream_slot_aux        = */ plug_set_stream_slot_aux,
};

} // namespace

extern "C" MOCK_WV_EXPORT const struct ggml_quant_plugin_api * ggml_quant_plugin_get_api(void) {
    return &g_api;
}
