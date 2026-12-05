#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-quant-plugin.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

extern "C" void ggml_internal_set_ext_type_traits(
        enum ggml_type    type,
        const char *      type_name,
        int64_t           blck_size,
        size_t            type_size,
        ggml_to_float_t   to_float,
        ggml_from_float_t from_float_ref);

// the plugin header names the ids without including ggml.h: the two must agree
static_assert(GGML_TYPE_EXT0 == GGML_QUANT_PLUGIN_TYPE_FIRST, "ggml-quant-plugin.h and ggml.h disagree on the first plugin type id");
static_assert(GGML_TYPE_EXT5 - GGML_TYPE_EXT0 + 1 == GGML_QUANT_PLUGIN_MAX_TYPES, "one ggml type per plugin slot");
static_assert(GGML_TYPE_EXT5 + 1 == GGML_TYPE_COUNT, "the plugin types are the last ggml types");

namespace {

struct vk_device_entry {
    int32_t  device_idx = -1;
    void *   vk_instance = nullptr;
    void *   vk_physical_device = nullptr;
    void *   vk_device = nullptr;
    uint32_t compute_queue_family = 0;
    void *   vk_compute_queue = nullptr;
    bool     initialized = false;
    bool     aux_loaded = false;
};

struct plugin_state_t {
    std::mutex                                           mu;
    std::atomic<const ggml_quant_plugin_api *>           api{ nullptr };
    std::string                                          path;
    bool                                                 ext_has_cuda[GGML_QUANT_PLUGIN_MAX_TYPES] = {};
    bool                                                 ext_has_vulkan[GGML_QUANT_PLUGIN_MAX_TYPES] = {};
    std::vector<void (*)(const ggml_quant_plugin_api *)> cpu_hooks;
    std::vector<uint8_t>                                 cached_aux_blob;
    std::atomic<bool>                                    has_cached_aux_blob{ false };
    std::vector<vk_device_entry>                         vk_devices;
    std::atomic<uint64_t>                                vk_init_mask{ 0 };
    std::atomic<uint64_t>                                vk_aux_mask{ 0 };
#ifdef _WIN32
    HMODULE                                              handle = nullptr;
#else
    void *                                               handle = nullptr;
#endif
};

plugin_state_t & plugin_state() {
    // Heap-allocated on first use so static destructors in backend TUs (e.g. ~vk_device_struct)
    // can safely call ggml_quant_plugin_vk_device_shutdown without static-destruction-order races.
    static plugin_state_t * s = new plugin_state_t();
    return *s;
}

#ifdef _WIN32
HMODULE load_shared_lib(const char * utf8_path, std::string & err_out) {
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, nullptr, 0);
    if (wlen <= 0) {
        err_out = "invalid UTF-8 path";
        return nullptr;
    }
    std::wstring wpath((size_t) wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, &wpath[0], wlen);

    const DWORD old_mode = SetErrorMode(SEM_FAILCRITICALERRORS);
    SetErrorMode(old_mode | SEM_FAILCRITICALERRORS);
    HMODULE h = LoadLibraryW(wpath.c_str());
    const DWORD gle = h ? 0 : GetLastError();
    SetErrorMode(old_mode);

    if (!h) {
        err_out = "LoadLibraryW failed (error " + std::to_string((unsigned long) gle) + ")";
    }
    return h;
}

void * resolve_sym(HMODULE h, const char * name) {
    return reinterpret_cast<void *>(GetProcAddress(h, name));
}

void close_shared_lib(HMODULE h) {
    FreeLibrary(h);
}
#else
void * load_shared_lib(const char * path, std::string & err_out) {
    dlerror();
    void * h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char * e = dlerror();
        err_out = e ? e : "dlopen failed";
    }
    return h;
}

void * resolve_sym(void * h, const char * name) {
    return dlsym(h, name);
}

void close_shared_lib(void * h) {
    dlclose(h);
}
#endif

// What makes a plugin type usable: the CPU computes every expert held in RAM, so a type needs its CPU dot product and
// the format its other operand is converted to (a built-in type), and dequantization for the operations that read rows
// (get_rows, the read-back check). Returns the reason a slot cannot be used, or nullptr.
const char * type_info_problem(const ggml_quant_plugin_type_info & info) {
    if (info.type_name == nullptr || info.type_name[0] == '\0') {
        return "no type name";
    }
    if (info.blck_size <= 0 || info.type_size == 0) {
        return "block size or bytes per block is 0";
    }
    if (info.to_float == nullptr) {
        return "no to_float (dequantization)";
    }
    if (info.vec_dot == nullptr) {
        return "no vec_dot (CPU dot product)";
    }
    // the formats ggml's CPU backend converts a matmul's other operand to (each has a CPU from_float)
    switch (info.vec_dot_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q8_K:
            return nullptr;
        default:
            return "a vec_dot_type other than F32, F16, BF16, Q8_0, Q8_1 or Q8_K";
    }
}

} // namespace

bool ggml_quant_plugin_load(const char * path) {
    if (path == nullptr || path[0] == '\0') {
        return true;
    }

    plugin_state_t & st = plugin_state();
    std::vector<void (*)(const ggml_quant_plugin_api *)> hooks_to_run;
    const ggml_quant_plugin_api * loaded_api = nullptr;

    {
        std::lock_guard<std::mutex> lock(st.mu);
        const ggml_quant_plugin_api * cur = st.api.load(std::memory_order_relaxed);
        if (cur != nullptr) {
            if (st.path == path) {
                return true;
            }
            GGML_LOG_ERROR("%s: quant plugin '%s' is already loaded; cannot also load '%s'\n",
                __func__, st.path.c_str(), path);
            return false;
        }

        std::string load_err;
        auto h = load_shared_lib(path, load_err);
        if (!h) {
            GGML_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path, load_err.c_str());
            return false;
        }

        // every way out below that refuses the plugin closes the library again; nothing global changes before the end
        auto get_api = reinterpret_cast<ggml_quant_plugin_get_api_t>(resolve_sym(h, GGML_QUANT_PLUGIN_ENTRY_NAME));
        if (!get_api) {
            GGML_LOG_ERROR("%s: '%s' does not export '%s'\n", __func__, path, GGML_QUANT_PLUGIN_ENTRY_NAME);
            close_shared_lib(h);
            return false;
        }

        const ggml_quant_plugin_api * api = get_api();
        if (!api) {
            GGML_LOG_ERROR("%s: '%s': %s returned no interface\n", __func__, path, GGML_QUANT_PLUGIN_ENTRY_NAME);
            close_shared_lib(h);
            return false;
        }
        if (api->abi_version != GGML_QUANT_PLUGIN_ABI_VERSION_V2 &&
            api->abi_version != GGML_QUANT_PLUGIN_ABI_VERSION) {
            GGML_LOG_ERROR("%s: '%s' was built for plugin interface version %u, this build supports versions %u and %u\n",
                __func__, path, api->abi_version,
                (unsigned) GGML_QUANT_PLUGIN_ABI_VERSION_V2,
                (unsigned) GGML_QUANT_PLUGIN_ABI_VERSION);
            close_shared_lib(h);
            return false;
        }
        if (api->get_type_info == nullptr) {
            GGML_LOG_ERROR("%s: '%s' has no get_type_info\n", __func__, path);
            close_shared_lib(h);
            return false;
        }

        if (api->init != nullptr) {
            const int32_t rc = api->init();
            if (rc != 0) {
                const char * why = api->last_error ? api->last_error() : "init failed";
                GGML_LOG_ERROR("%s: '%s' init failed (%d): %s\n", __func__, path, (int) rc, why ? why : "");
                close_shared_lib(h);
                return false;
            }
        }

        // all slots are checked before any of them is registered, so a refused plugin leaves ggml's type tables as they were
        const auto refuse = [&]() {
            if (api->shutdown) {
                api->shutdown();
            }
            close_shared_lib(h);
            return false;
        };
        ggml_quant_plugin_type_info infos[GGML_QUANT_PLUGIN_MAX_TYPES] = {};
        for (int32_t i = 0; i < GGML_QUANT_PLUGIN_MAX_TYPES; ++i) {
            if (api->get_type_info(i, &infos[i]) != 0) {
                const char * why = api->last_error ? api->last_error() : "get_type_info failed";
                GGML_LOG_ERROR("%s: '%s' get_type_info(%d) failed: %s\n", __func__, path, (int) i, why ? why : "");
                return refuse();
            }
            if (!infos[i].enabled) {
                continue;
            }
            if (const char * why = type_info_problem(infos[i])) {
                GGML_LOG_ERROR("%s: '%s' cannot be used: its type in slot %d (%s) has %s\n", __func__, path, (int) i,
                    infos[i].type_name ? infos[i].type_name : "?", why);
                return refuse();
            }
        }
        for (int32_t i = 0; i < GGML_QUANT_PLUGIN_MAX_TYPES; ++i) {
            const ggml_quant_plugin_type_info & info = infos[i];
            if (!info.enabled) {
                continue;
            }
            ggml_internal_set_ext_type_traits(
                (ggml_type) (GGML_TYPE_EXT0 + i),
                info.type_name,
                info.blck_size,
                info.type_size,
                reinterpret_cast<ggml_to_float_t>(info.to_float),
                reinterpret_cast<ggml_from_float_t>(info.from_float_ref));
            st.ext_has_cuda[i]   = (info.has_cuda != 0);
            st.ext_has_vulkan[i] = (api->abi_version >= 3 && info.has_vulkan != 0);
        }

        st.handle = h;
        st.path   = path;
        st.api.store(api, std::memory_order_release);
        loaded_api   = api;
        hooks_to_run = st.cpu_hooks;

        GGML_LOG_INFO("%s: loaded '%s' (%s, ABI v%u) from '%s'\n",
            __func__,
            api->plugin_name ? api->plugin_name : "quant-plugin",
            api->plugin_version ? api->plugin_version : "0",
            api->abi_version,
            path);
    }

    for (auto fn : hooks_to_run) {
        fn(loaded_api);
    }
    return true;
}

const struct ggml_quant_plugin_api * ggml_quant_plugin_get(void) {
    return plugin_state().api.load(std::memory_order_acquire);
}

bool ggml_quant_plugin_has_cuda(enum ggml_type type, bool is_id) {
    if (type < GGML_TYPE_EXT0 || type > GGML_TYPE_EXT5) {
        return false;
    }
    plugin_state_t & st = plugin_state();
    const ggml_quant_plugin_api * api = st.api.load(std::memory_order_acquire);
    if (!api || !st.ext_has_cuda[type - GGML_TYPE_EXT0]) {
        return false;
    }
    return is_id ? (api->mul_mat_id_cuda != nullptr) : (api->mul_mat_cuda != nullptr);
}

bool ggml_quant_plugin_has_vulkan(enum ggml_type type, int32_t op_kind) {
    if (type < GGML_TYPE_EXT0 || type > GGML_TYPE_EXT5) {
        return false;
    }
    plugin_state_t & st = plugin_state();
    const ggml_quant_plugin_api * api = st.api.load(std::memory_order_acquire);
    if (!api || api->abi_version < 3 || !st.ext_has_vulkan[type - GGML_TYPE_EXT0]) {
        return false;
    }
    if (api->vk_init == nullptr || api->vk_supports_op == nullptr) {
        return false;
    }
    switch (op_kind) {
        case GGML_QUANT_PLUGIN_VK_OP_DEQUANT:
            return api->vk_dequant != nullptr;
        case GGML_QUANT_PLUGIN_VK_OP_MUL_MAT:
            return api->vk_mul_mat != nullptr;
        case GGML_QUANT_PLUGIN_VK_OP_MUL_MAT_ID:
            return api->vk_mul_mat_id != nullptr;
        default:
            return false;
    }
}

int32_t ggml_quant_plugin_load_aux_blob_all(const void * data, size_t size) {
    plugin_state_t & st = plugin_state();
    std::lock_guard<std::mutex> lock(st.mu);
    const ggml_quant_plugin_api * api = st.api.load(std::memory_order_acquire);
    if (!api) {
        return 0;
    }
    if (api->load_aux_blob != nullptr) {
        const int32_t rc = api->load_aux_blob(data, size);
        if (rc != 0) {
            return rc;
        }
    }
    if (data != nullptr && size > 0) {
        const auto * bytes = reinterpret_cast<const uint8_t *>(data);
        st.cached_aux_blob.assign(bytes, bytes + size);
        st.has_cached_aux_blob.store(true, std::memory_order_release);
    } else {
        st.cached_aux_blob.clear();
        st.has_cached_aux_blob.store(false, std::memory_order_release);
    }
    st.vk_aux_mask.store(0, std::memory_order_release);
    for (auto & dev : st.vk_devices) {
        dev.aux_loaded = false;
        if (dev.initialized && api->abi_version >= 3 && api->vk_load_aux_blob != nullptr && !st.cached_aux_blob.empty()) {
            const int32_t rc = api->vk_load_aux_blob(dev.device_idx, st.cached_aux_blob.data(), st.cached_aux_blob.size());
            if (rc != 0) {
                return rc;
            }
            dev.aux_loaded = true;
            if (dev.device_idx >= 0 && dev.device_idx < 64) {
                st.vk_aux_mask.fetch_or(1ull << dev.device_idx, std::memory_order_release);
            }
        }
    }
    return 0;
}

int32_t ggml_quant_plugin_vk_device_ensure(
        int32_t device_idx, void * vk_instance, void * vk_physical_device, void * vk_device,
        uint32_t compute_queue_family, void * vk_compute_queue) {
    plugin_state_t & st = plugin_state();
    const ggml_quant_plugin_api * api = st.api.load(std::memory_order_acquire);
    if (!api || api->abi_version < 3 || api->vk_init == nullptr) {
        return 0;
    }
    if (device_idx >= 0 && device_idx < 64) {
        const uint64_t bit = 1ull << device_idx;
        const bool init_done = (st.vk_init_mask.load(std::memory_order_acquire) & bit) != 0;
        const bool aux_done = !st.has_cached_aux_blob.load(std::memory_order_acquire) ||
                              ((st.vk_aux_mask.load(std::memory_order_acquire) & bit) != 0);
        if (init_done && aux_done) {
            return 0;
        }
    }

    std::lock_guard<std::mutex> lock(st.mu);
    api = st.api.load(std::memory_order_acquire);
    if (!api || api->abi_version < 3 || api->vk_init == nullptr) {
        return 0;
    }

    vk_device_entry * entry = nullptr;
    for (auto & d : st.vk_devices) {
        if (d.device_idx == device_idx) {
            entry = &d;
            break;
        }
    }
    if (!entry) {
        st.vk_devices.push_back(vk_device_entry{
            device_idx, vk_instance, vk_physical_device, vk_device,
            compute_queue_family, vk_compute_queue, false, false
        });
        entry = &st.vk_devices.back();
    } else {
        entry->vk_instance = vk_instance;
        entry->vk_physical_device = vk_physical_device;
        entry->vk_device = vk_device;
        entry->compute_queue_family = compute_queue_family;
        entry->vk_compute_queue = vk_compute_queue;
    }

    if (!entry->initialized) {
        const int32_t rc = api->vk_init(
            entry->vk_instance, entry->vk_physical_device, entry->vk_device,
            entry->compute_queue_family, entry->vk_compute_queue, entry->device_idx);
        if (rc != 0) {
            return rc;
        }
        entry->initialized = true;
        if (device_idx >= 0 && device_idx < 64) {
            st.vk_init_mask.fetch_or(1ull << device_idx, std::memory_order_release);
        }
    }

    if (!entry->aux_loaded && !st.cached_aux_blob.empty()) {
        if (api->vk_load_aux_blob != nullptr) {
            const int32_t rc = api->vk_load_aux_blob(
                entry->device_idx, st.cached_aux_blob.data(), st.cached_aux_blob.size());
            if (rc != 0) {
                return rc;
            }
        }
        entry->aux_loaded = true;
        if (device_idx >= 0 && device_idx < 64) {
            st.vk_aux_mask.fetch_or(1ull << device_idx, std::memory_order_release);
        }
    }
    return 0;
}

void ggml_quant_plugin_vk_device_shutdown(int32_t device_idx) {
    plugin_state_t & st = plugin_state();
    std::lock_guard<std::mutex> lock(st.mu);
    const ggml_quant_plugin_api * api = st.api.load(std::memory_order_acquire);
    bool was_initialized = false;
    for (size_t i = 0; i < st.vk_devices.size(); ++i) {
        if (st.vk_devices[i].device_idx == device_idx) {
            was_initialized = st.vk_devices[i].initialized;
            st.vk_devices.erase(st.vk_devices.begin() + (ptrdiff_t) i);
            break;
        }
    }
    if (device_idx >= 0 && device_idx < 64) {
        const uint64_t mask = ~(1ull << device_idx);
        st.vk_init_mask.fetch_and(mask, std::memory_order_release);
        st.vk_aux_mask.fetch_and(mask, std::memory_order_release);
    }
    if (was_initialized && api && api->abi_version >= 3 && api->vk_shutdown != nullptr) {
        api->vk_shutdown(device_idx);
    }
}

void ggml_quant_plugin_register_cpu_hook(void (*hook)(const struct ggml_quant_plugin_api * api)) {
    if (!hook) {
        return;
    }
    plugin_state_t & st = plugin_state();
    const ggml_quant_plugin_api * cur = nullptr;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        for (auto existing : st.cpu_hooks) {
            if (existing == hook) {
                return;
            }
        }
        st.cpu_hooks.push_back(hook);
        cur = st.api.load(std::memory_order_acquire);
    }
    if (cur != nullptr) {
        hook(cur);
    }
}
