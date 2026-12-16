// ext (GGML_EXT_SYCL_ZC): SYCL host buffers over caller memory, imported into Level Zero in place (see ext-zc.hpp).
//
// Import: zeMemAllocHost with a ze_external_memmap_sysmem_ext_desc_t in pNext maps the caller's pages (page aligned
// start and size) as a USM host allocation of the queue's Level Zero context at the same address. Every import is
// checked: the returned pointer must be the requested one and zeMemGetAllocProperties must say HOST; anything else is
// freed and the buffer fails (never a copy).
//
// One import per buffer. A tensor that straddles two imports reads wrong bytes on the iGPU (measured, P2-T35a TV-4:
// neighbouring imports are not one device mapping), so a buffer is refused (nullptr, never a copy) when its pages
// are longer than the device's maxMemAllocSize, when they partly overlap the pages of another import
// (a buffer whose pages lie inside one import shares it, with a reference count), or when any of them is not
// writable in /proc/self/maps: a kernel that reads pages made read-only after their import fails
// (UR_RESULT_ERROR_UNKNOWN, P2-T35a TV-5), and read-only pages are not imported at all. The caller must not change
// the protection of, or unmap, the pages while the buffer lives.
//
// The buffer type can also allocate (llama allocates in a weight's buffer type for Prism Hadamard rotations and LoRA
// adapters): alloc_buffer maps anonymous pages of its own, imports them the same way and frees both with the buffer.
//
// Imports are kept per Level Zero context (the devices of one platform share the default context, so two devices never
// import the same pages twice). The registry is a leaked heap object, so a buffer freed late at exit still finds it.
//
// The buffer leaves tensor->extra null, so the SYCL backend never rewrites these bytes in place (MMVQ/DMMV reorder,
// the PQ2/PTQ1 XMX and T2 repacks all need an extra) and never pads rows: get_alloc_size is ggml_nbytes.
#ifdef GGML_EXT_SYCL_ZC

#    include "ext-zc.hpp"

#    include "common.hpp"

#    include <level_zero/ze_api.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <cstdint>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <iterator>
#    include <map>
#    include <mutex>
#    include <string>
#    include <sycl/ext/oneapi/backend/level_zero.hpp>
#    include <sycl/sycl.hpp>
#    include <vector>

namespace {

#    if defined(SYCL_EXT_ONEAPI_BACKEND_LEVEL_ZERO)
constexpr sycl::backend k_zc_l0 = sycl::backend::ext_oneapi_level_zero;
#    else
constexpr sycl::backend k_zc_l0 = sycl::backend::level_zero;
#    endif

// GGML_EXT_SYCL_ZC: 1|on = on; 0|off, auto, unset = off (auto = upstream until a tuned rule turns it on)
bool zc_switch_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_EXT_SYCL_ZC");
        if (v == nullptr || v[0] == '\0' || strcmp(v, "auto") == 0 || strcmp(v, "0") == 0 || strcmp(v, "off") == 0) {
            return false;
        }
        if (strcmp(v, "1") == 0 || strcmp(v, "on") == 0) {
            return true;
        }
        GGML_LOG_WARN("ggml_sycl_ext_zc: GGML_EXT_SYCL_ZC=%s is not 0, 1 or auto: auto (off)\n", v);
        return false;
    }();
    return on;
}

struct zc_import {
    size_t size;  // bytes mapped by this import (page multiple)
    int    refs;  // buffers using it
};

using zc_imports = std::map<uintptr_t, zc_import>;  // start address -> import

struct zc_device {
    int                      index  = -1;
    bool                     probed = false;
    bool                     usable = false;
    std::string              why;  // reason when not usable
    ze_context_handle_t      ctx   = nullptr;
    size_t                   page  = 0;
    size_t                   limit = 0;  // largest import (maxMemAllocSize), page multiple
    ggml_backend_buffer_type buft  = {};
    std::string              name;
};

struct zc_state {
    std::mutex                                mutex;
    zc_device                                 devices[GGML_SYCL_MAX_DEVICES];
    std::map<ze_context_handle_t, zc_imports> imports;  // per Level Zero context
};

// leaked on purpose: buffers freed from atexit handlers or static destructors still find the registry
zc_state & zc_st() {
    static zc_state * s = new zc_state();
    return *s;
}

std::string zc_hex(uint64_t v) {
    char b[32];
    snprintf(b, sizeof(b), "0x%llx", (unsigned long long) v);
    return b;
}

// ---- buffer type -------------------------------------------------------------------------------------------------

const char * zc_buft_get_name(ggml_backend_buffer_type_t buft) {
    return ((const zc_device *) buft->context)->name.c_str();
}

ggml_backend_buffer_t zc_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

size_t zc_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return TENSOR_ALIGNMENT;
}

size_t zc_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    return ((const zc_device *) buft->context)->limit;  // one import per buffer
}

bool zc_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

const ggml_backend_buffer_type_i k_zc_buft_iface = {
    /* .get_name         = */ zc_buft_get_name,
    /* .alloc_buffer     = */ zc_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ zc_buft_get_alignment,
    /* .get_max_size     = */ zc_buft_get_max_size,
    /* .get_alloc_size   = */ nullptr,  // ggml_nbytes: no row padding in caller memory
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ zc_buft_is_host,
};

// ---- probe ---------------------------------------------------------------------------------------------------------

// fills d (under the mutex): the Level Zero context of the device's queues, the extension, the largest import
void zc_probe(int device, zc_device & d) {
    d.index         = device;
    d.probed        = true;
    d.name          = GGML_SYCL_NAME + std::to_string(device) + "_ZC";
    d.buft          = { k_zc_buft_iface, nullptr, &d };
    const long page = sysconf(_SC_PAGESIZE);
    d.page          = page > 0 ? (size_t) page : 4096;
#    ifndef ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME
    d.why = "the Level Zero headers of this build lack ZE_extension_external_memmap_sysmem";
#    else
    try {
        sycl::queue & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        if (q.get_device().get_platform().get_backend() != k_zc_l0) {
            d.why = "not a Level Zero device";
            return;
        }
        d.ctx                         = sycl::get_native<k_zc_l0>(q.get_context());
        ze_device_handle_t ze_dev     = sycl::get_native<k_zc_l0>(q.get_device());
        ze_driver_handle_t ze_drv     = sycl::get_native<k_zc_l0>(q.get_device().get_platform());
        uint32_t           n_ext      = 0;
        bool               has_memmap = false;
        if (zeDriverGetExtensionProperties(ze_drv, &n_ext, nullptr) == ZE_RESULT_SUCCESS && n_ext > 0) {
            std::vector<ze_driver_extension_properties_t> ext(n_ext);
            if (zeDriverGetExtensionProperties(ze_drv, &n_ext, ext.data()) == ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < n_ext; i++) {
                    has_memmap = has_memmap || strcmp(ext[i].name, ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME) == 0;
                }
            }
        }
        if (!has_memmap) {
            d.why = std::string("the driver does not offer ") + ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME;
            return;
        }
        ze_device_properties_t props = {};
        props.stype                  = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (zeDeviceGetProperties(ze_dev, &props) != ZE_RESULT_SUCCESS || props.maxMemAllocSize < d.page) {
            d.why = "zeDeviceGetProperties failed";
            return;
        }
        d.limit = (size_t) props.maxMemAllocSize / d.page * d.page;
        if (const char * v = getenv("GGML_EXT_SYCL_ZC_MAX_KIB")) {  // test knob: a lower limit
            const size_t kib = strtoull(v, nullptr, 10);
            const size_t c   = kib * 1024 / d.page * d.page;
            if (c >= d.page && c < d.limit) {
                d.limit = c;
            }
        }
        d.usable = true;
    } catch (const sycl::exception & e) {
        d.why = std::string("SYCL exception: ") + e.what();
    }
#    endif
}

zc_device & zc_get(int device) {
    zc_device & d = zc_st().devices[device];
    if (!d.probed) {
        zc_probe(device, d);
        if (d.usable) {
            GGML_LOG_INFO(
                "ggml_sycl_ext_zc: %s: host-pointer buffers on (Level Zero %s, one import per buffer, "
                "up to %zu KiB)\n",
                d.name.c_str(), "external memmap sysmem", d.limit >> 10);
        } else {
            GGML_LOG_WARN("ggml_sycl_ext_zc: %s: host-pointer buffers off: %s\n", d.name.c_str(), d.why.c_str());
        }
    }
    return d;
}

// ---- imports (under the mutex) ------------------------------------------------------------------------------------

#    ifdef ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME
// one import of [base, base + size): page aligned; checked to be the same pages, as a host allocation
bool zc_import_one(zc_device & d, uintptr_t base, size_t size, std::string & err) {
    ze_external_memmap_sysmem_ext_desc_t mm = {};
    mm.stype                                = ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC;
    mm.pNext                                = nullptr;
    mm.pSystemMemory                        = (const void *) base;
    mm.size                                 = size;
    ze_host_mem_alloc_desc_t hd             = {};
    hd.stype                                = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    hd.pNext                                = &mm;
    hd.flags                                = 0;
    void *            out                   = nullptr;
    const ze_result_t r                     = zeMemAllocHost(d.ctx, &hd, size, d.page, &out);
    if (r != ZE_RESULT_SUCCESS || out == nullptr) {
        err = "zeMemAllocHost(external memmap sysmem, " + zc_hex(base) + ", " + std::to_string(size) +
              " bytes) = " + zc_hex((uint64_t) r);
        return false;
    }
    ze_memory_allocation_properties_t props = {};
    props.stype                             = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    void *     range_base                   = nullptr;
    size_t     range_size                   = 0;
    const bool same                         = (uintptr_t) out == base &&
                      zeMemGetAllocProperties(d.ctx, out, &props, nullptr) == ZE_RESULT_SUCCESS &&
                      props.type == ZE_MEMORY_TYPE_HOST &&
                      zeMemGetAddressRange(d.ctx, out, &range_base, &range_size) == ZE_RESULT_SUCCESS &&
                      (uintptr_t) range_base == base && range_size >= size;
    if (!same) {
        err = "the import of " + zc_hex(base) + " is not the caller's pages in place (got " + zc_hex((uintptr_t) out) +
              ", type " + std::to_string((int) props.type) + "): refusing a copy";
        zeMemFree(d.ctx, out);
        return false;
    }
    zc_st().imports[d.ctx][base] = { size, 1 };
    return true;
}
#    endif

void zc_release(zc_device & d, uintptr_t base) {
    zc_imports & imports = zc_st().imports[d.ctx];
    auto         it      = imports.find(base);
    GGML_ASSERT(it != imports.end());
    if (--it->second.refs == 0) {
        const ze_result_t r = zeMemFree(d.ctx, (void *) it->first);
        if (r != ZE_RESULT_SUCCESS) {
            GGML_LOG_WARN("ggml_sycl_ext_zc: %s: zeMemFree(%p) = %s\n", d.name.c_str(), (void *) it->first,
                          zc_hex((uint64_t) r).c_str());
        }
        imports.erase(it);
    }
}

// every page of [lo, hi) is mapped writable in this process (/proc/self/maps lists the mappings in address order)
bool zc_writable(uintptr_t lo, uintptr_t hi, std::string & err) {
    FILE * f = fopen("/proc/self/maps", "r");
    if (f == nullptr) {
        err = "cannot read /proc/self/maps to check that the pages are writable";
        return false;
    }
    uintptr_t cur  = lo;
    char *    line = nullptr;
    size_t    cap  = 0;
    while (cur < hi && getline(&line, &cap, f) > 0) {
        unsigned long long a = 0, b = 0;
        char               perms[8] = {};
        if (sscanf(line, "%llx-%llx %7s", &a, &b, perms) != 3 || (uintptr_t) b <= cur) {
            continue;
        }
        if ((uintptr_t) a > cur) {
            break;  // a hole
        }
        if (perms[1] != 'w') {
            err = "the pages at " + zc_hex(cur) + " are mapped " + perms + " (read-only pages are not imported)";
            free(line);
            fclose(f);
            return false;
        }
        cur = (uintptr_t) b;
    }
    free(line);
    fclose(f);
    if (cur < hi) {
        err = "the pages at " + zc_hex(cur) + " are not mapped";
        return false;
    }
    return true;
}

// the one import that holds the buffer's pages [lo, hi): an import that contains them is shared, a partial overlap
// refused, otherwise a new import of exactly these pages
bool zc_import_range(zc_device & d, uintptr_t lo, uintptr_t hi, uintptr_t & base, std::string & err) {
#    ifndef ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME
    GGML_UNUSED(d);
    GGML_UNUSED(lo);
    GGML_UNUSED(hi);
    GGML_UNUSED(base);
    err = "no memmap extension in this build";
    return false;
#    else
    if (hi - lo > d.limit) {
        err = std::to_string(hi - lo) + " bytes of pages exceed the largest import (" + std::to_string(d.limit) +
              " bytes, maxMemAllocSize): one import per buffer";
        return false;
    }
    zc_imports & imports = zc_st().imports[d.ctx];
    auto         next    = imports.upper_bound(lo);
    if (next != imports.begin()) {
        auto prev = std::prev(next);
        if (lo < prev->first + prev->second.size) {
            if (hi <= prev->first + prev->second.size) {
                if (!zc_writable(lo, hi, err)) {
                    return false;
                }
                prev->second.refs++;
                base = prev->first;
                return true;
            }
            err = "the pages partly overlap the import at " + zc_hex(prev->first) + " (a tensor must not straddle two)";
            return false;
        }
    }
    if (next != imports.end() && next->first < hi) {
        err = "the pages partly overlap the import at " + zc_hex(next->first) + " (a tensor must not straddle two)";
        return false;
    }
    if (!zc_writable(lo, hi, err) || !zc_import_one(d, lo, hi - lo, err)) {
        return false;
    }
    base = lo;
    return true;
#    endif
}

// ---- buffer --------------------------------------------------------------------------------------------------------

struct zc_buffer_ctx {
    zc_device * d;
    void *      ptr;
    uintptr_t   import;  // start of the import this buffer holds a reference to
    size_t      owned;   // bytes of anonymous pages this buffer mapped itself (alloc_buffer), else 0
};

void zc_buffer_free(ggml_backend_buffer_t buffer) {
    zc_buffer_ctx * ctx = (zc_buffer_ctx *) buffer->context;
    {
        std::lock_guard<std::mutex> lock(zc_st().mutex);
        zc_release(*ctx->d, ctx->import);
    }
    if (ctx->owned > 0) {
        munmap(ctx->ptr, ctx->owned);
    }
    delete ctx;
}

void * zc_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((zc_buffer_ctx *) buffer->context)->ptr;
}

void zc_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                             ggml_tensor *         tensor,
                             uint8_t               value,
                             size_t                offset,
                             size_t                size) {
    GGML_UNUSED(buffer);
    memset((char *) tensor->data + offset, value, size);
}

void zc_buffer_set_tensor(ggml_backend_buffer_t buffer,
                          ggml_tensor *         tensor,
                          const void *          data,
                          size_t                offset,
                          size_t                size) {
    GGML_UNUSED(buffer);
    memcpy((char *) tensor->data + offset, data, size);
}

void zc_buffer_get_tensor(ggml_backend_buffer_t buffer,
                          const ggml_tensor *   tensor,
                          void *                data,
                          size_t                offset,
                          size_t                size) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *) tensor->data + offset, size);
}

bool zc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

void zc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(((zc_buffer_ctx *) buffer->context)->ptr, value, buffer->size);
}

const ggml_backend_buffer_i k_zc_buffer_iface = {
    /* .free_buffer   = */ zc_buffer_free,
    /* .get_base      = */ zc_buffer_get_base,
    /* .init_tensor   = */ nullptr,  // no tensor extra: no in-place rewrite, no row padding
    /* .memset_tensor = */ zc_buffer_memset_tensor,
    /* .set_tensor    = */ zc_buffer_set_tensor,
    /* .get_tensor    = */ zc_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ zc_buffer_cpy_tensor,
    /* .clear         = */ zc_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// a buffer over [ptr, ptr + size) in one import (under the mutex); owned: bytes the buffer unmaps when freed
ggml_backend_buffer_t zc_wrap(zc_device & d, ggml_backend_dev_t dev, void * ptr, size_t size, size_t owned) {
    std::string err;
    if (d.buft.device == nullptr) {
        d.buft.device = dev;
    } else if (dev != d.buft.device) {
        err = "a different device handle than the buffer type's";
    }
    // the enclosing pages: the caller's range need not be page aligned
    const uintptr_t lo   = (uintptr_t) ptr / d.page * d.page;
    const uintptr_t hi   = ((uintptr_t) ptr + size + d.page - 1) / d.page * d.page;
    uintptr_t       base = 0;
    zc_buffer_ctx * ctx  = new zc_buffer_ctx{ &d, ptr, 0, owned };
    if (!err.empty() || !zc_import_range(d, lo, hi, base, err)) {
        GGML_LOG_WARN("ggml_sycl_ext_zc: %s: %zu bytes at %p not imported (no buffer): %s\n", d.name.c_str(), size, ptr,
                      err.c_str());
        delete ctx;
        return nullptr;
    }
    ctx->import = base;
    GGML_SYCL_DEBUG("[SYCL] ext_zc: %s buffer %p + %zu in the import at %p%s\n", d.name.c_str(), ptr, size,
                    (void *) base, owned > 0 ? " (own pages)" : "");
    try {
        return ggml_backend_buffer_init(&d.buft, k_zc_buffer_iface, ctx, size);
    } catch (...) {
        zc_release(d, base);
        delete ctx;
        throw;
    }
}

// a buffer of its own: anonymous pages of this process, imported like caller memory, unmapped with the buffer
ggml_backend_buffer_t zc_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    zc_device &  d   = *(zc_device *) buft->context;
    const size_t len = (size + d.page - 1) / d.page * d.page;
    void *       p   = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        GGML_LOG_WARN("ggml_sycl_ext_zc: %s: cannot map %zu bytes for a buffer of its own\n", d.name.c_str(), len);
        return nullptr;
    }
    ggml_backend_buffer_t buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(zc_st().mutex);
        buf = zc_wrap(d, buft->device, p, size, len);
    }
    if (buf == nullptr) {
        munmap(p, len);
    }
    return buf;
}

}  // namespace

bool ggml_sycl_ext_zc_enabled(int device) {
    if (!zc_switch_on() || device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(zc_st().mutex);
    return zc_get(device).usable;
}

ggml_backend_buffer_t ggml_sycl_ext_zc_buffer_from_host_ptr(ggml_backend_dev_t dev,
                                                            int                device,
                                                            void *             ptr,
                                                            size_t             size,
                                                            size_t             max_tensor_size) {
    GGML_UNUSED(max_tensor_size);  // one import holds the whole buffer
    if (!zc_switch_on() || device < 0 || device >= GGML_SYCL_MAX_DEVICES || ptr == nullptr || size == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(zc_st().mutex);
    zc_device &                 d = zc_get(device);
    if (!d.usable) {
        return nullptr;
    }
    return zc_wrap(d, dev, ptr, size, 0);
}

bool ggml_sycl_ext_zc_is_buft(ggml_backend_buffer_type_t buft, int device) {
    return buft != nullptr && device >= 0 && device < GGML_SYCL_MAX_DEVICES &&
           buft->iface.get_name == zc_buft_get_name && buft->context == (void *) &zc_st().devices[device];
}

#endif  // GGML_EXT_SYCL_ZC
