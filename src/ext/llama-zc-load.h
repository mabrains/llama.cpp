#pragma once

// Zero-copy load mode (tools/optimizer P2-T20): `-lm zero-copy` = LLAMA_LOAD_MODE_ZERO_COPY. Compiled only with
// LLAMA_EXT_ZERO_COPY on Linux; OFF = upstream.
//
// The model loads as with `-lm mmap`, except for the weights that mmap would wrap in host-pointer buffers (contexts
// whose buffer type is the default one of a device with caps.buffer_from_host_ptr: the CPU today, integrated GPUs once
// their backend sets the cap). Those weights are read with O_DIRECT into llama_zc_region pages
// (src/ext/llama-zc-alloc.h) and the device gets a buffer over the region pointer
// (ggml_backend_dev_buffer_from_host_ptr), so the page cache holds no second copy. The region spans are left out of
// the mapping's read-ahead and unmapped after the load, and the regions are made read-only (as the mapping is).
// The files are read through /proc/self/fd/<the loader's fd>: the inode that was parsed and mapped, also for a model
// loaded from a FILE * and when the path is replaced during the load; a file that cannot be reopened stays mapped.
// Region pages cannot be dropped like page cache, so when the regions do not fit in the RAM room read at run time
// (llama_zc_read_ram_room: MemAvailable and the cgroup limits) the model loads as mmap instead, with a warning.
//
// Run-time switches (environment, read once per model load):
//   LLAMA_EXT_ZERO_COPY      0|off|false: -lm zero-copy loads exactly as -lm mmap; unset, auto, 1: zero-copy
//   LLAMA_EXT_ZC_SCOPE       host (default): every such weight; experts: only the MUL_MAT_ID weights (with their
//                            scales and biases), the rest stays mapped
//   LLAMA_EXT_ZC_KIND        anon (default) | udmabuf | auto (= anon until a dma-buf importer exists)
//   LLAMA_EXT_ZC_REGION_MIB  largest region in MiB, 0 (default) = no limit; udmabuf regions are also capped by the
//                            module's size_limit_mb, and a tensor larger than that gets an anonymous region
//   LLAMA_EXT_ZC_DIRECT      1 (default): O_DIRECT fill; 0: buffered reads followed by POSIX_FADV_DONTNEED
//   LLAMA_EXT_ZC_RAM_RESERVE_MIB  RAM to keep free besides the regions (KV cache, compute buffers come later), 0
//   LLAMA_EXT_ZC_SKIP_RAM_CHECK   1|on|true: use regions even when they do not fit the room (logged)

#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include "ggml-backend.h"
#    include "ggml-cpp.h"
#    include "llama-zc-alloc.h"

#    include <cstddef>
#    include <cstdint>
#    include <memory>
#    include <string>
#    include <unordered_map>
#    include <unordered_set>
#    include <vector>

struct llama_model_loader;
struct llama_mmap;

struct llama_zc_load {
    struct config {
        bool          experts_only = false;
        llama_zc_kind kind         = LLAMA_ZC_ANON;
        size_t        region_max   = 0;  // bytes, 0 = no limit
        bool          direct       = true;
        uint64_t      ram_reserve  = 0;  // bytes kept free besides the regions
        bool          skip_ram     = false;
    };

    // reads the environment; nullptr when LLAMA_EXT_ZERO_COPY=0 (the loader then loads as plain mmap)
    static std::shared_ptr<llama_zc_load> create();

    explicit llama_zc_load(const config & cfg) : cfg(cfg) {}

    // names of the MUL_MAT_ID weights, recorded by llama_model_loader::create_tensor (LLAMA_EXT_ZC_SCOPE=experts)
    std::unordered_set<std::string> expert_names;

    // init_mappings, before the files are mapped: choose the region spans. false when they do not fit in RAM: the
    // caller then drops this object and loads as mmap
    bool plan(const llama_model_loader & ml);

    // init_mappings: map file idx without MAP_POPULATE; read ahead everything but the region spans and lazy ranges
    std::unique_ptr<llama_mmap> map_file(const llama_model_loader & ml, uint32_t idx, bool prefetch, bool numa) const;

    // load_tensors, for a context that mmap would wrap: one buffer per region span of ctx in file idx, and
    // host-pointer buffers over the mapping for its other tensors (as -lm mmap does)
    void add_buffers(const llama_model_loader &             ml,
                     ggml_context *                         ctx,
                     uint32_t                               idx,
                     ggml_backend_dev_t                     dev,
                     size_t                                 max_tensor_size,
                     std::vector<ggml_backend_buffer_ptr> & bufs);

    // load_all_data: read tensor t (file idx, data at file offset offs) into its region and return its address;
    // nullptr when t has no region (it is mapped). Throws on a read error.
    uint8_t * fill(const llama_model_loader & ml, const ggml_tensor * t, uint32_t idx, size_t offs);

    // the last load_all_data call: unmap the region spans from the mappings, log each region and a summary
    void finish(const llama_model_loader & ml);

  private:
    struct span {
        uint32_t       idx             = 0;
        size_t         first           = 0;  // file byte range [first, last)
        size_t         last            = 0;
        ggml_context * ctx             = nullptr;
        int            n_tensors       = 0;
        int            region          = -1;  // index into regions once add_buffers made it
        size_t         region_off      = 0;   // where `first` sits in the region
        size_t         bytes           = 0;   // filled so far
        size_t         direct_expected = 0;   // bytes the fills could read with O_DIRECT
        size_t         direct_bytes    = 0;   // bytes they did read with O_DIRECT
        std::string    fallback;              // why a udmabuf region became anonymous
    };

    config                                        cfg;
    std::vector<std::string>                      read_path;  // /proc/self/fd/<fd> of each file, "" = stays mapped
    std::vector<size_t>                           align;      // O_DIRECT alignment of each file
    std::vector<span>                             spans;
    std::unordered_map<const ggml_tensor *, int>  span_of;
    std::vector<std::unique_ptr<llama_zc_region>> regions;
    int                                           n_shared = 0;  // weights left mapped: in more than one context
    bool                                          finished = false;
};

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
