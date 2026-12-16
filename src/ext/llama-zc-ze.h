#pragma once

// Level Zero declarations for the zero-copy allocator's npu_host kind (tools/optimizer P2-T19) and its test. Compiled
// only with LLAMA_EXT_ZERO_COPY on Linux; OFF = upstream. No Level Zero header or library is needed at build time: the
// loader (libze_loader.so.1) is opened with dlopen at run time. Values and layouts are those of ze_api.h, API 1.15
// (only the subset used here). C enums are declared as uint32_t fields (same size and alignment).

#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include <cstddef>
#    include <cstdint>
#    include <string>

namespace zc_ze {

typedef int32_t result;  // ze_result_t, 0 = ZE_RESULT_SUCCESS
typedef void *  handle;  // ze_driver_handle_t, ze_device_handle_t, ze_context_handle_t, ze_command_list_handle_t

// ze_structure_type_t
constexpr uint32_t STYPE_DEVICE_PROPERTIES                 = 0x3;
constexpr uint32_t STYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES = 0xc;
constexpr uint32_t STYPE_CONTEXT_DESC                      = 0xd;
constexpr uint32_t STYPE_COMMAND_QUEUE_DESC                = 0xe;
constexpr uint32_t STYPE_DEVICE_MEM_ALLOC_DESC             = 0x15;
constexpr uint32_t STYPE_HOST_MEM_ALLOC_DESC               = 0x16;
constexpr uint32_t STYPE_MEMORY_ALLOCATION_PROPERTIES      = 0x17;
constexpr uint32_t STYPE_EXTERNAL_MEMORY_EXPORT_DESC       = 0x18;
constexpr uint32_t STYPE_EXTERNAL_MEMORY_IMPORT_FD         = 0x19;
constexpr uint32_t STYPE_EXTERNAL_MEMORY_EXPORT_FD         = 0x1a;
constexpr uint32_t STYPE_INIT_DRIVER_TYPE_DESC             = 0x00020021;

constexpr uint32_t DEVICE_TYPE_GPU                   = 1;  // ze_device_type_t
constexpr uint32_t DEVICE_TYPE_VPU                   = 5;  // the NPU
constexpr uint32_t DEVICE_PROPERTY_FLAG_INTEGRATED   = 1u << 0;
constexpr uint32_t EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF = 1u << 1;
constexpr uint32_t HOST_MEM_ALLOC_FLAG_BIAS_CACHED   = 1u << 0;
constexpr uint32_t COMMAND_QUEUE_MODE_SYNCHRONOUS    = 1;  // ze_command_queue_mode_t

// ze_init_driver_type_flag_t
constexpr uint32_t INIT_DRIVER_TYPE_FLAG_GPU = 1u << 0;
constexpr uint32_t INIT_DRIVER_TYPE_FLAG_NPU = 1u << 1;

// ze_init_driver_type_desc_t
struct init_driver_type_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
};

// ze_device_properties_t
struct device_properties {
    uint32_t stype;
    void *   pNext;
    uint32_t type;
    uint32_t vendorId;
    uint32_t deviceId;
    uint32_t flags;
    uint32_t subdeviceId;
    uint32_t coreClockRate;
    uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts;
    uint32_t maxCommandQueuePriority;
    uint32_t numThreadsPerEU;
    uint32_t physicalEUSimdWidth;
    uint32_t numEUsPerSubslice;
    uint32_t numSubslicesPerSlice;
    uint32_t numSlices;
    uint64_t timerResolution;
    uint32_t timestampValidBits;
    uint32_t kernelTimestampValidBits;
    uint8_t  uuid[16];
    char     name[256];
};

// ze_device_external_memory_properties_t
struct device_external_memory_properties {
    uint32_t stype;
    void *   pNext;
    uint32_t memoryAllocationImportTypes;
    uint32_t memoryAllocationExportTypes;
    uint32_t imageImportTypes;
    uint32_t imageExportTypes;
};

// ze_context_desc_t
struct context_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
};

// ze_host_mem_alloc_desc_t
struct host_mem_alloc_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
};

// ze_device_mem_alloc_desc_t
struct device_mem_alloc_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
    uint32_t     ordinal;
};

// ze_external_memory_export_desc_t
struct external_memory_export_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
};

// ze_external_memory_import_fd_t
struct external_memory_import_fd {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
    int          fd;
};

// ze_external_memory_export_fd_t
struct external_memory_export_fd {
    uint32_t     stype;
    const void * pNext;
    uint32_t     flags;
    int          fd;
};

// ze_memory_allocation_properties_t
struct memory_allocation_properties {
    uint32_t stype;
    void *   pNext;
    uint32_t type;
    uint64_t id;
    uint64_t pageSize;
};

// ze_command_queue_desc_t
struct command_queue_desc {
    uint32_t     stype;
    const void * pNext;
    uint32_t     ordinal;
    uint32_t     index;
    uint32_t     flags;
    uint32_t     mode;
    uint32_t     priority;
};

// the loader's entry points (ZE_APICALL is empty on Linux)
struct api {
    // zeInitDrivers (API 1.10) when the loader has it, else zeInit + zeDriverGet (deprecated since 1.10; the spec
    // forbids mixing zeInitDrivers and zeDriverGet in one process)
    result (*InitDrivers)(uint32_t * count, handle * drivers, init_driver_type_desc * desc);  // may be nullptr
    result (*Init)(uint32_t flags);
    result (*DriverGet)(uint32_t * count, handle * drivers);
    result (*DeviceGet)(handle driver, uint32_t * count, handle * devices);
    result (*DeviceGetProperties)(handle device, device_properties * props);
    result (*DeviceGetExternalMemoryProperties)(handle device, device_external_memory_properties * props);
    result (*ContextCreate)(handle driver, const context_desc * desc, handle * context);
    result (*ContextDestroy)(handle context);
    result (*MemAllocHost)(handle context, const host_mem_alloc_desc * desc, size_t size, size_t align, void ** ptr);
    result (*MemAllocDevice)(handle                        context,
                             const device_mem_alloc_desc * desc,
                             size_t                        size,
                             size_t                        align,
                             handle                        device,
                             void **                       ptr);
    result (*MemFree)(handle context, void * ptr);
    result (*MemGetAllocProperties)(handle                         context,
                                    const void *                   ptr,
                                    memory_allocation_properties * props,
                                    handle *                       dev);
    result (*CommandListCreateImmediate)(handle context, handle device, const command_queue_desc * desc, handle * list);
    result (*CommandListAppendMemoryCopy)(handle       list,
                                          void *       dst,
                                          const void * src,
                                          size_t       size,
                                          handle       signal_event,
                                          uint32_t     n_wait,
                                          handle *     wait_events);
    result (*CommandListHostSynchronize)(handle list, uint64_t timeout);  // optional (API 1.6), may be nullptr
    result (*CommandListDestroy)(handle list);
};

// The loader, opened once per process: dlopen("libze_loader.so.1"), then zeInitDrivers for the GPU and NPU drivers
// (zeInit(0) on a loader older than API 1.10). Returns nullptr and sets err when the loader, a required entry point or
// the driver initialisation fails. Never unloaded.
const api * get(std::string & err);

// first device over all drivers whose type is `type` and whose property flags include all of `flags`
bool find_device(const api &         ze,
                 uint32_t            type,
                 uint32_t            flags,
                 handle &            driver,
                 handle &            device,
                 device_properties * props);

}  // namespace zc_ze

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
