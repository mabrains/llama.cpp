// ext (GGML_EXT_SYCL_ZC): SYCL host buffers over caller memory, imported into Level Zero in place.
//
// ggml_backend_dev_buffer_from_host_ptr() on a SYCL device maps the caller's pages into the device's Level Zero
// context with the ZE_extension_external_memmap_sysmem extension (zeMemAllocHost with a
// ze_external_memmap_sysmem_ext_desc_t: same address, no copy). Kernels then read the bytes in place, the buffer type
// reports is_host, so the CPU backend can use the same tensors. The buffer type also allocates (anonymous pages of its
// own, imported the same way), for code that allocates in a weight's buffer type.
//
// Run-time switch, env GGML_EXT_SYCL_ZC: 1|on = offer host-pointer buffers on devices whose driver has the extension;
// 0|off, auto or unset = upstream (no host-pointer buffers). Test knob GGML_EXT_SYCL_ZC_MAX_KIB: a lower limit for
// the one import of a buffer, in KiB (default: the device's maxMemAllocSize), so tests can see refusals.
#ifdef GGML_EXT_SYCL_ZC
#    pragma once

#    include "ggml-backend-impl.h"

#    include <cstddef>

// true when the switch is on and the device can import host memory in place (probed once per device, logged)
bool ggml_sycl_ext_zc_enabled(int device);

// a buffer over [ptr, ptr + size) of caller memory, or nullptr (logged) when the switch is off or the range is
// refused (longer than one import, partly overlapping another import, read-only or unmapped pages) or the import
// fails; never a copy. The caller keeps the pages mapped and writable until the buffer is freed.
ggml_backend_buffer_t ggml_sycl_ext_zc_buffer_from_host_ptr(ggml_backend_dev_t dev,
                                                            int                device,
                                                            void *             ptr,
                                                            size_t             size,
                                                            size_t             max_tensor_size);

// true when buft is the host-pointer buffer type of this device
bool ggml_sycl_ext_zc_is_buft(ggml_backend_buffer_type_t buft, int device);

#endif  // GGML_EXT_SYCL_ZC
