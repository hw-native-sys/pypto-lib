#pragma once
#include <stdint.h>

// The calling thread owns this rank's current ACL context. peer_windows
// contains imported addresses in logical owner order. All ranks must retire
// slab uploads before any device lookup may consume the published addresses.
// A null slab path requires the safetensors path and disables raw-file fallback.
extern "C" int dsv41_upload_engram_ipc(const char *slab_path, uint32_t rank, const uint64_t *peer_windows,
                                     uint64_t window_bytes, uint64_t offset, uint64_t device_bases);
