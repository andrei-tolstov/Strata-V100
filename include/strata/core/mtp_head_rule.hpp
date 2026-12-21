// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer.
//
// --mtp-q4 head|all rewrites the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes).
// When the main head is IQ4_XS (n_embd / 256 * 136 bytes = 1,360 B vs Q4_0's 1,440 B at n_embd=2560),
// sizing the subset buffer by head->row_bytes() alone under-allocates and overflows on upload.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// The bytes a subset row needs: the head's own row, or the Q4_0 row when --mtp-q4 rewrites the subset
/// (and n_embd is a multiple of 32), whichever is wider.
inline int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    const int64_t q4_row = (q4_head && n_embd > 0 && n_embd % 32 == 0) ? (n_embd / 32) * 18 : 0;
    return std::max(head_row_bytes, q4_row);
}

}  // namespace strata::core
