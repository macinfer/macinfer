// The tokens of a prefill pass, grouped by expert (design doc: Kernels, "MXFP4 expert
// matmul"; milestone 7; ADR-030).
//
// In a pass of T tokens, the router of a layer picks k experts for each token. A prefill
// multiplies each expert's weights once, with the rows of all the tokens that picked it:
// one matmul per expert. So the T x k choices are laid out as rows grouped by expert.
//
//   groups  the experts that the pass picked, in order of expert id. Group g holds rows
//           first .. first + count - 1.
//   tokens  for each grouped row, the token that it comes from. Inside a group the tokens
//           are in increasing order.
//   rows    for choice r of token t, at index t * k + r, its grouped row. The sum of a
//           token's k expert outputs reads them in the router's order r = 0, 1, ..., so the
//           result does not depend on the order of the groups.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"

namespace macinfer::experts {

struct ExpertGroup {
    int expert = 0;
    std::uint32_t first = 0; // the group's first row
    std::uint32_t count = 0; // its rows, one per token that picked the expert
};

struct TokenGroups {
    std::vector<ExpertGroup> groups;
    std::vector<std::uint32_t> tokens; // [T * k]
    std::vector<std::uint32_t> rows;   // [T * k]
};

// ids holds the k experts of each token: [T][k]. Fails when an id is outside
// [0, num_experts) or when ids.size() is not a multiple of k.
Result<TokenGroups> group_tokens(std::span<const std::int32_t> ids, std::size_t k, int num_experts);

} // namespace macinfer::experts
