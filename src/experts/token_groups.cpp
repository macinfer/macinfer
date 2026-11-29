#include "experts/token_groups.hpp"

namespace macinfer::experts {

Result<TokenGroups> group_tokens(std::span<const std::int32_t> ids, std::size_t k,
                                 int num_experts) {
    if (k == 0 || ids.size() % k != 0) {
        return fail(ErrorCode::InvalidArgument, "{} expert ids do not split into tokens of {} each",
                    ids.size(), k);
    }
    // A counting sort: count the rows of each expert, give each group its first row, then
    // place the choices token by token, so the tokens of a group stay in increasing order.
    std::vector<std::uint32_t> count(static_cast<std::size_t>(num_experts), 0);
    for (const std::int32_t id : ids) {
        if (id < 0 || id >= num_experts) {
            return fail(ErrorCode::InvalidArgument, "expert id {} is outside the {} experts", id,
                        num_experts);
        }
        ++count[static_cast<std::size_t>(id)];
    }
    TokenGroups result;
    std::vector<std::uint32_t> next(count.size(), 0);
    std::uint32_t first = 0;
    for (std::size_t e = 0; e < count.size(); ++e) {
        if (count[e] > 0) {
            result.groups.push_back(
                {.expert = static_cast<int>(e), .first = first, .count = count[e]});
        }
        next[e] = first;
        first += count[e];
    }
    result.tokens.resize(ids.size());
    result.rows.resize(ids.size());
    for (std::size_t choice = 0; choice < ids.size(); ++choice) {
        const auto row = next[static_cast<std::size_t>(ids[choice])]++;
        result.tokens[row] = static_cast<std::uint32_t>(choice / k);
        result.rows[choice] = row;
    }
    return result;
}

} // namespace macinfer::experts
