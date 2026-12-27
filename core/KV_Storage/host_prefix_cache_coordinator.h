#ifndef HOST_PREFIX_CACHE_COORDINATOR_H_
#define HOST_PREFIX_CACHE_COORDINATOR_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace batchgen::kv {

using PrefixDigest = std::array<std::uint64_t, 4>;

enum class HostKVGroupSemantic : std::uint32_t {
    kFullKV = 0,
    kMlaCompressedKV = 1,
    kSwaKV = 2,
    kCompressedRatioKV = 3,
};

struct HostKVGroupSpec {
    std::uint32_t group_id = 0;
    HostKVGroupSemantic semantic = HostKVGroupSemantic::kFullKV;
    bool required_for_reuse = true;
    std::uint32_t raw_page_tokens = 0;
    std::uint32_t compression_ratio = 1;
};

struct HostPageHandle {
    std::uint32_t page_id = 0;
};

struct GroupCommitPages {
    std::uint32_t group_id = 0;
    std::vector<HostPageHandle> pages;
};

struct GroupPageRequirement {
    std::uint32_t group_id = 0;
    std::uint32_t min_pages = 0;
};

struct GroupMaterializationSpan {
    std::uint32_t group_id = 0;
    std::uint32_t raw_end_token = 0;
    std::vector<HostPageHandle> pages;
};

struct PrefixLookupResult {
    std::uint64_t attachment_handle = 0;
    std::uint32_t common_cached_tokens = 0;
    std::vector<GroupMaterializationSpan> materialization_spans;
    std::uint64_t miss_reason_mask = 0;
};

struct PrefixCommitResult {
    std::uint32_t committed_tokens = 0;
    std::uint32_t inserted_nodes = 0;
    std::uint32_t existing_nodes = 0;
    std::uint64_t active_attachment_handle = 0;
    std::vector<GroupCommitPages> inserted_group_pages;
};

struct PrefixEvictionResult {
    std::uint32_t evicted_nodes = 0;
    std::uint32_t protected_nodes = 0;
    std::uint32_t freed_group_entries = 0;
    std::uint32_t freed_page_handles = 0;
    std::vector<GroupCommitPages> evicted_group_pages;
};

struct HostPrefixCacheStats {
    std::uint32_t resident_nodes = 0;
    std::uint32_t active_attachments = 0;
    std::uint32_t pending_load_entries = 0;
    std::uint32_t pending_load_refs = 0;
    std::uint32_t used_group_entries = 0;
    std::uint32_t used_page_handles = 0;
    std::uint64_t lookup_hits = 0;
    std::uint64_t lookup_misses = 0;
    std::uint64_t evicted_nodes = 0;
    std::uint64_t eviction_protected_skips = 0;
};

struct HostPrefixCacheConfig {
    // Diagnostic label only; the region is an anonymous memfd. Attachers
    // reach it through /proc/<memfd_creator_pid>/fd/<memfd_fd>.
    std::string shm_name;
    int memfd_creator_pid = -1;
    int memfd_fd = -1;
    std::vector<HostKVGroupSpec> group_specs;
    std::uint32_t hash_block_tokens = 0;
    std::uint32_t max_nodes = 0;
    std::uint32_t max_group_entries = 0;
    std::uint32_t max_page_handles = 0;
    std::uint32_t max_attachments = 0;
};

std::string ToString(const HostKVGroupSpec& spec);
std::string ToString(const HostPrefixCacheStats& stats);
std::vector<std::pair<std::uint32_t, PrefixDigest>> BuildPrefixHashChain(
    PrefixDigest namespace_digest, const std::vector<std::int64_t>& token_ids,
    std::uint32_t block_tokens);

class HostPrefixCacheCoordinator {
   public:
    explicit HostPrefixCacheCoordinator(HostPrefixCacheConfig config);
    // The owner's anonymous region fd, published to attaching workers.
    int memfd_fd() const;
    HostPrefixCacheCoordinator(const HostPrefixCacheCoordinator&) = delete;
    HostPrefixCacheCoordinator& operator=(const HostPrefixCacheCoordinator&) =
        delete;
    HostPrefixCacheCoordinator(HostPrefixCacheCoordinator&&) = delete;
    HostPrefixCacheCoordinator& operator=(HostPrefixCacheCoordinator&&) =
        delete;
    ~HostPrefixCacheCoordinator();

    void Initialize(bool create_region);

    // Cohort-boundary metadata reset on the existing memfd. Precondition: no
    // worker is attached. Clears local attachments, zeroes metadata regions,
    // restores header/group specs with releasable_pages=0, and re-initializes
    // header->mutex via InitProcessSharedRobustMutex to unconditionally heal
    // EOWNERDEAD / ENOTRECOVERABLE.
    void Reset();

    PrefixCommitResult CommitPrefixPages(
        PrefixDigest namespace_digest,
        const std::vector<std::int64_t>& token_ids, std::uint32_t commit_tokens,
        const std::vector<GroupCommitPages>& group_pages,
        bool protect_active = false);

    PrefixCommitResult CommitPrefixPagesSpan(
        PrefixDigest namespace_digest, const std::int64_t* token_ids,
        std::size_t token_count, std::uint32_t commit_tokens,
        const std::vector<GroupCommitPages>& group_pages,
        bool protect_active = false);

    PrefixCommitResult CommitPrefixPagesSpan(
        PrefixDigest namespace_digest, const std::int32_t* token_ids,
        std::size_t token_count, std::uint32_t commit_tokens,
        const std::vector<GroupCommitPages>& group_pages,
        bool protect_active = false);

    PrefixCommitResult CommitPrefixPagesFromAttachmentSpan(
        PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
        const std::int64_t* suffix_token_ids, std::size_t suffix_token_count,
        std::uint32_t total_commit_tokens,
        const std::vector<GroupCommitPages>& suffix_group_pages,
        bool protect_active = false);

    PrefixCommitResult CommitPrefixPagesFromAttachmentSpan(
        PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
        const std::int32_t* suffix_token_ids, std::size_t suffix_token_count,
        std::uint32_t total_commit_tokens,
        const std::vector<GroupCommitPages>& suffix_group_pages,
        bool protect_active = false);

    PrefixLookupResult LookupAndAttach(
        PrefixDigest namespace_digest,
        const std::vector<std::int64_t>& token_ids);

    PrefixLookupResult LookupAndAttachSpan(
        PrefixDigest namespace_digest, const std::int64_t* token_ids,
        std::size_t token_count, bool include_spans = true);

    PrefixLookupResult LookupAndAttachSpan(
        PrefixDigest namespace_digest, const std::int32_t* token_ids,
        std::size_t token_count, bool include_spans = true);

    PrefixLookupResult EstimateLookup(
        PrefixDigest namespace_digest,
        const std::vector<std::int64_t>& token_ids);

    PrefixLookupResult EstimateLookupSpan(
        PrefixDigest namespace_digest, const std::int64_t* token_ids,
        std::size_t token_count);

    PrefixLookupResult EstimateLookupSpan(
        PrefixDigest namespace_digest, const std::int32_t* token_ids,
        std::size_t token_count);

    std::uint64_t CloneAttachment(std::uint64_t attachment_handle);
    std::uint32_t AttachmentEndToken(std::uint64_t attachment_handle) const;

    void ReleaseAttachment(std::uint64_t attachment_handle);

    void BeginAttachmentLoad(std::uint64_t attachment_handle);
    void EndAttachmentLoad(std::uint64_t attachment_handle);

    PrefixEvictionResult EvictUntilFree(std::uint32_t min_free_nodes,
                                        std::uint32_t min_free_group_entries,
                                        std::uint32_t min_free_page_handles,
                                        std::uint32_t max_scan_nodes);
    PrefixEvictionResult EvictUntilReleasablePages(
        const std::vector<GroupPageRequirement>& requirements,
        std::uint32_t max_scan_nodes);

    PrefixEvictionResult ClearUnprotected();
    PrefixEvictionResult ClearNamespace(PrefixDigest namespace_digest);

    // Pages an eviction of every unprotected node would actually free for
    // `group_id` right now: same resident/unprotected predicate as the
    // reclaim, each physical page counted once, no mutation.
    std::uint64_t CountReleasablePages(std::uint32_t group_id) const;

    HostPrefixCacheStats GetStats() const;

    std::uint32_t hash_block_tokens() const { return hash_block_tokens_; }
    std::uint32_t commit_boundary_tokens() const {
        return commit_boundary_tokens_;
    }
    const HostPrefixCacheConfig& config() const { return config_; }

   private:
    struct SharedState;

    HostPrefixCacheConfig config_;
    std::uint32_t hash_block_tokens_ = 0;
    std::uint32_t commit_boundary_tokens_ = 0;
    SharedState* state_ = nullptr;
};

}  // namespace batchgen::kv

#endif  // HOST_PREFIX_CACHE_COORDINATOR_H_
