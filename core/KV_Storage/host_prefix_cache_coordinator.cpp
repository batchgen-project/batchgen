#include "host_prefix_cache_coordinator.h"

#include "shared_memory_utils.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace batchgen::kv {

namespace {

constexpr std::uint64_t kPrefixCacheMagic = 0x484f535450434348ULL;
constexpr std::uint32_t kPrefixCacheAbiVersion = 6;
constexpr std::uint32_t kInvalidNodeIndex = UINT32_MAX;
constexpr std::uint32_t kNodeIndexRebuildMinTombstones = 1024;
constexpr std::uint32_t kPageRefRebuildMinTombstones = 1024;
constexpr std::uint32_t kArenaCompactMinDeadGroupEntries = 1024;
constexpr std::uint32_t kArenaCompactMinDeadPageHandles = 4096;

enum class EntryState : std::uint32_t {
    kEmpty = 0,
    kResident = 1,
    kTombstone = 2,
};

enum class IndexSlotState : std::uint32_t {
    kEmpty = 0,
    kResident = 1,
    kTombstone = 2,
};

struct SharedHeader {
    std::atomic<std::uint32_t> init_state{
        static_cast<std::uint32_t>(SharedMemoryInitState::kUninitialized)};
    std::uint64_t magic = kPrefixCacheMagic;
    std::uint32_t abi_version = kPrefixCacheAbiVersion;
    std::uint64_t create_time_ns = 0;

    std::uint32_t group_count = 0;
    std::uint32_t hash_block_tokens = 0;
    std::uint32_t commit_boundary_tokens = 0;
    std::uint32_t max_nodes = 0;
    std::uint32_t max_node_index_slots = 0;
    std::uint32_t max_page_ref_slots = 0;
    std::uint32_t max_group_entries = 0;
    std::uint32_t max_page_handles = 0;

    // All allocator and accounting fields are protected by mutex. Node
    // indices stay stable across arena compaction and index rebuilds.
    std::uint32_t next_unused_node = 0;
    std::uint32_t free_node_head = kInvalidNodeIndex;
    std::uint32_t resident_nodes = 0;
    std::uint32_t resident_groups = 0;
    std::uint32_t resident_handles = 0;
    std::uint32_t node_tombstones = 0;
    std::uint32_t page_tombstones = 0;
    std::uint32_t pending_entries = 0;
    std::uint32_t pending_refs = 0;
    std::atomic<std::uint32_t> next_group_entry{0};
    std::atomic<std::uint32_t> next_page_handle{0};
    std::atomic<std::uint64_t> global_epoch{0};
    std::atomic<std::uint64_t> lookup_hits{0};
    std::atomic<std::uint64_t> lookup_misses{0};
    std::atomic<std::uint64_t> evicted_nodes{0};
    std::atomic<std::uint64_t> eviction_protected_skips{0};
    pthread_mutex_t mutex{};
};

struct SharedGroupSpec {
    std::uint32_t group_id = 0;
    std::uint32_t semantic = 0;
    std::uint32_t required_for_reuse = 0;
    std::uint32_t raw_page_tokens = 0;
    std::uint32_t compression_ratio = 1;
    std::uint32_t releasable_pages = 0;
};

struct SharedPrefixNode {
    std::uint32_t state = static_cast<std::uint32_t>(EntryState::kEmpty);
    std::uint32_t next_free = kInvalidNodeIndex;
    PrefixDigest namespace_digest{};
    PrefixDigest digest{};
    std::uint32_t raw_start_token = 0;
    std::uint32_t raw_end_token = 0;
    std::uint32_t first_group_entry = 0;
    std::uint32_t group_entry_count = 0;
    std::uint64_t last_access_epoch = 0;
};

struct SharedNodeIndexSlot {
    std::uint32_t state = static_cast<std::uint32_t>(IndexSlotState::kEmpty);
    std::uint32_t node_index = 0;
    PrefixDigest digest{};
};

struct SharedGroupEntry {
    std::uint32_t state = static_cast<std::uint32_t>(EntryState::kEmpty);
    std::uint32_t group_id = 0;
    std::uint32_t raw_start_token = 0;
    std::uint32_t raw_end_token = 0;
    std::uint32_t first_page_handle = 0;
    std::uint32_t page_handle_count = 0;
    std::atomic<std::uint32_t> active_ref_count{0};
    std::atomic<std::uint32_t> pending_load_count{0};
};

struct SharedPageHandle {
    std::uint32_t page_id = 0;
};

struct SharedPageRefSlot {
    std::uint32_t state = static_cast<std::uint32_t>(IndexSlotState::kEmpty);
    std::uint32_t group_id = 0;
    std::uint32_t page_id = 0;
    std::uint32_t ref_count = 0;
    std::uint32_t protected_refs = 0;
};

static_assert(std::is_trivially_copyable_v<SharedHeader>);
static_assert(std::is_trivially_copyable_v<SharedPrefixNode>);
static_assert(std::is_trivially_copyable_v<SharedPageRefSlot>);
static_assert(std::is_trivially_copyable_v<SharedGroupSpec>);

std::uint64_t NowNs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

std::uint64_t SplitMix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::uint32_t NextPowerOfTwo(std::uint32_t value) {
    if (value <= 1) {
        return 1;
    }
    --value;
    value |= value >> 1;
    value |= value >> 2;
    value |= value >> 4;
    value |= value >> 8;
    value |= value >> 16;
    return value + 1;
}

std::uint64_t DigestHash(const PrefixDigest& digest) {
    std::uint64_t value = 0x9e3779b97f4a7c15ULL;
    for (std::size_t lane = 0; lane < digest.size(); ++lane) {
        value ^= SplitMix64(digest[lane] + lane);
    }
    return SplitMix64(value);
}

std::uint64_t PageRefHash(std::uint32_t group_id, std::uint32_t page_id) {
    return SplitMix64((static_cast<std::uint64_t>(group_id) << 32) |
                      static_cast<std::uint64_t>(page_id));
}

template <typename TokenT>
PrefixDigest HashPrefixBlock(PrefixDigest namespace_digest,
                             PrefixDigest parent_digest, const TokenT* tokens,
                             std::uint32_t token_count) {
    PrefixDigest state{
        0x243f6a8885a308d3ULL,
        0x13198a2e03707344ULL,
        0xa4093822299f31d0ULL,
        0x082efa98ec4e6c89ULL,
    };
    for (std::size_t lane = 0; lane < state.size(); ++lane) {
        state[lane] ^= SplitMix64(namespace_digest[lane]);
        state[lane] ^= SplitMix64(parent_digest[lane] + lane);
    }
    for (std::uint32_t idx = 0; idx < token_count; ++idx) {
        const auto token =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(tokens[idx]));
        const std::size_t lane = idx % state.size();
        state[lane] = SplitMix64(state[lane] ^ token ^
                                 (static_cast<std::uint64_t>(idx) << 32));
        state[(lane + 1) % state.size()] ^= state[lane];
    }
    for (std::size_t lane = 0; lane < state.size(); ++lane) {
        state[lane] = SplitMix64(state[lane] ^ token_count ^ lane);
    }
    return state;
}

template <typename TokenT>
std::vector<std::pair<std::uint32_t, PrefixDigest>> BuildPrefixHashChainSpan(
    PrefixDigest namespace_digest, PrefixDigest parent_digest,
    std::uint32_t start_token, const TokenT* token_ids,
    std::size_t token_count, std::uint32_t block_tokens) {
    if (block_tokens == 0) {
        throw std::invalid_argument("block_tokens must be > 0");
    }
    std::vector<std::pair<std::uint32_t, PrefixDigest>> chain;
    const std::uint32_t full_tokens =
        static_cast<std::uint32_t>(token_count) -
        (static_cast<std::uint32_t>(token_count) % block_tokens);
    chain.reserve(full_tokens / block_tokens);
    for (std::uint32_t rel = 0; rel < full_tokens; rel += block_tokens) {
        parent_digest = HashPrefixBlock(namespace_digest, parent_digest,
                                        token_ids + rel, block_tokens);
        chain.emplace_back(start_token + rel + block_tokens, parent_digest);
    }
    return chain;
}

bool DigestEquals(const PrefixDigest& lhs, const PrefixDigest& rhs) {
    return lhs == rhs;
}

void ResetGroupEntry(SharedGroupEntry& entry) {
    entry.state = static_cast<std::uint32_t>(EntryState::kEmpty);
    entry.group_id = 0;
    entry.raw_start_token = 0;
    entry.raw_end_token = 0;
    entry.first_page_handle = 0;
    entry.page_handle_count = 0;
    entry.active_ref_count.store(0, std::memory_order_relaxed);
    entry.pending_load_count.store(0, std::memory_order_relaxed);
}

std::uint32_t Gcd(std::uint32_t lhs, std::uint32_t rhs) {
    return static_cast<std::uint32_t>(std::gcd(lhs, rhs));
}

std::uint32_t Lcm(std::uint32_t lhs, std::uint32_t rhs) {
    if (lhs == 0 || rhs == 0) {
        return 0;
    }
    return static_cast<std::uint32_t>(std::lcm(lhs, rhs));
}

std::map<std::uint32_t, std::uint32_t> NormalizePageRequirements(
    const std::vector<GroupPageRequirement>& requirements) {
    std::map<std::uint32_t, std::uint32_t> result;
    for (const GroupPageRequirement& requirement : requirements) {
        if (requirement.min_pages == 0) {
            continue;
        }
        result[requirement.group_id] += requirement.min_pages;
    }
    return result;
}

bool HasEnoughReleasablePages(
    const PrefixEvictionResult& result,
    const std::map<std::uint32_t, std::uint32_t>& requirements) {
    if (requirements.empty()) {
        return true;
    }
    std::map<std::uint32_t, std::uint32_t> released_by_group;
    for (const GroupCommitPages& group_pages : result.evicted_group_pages) {
        released_by_group[group_pages.group_id] +=
            static_cast<std::uint32_t>(group_pages.pages.size());
    }
    for (const auto& [group_id, min_pages] : requirements) {
        const auto iter = released_by_group.find(group_id);
        const std::uint32_t released =
            iter == released_by_group.end() ? 0 : iter->second;
        if (released < min_pages) {
            return false;
        }
    }
    return true;
}

void ValidateGroupSpec(const HostKVGroupSpec& spec) {
    if (spec.raw_page_tokens == 0) {
        throw std::invalid_argument(
            "HostKVGroupSpec.raw_page_tokens must be > 0");
    }
    if (spec.compression_ratio == 0) {
        throw std::invalid_argument(
            "HostKVGroupSpec.compression_ratio must be > 0");
    }
}

std::uint32_t ComputeHashBlockTokens(
    const std::vector<HostKVGroupSpec>& group_specs) {
    std::uint32_t result = 0;
    for (const auto& spec : group_specs) {
        if (!spec.required_for_reuse) {
            continue;
        }
        result = result == 0 ? spec.raw_page_tokens
                             : Gcd(result, spec.raw_page_tokens);
    }
    return result;
}

std::uint32_t ComputeCommitBoundaryTokens(
    const std::vector<HostKVGroupSpec>& group_specs) {
    std::uint32_t result = 1;
    bool has_required_group = false;
    for (const auto& spec : group_specs) {
        if (!spec.required_for_reuse) {
            continue;
        }
        has_required_group = true;
        result = Lcm(result, spec.raw_page_tokens);
    }
    return has_required_group ? result : 0;
}

}  // namespace

std::string ToString(const HostKVGroupSpec& spec) {
    std::ostringstream oss;
    oss << "HostKVGroupSpec(group_id=" << spec.group_id
        << ", semantic=" << static_cast<std::uint32_t>(spec.semantic)
        << ", required_for_reuse=" << spec.required_for_reuse
        << ", raw_page_tokens=" << spec.raw_page_tokens
        << ", compression_ratio=" << spec.compression_ratio << ")";
    return oss.str();
}

std::string ToString(const HostPrefixCacheStats& stats) {
    std::ostringstream oss;
    oss << "HostPrefixCacheStats(resident_nodes=" << stats.resident_nodes
        << ", active_attachments=" << stats.active_attachments
        << ", pending_load_entries=" << stats.pending_load_entries
        << ", pending_load_refs=" << stats.pending_load_refs
        << ", used_group_entries=" << stats.used_group_entries
        << ", used_page_handles=" << stats.used_page_handles
        << ", lookup_hits=" << stats.lookup_hits
        << ", lookup_misses=" << stats.lookup_misses
        << ", evicted_nodes=" << stats.evicted_nodes
        << ", eviction_protected_skips=" << stats.eviction_protected_skips
        << ")";
    return oss.str();
}

std::vector<std::pair<std::uint32_t, PrefixDigest>> BuildPrefixHashChain(
    PrefixDigest namespace_digest, const std::vector<std::int64_t>& token_ids,
    std::uint32_t block_tokens) {
    if (block_tokens == 0) {
        throw std::invalid_argument("block_tokens must be > 0");
    }
    std::vector<std::pair<std::uint32_t, PrefixDigest>> chain;
    const std::uint32_t full_tokens =
        static_cast<std::uint32_t>(token_ids.size()) -
        (static_cast<std::uint32_t>(token_ids.size()) % block_tokens);
    chain.reserve(full_tokens / block_tokens);
    PrefixDigest parent_digest{};
    for (std::uint32_t start = 0; start < full_tokens; start += block_tokens) {
        parent_digest = HashPrefixBlock(namespace_digest, parent_digest,
                                        token_ids.data() + start, block_tokens);
        chain.emplace_back(start + block_tokens, parent_digest);
    }
    return chain;
}

struct HostPrefixCacheCoordinator::SharedState {
    struct LocalAttachment {
        std::vector<std::uint32_t> node_indices;
        std::uint32_t pending_load_count = 0;
        bool release_requested = false;
    };
    struct ArenaUsage {
        std::uint32_t group_entries = 0;
        std::uint32_t page_handles = 0;
    };

    explicit SharedState(HostPrefixCacheConfig cfg,
                         std::uint32_t hash_block_tokens,
                         std::uint32_t commit_boundary_tokens)
        : config(std::move(cfg)),
          hash_block_tokens(hash_block_tokens),
          commit_boundary_tokens(commit_boundary_tokens) {
        ComputeOffsets();
    }

    void Initialize(bool create_region);
    template <typename TokenT>
    PrefixCommitResult CommitPrefixPagesSpan(
        PrefixDigest namespace_digest, const TokenT* token_ids,
        std::size_t token_count, std::uint32_t commit_tokens,
        const std::vector<GroupCommitPages>& group_pages,
        bool protect_active);
    template <typename TokenT>
    PrefixCommitResult CommitPrefixPagesFromAttachmentSpan(
        PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
        const TokenT* suffix_token_ids, std::size_t suffix_token_count,
        std::uint32_t total_commit_tokens,
        const std::vector<GroupCommitPages>& suffix_group_pages,
        bool protect_active);
    template <typename TokenT>
    PrefixLookupResult LookupAndAttachSpan(
        PrefixDigest namespace_digest, const TokenT* token_ids,
        std::size_t token_count, bool include_spans);
    template <typename TokenT>
    PrefixLookupResult EstimateLookupSpan(
        PrefixDigest namespace_digest, const TokenT* token_ids,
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
    std::uint64_t CountReleasablePages(std::uint32_t group_id) const;
    HostPrefixCacheStats GetStats() const;
    void Reset();

    HostPrefixCacheConfig config;
    std::uint32_t hash_block_tokens = 0;
    std::uint32_t commit_boundary_tokens = 0;

    int shm_fd = -1;
    std::size_t total_bytes = 0;
    std::byte* mapping = nullptr;
    SharedHeader* header = nullptr;
    SharedGroupSpec* group_specs = nullptr;
    SharedPrefixNode* nodes = nullptr;
    SharedNodeIndexSlot* node_index_slots = nullptr;
    SharedPageRefSlot* page_ref_slots = nullptr;
    SharedGroupEntry* group_entries = nullptr;
    SharedPageHandle* page_handles = nullptr;

    std::size_t header_offset = 0;
    std::size_t group_spec_offset = 0;
    std::size_t node_offset = 0;
    std::size_t node_index_offset = 0;
    std::size_t page_ref_offset = 0;
    std::size_t group_entry_offset = 0;
    std::size_t page_handle_offset = 0;
    std::size_t total_bytes_unaligned = 0;

   private:
    mutable std::mutex local_attachment_mutex;
    std::unordered_map<std::uint64_t, LocalAttachment> local_attachments;
    std::uint64_t next_local_attachment_handle = 1;

    void ComputeOffsets();
    void MapPointers();
    void ConstructSharedState();
    void WaitForInitialization() const;
    void ValidateSharedState() const;
    std::optional<std::uint32_t> FindNodeLocked(
        const PrefixDigest& digest) const;
    std::uint32_t AllocateNodeLocked();
    bool NodeHasRequiredGroupsLocked(const SharedPrefixNode& node) const;
    std::vector<GroupMaterializationSpan> BuildMaterializationSpansLocked(
        const std::vector<std::uint32_t>& node_indices) const;
    std::uint64_t AttachNodesLocked(
        const std::vector<std::uint32_t>& node_indices);
    std::uint32_t CountFreeNodeSlotsLocked() const;
    bool NodeIsProtectedLocked(const SharedPrefixNode& node) const;
    void IncrementActiveRefsLocked(
        const std::vector<std::uint32_t>& node_indices);
    void DecrementActiveRefsLocked(
        const std::vector<std::uint32_t>& node_indices);
    void UpdateLoadRefsLocked(const std::vector<std::uint32_t>& node_indices,
                              int delta);
    void EvictNodeLocked(SharedPrefixNode* node, PrefixEvictionResult* result);
    void AppendEvictedPagesLocked(const SharedPrefixNode& node,
                                  PrefixEvictionResult* result);
    void CompactArenasLocked();
    std::uint32_t MaxNodeIndexSlots() const;
    std::optional<std::uint32_t> FindNodeIndexSlotLocked(
        const PrefixDigest& digest) const;
    void InsertNodeIndexLocked(const PrefixDigest& digest,
                               std::uint32_t node_index);
    void RemoveNodeIndexLocked(const PrefixDigest& digest);
    void RebuildNodeIndexLocked();
    std::uint32_t MaxPageRefSlots() const;
    std::optional<std::uint32_t> FindPageRefSlotLocked(
        std::uint32_t group_id, std::uint32_t page_id) const;
    SharedPageRefSlot& InsertOrGetPageRefSlotLocked(std::uint32_t group_id,
                                                    std::uint32_t page_id);
    void IncrementPageRefLocked(std::uint32_t group_id, std::uint32_t page_id);
    SharedGroupSpec& GroupLocked(std::uint32_t group_id) const;
    void ProtectPagesLocked(const SharedGroupEntry& entry, bool protect);
    bool DecrementPageRefLocked(std::uint32_t group_id, std::uint32_t page_id);
    void RebuildPageRefIndexLocked();
    void RebuildPageRefIndexIfNeededLocked();
    ArenaUsage ResidentArenaUsageLocked() const;
    bool TailArenaCapacityEnoughLocked(std::uint32_t min_group_entries,
                                       std::uint32_t min_page_handles) const;
    bool CompactedArenaCapacityEnoughLocked(
        std::uint32_t min_group_entries,
        std::uint32_t min_page_handles) const;
    void CompactArenasForCapacityLocked(std::uint32_t min_group_entries,
                                        std::uint32_t min_page_handles);
    void CompactArenasAfterEvictionIfUsefulLocked(
        std::uint32_t min_group_entries, std::uint32_t min_page_handles);
    void RebuildNodeIndexIfNeededLocked();
};

void HostPrefixCacheCoordinator::SharedState::ComputeOffsets() {
    std::size_t offset = 0;
    offset = AlignUp(offset, alignof(SharedHeader));
    header_offset = offset;
    offset += sizeof(SharedHeader);

    offset = AlignUp(offset, alignof(SharedGroupSpec));
    group_spec_offset = offset;
    offset += sizeof(SharedGroupSpec) * config.group_specs.size();

    offset = AlignUp(offset, alignof(SharedPrefixNode));
    node_offset = offset;
    offset += sizeof(SharedPrefixNode) * config.max_nodes;

    offset = AlignUp(offset, alignof(SharedNodeIndexSlot));
    node_index_offset = offset;
    offset += sizeof(SharedNodeIndexSlot) * MaxNodeIndexSlots();

    offset = AlignUp(offset, alignof(SharedPageRefSlot));
    page_ref_offset = offset;
    offset += sizeof(SharedPageRefSlot) * MaxPageRefSlots();

    offset = AlignUp(offset, alignof(SharedGroupEntry));
    group_entry_offset = offset;
    offset += sizeof(SharedGroupEntry) * config.max_group_entries;

    offset = AlignUp(offset, alignof(SharedPageHandle));
    page_handle_offset = offset;
    offset += sizeof(SharedPageHandle) * config.max_page_handles;

    total_bytes_unaligned = offset;
}

void HostPrefixCacheCoordinator::SharedState::MapPointers() {
    header = reinterpret_cast<SharedHeader*>(mapping + header_offset);
    group_specs =
        reinterpret_cast<SharedGroupSpec*>(mapping + group_spec_offset);
    nodes = reinterpret_cast<SharedPrefixNode*>(mapping + node_offset);
    node_index_slots = reinterpret_cast<SharedNodeIndexSlot*>(
        mapping + node_index_offset);
    page_ref_slots =
        reinterpret_cast<SharedPageRefSlot*>(mapping + page_ref_offset);
    group_entries =
        reinterpret_cast<SharedGroupEntry*>(mapping + group_entry_offset);
    page_handles =
        reinterpret_cast<SharedPageHandle*>(mapping + page_handle_offset);
}

void HostPrefixCacheCoordinator::SharedState::ConstructSharedState() {
    std::memset(mapping, 0, total_bytes);
    MapPointers();
    new (header) SharedHeader{};
    header->create_time_ns = NowNs();
    header->group_count = static_cast<std::uint32_t>(config.group_specs.size());
    header->hash_block_tokens = hash_block_tokens;
    header->commit_boundary_tokens = commit_boundary_tokens;
    header->max_nodes = config.max_nodes;
    header->max_node_index_slots = MaxNodeIndexSlots();
    header->max_page_ref_slots = MaxPageRefSlots();
    header->max_group_entries = config.max_group_entries;
    header->max_page_handles = config.max_page_handles;
    header->next_group_entry.store(0, std::memory_order_relaxed);
    header->next_page_handle.store(0, std::memory_order_relaxed);
    header->global_epoch.store(0, std::memory_order_relaxed);
    header->lookup_hits.store(0, std::memory_order_relaxed);
    header->lookup_misses.store(0, std::memory_order_relaxed);
    header->evicted_nodes.store(0, std::memory_order_relaxed);
    header->eviction_protected_skips.store(0, std::memory_order_relaxed);

    for (std::size_t i = 0; i < config.group_specs.size(); ++i) {
        const HostKVGroupSpec& spec = config.group_specs[i];
        group_specs[i].group_id = spec.group_id;
        group_specs[i].semantic = static_cast<std::uint32_t>(spec.semantic);
        group_specs[i].required_for_reuse = spec.required_for_reuse ? 1 : 0;
        group_specs[i].raw_page_tokens = spec.raw_page_tokens;
        group_specs[i].releasable_pages = 0;
        group_specs[i].compression_ratio = spec.compression_ratio;
    }

    InitProcessSharedRobustMutex(&header->mutex, "pthread_mutex_init failed");
    header->init_state.store(
        static_cast<std::uint32_t>(SharedMemoryInitState::kReady),
        std::memory_order_release);
}

void HostPrefixCacheCoordinator::SharedState::WaitForInitialization() const {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto state = static_cast<SharedMemoryInitState>(
            header->init_state.load(std::memory_order_acquire));
        if (state == SharedMemoryInitState::kReady) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error(
        "Timed out waiting for host prefix cache initialization");
}

void HostPrefixCacheCoordinator::SharedState::ValidateSharedState() const {
    if (header->magic != kPrefixCacheMagic) {
        throw std::runtime_error(
            "Host prefix cache shared memory magic mismatch");
    }
    if (header->abi_version != kPrefixCacheAbiVersion) {
        throw std::runtime_error("Host prefix cache ABI version mismatch");
    }
    if (header->group_count != config.group_specs.size()) {
        throw std::runtime_error("Host prefix cache group count mismatch");
    }
    if (header->hash_block_tokens != hash_block_tokens ||
        header->commit_boundary_tokens != commit_boundary_tokens ||
        header->max_nodes != config.max_nodes ||
        header->max_node_index_slots != MaxNodeIndexSlots() ||
        header->max_page_ref_slots != MaxPageRefSlots() ||
        header->max_group_entries != config.max_group_entries ||
        header->max_page_handles != config.max_page_handles) {
        throw std::runtime_error("Host prefix cache config mismatch");
    }
    for (std::size_t i = 0; i < config.group_specs.size(); ++i) {
        const HostKVGroupSpec& expected = config.group_specs[i];
        const SharedGroupSpec& actual = group_specs[i];
        if (actual.group_id != expected.group_id ||
            actual.semantic != static_cast<std::uint32_t>(expected.semantic) ||
            actual.required_for_reuse !=
                (expected.required_for_reuse ? 1U : 0U) ||
            actual.raw_page_tokens != expected.raw_page_tokens ||
            actual.compression_ratio != expected.compression_ratio) {
            throw std::runtime_error("Host prefix cache group spec mismatch");
        }
    }
    ScopedPthreadMutexLock lock(&header->mutex);
    const auto head = header->free_node_head;
    if (header->next_unused_node > config.max_nodes ||
        header->resident_nodes > header->next_unused_node ||
        (head == kInvalidNodeIndex) !=
            (header->resident_nodes == header->next_unused_node) ||
        (head != kInvalidNodeIndex &&
         (head >= header->next_unused_node ||
          nodes[head].state !=
              static_cast<std::uint32_t>(EntryState::kTombstone))) ||
        header->next_group_entry > config.max_group_entries ||
        header->next_page_handle > config.max_page_handles ||
        header->resident_groups > header->next_group_entry ||
        header->resident_handles > header->next_page_handle ||
        header->pending_entries > header->resident_groups ||
        header->node_tombstones > MaxNodeIndexSlots() ||
        header->page_tombstones > MaxPageRefSlots()) {
        throw std::runtime_error("Invalid host prefix cache allocator state");
    }
}

void HostPrefixCacheCoordinator::SharedState::Reset() {
    if (mapping == nullptr || header == nullptr || total_bytes == 0) {
        throw std::runtime_error(
            "HostPrefixCacheCoordinator::Reset called before Initialize");
    }
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        local_attachments.clear();
        next_local_attachment_handle = 1;
    }
    header->init_state.store(
        static_cast<std::uint32_t>(SharedMemoryInitState::kInitializing),
        std::memory_order_relaxed);
    ConstructSharedState();
}

void HostPrefixCacheCoordinator::SharedState::Initialize(bool create_region) {
    const std::size_t page_size = SystemPageSize();
    total_bytes = AlignUp(total_bytes_unaligned, page_size);
    if (create_region) {
        // Anonymous region: the kernel reclaims it with the last mapping on
        // ANY exit, so no named object can leak. Workers attach through
        // /proc/<creator_pid>/fd/<fd>.
        shm_fd = static_cast<int>(
            syscall(SYS_memfd_create, "batchgen_prefix_cache", MFD_CLOEXEC));
        if (shm_fd == -1) {
            throw std::system_error(
                errno, std::generic_category(),
                "host prefix cache memfd_create failed");
        }
        if (ftruncate(shm_fd, static_cast<off_t>(total_bytes)) == -1) {
            const int err = errno;
            close(shm_fd);
            shm_fd = -1;
            throw std::system_error(err, std::generic_category(),
                                    "host prefix cache ftruncate failed");
        }
    } else {
        if (config.memfd_creator_pid <= 0 || config.memfd_fd < 0) {
            throw std::runtime_error(
                "host prefix cache attach requires a valid memfd_creator_pid "
                "and memfd_fd (got pid=" +
                std::to_string(config.memfd_creator_pid) +
                ", fd=" + std::to_string(config.memfd_fd) + ")");
        }
        const std::string proc_path =
            "/proc/" + std::to_string(config.memfd_creator_pid) + "/fd/" +
            std::to_string(config.memfd_fd);
        shm_fd = open(proc_path.c_str(), O_RDWR | O_CLOEXEC);
        if (shm_fd == -1) {
            throw std::system_error(
                errno, std::generic_category(),
                "host prefix cache memfd attach cannot open " + proc_path);
        }
        struct stat stat_buffer{};
        if (fstat(shm_fd, &stat_buffer) == -1) {
            const int err = errno;
            close(shm_fd);
            shm_fd = -1;
            throw std::system_error(err, std::generic_category(),
                                    "host prefix cache fstat failed");
        }
        if (static_cast<std::size_t>(stat_buffer.st_size) < total_bytes) {
            close(shm_fd);
            shm_fd = -1;
            throw std::runtime_error(
                "host prefix cache shared memory segment is too small");
        }
    }

    void* mapped = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED, shm_fd, 0);
    if (mapped == MAP_FAILED) {
        const int err = errno;
        close(shm_fd);
        shm_fd = -1;
        throw std::system_error(err, std::generic_category(),
                                "host prefix cache mmap failed");
    }
    mapping = static_cast<std::byte*>(mapped);
    MapPointers();

    if (create_region) {
        header->init_state.store(
            static_cast<std::uint32_t>(SharedMemoryInitState::kInitializing),
            std::memory_order_relaxed);
        ConstructSharedState();
    } else {
        WaitForInitialization();
        ValidateSharedState();
    }
}

std::uint32_t
HostPrefixCacheCoordinator::SharedState::MaxNodeIndexSlots() const {
    if (config.max_nodes == 0) {
        return 1;
    }
    return NextPowerOfTwo(config.max_nodes * 2);
}

std::optional<std::uint32_t>
HostPrefixCacheCoordinator::SharedState::FindNodeIndexSlotLocked(
    const PrefixDigest& digest) const {
    const std::uint32_t slot_count = MaxNodeIndexSlots();
    const std::uint32_t start =
        static_cast<std::uint32_t>(DigestHash(digest) & (slot_count - 1));
    for (std::uint32_t probe = 0; probe < slot_count; ++probe) {
        const std::uint32_t slot_index = (start + probe) & (slot_count - 1);
        const SharedNodeIndexSlot& slot = node_index_slots[slot_index];
        const auto state = static_cast<IndexSlotState>(slot.state);
        if (state == IndexSlotState::kEmpty) {
            return std::nullopt;
        }
        if (state == IndexSlotState::kResident &&
            DigestEquals(slot.digest, digest)) {
            return slot_index;
        }
    }
    return std::nullopt;
}

void HostPrefixCacheCoordinator::SharedState::InsertNodeIndexLocked(
    const PrefixDigest& digest, std::uint32_t node_index) {
    const std::uint32_t slot_count = MaxNodeIndexSlots();
    const std::uint32_t start =
        static_cast<std::uint32_t>(DigestHash(digest) & (slot_count - 1));
    std::optional<std::uint32_t> first_tombstone;
    for (std::uint32_t probe = 0; probe < slot_count; ++probe) {
        const std::uint32_t slot_index = (start + probe) & (slot_count - 1);
        SharedNodeIndexSlot& slot = node_index_slots[slot_index];
        const auto state = static_cast<IndexSlotState>(slot.state);
        if (state == IndexSlotState::kResident) {
            if (DigestEquals(slot.digest, digest)) {
                slot.node_index = node_index;
                return;
            }
            continue;
        }
        if (state == IndexSlotState::kTombstone) {
            if (!first_tombstone.has_value()) {
                first_tombstone = slot_index;
            }
            continue;
        }
        const std::uint32_t target =
            first_tombstone.has_value() ? first_tombstone.value() : slot_index;
        SharedNodeIndexSlot& target_slot = node_index_slots[target];
        if (first_tombstone) {
            --header->node_tombstones;
        }
        target_slot.state =
            static_cast<std::uint32_t>(IndexSlotState::kResident);
        target_slot.node_index = node_index;
        target_slot.digest = digest;
        return;
    }

    if (first_tombstone.has_value()) {
        SharedNodeIndexSlot& slot = node_index_slots[first_tombstone.value()];
        --header->node_tombstones;
        slot.state = static_cast<std::uint32_t>(IndexSlotState::kResident);
        slot.node_index = node_index;
        slot.digest = digest;
        return;
    }
    throw std::runtime_error("Host prefix cache node index table is full");
}

void HostPrefixCacheCoordinator::SharedState::RemoveNodeIndexLocked(
    const PrefixDigest& digest) {
    const auto slot_index = FindNodeIndexSlotLocked(digest);
    if (!slot_index.has_value()) {
        return;
    }
    SharedNodeIndexSlot& slot = node_index_slots[slot_index.value()];
    slot.state = static_cast<std::uint32_t>(IndexSlotState::kTombstone);
    ++header->node_tombstones;
    slot.node_index = 0;
    slot.digest = PrefixDigest{};
}

void HostPrefixCacheCoordinator::SharedState::RebuildNodeIndexLocked() {
    header->node_tombstones = 0;
    std::fill(node_index_slots, node_index_slots + MaxNodeIndexSlots(),
              SharedNodeIndexSlot{});
    for (std::uint32_t node_index = 0; node_index < header->next_unused_node;
         ++node_index) {
        const SharedPrefixNode& node = nodes[node_index];
        if (node.state == static_cast<std::uint32_t>(EntryState::kResident)) {
            InsertNodeIndexLocked(node.digest, node_index);
        }
    }
}

std::uint32_t
HostPrefixCacheCoordinator::SharedState::MaxPageRefSlots() const {
    if (config.max_page_handles == 0) {
        return 1;
    }
    return NextPowerOfTwo(config.max_page_handles * 2);
}

std::optional<std::uint32_t>
HostPrefixCacheCoordinator::SharedState::FindPageRefSlotLocked(
    std::uint32_t group_id, std::uint32_t page_id) const {
    const std::uint32_t slot_count = MaxPageRefSlots();
    const std::uint32_t start =
        static_cast<std::uint32_t>(PageRefHash(group_id, page_id) &
                                   (slot_count - 1));
    for (std::uint32_t probe = 0; probe < slot_count; ++probe) {
        const std::uint32_t slot_index = (start + probe) & (slot_count - 1);
        const SharedPageRefSlot& slot = page_ref_slots[slot_index];
        const auto state = static_cast<IndexSlotState>(slot.state);
        if (state == IndexSlotState::kEmpty) {
            return std::nullopt;
        }
        if (state == IndexSlotState::kResident &&
            slot.group_id == group_id && slot.page_id == page_id) {
            return slot_index;
        }
    }
    return std::nullopt;
}

SharedPageRefSlot&
HostPrefixCacheCoordinator::SharedState::InsertOrGetPageRefSlotLocked(
    std::uint32_t group_id, std::uint32_t page_id) {
    const std::uint32_t slot_count = MaxPageRefSlots();
    const std::uint32_t start =
        static_cast<std::uint32_t>(PageRefHash(group_id, page_id) &
                                   (slot_count - 1));
    std::optional<std::uint32_t> first_tombstone;
    for (std::uint32_t probe = 0; probe < slot_count; ++probe) {
        const std::uint32_t slot_index = (start + probe) & (slot_count - 1);
        SharedPageRefSlot& slot = page_ref_slots[slot_index];
        const auto state = static_cast<IndexSlotState>(slot.state);
        if (state == IndexSlotState::kResident) {
            if (slot.group_id == group_id && slot.page_id == page_id) {
                return slot;
            }
            continue;
        }
        if (state == IndexSlotState::kTombstone) {
            if (!first_tombstone.has_value()) {
                first_tombstone = slot_index;
            }
            continue;
        }
        const std::uint32_t target =
            first_tombstone.has_value() ? first_tombstone.value() : slot_index;
        SharedPageRefSlot& target_slot = page_ref_slots[target];
        if (first_tombstone) {
            --header->page_tombstones;
        }
        target_slot.state =
            static_cast<std::uint32_t>(IndexSlotState::kResident);
        target_slot.group_id = group_id;
        target_slot.page_id = page_id;
        target_slot.ref_count = 0;
        return target_slot;
    }

    if (first_tombstone.has_value()) {
        SharedPageRefSlot& slot = page_ref_slots[first_tombstone.value()];
        --header->page_tombstones;
        slot.state = static_cast<std::uint32_t>(IndexSlotState::kResident);
        slot.group_id = group_id;
        slot.page_id = page_id;
        slot.ref_count = 0;
        return slot;
    }
    throw std::runtime_error("Host prefix cache page ref table is full");
}

void HostPrefixCacheCoordinator::SharedState::IncrementPageRefLocked(
    std::uint32_t group_id, std::uint32_t page_id) {
    SharedPageRefSlot& slot = InsertOrGetPageRefSlotLocked(group_id, page_id);
    if (slot.ref_count == std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Host prefix cache page ref count overflow");
    }
    if (slot.ref_count++ == 0) {
        ++GroupLocked(group_id).releasable_pages;
    }
}

bool HostPrefixCacheCoordinator::SharedState::DecrementPageRefLocked(
    std::uint32_t group_id, std::uint32_t page_id) {
    const auto slot_index = FindPageRefSlotLocked(group_id, page_id);
    if (!slot_index.has_value()) {
        throw std::runtime_error("Host prefix cache page ref is missing");
    }
    SharedPageRefSlot& slot = page_ref_slots[slot_index.value()];
    if (slot.ref_count == 0) {
        throw std::runtime_error("Host prefix cache page ref underflow");
    }
    --slot.ref_count;
    if (slot.ref_count != 0) {
        return false;
    }
    slot.state = static_cast<std::uint32_t>(IndexSlotState::kTombstone);
    ++header->page_tombstones;
    --GroupLocked(group_id).releasable_pages;
    slot.group_id = 0;
    slot.page_id = 0;
    return true;
}

void HostPrefixCacheCoordinator::SharedState::RebuildPageRefIndexLocked() {
    std::vector<SharedPageRefSlot> refs;
    refs.reserve(header->resident_handles);
    for (std::uint32_t slot_index = 0; slot_index < MaxPageRefSlots();
         ++slot_index) {
        const SharedPageRefSlot& slot = page_ref_slots[slot_index];
        if (slot.state == static_cast<std::uint32_t>(IndexSlotState::kResident)) {
            refs.push_back(slot);
        }
    }
    header->page_tombstones = 0;
    std::fill(page_ref_slots, page_ref_slots + MaxPageRefSlots(),
              SharedPageRefSlot{});
    for (const SharedPageRefSlot& ref : refs) {
        SharedPageRefSlot& slot =
            InsertOrGetPageRefSlotLocked(ref.group_id, ref.page_id);
        slot = ref;
    }
}

void HostPrefixCacheCoordinator::SharedState::
    RebuildPageRefIndexIfNeededLocked() {
    const std::uint32_t tombstones = header->page_tombstones;
    const std::uint32_t threshold =
        std::max(kPageRefRebuildMinTombstones, MaxPageRefSlots() / 4);
    if (tombstones >= threshold) {
        RebuildPageRefIndexLocked();
    }
}

HostPrefixCacheCoordinator::SharedState::ArenaUsage
HostPrefixCacheCoordinator::SharedState::ResidentArenaUsageLocked() const {
    return {header->resident_groups, header->resident_handles};
}

bool HostPrefixCacheCoordinator::SharedState::TailArenaCapacityEnoughLocked(
    std::uint32_t min_group_entries,
    std::uint32_t min_page_handles) const {
    const std::uint32_t next_group_entry =
        header->next_group_entry.load(std::memory_order_relaxed);
    const std::uint32_t next_page_handle =
        header->next_page_handle.load(std::memory_order_relaxed);
    return config.max_group_entries - next_group_entry >= min_group_entries &&
           config.max_page_handles - next_page_handle >= min_page_handles;
}

bool HostPrefixCacheCoordinator::SharedState::
    CompactedArenaCapacityEnoughLocked(std::uint32_t min_group_entries,
                                       std::uint32_t min_page_handles) const {
    const ArenaUsage usage = ResidentArenaUsageLocked();
    return config.max_group_entries - usage.group_entries >=
               min_group_entries &&
           config.max_page_handles - usage.page_handles >= min_page_handles;
}

void HostPrefixCacheCoordinator::SharedState::CompactArenasForCapacityLocked(
    std::uint32_t min_group_entries, std::uint32_t min_page_handles) {
    if (TailArenaCapacityEnoughLocked(min_group_entries, min_page_handles)) {
        return;
    }
    if (CompactedArenaCapacityEnoughLocked(min_group_entries,
                                           min_page_handles)) {
        CompactArenasLocked();
    }
}

void HostPrefixCacheCoordinator::SharedState::
    RebuildNodeIndexIfNeededLocked() {
    const std::uint32_t tombstones = header->node_tombstones;
    const std::uint32_t threshold = std::max(
        kNodeIndexRebuildMinTombstones, MaxNodeIndexSlots() / 4);
    if (tombstones >= threshold) {
        RebuildNodeIndexLocked();
    }
}

void HostPrefixCacheCoordinator::SharedState::
    CompactArenasAfterEvictionIfUsefulLocked(
        std::uint32_t min_group_entries, std::uint32_t min_page_handles) {
    if (!TailArenaCapacityEnoughLocked(min_group_entries, min_page_handles) &&
        CompactedArenaCapacityEnoughLocked(min_group_entries,
                                           min_page_handles)) {
        CompactArenasLocked();
        return;
    }

    const ArenaUsage usage = ResidentArenaUsageLocked();
    const std::uint32_t next_group_entry =
        header->next_group_entry.load(std::memory_order_relaxed);
    const std::uint32_t next_page_handle =
        header->next_page_handle.load(std::memory_order_relaxed);
    const std::uint32_t dead_group_entries =
        next_group_entry >= usage.group_entries
            ? next_group_entry - usage.group_entries
            : 0;
    const std::uint32_t dead_page_handles =
        next_page_handle >= usage.page_handles
            ? next_page_handle - usage.page_handles
            : 0;
    const std::uint32_t group_threshold = std::max(
        kArenaCompactMinDeadGroupEntries, config.max_group_entries / 4);
    const std::uint32_t page_threshold = std::max(
        kArenaCompactMinDeadPageHandles, config.max_page_handles / 4);
    if (dead_group_entries >= group_threshold ||
        dead_page_handles >= page_threshold) {
        CompactArenasLocked();
        return;
    }

    RebuildNodeIndexIfNeededLocked();
    RebuildPageRefIndexIfNeededLocked();
}

std::optional<std::uint32_t>
HostPrefixCacheCoordinator::SharedState::FindNodeLocked(
    const PrefixDigest& digest) const {
    const auto slot_index = FindNodeIndexSlotLocked(digest);
    if (!slot_index.has_value()) {
        return std::nullopt;
    }
    const SharedNodeIndexSlot& slot = node_index_slots[slot_index.value()];
    if (slot.node_index >= config.max_nodes) {
        return std::nullopt;
    }
    const SharedPrefixNode& node = nodes[slot.node_index];
    if (node.state != static_cast<std::uint32_t>(EntryState::kResident) ||
        !DigestEquals(node.digest, digest)) {
        return std::nullopt;
    }
    return slot.node_index;
}

std::uint32_t HostPrefixCacheCoordinator::SharedState::AllocateNodeLocked() {
    std::uint32_t index = header->free_node_head;
    if (index != kInvalidNodeIndex) {
        if (index >= header->next_unused_node ||
            nodes[index].state !=
                static_cast<std::uint32_t>(EntryState::kTombstone)) {
            throw std::runtime_error("Invalid host prefix cache free node");
        }
        header->free_node_head = nodes[index].next_free;
    } else {
        if (header->next_unused_node == config.max_nodes) {
            throw std::runtime_error("Host prefix cache node table is full");
        }
        index = header->next_unused_node++;
    }
    nodes[index] = SharedPrefixNode{};
    ++header->resident_nodes;
    return index;
}

bool HostPrefixCacheCoordinator::SharedState::NodeHasRequiredGroupsLocked(
    const SharedPrefixNode& node) const {
    for (std::size_t spec_idx = 0; spec_idx < config.group_specs.size();
         ++spec_idx) {
        const SharedGroupSpec& spec = group_specs[spec_idx];
        if (spec.required_for_reuse == 0) {
            continue;
        }
        bool found = false;
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            const SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            if (entry.state ==
                    static_cast<std::uint32_t>(EntryState::kResident) &&
                entry.group_id == spec.group_id &&
                entry.raw_start_token <= node.raw_start_token &&
                entry.raw_end_token >= node.raw_end_token) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

std::vector<GroupMaterializationSpan>
HostPrefixCacheCoordinator::SharedState::BuildMaterializationSpansLocked(
    const std::vector<std::uint32_t>& node_indices) const {
    std::map<std::uint32_t, GroupMaterializationSpan> spans_by_group;
    for (std::uint32_t node_index : node_indices) {
        if (node_index >= config.max_nodes) {
            throw std::out_of_range("prefix cache node index out of range");
        }
        const SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            throw std::runtime_error(
                "prefix cache materialization refers to non-resident node");
        }
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            const SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            if (entry.state !=
                static_cast<std::uint32_t>(EntryState::kResident)) {
                continue;
            }
            GroupMaterializationSpan& span = spans_by_group[entry.group_id];
            span.group_id = entry.group_id;
            span.raw_end_token = std::max(span.raw_end_token,
                                          entry.raw_end_token);
            span.pages.reserve(span.pages.size() + entry.page_handle_count);
            for (std::uint32_t page_idx = 0;
                 page_idx < entry.page_handle_count; ++page_idx) {
                const SharedPageHandle& page =
                    page_handles[entry.first_page_handle + page_idx];
                span.pages.push_back({page.page_id});
            }
        }
    }

    std::vector<GroupMaterializationSpan> spans;
    spans.reserve(spans_by_group.size());
    for (std::size_t spec_idx = 0; spec_idx < config.group_specs.size();
         ++spec_idx) {
        const std::uint32_t group_id = group_specs[spec_idx].group_id;
        auto iter = spans_by_group.find(group_id);
        if (iter == spans_by_group.end()) {
            continue;
        }
        spans.emplace_back(std::move(iter->second));
        spans_by_group.erase(iter);
    }
    for (auto& [_, span] : spans_by_group) {
        spans.emplace_back(std::move(span));
    }
    return spans;
}

std::uint64_t HostPrefixCacheCoordinator::SharedState::AttachNodesLocked(
    const std::vector<std::uint32_t>& node_indices) {
    if (node_indices.empty()) {
        throw std::invalid_argument(
            "prefix cache attach needs at least one node");
    }
    LocalAttachment attachment;
    attachment.node_indices = node_indices;
    const std::uint64_t epoch =
        header->global_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    for (std::uint32_t node_index : attachment.node_indices) {
        if (node_index >= config.max_nodes) {
            throw std::out_of_range("prefix cache node index out of range");
        }
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            throw std::runtime_error(
                "prefix cache attach refers to non-resident node");
        }
        node.last_access_epoch = epoch;
    }
    IncrementActiveRefsLocked(attachment.node_indices);
    try {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        const std::uint64_t handle = next_local_attachment_handle++;
        local_attachments.emplace(handle, std::move(attachment));
        return handle;
    } catch (...) {
        DecrementActiveRefsLocked(node_indices);
        throw;
    }
}

std::uint32_t
HostPrefixCacheCoordinator::SharedState::CountFreeNodeSlotsLocked() const {
    return config.max_nodes - header->resident_nodes;
}

bool HostPrefixCacheCoordinator::SharedState::NodeIsProtectedLocked(
    const SharedPrefixNode& node) const {
    for (std::uint32_t offset = 0; offset < node.group_entry_count; ++offset) {
        const SharedGroupEntry& entry =
            group_entries[node.first_group_entry + offset];
        if (entry.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        if (entry.active_ref_count.load(std::memory_order_relaxed) != 0 ||
            entry.pending_load_count.load(std::memory_order_relaxed) != 0) {
            return true;
        }
    }
    return false;
}

SharedGroupSpec& HostPrefixCacheCoordinator::SharedState::GroupLocked(
    std::uint32_t group_id) const {
    for (std::size_t i = 0; i < config.group_specs.size(); ++i) {
        if (group_specs[i].group_id == group_id) {
            return group_specs[i];
        }
    }
    throw std::runtime_error("Unknown host prefix cache group");
}

// Track the union of active and pending references, as in NodeIsProtectedLocked.
// Count each physical page once, even when multiple entries pin it.
void HostPrefixCacheCoordinator::SharedState::ProtectPagesLocked(
    const SharedGroupEntry& entry, bool protect) {
    auto& group = GroupLocked(entry.group_id);
    for (std::uint32_t i = 0; i < entry.page_handle_count; ++i) {
        const auto page = page_handles[entry.first_page_handle + i].page_id;
        const auto index = FindPageRefSlotLocked(entry.group_id, page);
        auto& slot = page_ref_slots[index.value()];
        if (protect) {
            if (slot.protected_refs++ == 0) {
                --group.releasable_pages;
            }
        } else if (--slot.protected_refs == 0) {
            ++group.releasable_pages;
        }
    }
}

void HostPrefixCacheCoordinator::SharedState::IncrementActiveRefsLocked(
    const std::vector<std::uint32_t>& node_indices) {
    for (std::uint32_t node_index : node_indices) {
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            throw std::runtime_error(
                "host prefix cache attachment refers to non-resident node");
        }
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            if (entry.active_ref_count.fetch_add(1, std::memory_order_relaxed) ==
                    0 &&
                entry.pending_load_count.load(std::memory_order_relaxed) == 0) {
                ProtectPagesLocked(entry, true);
            }
        }
    }
}

void HostPrefixCacheCoordinator::SharedState::DecrementActiveRefsLocked(
    const std::vector<std::uint32_t>& node_indices) {
    for (std::uint32_t node_index : node_indices) {
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            const std::uint32_t refs =
                entry.active_ref_count.load(std::memory_order_relaxed);
            if (refs == 0) {
                throw std::runtime_error(
                    "host prefix cache active attachment ref underflow");
            }
            if (refs == 1 &&
                entry.pending_load_count.load(std::memory_order_relaxed) == 0) {
                ProtectPagesLocked(entry, false);
            }
            entry.active_ref_count.store(refs - 1, std::memory_order_relaxed);
        }
    }
}

void HostPrefixCacheCoordinator::SharedState::UpdateLoadRefsLocked(
    const std::vector<std::uint32_t>& node_indices, int delta) {
    for (std::uint32_t node_index : node_indices) {
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            throw std::runtime_error(
                "host prefix cache attachment refers to non-resident node");
        }
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            const std::uint32_t pending =
                entry.pending_load_count.load(std::memory_order_relaxed);
            if (delta > 0) {
                if (pending == 0 &&
                    entry.active_ref_count.load(std::memory_order_relaxed) == 0) {
                    ProtectPagesLocked(entry, true);
                }
                ++header->pending_refs;
                header->pending_entries += pending == 0;
                entry.pending_load_count.store(pending + 1,
                                               std::memory_order_relaxed);
            } else {
                if (pending == 0) {
                    throw std::runtime_error(
                        "host prefix cache pending load ref underflow");
                }
                if (pending == 1 &&
                    entry.active_ref_count.load(std::memory_order_relaxed) == 0) {
                    ProtectPagesLocked(entry, false);
                }
                --header->pending_refs;
                header->pending_entries -= pending == 1;
                entry.pending_load_count.store(pending - 1,
                                               std::memory_order_relaxed);
            }
        }
    }
}

void HostPrefixCacheCoordinator::SharedState::EvictNodeLocked(
    SharedPrefixNode* node, PrefixEvictionResult* result) {
    if (node->state != static_cast<std::uint32_t>(EntryState::kResident)) {
        throw std::runtime_error("Cannot evict non-resident prefix node");
    }
    AppendEvictedPagesLocked(*node, result);
    header->resident_groups -= node->group_entry_count;
    RemoveNodeIndexLocked(node->digest);
    result->freed_group_entries += node->group_entry_count;
    for (std::uint32_t offset = 0; offset < node->group_entry_count; ++offset) {
        const SharedGroupEntry& entry =
            group_entries[node->first_group_entry + offset];
        if (entry.state == static_cast<std::uint32_t>(EntryState::kResident)) {
            header->resident_handles -= entry.page_handle_count;
            result->freed_page_handles += entry.page_handle_count;
        }
    }
    *node = SharedPrefixNode();
    node->state = static_cast<std::uint32_t>(EntryState::kTombstone);
    node->next_free = header->free_node_head;
    header->free_node_head = static_cast<std::uint32_t>(node - nodes);
    --header->resident_nodes;
    ++result->evicted_nodes;
}

void HostPrefixCacheCoordinator::SharedState::AppendEvictedPagesLocked(
    const SharedPrefixNode& node, PrefixEvictionResult* result) {
    for (std::uint32_t offset = 0; offset < node.group_entry_count; ++offset) {
        const SharedGroupEntry& entry =
            group_entries[node.first_group_entry + offset];
        if (entry.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        for (std::uint32_t page_idx = 0; page_idx < entry.page_handle_count;
             ++page_idx) {
            const SharedPageHandle& handle =
                page_handles[entry.first_page_handle + page_idx];
            if (DecrementPageRefLocked(entry.group_id, handle.page_id)) {
                auto iter = std::find_if(
                    result->evicted_group_pages.begin(),
                    result->evicted_group_pages.end(),
                    [&entry](const GroupCommitPages& group_pages) {
                        return group_pages.group_id == entry.group_id;
                    });
                if (iter == result->evicted_group_pages.end()) {
                    result->evicted_group_pages.push_back(
                        GroupCommitPages{entry.group_id, {}});
                    iter = result->evicted_group_pages.end() - 1;
                }
                iter->pages.push_back({handle.page_id});
            }
        }
    }
}

void HostPrefixCacheCoordinator::SharedState::CompactArenasLocked() {
    struct GroupEntrySnapshot {
        std::uint32_t group_id = 0;
        std::uint32_t raw_start_token = 0;
        std::uint32_t raw_end_token = 0;
        std::uint32_t active_ref_count = 0;
        std::uint32_t pending_load_count = 0;
        std::vector<SharedPageHandle> pages;
    };
    struct NodeSnapshot {
        std::uint32_t node_index = 0;
        PrefixDigest namespace_digest{};
        PrefixDigest digest{};
        std::uint32_t raw_start_token = 0;
        std::uint32_t raw_end_token = 0;
        std::uint64_t last_access_epoch = 0;
        std::vector<GroupEntrySnapshot> groups;
    };

    std::vector<NodeSnapshot> snapshots;
    snapshots.reserve(header->resident_nodes);
    for (std::uint32_t node_index = 0; node_index < header->next_unused_node;
         ++node_index) {
        const SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        NodeSnapshot snapshot;
        snapshot.node_index = node_index;
        snapshot.namespace_digest = node.namespace_digest;
        snapshot.digest = node.digest;
        snapshot.raw_start_token = node.raw_start_token;
        snapshot.raw_end_token = node.raw_end_token;
        snapshot.last_access_epoch = node.last_access_epoch;
        snapshot.groups.reserve(node.group_entry_count);
        for (std::uint32_t offset = 0; offset < node.group_entry_count;
             ++offset) {
            const SharedGroupEntry& entry =
                group_entries[node.first_group_entry + offset];
            if (entry.state !=
                static_cast<std::uint32_t>(EntryState::kResident)) {
                continue;
            }
            GroupEntrySnapshot group;
            group.group_id = entry.group_id;
            group.raw_start_token = entry.raw_start_token;
            group.raw_end_token = entry.raw_end_token;
            group.active_ref_count =
                entry.active_ref_count.load(std::memory_order_relaxed);
            group.pending_load_count =
                entry.pending_load_count.load(std::memory_order_relaxed);
            group.pages.reserve(entry.page_handle_count);
            for (std::uint32_t page_idx = 0; page_idx < entry.page_handle_count;
                 ++page_idx) {
                group.pages.push_back(
                    page_handles[entry.first_page_handle + page_idx]);
            }
            snapshot.groups.emplace_back(std::move(group));
        }
        snapshots.emplace_back(std::move(snapshot));
    }

    for (std::uint32_t index = 0; index < config.max_group_entries; ++index) {
        ResetGroupEntry(group_entries[index]);
    }
    std::fill(page_handles, page_handles + config.max_page_handles,
              SharedPageHandle{});

    std::uint32_t next_group_entry = 0;
    std::uint32_t next_page_handle = 0;
    for (const NodeSnapshot& snapshot : snapshots) {
        SharedPrefixNode& node = nodes[snapshot.node_index];
        node.state = static_cast<std::uint32_t>(EntryState::kResident);
        node.namespace_digest = snapshot.namespace_digest;
        node.digest = snapshot.digest;
        node.raw_start_token = snapshot.raw_start_token;
        node.raw_end_token = snapshot.raw_end_token;
        node.first_group_entry = next_group_entry;
        node.group_entry_count =
            static_cast<std::uint32_t>(snapshot.groups.size());
        node.last_access_epoch = snapshot.last_access_epoch;

        for (const GroupEntrySnapshot& group : snapshot.groups) {
            SharedGroupEntry& entry = group_entries[next_group_entry++];
            ResetGroupEntry(entry);
            entry.state = static_cast<std::uint32_t>(EntryState::kResident);
            entry.group_id = group.group_id;
            entry.raw_start_token = group.raw_start_token;
            entry.raw_end_token = group.raw_end_token;
            entry.first_page_handle = next_page_handle;
            entry.page_handle_count =
                static_cast<std::uint32_t>(group.pages.size());
            entry.active_ref_count.store(group.active_ref_count,
                                         std::memory_order_relaxed);
            entry.pending_load_count.store(group.pending_load_count,
                                           std::memory_order_relaxed);
            for (const SharedPageHandle& page : group.pages) {
                page_handles[next_page_handle++] = page;
            }
        }
    }
    header->next_group_entry.store(next_group_entry, std::memory_order_relaxed);
    header->next_page_handle.store(next_page_handle, std::memory_order_relaxed);
    RebuildNodeIndexLocked();
    RebuildPageRefIndexIfNeededLocked();
}

template <typename TokenT>
PrefixCommitResult
HostPrefixCacheCoordinator::SharedState::CommitPrefixPagesSpan(
    PrefixDigest namespace_digest, const TokenT* token_ids,
    std::size_t token_count_sz, std::uint32_t commit_tokens,
    const std::vector<GroupCommitPages>& group_pages, bool protect_active) {
    const std::uint32_t token_count = static_cast<std::uint32_t>(token_count_sz);
    commit_tokens = std::min(commit_tokens, token_count);
    commit_tokens -= commit_tokens % commit_boundary_tokens;
    if (commit_tokens == 0) {
        return {};
    }

    std::unordered_map<std::uint32_t, const std::vector<HostPageHandle>*>
        pages_by_group;
    pages_by_group.reserve(group_pages.size());
    for (const auto& pages : group_pages) {
        pages_by_group[pages.group_id] = &pages.pages;
    }
    for (const auto& spec : config.group_specs) {
        if (!spec.required_for_reuse) {
            continue;
        }
        const auto iter = pages_by_group.find(spec.group_id);
        if (iter == pages_by_group.end()) {
            throw std::invalid_argument("missing pages for required group " +
                                        std::to_string(spec.group_id));
        }
        const std::uint32_t required_pages =
            commit_tokens / spec.raw_page_tokens;
        if (iter->second->size() < required_pages) {
            throw std::invalid_argument(
                "insufficient pages for required group " +
                std::to_string(spec.group_id));
        }
    }

    const auto chain = BuildPrefixHashChainSpan(
        namespace_digest, PrefixDigest{}, 0, token_ids, commit_tokens,
        hash_block_tokens);
    PrefixCommitResult result;
    result.committed_tokens = commit_tokens;

    ScopedPthreadMutexLock lock(&header->mutex);
    std::uint32_t new_nodes_needed = 0;
    std::uint32_t group_entries_needed = 0;
    std::uint32_t page_handles_needed = 0;
    std::map<std::uint32_t, std::vector<HostPageHandle>>
        inserted_pages_by_group;
    std::vector<std::uint8_t> existing_flags;
    existing_flags.reserve(chain.size());
    std::uint32_t raw_start_token = 0;
    for (const auto& [raw_end_token, digest] : chain) {
        if (raw_end_token > commit_tokens ||
            raw_end_token % commit_boundary_tokens != 0) {
            existing_flags.push_back(2);  // skipped
            continue;
        }
        if (FindNodeLocked(digest).has_value()) {
            existing_flags.push_back(1);
            raw_start_token = raw_end_token;
            continue;
        }
        existing_flags.push_back(0);
        ++new_nodes_needed;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end()) {
                continue;
            }
            if (raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                continue;
            }
            const std::uint32_t first_page =
                raw_start_token / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                continue;
            }
            ++group_entries_needed;
            page_handles_needed += pages_needed;
            auto& inserted_pages = inserted_pages_by_group[spec.group_id];
            inserted_pages.insert(
                inserted_pages.end(), iter->second->begin() + first_page,
                iter->second->begin() + first_page + pages_needed);
        }
        raw_start_token = raw_end_token;
    }

    if (CountFreeNodeSlotsLocked() < new_nodes_needed) {
        throw std::runtime_error("Host prefix cache node table is full");
    }
    CompactArenasForCapacityLocked(group_entries_needed, page_handles_needed);
    const std::uint32_t first_group_entry_check =
        header->next_group_entry.load(std::memory_order_relaxed);
    const std::uint32_t first_page_handle_check =
        header->next_page_handle.load(std::memory_order_relaxed);
    if (first_group_entry_check + group_entries_needed >
        config.max_group_entries) {
        throw std::runtime_error("Host prefix cache group entry table is full");
    }
    if (first_page_handle_check + page_handles_needed >
        config.max_page_handles) {
        throw std::runtime_error("Host prefix cache page handle arena is full");
    }
    result.inserted_group_pages.reserve(inserted_pages_by_group.size());
    for (auto& [group_id, pages] : inserted_pages_by_group) {
        result.inserted_group_pages.push_back(
            GroupCommitPages{group_id, std::move(pages)});
    }

    std::vector<std::uint32_t> inserted_node_indices;
    inserted_node_indices.reserve(new_nodes_needed);
    raw_start_token = 0;
    for (std::size_t idx = 0; idx < chain.size(); ++idx) {
        const auto& [raw_end_token, digest] = chain[idx];
        const std::uint8_t flag = existing_flags[idx];
        if (flag == 2) {
            continue;
        }
        if (flag == 1) {
            ++result.existing_nodes;
            raw_start_token = raw_end_token;
            continue;
        }

        std::uint32_t group_entry_count = 0;
        std::uint32_t page_handle_count = 0;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end()) {
                continue;
            }
            if (raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                if (spec.required_for_reuse) {
                    throw std::runtime_error(
                        "required group is not aligned to raw page tokens");
                }
                continue;
            }
            const std::uint32_t first_page =
                raw_start_token / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                if (spec.required_for_reuse) {
                    throw std::runtime_error(
                        "required group page list became too short");
                }
                continue;
            }
            ++group_entry_count;
            page_handle_count += pages_needed;
        }

        const std::uint32_t first_group_entry =
            header->next_group_entry.load(std::memory_order_relaxed);
        const std::uint32_t first_page_handle =
            header->next_page_handle.load(std::memory_order_relaxed);
        if (first_group_entry + group_entry_count > config.max_group_entries) {
            throw std::runtime_error(
                "Host prefix cache group entry table is full");
        }
        if (first_page_handle + page_handle_count > config.max_page_handles) {
            throw std::runtime_error(
                "Host prefix cache page handle arena is full");
        }

        std::uint32_t next_group_entry = first_group_entry;
        std::uint32_t next_page_handle = first_page_handle;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end() ||
                raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                continue;
            }
            const std::uint32_t first_page =
                raw_start_token / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                continue;
            }

            SharedGroupEntry& entry = group_entries[next_group_entry++];
            ResetGroupEntry(entry);
            entry.state = static_cast<std::uint32_t>(EntryState::kResident);
            entry.group_id = spec.group_id;
            entry.raw_start_token = raw_start_token;
            entry.raw_end_token = raw_end_token;
            entry.first_page_handle = next_page_handle;
            entry.page_handle_count = pages_needed;
            for (std::uint32_t page_idx = 0; page_idx < pages_needed;
                 ++page_idx) {
                const HostPageHandle& handle =
                    (*iter->second)[first_page + page_idx];
                page_handles[next_page_handle++] =
                    SharedPageHandle{handle.page_id};
                IncrementPageRefLocked(spec.group_id, handle.page_id);
            }
        }

        const std::uint32_t node_index = AllocateNodeLocked();
        SharedPrefixNode& node = nodes[node_index];
        node.state = static_cast<std::uint32_t>(EntryState::kResident);
        node.namespace_digest = namespace_digest;
        node.digest = digest;
        node.raw_start_token = raw_start_token;
        node.raw_end_token = raw_end_token;
        node.first_group_entry = first_group_entry;
        node.group_entry_count = group_entry_count;
        node.last_access_epoch =
            header->global_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
        header->next_group_entry.store(next_group_entry,
                                       std::memory_order_relaxed);
        header->next_page_handle.store(next_page_handle,
                                       std::memory_order_relaxed);
        header->resident_groups += group_entry_count;
        header->resident_handles += page_handle_count;
        InsertNodeIndexLocked(digest, node_index);
        inserted_node_indices.push_back(node_index);
        ++result.inserted_nodes;
        raw_start_token = raw_end_token;
    }
    if (protect_active && !inserted_node_indices.empty()) {
        // The publishing sequence still decodes from these pages. Pin them
        // before another worker can evict the newly resident nodes.
        result.active_attachment_handle =
            AttachNodesLocked(inserted_node_indices);
    }
    return result;
}

template <typename TokenT>
PrefixCommitResult
HostPrefixCacheCoordinator::SharedState::CommitPrefixPagesFromAttachmentSpan(
    PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
    const TokenT* suffix_token_ids, std::size_t suffix_token_count,
    std::uint32_t total_commit_tokens,
    const std::vector<GroupCommitPages>& suffix_group_pages,
    bool protect_active) {
    if (base_attachment_handle == 0) {
        throw std::invalid_argument(
            "base_attachment_handle must be non-zero for suffix commit");
    }
    std::uint32_t last_node_index = kInvalidNodeIndex;
    std::size_t attached_node_count = 0;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(base_attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.release_requested) {
            throw std::runtime_error(
                "cannot commit suffix from a released attachment handle");
        }
        if (iter->second.node_indices.empty()) {
            throw std::runtime_error(
                "host prefix cache attachment has no nodes");
        }
        last_node_index = iter->second.node_indices.back();
        attached_node_count = iter->second.node_indices.size();
    }

    std::uint32_t base_tokens = 0;
    PrefixDigest base_digest{};
    {
        ScopedPthreadMutexLock lock(&header->mutex);
        if (last_node_index >= config.max_nodes) {
            throw std::out_of_range("prefix cache node index out of range");
        }
        const SharedPrefixNode& base_node = nodes[last_node_index];
        if (base_node.state !=
            static_cast<std::uint32_t>(EntryState::kResident)) {
            throw std::runtime_error(
                "base attachment terminal node is not resident");
        }
        if (!DigestEquals(base_node.namespace_digest, namespace_digest)) {
            throw std::invalid_argument(
                "base attachment namespace does not match commit namespace");
        }
        base_tokens = base_node.raw_end_token;
        base_digest = base_node.digest;
    }
    if (base_tokens == 0 || base_tokens % commit_boundary_tokens != 0 ||
        attached_node_count != base_tokens / commit_boundary_tokens) {
        throw std::runtime_error(
            "base attachment does not cover a contiguous prefix from token 0");
    }

    total_commit_tokens -= total_commit_tokens % commit_boundary_tokens;
    if (total_commit_tokens == 0) {
        return {};
    }
    if (total_commit_tokens <= base_tokens) {
        PrefixCommitResult result;
        result.committed_tokens = total_commit_tokens;
        result.existing_nodes = total_commit_tokens / commit_boundary_tokens;
        return result;
    }

    const std::uint32_t suffix_commit_tokens = total_commit_tokens - base_tokens;
    if (suffix_token_count < suffix_commit_tokens) {
        throw std::invalid_argument(
            "insufficient suffix tokens for total_commit_tokens");
    }

    std::unordered_map<std::uint32_t, const std::vector<HostPageHandle>*>
        pages_by_group;
    pages_by_group.reserve(suffix_group_pages.size());
    for (const auto& pages : suffix_group_pages) {
        pages_by_group[pages.group_id] = &pages.pages;
    }
    for (const auto& spec : config.group_specs) {
        if (!spec.required_for_reuse) {
            continue;
        }
        const auto iter = pages_by_group.find(spec.group_id);
        if (iter == pages_by_group.end()) {
            throw std::invalid_argument("missing pages for required group " +
                                        std::to_string(spec.group_id));
        }
        const std::uint32_t required_pages =
            suffix_commit_tokens / spec.raw_page_tokens;
        if (iter->second->size() < required_pages) {
            throw std::invalid_argument(
                "insufficient suffix pages for required group " +
                std::to_string(spec.group_id));
        }
    }

    const auto chain = BuildPrefixHashChainSpan(
        namespace_digest, base_digest, base_tokens, suffix_token_ids,
        suffix_commit_tokens, hash_block_tokens);
    PrefixCommitResult result;
    result.committed_tokens = total_commit_tokens;
    result.existing_nodes = base_tokens / commit_boundary_tokens;

    ScopedPthreadMutexLock lock(&header->mutex);
    std::uint32_t new_nodes_needed = 0;
    std::uint32_t group_entries_needed = 0;
    std::uint32_t page_handles_needed = 0;
    std::map<std::uint32_t, std::vector<HostPageHandle>>
        inserted_pages_by_group;
    std::vector<std::uint8_t> existing_flags;
    existing_flags.reserve(chain.size());
    std::uint32_t raw_start_token = base_tokens;
    for (const auto& [raw_end_token, digest] : chain) {
        if (raw_end_token > total_commit_tokens ||
            raw_end_token % commit_boundary_tokens != 0) {
            existing_flags.push_back(2);
            continue;
        }
        if (FindNodeLocked(digest).has_value()) {
            existing_flags.push_back(1);
            raw_start_token = raw_end_token;
            continue;
        }
        existing_flags.push_back(0);
        ++new_nodes_needed;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end()) {
                continue;
            }
            if (raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                continue;
            }
            const std::uint32_t first_page =
                (raw_start_token - base_tokens) / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                continue;
            }
            ++group_entries_needed;
            page_handles_needed += pages_needed;
            auto& inserted_pages = inserted_pages_by_group[spec.group_id];
            inserted_pages.insert(
                inserted_pages.end(), iter->second->begin() + first_page,
                iter->second->begin() + first_page + pages_needed);
        }
        raw_start_token = raw_end_token;
    }

    if (CountFreeNodeSlotsLocked() < new_nodes_needed) {
        throw std::runtime_error("Host prefix cache node table is full");
    }
    CompactArenasForCapacityLocked(group_entries_needed, page_handles_needed);
    const std::uint32_t first_group_entry_check =
        header->next_group_entry.load(std::memory_order_relaxed);
    const std::uint32_t first_page_handle_check =
        header->next_page_handle.load(std::memory_order_relaxed);
    if (first_group_entry_check + group_entries_needed >
        config.max_group_entries) {
        throw std::runtime_error("Host prefix cache group entry table is full");
    }
    if (first_page_handle_check + page_handles_needed >
        config.max_page_handles) {
        throw std::runtime_error("Host prefix cache page handle arena is full");
    }
    result.inserted_group_pages.reserve(inserted_pages_by_group.size());
    for (auto& [group_id, pages] : inserted_pages_by_group) {
        result.inserted_group_pages.push_back(
            GroupCommitPages{group_id, std::move(pages)});
    }

    std::vector<std::uint32_t> inserted_node_indices;
    inserted_node_indices.reserve(new_nodes_needed);
    raw_start_token = base_tokens;
    for (std::size_t idx = 0; idx < chain.size(); ++idx) {
        const auto& [raw_end_token, digest] = chain[idx];
        const std::uint8_t flag = existing_flags[idx];
        if (flag == 2) {
            continue;
        }
        if (flag == 1) {
            ++result.existing_nodes;
            raw_start_token = raw_end_token;
            continue;
        }

        std::uint32_t group_entry_count = 0;
        std::uint32_t page_handle_count = 0;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end()) {
                continue;
            }
            if (raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                if (spec.required_for_reuse) {
                    throw std::runtime_error(
                        "required group is not aligned to raw page tokens");
                }
                continue;
            }
            const std::uint32_t first_page =
                (raw_start_token - base_tokens) / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                if (spec.required_for_reuse) {
                    throw std::runtime_error(
                        "required group page list became too short");
                }
                continue;
            }
            ++group_entry_count;
            page_handle_count += pages_needed;
        }

        const std::uint32_t first_group_entry =
            header->next_group_entry.load(std::memory_order_relaxed);
        const std::uint32_t first_page_handle =
            header->next_page_handle.load(std::memory_order_relaxed);
        if (first_group_entry + group_entry_count > config.max_group_entries) {
            throw std::runtime_error(
                "Host prefix cache group entry table is full");
        }
        if (first_page_handle + page_handle_count > config.max_page_handles) {
            throw std::runtime_error(
                "Host prefix cache page handle arena is full");
        }

        std::uint32_t next_group_entry = first_group_entry;
        std::uint32_t next_page_handle = first_page_handle;
        for (const auto& spec : config.group_specs) {
            const auto iter = pages_by_group.find(spec.group_id);
            if (iter == pages_by_group.end() ||
                raw_start_token % spec.raw_page_tokens != 0 ||
                raw_end_token % spec.raw_page_tokens != 0) {
                continue;
            }
            const std::uint32_t first_page =
                (raw_start_token - base_tokens) / spec.raw_page_tokens;
            const std::uint32_t pages_needed =
                (raw_end_token - raw_start_token) / spec.raw_page_tokens;
            if (iter->second->size() < first_page + pages_needed) {
                continue;
            }

            SharedGroupEntry& entry = group_entries[next_group_entry++];
            ResetGroupEntry(entry);
            entry.state = static_cast<std::uint32_t>(EntryState::kResident);
            entry.group_id = spec.group_id;
            entry.raw_start_token = raw_start_token;
            entry.raw_end_token = raw_end_token;
            entry.first_page_handle = next_page_handle;
            entry.page_handle_count = pages_needed;
            for (std::uint32_t page_idx = 0; page_idx < pages_needed;
                 ++page_idx) {
                const HostPageHandle& handle =
                    (*iter->second)[first_page + page_idx];
                page_handles[next_page_handle++] =
                    SharedPageHandle{handle.page_id};
                IncrementPageRefLocked(spec.group_id, handle.page_id);
            }
        }

        const std::uint32_t node_index = AllocateNodeLocked();
        SharedPrefixNode& node = nodes[node_index];
        node.state = static_cast<std::uint32_t>(EntryState::kResident);
        node.namespace_digest = namespace_digest;
        node.digest = digest;
        node.raw_start_token = raw_start_token;
        node.raw_end_token = raw_end_token;
        node.first_group_entry = first_group_entry;
        node.group_entry_count = group_entry_count;
        node.last_access_epoch =
            header->global_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
        header->next_group_entry.store(next_group_entry,
                                       std::memory_order_relaxed);
        header->next_page_handle.store(next_page_handle,
                                       std::memory_order_relaxed);
        header->resident_groups += group_entry_count;
        header->resident_handles += page_handle_count;
        InsertNodeIndexLocked(digest, node_index);
        inserted_node_indices.push_back(node_index);
        ++result.inserted_nodes;
        raw_start_token = raw_end_token;
    }
    if (protect_active && !inserted_node_indices.empty()) {
        result.active_attachment_handle =
            AttachNodesLocked(inserted_node_indices);
    }
    return result;
}

template <typename TokenT>
PrefixLookupResult HostPrefixCacheCoordinator::SharedState::LookupAndAttachSpan(
    PrefixDigest namespace_digest, const TokenT* token_ids,
    std::size_t token_count, bool include_spans) {
    const auto chain = BuildPrefixHashChainSpan(
        namespace_digest, PrefixDigest{}, 0, token_ids, token_count,
        hash_block_tokens);
    PrefixLookupResult result;
    ScopedPthreadMutexLock lock(&header->mutex);
    std::vector<std::uint32_t> hit_node_indices;
    for (const auto& [raw_end_token, digest] : chain) {
        if (raw_end_token % commit_boundary_tokens != 0) {
            continue;
        }
        const auto node_index = FindNodeLocked(digest);
        if (!node_index.has_value()) {
            break;
        }
        SharedPrefixNode& node = nodes[node_index.value()];
        if (!NodeHasRequiredGroupsLocked(node)) {
            break;
        }
        hit_node_indices.push_back(node_index.value());
        result.common_cached_tokens = node.raw_end_token;
    }
    if (!hit_node_indices.empty()) {
        result.attachment_handle = AttachNodesLocked(hit_node_indices);
        if (include_spans) {
            result.materialization_spans =
                BuildMaterializationSpansLocked(hit_node_indices);
        }
        header->lookup_hits.fetch_add(1, std::memory_order_relaxed);
        return result;
    }
    result.miss_reason_mask = 1;
    header->lookup_misses.fetch_add(1, std::memory_order_relaxed);
    return result;
}

template <typename TokenT>
PrefixLookupResult HostPrefixCacheCoordinator::SharedState::EstimateLookupSpan(
    PrefixDigest namespace_digest, const TokenT* token_ids,
    std::size_t token_count) {
    const auto chain = BuildPrefixHashChainSpan(
        namespace_digest, PrefixDigest{}, 0, token_ids, token_count,
        hash_block_tokens);
    PrefixLookupResult result;
    ScopedPthreadMutexLock lock(&header->mutex);
    std::vector<std::uint32_t> hit_node_indices;
    for (const auto& [raw_end_token, digest] : chain) {
        if (raw_end_token % commit_boundary_tokens != 0) {
            continue;
        }
        const auto node_index = FindNodeLocked(digest);
        if (!node_index.has_value()) {
            break;
        }
        const SharedPrefixNode& node = nodes[node_index.value()];
        if (!NodeHasRequiredGroupsLocked(node)) {
            break;
        }
        hit_node_indices.push_back(node_index.value());
        result.common_cached_tokens = node.raw_end_token;
    }
    if (!hit_node_indices.empty()) {
        result.materialization_spans =
            BuildMaterializationSpansLocked(hit_node_indices);
        return result;
    }
    result.miss_reason_mask = 1;
    return result;
}

std::uint64_t HostPrefixCacheCoordinator::SharedState::CloneAttachment(
    std::uint64_t attachment_handle) {
    if (attachment_handle == 0) {
        throw std::invalid_argument(
            "host prefix cache clone attachment handle must be non-zero");
    }
    std::vector<std::uint32_t> node_indices;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.release_requested) {
            throw std::runtime_error(
                "cannot clone a released host prefix cache attachment");
        }
        node_indices = iter->second.node_indices;
    }
    ScopedPthreadMutexLock lock(&header->mutex);
    return AttachNodesLocked(node_indices);
}

std::uint32_t HostPrefixCacheCoordinator::SharedState::AttachmentEndToken(
    std::uint64_t attachment_handle) const {
    if (attachment_handle == 0) {
        throw std::invalid_argument(
            "host prefix cache attachment handle must be non-zero");
    }
    std::uint32_t last_node = kInvalidNodeIndex;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.release_requested) {
            throw std::runtime_error(
                "host prefix cache attachment was already released");
        }
        if (iter->second.node_indices.empty()) {
            return 0;
        }
        last_node = iter->second.node_indices.back();
    }
    ScopedPthreadMutexLock lock(&header->mutex);
    if (last_node >= config.max_nodes ||
        nodes[last_node].state !=
            static_cast<std::uint32_t>(EntryState::kResident)) {
        throw std::runtime_error(
            "host prefix cache attachment terminal node is not resident");
    }
    return nodes[last_node].raw_end_token;
}

void HostPrefixCacheCoordinator::SharedState::ReleaseAttachment(
    std::uint64_t attachment_handle) {
    if (attachment_handle == 0) {
        return;
    }
    LocalAttachment attachment;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.release_requested) {
            throw std::runtime_error(
                "host prefix cache attachment release was already requested");
        }
        if (iter->second.pending_load_count != 0) {
            iter->second.release_requested = true;
            return;
        }
        attachment = std::move(iter->second);
        local_attachments.erase(iter);
    }
    ScopedPthreadMutexLock lock(&header->mutex);
    DecrementActiveRefsLocked(attachment.node_indices);
}

void HostPrefixCacheCoordinator::SharedState::BeginAttachmentLoad(
    std::uint64_t attachment_handle) {
    if (attachment_handle == 0) {
        throw std::invalid_argument(
            "host prefix cache load attachment handle must be non-zero");
    }
    std::vector<std::uint32_t> node_indices;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.release_requested) {
            throw std::runtime_error(
                "cannot begin load for a released host prefix cache attachment");
        }
        ++iter->second.pending_load_count;
        node_indices = iter->second.node_indices;
    }
    try {
        ScopedPthreadMutexLock lock(&header->mutex);
        UpdateLoadRefsLocked(node_indices, 1);
    } catch (...) {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter != local_attachments.end() &&
            iter->second.pending_load_count != 0) {
            --iter->second.pending_load_count;
        }
        throw;
    }
}

void HostPrefixCacheCoordinator::SharedState::EndAttachmentLoad(
    std::uint64_t attachment_handle) {
    if (attachment_handle == 0) {
        throw std::invalid_argument(
            "host prefix cache load attachment handle must be non-zero");
    }
    std::vector<std::uint32_t> node_indices;
    bool finalize_release = false;
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        auto iter = local_attachments.find(attachment_handle);
        if (iter == local_attachments.end()) {
            throw std::out_of_range(
                "unknown host prefix cache attachment handle");
        }
        if (iter->second.pending_load_count == 0) {
            throw std::runtime_error(
                "host prefix cache attachment pending load underflow");
        }
        --iter->second.pending_load_count;
        node_indices = iter->second.node_indices;
        finalize_release = iter->second.release_requested &&
                           iter->second.pending_load_count == 0;
        if (finalize_release) {
            local_attachments.erase(iter);
        }
    }
    ScopedPthreadMutexLock lock(&header->mutex);
    UpdateLoadRefsLocked(node_indices, -1);
    if (finalize_release) {
        DecrementActiveRefsLocked(node_indices);
    }
}

PrefixEvictionResult HostPrefixCacheCoordinator::SharedState::EvictUntilFree(
    std::uint32_t min_free_nodes, std::uint32_t min_free_group_entries,
    std::uint32_t min_free_page_handles, std::uint32_t max_scan_nodes) {
    PrefixEvictionResult result;
    ScopedPthreadMutexLock lock(&header->mutex);

    const auto has_enough_free_capacity = [this, min_free_nodes,
                                           min_free_group_entries,
                                           min_free_page_handles]() {
        const std::uint32_t free_nodes = CountFreeNodeSlotsLocked();
        return free_nodes >= min_free_nodes && TailArenaCapacityEnoughLocked(
                                                   min_free_group_entries,
                                                   min_free_page_handles);
    };
    const auto can_satisfy_after_compact = [this, min_free_nodes,
                                            min_free_group_entries,
                                            min_free_page_handles]() {
        const std::uint32_t free_nodes = CountFreeNodeSlotsLocked();
        return free_nodes >= min_free_nodes &&
               CompactedArenaCapacityEnoughLocked(min_free_group_entries,
                                                  min_free_page_handles);
    };

    if (has_enough_free_capacity()) {
        return result;
    }
    CompactArenasForCapacityLocked(min_free_group_entries,
                                   min_free_page_handles);
    if (has_enough_free_capacity()) {
        return result;
    }

    std::vector<std::uint32_t> candidates;
    candidates.reserve(header->resident_nodes);
    for (std::uint32_t index = 0; index < header->next_unused_node; ++index) {
        if (nodes[index].state ==
            static_cast<std::uint32_t>(EntryState::kResident)) {
            candidates.push_back(index);
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [this](std::uint32_t lhs, std::uint32_t rhs) {
                  return nodes[lhs].last_access_epoch <
                         nodes[rhs].last_access_epoch;
              });

    std::uint32_t scanned = 0;
    for (std::uint32_t node_index : candidates) {
        if (max_scan_nodes != 0 && scanned >= max_scan_nodes) {
            break;
        }
        ++scanned;
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        if (NodeIsProtectedLocked(node)) {
            ++result.protected_nodes;
            continue;
        }

        EvictNodeLocked(&node, &result);

        if (has_enough_free_capacity() || can_satisfy_after_compact()) {
            break;
        }
    }

    if (result.evicted_nodes != 0) {
        CompactArenasAfterEvictionIfUsefulLocked(min_free_group_entries,
                                                 min_free_page_handles);
    }
    header->evicted_nodes.fetch_add(result.evicted_nodes,
                                    std::memory_order_relaxed);
    header->eviction_protected_skips.fetch_add(result.protected_nodes,
                                               std::memory_order_relaxed);
    return result;
}

PrefixEvictionResult
HostPrefixCacheCoordinator::SharedState::EvictUntilReleasablePages(
    const std::vector<GroupPageRequirement>& requirements,
    std::uint32_t max_scan_nodes) {
    const auto required_pages = NormalizePageRequirements(requirements);
    PrefixEvictionResult result;
    if (required_pages.empty()) {
        return result;
    }

    ScopedPthreadMutexLock lock(&header->mutex);

    std::vector<std::uint32_t> candidates;
    candidates.reserve(header->resident_nodes);
    for (std::uint32_t index = 0; index < header->next_unused_node; ++index) {
        if (nodes[index].state ==
            static_cast<std::uint32_t>(EntryState::kResident)) {
            candidates.push_back(index);
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [this](std::uint32_t lhs, std::uint32_t rhs) {
                  return nodes[lhs].last_access_epoch <
                         nodes[rhs].last_access_epoch;
              });

    std::uint32_t scanned = 0;
    for (std::uint32_t node_index : candidates) {
        if (max_scan_nodes != 0 && scanned >= max_scan_nodes) {
            break;
        }
        ++scanned;
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        if (NodeIsProtectedLocked(node)) {
            ++result.protected_nodes;
            continue;
        }

        EvictNodeLocked(&node, &result);

        if (HasEnoughReleasablePages(result, required_pages)) {
            break;
        }
    }

    if (result.evicted_nodes != 0) {
        CompactArenasAfterEvictionIfUsefulLocked(0, 0);
    }
    header->evicted_nodes.fetch_add(result.evicted_nodes,
                                    std::memory_order_relaxed);
    header->eviction_protected_skips.fetch_add(result.protected_nodes,
                                               std::memory_order_relaxed);
    return result;
}

std::uint64_t HostPrefixCacheCoordinator::SharedState::CountReleasablePages(
    std::uint32_t group_id) const {
    ScopedPthreadMutexLock lock(&header->mutex);
    for (std::size_t i = 0; i < config.group_specs.size(); ++i) {
        if (group_specs[i].group_id == group_id) {
            return group_specs[i].releasable_pages;
        }
    }
    return 0;
}

PrefixEvictionResult
HostPrefixCacheCoordinator::SharedState::ClearUnprotected() {
    PrefixEvictionResult result;
    ScopedPthreadMutexLock lock(&header->mutex);

    for (std::uint32_t node_index = 0; node_index < header->next_unused_node;
         ++node_index) {
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        if (NodeIsProtectedLocked(node)) {
            ++result.protected_nodes;
            continue;
        }
        EvictNodeLocked(&node, &result);
    }

    if (result.evicted_nodes != 0) {
        CompactArenasAfterEvictionIfUsefulLocked(0, 0);
    }
    header->evicted_nodes.fetch_add(result.evicted_nodes,
                                    std::memory_order_relaxed);
    header->eviction_protected_skips.fetch_add(result.protected_nodes,
                                               std::memory_order_relaxed);
    return result;
}

PrefixEvictionResult HostPrefixCacheCoordinator::SharedState::ClearNamespace(
    PrefixDigest namespace_digest) {
    PrefixEvictionResult result;
    ScopedPthreadMutexLock lock(&header->mutex);

    for (std::uint32_t node_index = 0; node_index < header->next_unused_node;
         ++node_index) {
        SharedPrefixNode& node = nodes[node_index];
        if (node.state != static_cast<std::uint32_t>(EntryState::kResident)) {
            continue;
        }
        if (!DigestEquals(node.namespace_digest, namespace_digest)) {
            continue;
        }
        if (NodeIsProtectedLocked(node)) {
            ++result.protected_nodes;
            continue;
        }
        EvictNodeLocked(&node, &result);
    }

    if (result.evicted_nodes != 0) {
        CompactArenasAfterEvictionIfUsefulLocked(0, 0);
    }
    header->evicted_nodes.fetch_add(result.evicted_nodes,
                                    std::memory_order_relaxed);
    header->eviction_protected_skips.fetch_add(result.protected_nodes,
                                               std::memory_order_relaxed);
    return result;
}

HostPrefixCacheStats HostPrefixCacheCoordinator::SharedState::GetStats() const {
    HostPrefixCacheStats stats;
    {
        ScopedPthreadMutexLock lock(&header->mutex);
        stats.resident_nodes = header->resident_nodes;
        stats.pending_load_entries = header->pending_entries;
        stats.pending_load_refs = header->pending_refs;
        stats.used_group_entries =
            header->next_group_entry.load(std::memory_order_relaxed);
        stats.used_page_handles =
            header->next_page_handle.load(std::memory_order_relaxed);
        stats.lookup_hits =
            header->lookup_hits.load(std::memory_order_relaxed);
        stats.lookup_misses =
            header->lookup_misses.load(std::memory_order_relaxed);
        stats.evicted_nodes =
            header->evicted_nodes.load(std::memory_order_relaxed);
        stats.eviction_protected_skips =
            header->eviction_protected_skips.load(std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> attachment_lock(local_attachment_mutex);
        stats.active_attachments =
            static_cast<std::uint32_t>(local_attachments.size());
    }
    return stats;
}

HostPrefixCacheCoordinator::HostPrefixCacheCoordinator(
    HostPrefixCacheConfig config)
    : config_(std::move(config)) {
    if (config_.shm_name.empty()) {
        throw std::invalid_argument("HostPrefixCacheConfig.shm_name is empty");
    }
    if (config_.group_specs.empty()) {
        throw std::invalid_argument(
            "HostPrefixCacheConfig.group_specs is empty");
    }
    if (config_.max_nodes == 0 || config_.max_group_entries == 0 ||
        config_.max_page_handles == 0) {
        throw std::invalid_argument(
            "HostPrefixCacheConfig capacities must be positive");
    }
    bool has_required_group = false;
    for (const auto& spec : config_.group_specs) {
        ValidateGroupSpec(spec);
        has_required_group = has_required_group || spec.required_for_reuse;
    }
    if (!has_required_group) {
        throw std::invalid_argument(
            "HostPrefixCacheConfig needs at least one required group");
    }
    hash_block_tokens_ = config_.hash_block_tokens == 0
                             ? ComputeHashBlockTokens(config_.group_specs)
                             : config_.hash_block_tokens;
    commit_boundary_tokens_ = ComputeCommitBoundaryTokens(config_.group_specs);
    if (hash_block_tokens_ == 0 || commit_boundary_tokens_ == 0) {
        throw std::invalid_argument(
            "HostPrefixCacheConfig computed zero token boundary");
    }
    state_ =
        new SharedState(config_, hash_block_tokens_, commit_boundary_tokens_);
}

HostPrefixCacheCoordinator::~HostPrefixCacheCoordinator() {
    if (state_ != nullptr) {
        if (state_->mapping != nullptr && state_->total_bytes != 0) {
            munmap(state_->mapping, state_->total_bytes);
        }
        if (state_->shm_fd >= 0) {
            close(state_->shm_fd);
        }
        delete state_;
    }
}

void HostPrefixCacheCoordinator::Initialize(bool create_region) {
    state_->Initialize(create_region);
}

void HostPrefixCacheCoordinator::Reset() { state_->Reset(); }

int HostPrefixCacheCoordinator::memfd_fd() const { return state_->shm_fd; }

PrefixCommitResult HostPrefixCacheCoordinator::CommitPrefixPages(
    PrefixDigest namespace_digest, const std::vector<std::int64_t>& token_ids,
    std::uint32_t commit_tokens,
    const std::vector<GroupCommitPages>& group_pages, bool protect_active) {
    return state_->CommitPrefixPagesSpan(namespace_digest, token_ids.data(),
                                         token_ids.size(), commit_tokens,
                                         group_pages, protect_active);
}

PrefixCommitResult HostPrefixCacheCoordinator::CommitPrefixPagesSpan(
    PrefixDigest namespace_digest, const std::int64_t* token_ids,
    std::size_t token_count, std::uint32_t commit_tokens,
    const std::vector<GroupCommitPages>& group_pages, bool protect_active) {
    return state_->CommitPrefixPagesSpan(namespace_digest, token_ids,
                                         token_count, commit_tokens,
                                         group_pages, protect_active);
}

PrefixCommitResult HostPrefixCacheCoordinator::CommitPrefixPagesSpan(
    PrefixDigest namespace_digest, const std::int32_t* token_ids,
    std::size_t token_count, std::uint32_t commit_tokens,
    const std::vector<GroupCommitPages>& group_pages, bool protect_active) {
    return state_->CommitPrefixPagesSpan(namespace_digest, token_ids,
                                         token_count, commit_tokens,
                                         group_pages, protect_active);
}

PrefixCommitResult
HostPrefixCacheCoordinator::CommitPrefixPagesFromAttachmentSpan(
    PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
    const std::int64_t* suffix_token_ids, std::size_t suffix_token_count,
    std::uint32_t total_commit_tokens,
    const std::vector<GroupCommitPages>& suffix_group_pages,
    bool protect_active) {
    return state_->CommitPrefixPagesFromAttachmentSpan(
        namespace_digest, base_attachment_handle, suffix_token_ids,
        suffix_token_count, total_commit_tokens, suffix_group_pages,
        protect_active);
}

PrefixCommitResult
HostPrefixCacheCoordinator::CommitPrefixPagesFromAttachmentSpan(
    PrefixDigest namespace_digest, std::uint64_t base_attachment_handle,
    const std::int32_t* suffix_token_ids, std::size_t suffix_token_count,
    std::uint32_t total_commit_tokens,
    const std::vector<GroupCommitPages>& suffix_group_pages,
    bool protect_active) {
    return state_->CommitPrefixPagesFromAttachmentSpan(
        namespace_digest, base_attachment_handle, suffix_token_ids,
        suffix_token_count, total_commit_tokens, suffix_group_pages,
        protect_active);
}

PrefixLookupResult HostPrefixCacheCoordinator::LookupAndAttach(
    PrefixDigest namespace_digest, const std::vector<std::int64_t>& token_ids) {
    return state_->LookupAndAttachSpan(namespace_digest, token_ids.data(),
                                       token_ids.size(), true);
}

PrefixLookupResult HostPrefixCacheCoordinator::LookupAndAttachSpan(
    PrefixDigest namespace_digest, const std::int64_t* token_ids,
    std::size_t token_count, bool include_spans) {
    return state_->LookupAndAttachSpan(namespace_digest, token_ids, token_count,
                                       include_spans);
}

PrefixLookupResult HostPrefixCacheCoordinator::LookupAndAttachSpan(
    PrefixDigest namespace_digest, const std::int32_t* token_ids,
    std::size_t token_count, bool include_spans) {
    return state_->LookupAndAttachSpan(namespace_digest, token_ids, token_count,
                                       include_spans);
}

PrefixLookupResult HostPrefixCacheCoordinator::EstimateLookup(
    PrefixDigest namespace_digest, const std::vector<std::int64_t>& token_ids) {
    return state_->EstimateLookupSpan(namespace_digest, token_ids.data(),
                                      token_ids.size());
}

PrefixLookupResult HostPrefixCacheCoordinator::EstimateLookupSpan(
    PrefixDigest namespace_digest, const std::int64_t* token_ids,
    std::size_t token_count) {
    return state_->EstimateLookupSpan(namespace_digest, token_ids, token_count);
}

PrefixLookupResult HostPrefixCacheCoordinator::EstimateLookupSpan(
    PrefixDigest namespace_digest, const std::int32_t* token_ids,
    std::size_t token_count) {
    return state_->EstimateLookupSpan(namespace_digest, token_ids, token_count);
}

std::uint64_t HostPrefixCacheCoordinator::CloneAttachment(
    std::uint64_t attachment_handle) {
    return state_->CloneAttachment(attachment_handle);
}

std::uint32_t HostPrefixCacheCoordinator::AttachmentEndToken(
    std::uint64_t attachment_handle) const {
    return state_->AttachmentEndToken(attachment_handle);
}

void HostPrefixCacheCoordinator::ReleaseAttachment(
    std::uint64_t attachment_handle) {
    state_->ReleaseAttachment(attachment_handle);
}

void HostPrefixCacheCoordinator::BeginAttachmentLoad(
    std::uint64_t attachment_handle) {
    state_->BeginAttachmentLoad(attachment_handle);
}

void HostPrefixCacheCoordinator::EndAttachmentLoad(
    std::uint64_t attachment_handle) {
    state_->EndAttachmentLoad(attachment_handle);
}

PrefixEvictionResult HostPrefixCacheCoordinator::EvictUntilFree(
    std::uint32_t min_free_nodes, std::uint32_t min_free_group_entries,
    std::uint32_t min_free_page_handles, std::uint32_t max_scan_nodes) {
    return state_->EvictUntilFree(min_free_nodes, min_free_group_entries,
                                  min_free_page_handles, max_scan_nodes);
}

PrefixEvictionResult HostPrefixCacheCoordinator::EvictUntilReleasablePages(
    const std::vector<GroupPageRequirement>& requirements,
    std::uint32_t max_scan_nodes) {
    return state_->EvictUntilReleasablePages(requirements, max_scan_nodes);
}

PrefixEvictionResult HostPrefixCacheCoordinator::ClearUnprotected() {
    return state_->ClearUnprotected();
}

PrefixEvictionResult HostPrefixCacheCoordinator::ClearNamespace(
    PrefixDigest namespace_digest) {
    return state_->ClearNamespace(namespace_digest);
}

std::uint64_t HostPrefixCacheCoordinator::CountReleasablePages(
    std::uint32_t group_id) const {
    return state_->CountReleasablePages(group_id);
}

HostPrefixCacheStats HostPrefixCacheCoordinator::GetStats() const {
    return state_->GetStats();
}

}  // namespace batchgen::kv
