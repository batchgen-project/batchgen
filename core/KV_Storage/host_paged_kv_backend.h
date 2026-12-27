#ifndef HOST_PAGED_KV_BACKEND_H_
#define HOST_PAGED_KV_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace batchgen::kv {

using LayerMapping = std::vector<std::int32_t>;

// How the bytes of ONE host K page are arranged.
//
// kContiguousAoS   token-major records: token t occupies
//                  [t * k_token_bytes, (t + 1) * k_token_bytes).
// kPageSplitFp8Scale  the SoA page DeepGEMM's fp8_paged_mqa_logits reads:
//                  [page_size_tokens * data_bytes   e4m3 K bytes]
//                  [page_size_tokens * 4            fp32 scale bytes]
//                  with ONE fp32 scale per token (quantization block size ==
//                  the token's data bytes). k_head_dim carries the TOTAL byte
//                  count per token (data + scale), so every page/layer/region
//                  size and the page identity stay a plain product.
enum class HostKVPageFormat : std::uint32_t {
    kContiguousAoS = 0,
    kPageSplitFp8Scale = 1,
};

// One fp32 scale per token in kPageSplitFp8Scale.
inline constexpr std::size_t kHostKVScaleBytesPerToken = 4;

inline std::string ToString(HostKVPageFormat format) {
    switch (format) {
        case HostKVPageFormat::kContiguousAoS:
            return "contiguous_aos";
        case HostKVPageFormat::kPageSplitFp8Scale:
            return "page_split_fp8_scale";
    }
    return "unknown";
}

// A whole-region walk, produced only by CollectAuditedStats(). It is
// O(sequence_table_capacity + num_pages) under both region mutexes, so it is
// for a periodic health line, never for a per-step path.
struct HostPagedKVSequenceAudit {
    // Sequence-table occupancy; the three always sum to the capacity.
    std::size_t live_entries = 0;
    std::size_t tombstone_entries = 0;
    std::size_t empty_entries = 0;
    // Pages held by live sequence entries (sum of their page counts), and
    // pages parked as prefix-resident, which belong to no sequence entry.
    std::size_t live_sequence_pages = 0;
    std::size_t prefix_resident_pages = 0;
    // used_pages - (live_sequence_pages + prefix_resident_pages). Exactly 0
    // when the region is quiescent; a page leak (popped off the free stack and
    // reachable from nothing) makes it positive. Another process's acquire or
    // release that is between its two critical sections when the walk runs
    // shows up as a transient positive bounded by that request's pages, so
    // only a value that persists or grows across walks indicates a leak.
    std::int64_t page_identity_delta = 0;
};

struct HostPagedKVStats {
    std::size_t num_total_pages = 0;
    std::size_t num_free_pages = 0;
    std::size_t num_used_pages = 0;
    std::size_t num_active_sequences = 0;
    std::size_t sequence_table_capacity = 0;
    std::size_t total_bytes = 0;
    // Lifetime counters of the shared region, kept in its header so every
    // attached process reads the same values. Inserted counts committed new
    // sequence entries, released counts ReleaseSequence calls, and
    // acquire_failures counts acquires the region refused once the request
    // was valid (out of free pages, or the sequence table full).
    std::uint64_t sequences_inserted = 0;
    std::uint64_t sequences_released = 0;
    std::uint64_t acquire_failures = 0;
    // Present only in CollectAuditedStats() results.
    std::optional<HostPagedKVSequenceAudit> audit;
};

struct HostPagedKVConfig {
    std::string shm_name;
    std::size_t num_layers = 0;
    std::size_t num_pages = 0;
    std::size_t page_size_tokens = 0;
    std::size_t num_k_heads = 0;
    std::size_t k_head_dim = 0;
    std::size_t num_v_heads = 0;
    std::size_t v_head_dim = 0;
    std::size_t k_element_size_bytes = 0;
    std::size_t v_element_size_bytes = 0;
    // Typed K regions include the token encoding in the shared layout.
    // An empty dtype preserves the layout identity of existing raw regions.
    std::string k_dtype;
    std::size_t sequence_table_capacity = 0;
    std::size_t alignment_bytes = 64;
    // Arrangement of the bytes inside one K page. It changes where a token's
    // bytes live, so it IS part of the physical layout and is hashed into the
    // shared-memory config fingerprint: a creator and an attacher that
    // disagree fail loud instead of reading each other's tokens as noise.
    HostKVPageFormat page_format = HostKVPageFormat::kContiguousAoS;
    // Transparent huge pages for the region (--fast-init). Purely a paging
    // hint: it changes neither the layout nor the lifetime of the region, so
    // it is deliberately absent from HashHostKVConfig().
    bool enable_thp = false;
    int memfd_creator_pid = -1;
    int memfd_fd = -1;
    LayerMapping logical_to_physical_layer;
    std::string logger_name;  // Custom logger name (empty = use default)
    // Level this component's logger is created at. The config-only
    // constructors have no EngineConfig to read, so the level travels with the
    // config: BuildHostPagedKVConfig() copies it out of
    // basic_config.log_level, and the Python builders set it from the
    // process-wide configured level.
    std::string log_level = "info";
    // Creator-only placement does not affect the shared layout or its hash.
    std::vector<int> allowed_numa_nodes;
};

inline std::uint64_t HashCombine(std::uint64_t seed, std::uint64_t value) {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    return seed;
}

namespace detail {

inline HostPagedKVConfig SanitizeConfig(HostPagedKVConfig config) {
    if (config.sequence_table_capacity == 0) {
        config.sequence_table_capacity = config.num_pages;
    }
    if (config.alignment_bytes == 0) {
        config.alignment_bytes = 64;
    }
    std::vector<std::string> errors;
    if (config.num_layers == 0) {
        errors.emplace_back("num_layers must be > 0");
    }
    if (config.num_pages == 0) {
        errors.emplace_back("num_pages must be > 0");
    }
    if (config.page_size_tokens == 0) {
        errors.emplace_back("page_size_tokens must be > 0");
    }
    if (config.num_k_heads == 0) {
        errors.emplace_back("num_k_heads must be > 0");
    }
    if (config.k_head_dim == 0) {
        errors.emplace_back("k_head_dim must be > 0");
    }
    if (config.k_element_size_bytes == 0) {
        errors.emplace_back("k_element_size_bytes must be > 0");
    }
    if (!config.k_dtype.empty()) {
        const bool packed_fp8 = config.k_dtype == "fp8-packed-656";
        const std::size_t dtype_bytes = config.k_dtype == "bfloat16" ? 2 :
            (config.k_dtype == "float8_e4m3fn" || packed_fp8) ? 1 : 0;
        if (dtype_bytes == 0 || dtype_bytes != config.k_element_size_bytes) {
            errors.emplace_back("k_dtype does not match k_element_size_bytes: " +
                                config.k_dtype);
        }
        if (config.page_format != HostKVPageFormat::kContiguousAoS) {
            errors.emplace_back("k_dtype requires contiguous_aos");
        }
        if (packed_fp8 && (config.k_head_dim != 656 || config.num_k_heads != 1 ||
                          config.num_v_heads != 0)) {
            errors.emplace_back("fp8-packed-656 requires a single 656-byte K record and no V");
        }
    }
    if (config.page_format == HostKVPageFormat::kPageSplitFp8Scale) {
        // The page-split page is one SoA block per region, so it carries no
        // head dimension and no V cache, its data elements are e4m3 bytes,
        // and k_head_dim is the per-token BYTE count (data + one fp32 scale).
        if (config.num_k_heads != 1) {
            errors.emplace_back(
                "page_split_fp8_scale requires num_k_heads == 1");
        }
        if (config.k_element_size_bytes != 1) {
            errors.emplace_back(
                "page_split_fp8_scale requires k_element_size_bytes == 1 "
                "(k_head_dim is a byte count)");
        }
        if (config.num_v_heads != 0) {
            errors.emplace_back(
                "page_split_fp8_scale requires num_v_heads == 0");
        }
        if (config.k_head_dim <= kHostKVScaleBytesPerToken) {
            errors.emplace_back(
                "page_split_fp8_scale requires k_head_dim > 4 (data bytes + "
                "one fp32 scale)");
        } else if ((config.k_head_dim - kHostKVScaleBytesPerToken) % 16 != 0) {
            errors.emplace_back(
                "page_split_fp8_scale requires (k_head_dim - 4) to be a "
                "multiple of 16");
        }
    }
    for (std::size_t logical_layer = 0;
         logical_layer < config.logical_to_physical_layer.size();
         ++logical_layer) {
        const std::int32_t physical_layer =
            config.logical_to_physical_layer[logical_layer];
        if (physical_layer < -1) {
            std::ostringstream oss;
            oss << "logical_to_physical_layer[" << logical_layer
                << "] must be >= -1";
            errors.emplace_back(oss.str());
            continue;
        }
        if (config.num_layers > 0 && physical_layer >= 0 &&
            static_cast<std::size_t>(physical_layer) >= config.num_layers) {
            std::ostringstream oss;
            oss << "logical_to_physical_layer[" << logical_layer
                << "] physical layer id " << physical_layer
                << " must be < num_layers (" << config.num_layers << ")";
            errors.emplace_back(oss.str());
        }
    }
    if (!errors.empty()) {
        std::string message = "Invalid HostPagedKVConfig: ";
        for (std::size_t i = 0; i < errors.size(); ++i) {
            message.append(errors[i]);
            if (i + 1 < errors.size()) {
                message.append(", ");
            }
        }
        message.append(" (shm_name='" + config.shm_name + "')");
        throw std::invalid_argument(message);
    }
    if (config.num_v_heads == 0) {
        config.v_head_dim = 0;
        config.v_element_size_bytes = 0;
    } else {
        if (config.v_head_dim == 0) {
            config.v_head_dim = config.k_head_dim;
        }
        if (config.v_element_size_bytes == 0) {
            config.v_element_size_bytes = config.k_element_size_bytes;
        }
    }
    return config;
}

inline std::size_t AlignUp(std::size_t value, std::size_t alignment) {
    if (alignment == 0) {
        return value;
    }
    const std::size_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    return value + (alignment - remainder);
}

}  // namespace detail

inline void AppendLogicalLayerMapping(std::ostringstream& oss,
                                      const LayerMapping& mapping) {
    oss << '[';
    constexpr std::size_t kMaxEntriesToPrint = 32;
    const std::size_t entries =
        mapping.size() < kMaxEntriesToPrint ? mapping.size()
                                            : kMaxEntriesToPrint;
    for (std::size_t i = 0; i < entries; ++i) {
        if (i != 0) {
            oss << ',';
        }
        oss << mapping[i];
    }
    if (mapping.size() > entries) {
        if (entries != 0) {
            oss << ',';
        }
        oss << "...(" << mapping.size() << " total)";
    }
    oss << ']';
}

inline std::string ToString(const HostPagedKVConfig& config) {
    std::ostringstream oss;
    oss << "HostPagedKVConfig(shm_name='" << config.shm_name
        << "', num_layers=" << config.num_layers
        << ", num_pages=" << config.num_pages
        << ", page_size_tokens=" << config.page_size_tokens
        << ", num_k_heads=" << config.num_k_heads
        << ", k_head_dim=" << config.k_head_dim
        << ", num_v_heads=" << config.num_v_heads
        << ", v_head_dim=" << config.v_head_dim
        << ", k_element_size_bytes=" << config.k_element_size_bytes
        << ", k_dtype='" << config.k_dtype << "'"
        << ", v_element_size_bytes=" << config.v_element_size_bytes
        << ", sequence_table_capacity=" << config.sequence_table_capacity
        << ", alignment_bytes=" << config.alignment_bytes
        << ", page_format=" << ToString(config.page_format)
        << ", logical_to_physical_layer=";
    AppendLogicalLayerMapping(oss, config.logical_to_physical_layer);
    oss << ")";
    return oss.str();
}

inline std::string ToString(const HostPagedKVStats& stats) {
    std::ostringstream oss;
    oss << "HostPagedKVStats(total_pages=" << stats.num_total_pages
        << ", free_pages=" << stats.num_free_pages
        << ", used_pages=" << stats.num_used_pages
        << ", active_sequences=" << stats.num_active_sequences
        << ", sequence_table_capacity=" << stats.sequence_table_capacity
        << ", total_bytes=" << stats.total_bytes
        << ", sequences_inserted=" << stats.sequences_inserted
        << ", sequences_released=" << stats.sequences_released
        << ", acquire_failures=" << stats.acquire_failures;
    if (stats.audit.has_value()) {
        const HostPagedKVSequenceAudit& audit = *stats.audit;
        oss << ", live_entries=" << audit.live_entries
            << ", tombstone_entries=" << audit.tombstone_entries
            << ", empty_entries=" << audit.empty_entries
            << ", live_sequence_pages=" << audit.live_sequence_pages
            << ", prefix_resident_pages=" << audit.prefix_resident_pages
            << ", page_identity_delta=" << audit.page_identity_delta;
    }
    oss << ")";
    return oss.str();
}

inline std::uint64_t HashHostKVConfig(const HostPagedKVConfig& config) {
    const HostPagedKVConfig sanitized = detail::SanitizeConfig(config);
    std::uint64_t seed = 0;
    seed = HashCombine(seed, sanitized.num_layers);
    seed = HashCombine(seed, sanitized.num_pages);
    seed = HashCombine(seed, sanitized.page_size_tokens);
    seed = HashCombine(seed, sanitized.num_k_heads);
    seed = HashCombine(seed, sanitized.k_head_dim);
    seed = HashCombine(seed, sanitized.num_v_heads);
    seed = HashCombine(seed, sanitized.v_head_dim);
    seed = HashCombine(seed, sanitized.k_element_size_bytes);
    seed = HashCombine(seed, sanitized.v_element_size_bytes);
    seed = HashCombine(seed, sanitized.sequence_table_capacity);
    seed = HashCombine(seed, sanitized.alignment_bytes);
    // The page format moves a token's bytes inside its page, so a creator and
    // an attacher must agree on it exactly like they agree on the dimensions.
    seed = HashCombine(
        seed, static_cast<std::uint64_t>(sanitized.page_format));
    for (unsigned char byte : sanitized.k_dtype) {
        seed = HashCombine(seed, byte);
    }
    // logical_to_physical_layer is view-level routing. It does not change the
    // physical shared-memory layout, so it is intentionally excluded here.
    // enable_thp is likewise excluded: the creator and an attacher must agree
    // on the layout, not on their paging hints.
    return seed;
}

class HostPagedKVBackend {
   public:
    HostPagedKVBackend(HostPagedKVConfig config, std::size_t data_bytes,
                       std::uint64_t layout_fingerprint, bool has_v_cache);
    HostPagedKVBackend(const HostPagedKVBackend&) = delete;
    HostPagedKVBackend& operator=(const HostPagedKVBackend&) = delete;
    HostPagedKVBackend(HostPagedKVBackend&&) = delete;
    HostPagedKVBackend& operator=(HostPagedKVBackend&&) = delete;
    ~HostPagedKVBackend();

    void Initialize(bool create_region);

    std::vector<std::int32_t> AcquirePages(std::int64_t sequence_id,
                                           std::size_t num_pages);

    std::vector<std::vector<std::int32_t>> AcquirePagesForSequences(
        const std::vector<std::int64_t>& sequence_ids,
        const std::vector<std::size_t>& num_tokens);

    void ReleaseSequence(std::int64_t sequence_id);

    void ReleaseSequences(const std::vector<std::int64_t>& sequence_ids);

    // Count live entries in the shared sequence table without walking
    // potentially torn page_links, then rebuild the allocator's free state to
    // reclaim all config.num_pages pages (including prefix-resident pages)
    // back to fresh allocator state. Requires that no worker is attached (the
    // server's cohort reconcile). Never writes the host-KV data region.
    void ReleaseAllSequences();

    std::vector<std::int32_t> ReleaseSequencePrefixPages(
        std::int64_t sequence_id, std::size_t num_pages);

    std::vector<std::int32_t> RetainSequencePages(
        std::int64_t sequence_id,
        const std::vector<std::int32_t>& page_ids);

    void ReleaseResidentPages(const std::vector<std::int32_t>& page_ids);

    std::vector<std::int32_t> SequencePages(
        std::int64_t sequence_id, std::optional<std::size_t> max_pages) const;

    // O(1): header counters only, no lock. Safe on any path.
    HostPagedKVStats CollectStats() const;

    // CollectStats() plus a full sequence-table and page-owner walk taken
    // under allocation_mutex then sequence_mutex (the file's lock order), so
    // the counts and the walk are one consistent snapshot. It blocks every
    // acquire and release on the region for the duration of the walk: call it
    // from a periodic health line, never per step.
    HostPagedKVStats CollectAuditedStats() const;

    std::byte* DataBase();
    const std::byte* DataBase() const;

    const HostPagedKVConfig& config() const { return config_; }
    bool has_v_cache() const { return has_v_cache_; }
    int memfd_fd() const;

   private:
    struct SharedState;

    HostPagedKVConfig config_;
    std::size_t data_bytes_ = 0;
    std::uint64_t layout_fingerprint_ = 0;
    bool has_v_cache_ = false;
    std::unique_ptr<SharedState> state_;
};

}  // namespace batchgen::kv

#endif  // HOST_PAGED_KV_BACKEND_H_
