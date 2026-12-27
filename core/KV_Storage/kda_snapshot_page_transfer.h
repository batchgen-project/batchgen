#pragma once

// KDA snapshot page transfer planner (header-only, C++17 standard library
// only -- no CUDA or Torch includes, so it compiles and is unit-tested on a
// CPU-only host).
//
// The byte-mapping contract mirrors
// batchgen/prefix_reuse/trajectory_commit.py::_plan_page_segments: the
// buffer spans of one transfer item are consumed, in order, into
//
//     for window in item.windows          (ascending KV group id)
//       for layer in group.layer_base_ptrs  (PHYSICAL address order)
//         for run in window.runs          (maximal runs of consecutive pages)
//           room = run.count * page_bytes at layer_base + first * page_bytes
//
// and planning stops as soon as the spans are exhausted; windows past the
// payload are reserved capacity and are never touched. A copy never crosses
// a layer boundary, because each layer extent is a separate pinned-memory
// registration (host_paged_kv_worker_view.h RegisterPinnedMemory).
//
// The whole plan is built and validated before any byte is copied or any
// DMA is submitted. Validation errors throw std::invalid_argument with the
// same phrases the Python reference raises as SnapshotArenaCorrupt.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace batchgen::kv::kda_snapshot {

inline constexpr const char* kPageOutsideRegion =
    "snapshot page outside Host KV region";
inline constexpr const char* kNullHostPage = "null Host KV page";
inline constexpr const char* kExceedsWindow =
    "snapshot exceeds Host KV page window";

// One KV group's Host page region: page p of the layer at position i lives at
// layer_base_ptrs[i] + p * page_bytes, for p in [0, page_count).
struct PageGroup {
    std::vector<std::uintptr_t> layer_base_ptrs;
    std::size_t page_bytes = 0;
    std::int64_t page_count = 0;
};

struct PageRun {
    std::int64_t first_page = 0;
    std::int64_t count = 0;
};

// group = index into the groups vector (not the KV group id).
struct GroupWindow {
    std::size_t group = 0;
    std::vector<PageRun> runs;
};

struct BufferSpan {
    std::uintptr_t address = 0;
    std::size_t bytes = 0;
};

struct TransferItem {
    std::vector<GroupWindow> windows;
    std::vector<BufferSpan> spans;
};

// One contiguous copy between a Host page range and a buffer range. `layer`
// is the position in the group's layer_base_ptrs (physical order).
struct CopySegment {
    std::uintptr_t host = 0;
    std::uintptr_t buffer = 0;
    std::size_t bytes = 0;
    std::size_t group = 0;
    std::size_t layer = 0;
};

namespace detail {

[[noreturn]] inline void Fail(const char* phrase, const std::string& detail = {}) {
    std::string message(phrase);
    if (!detail.empty()) {
        message += ": ";
        message += detail;
    }
    throw std::invalid_argument(message);
}

inline bool MulOverflows(std::size_t a, std::size_t b, std::size_t* out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

inline bool AddOverflows(std::uintptr_t a, std::uintptr_t b, std::uintptr_t* out) {
    if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
        return true;
    }
    *out = a + b;
    return false;
}

inline void ValidateGroups(const std::vector<PageGroup>& groups) {
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const PageGroup& group = groups[g];
        if (group.page_bytes == 0) {
            throw std::invalid_argument(
                "invalid Host KV page group " + std::to_string(g) +
                ": page_bytes must be positive");
        }
        if (group.page_count < 0) {
            throw std::invalid_argument(
                "invalid Host KV page group " + std::to_string(g) +
                ": negative page_count");
        }
        std::size_t extent = 0;
        if (MulOverflows(static_cast<std::size_t>(group.page_count),
                         group.page_bytes, &extent)) {
            throw std::invalid_argument(
                "invalid Host KV page group " + std::to_string(g) +
                ": page extent overflows");
        }
        for (const std::uintptr_t base : group.layer_base_ptrs) {
            if (base == 0) {
                Fail(kNullHostPage, "group " + std::to_string(g));
            }
            std::uintptr_t end = 0;
            if (AddOverflows(base, extent, &end)) {
                throw std::invalid_argument(
                    "invalid Host KV page group " + std::to_string(g) +
                    ": layer extent overflows the address space");
            }
        }
    }
}

inline void ValidateWindow(const std::vector<PageGroup>& groups,
                           const GroupWindow& window) {
    if (window.group >= groups.size()) {
        Fail(kPageOutsideRegion,
             "group index " + std::to_string(window.group) + " out of range");
    }
    const std::int64_t page_count = groups[window.group].page_count;
    for (const PageRun& run : window.runs) {
        if (run.first_page < 0 || run.count <= 0 || run.first_page >= page_count ||
            run.count > page_count - run.first_page) {
            Fail(kPageOutsideRegion,
                 "run [" + std::to_string(run.first_page) + ", +" +
                     std::to_string(run.count) + ") of " +
                     std::to_string(page_count) + " page(s)");
        }
    }
}

}  // namespace detail

// Plan every item's copies. Validates groups, every window of every item and
// every span before returning; nothing is copied here.
inline std::vector<CopySegment> PlanSnapshotPageCopies(
    const std::vector<PageGroup>& groups, const std::vector<TransferItem>& items) {
    detail::ValidateGroups(groups);
    std::vector<CopySegment> segments;
    for (const TransferItem& item : items) {
        for (const GroupWindow& window : item.windows) {
            detail::ValidateWindow(groups, window);
        }
        std::size_t remaining = 0;
        for (const BufferSpan& span : item.spans) {
            std::uintptr_t end = 0;
            if (span.bytes != 0 && span.address == 0) {
                throw std::invalid_argument("null snapshot buffer span");
            }
            if (detail::AddOverflows(span.address, span.bytes, &end) ||
                span.bytes > std::numeric_limits<std::size_t>::max() - remaining) {
                throw std::invalid_argument(
                    "snapshot buffer span overflows the address space");
            }
            remaining += span.bytes;
        }
        if (remaining == 0) {
            continue;
        }
        const std::size_t item_begin = segments.size();
        std::size_t span_index = 0;
        std::size_t span_offset = 0;
        for (const GroupWindow& window : item.windows) {
            const PageGroup& group = groups[window.group];
            for (std::size_t layer = 0; layer < group.layer_base_ptrs.size(); ++layer) {
                const std::uintptr_t base = group.layer_base_ptrs[layer];
                for (const PageRun& run : window.runs) {
                    // Validated: first + count <= page_count, and the whole
                    // layer extent fits the address space.
                    std::uintptr_t host =
                        base + static_cast<std::uintptr_t>(run.first_page) * group.page_bytes;
                    std::size_t room = static_cast<std::size_t>(run.count) * group.page_bytes;
                    while (room != 0 && remaining != 0) {
                        while (item.spans[span_index].bytes == span_offset) {
                            ++span_index;
                            span_offset = 0;
                        }
                        const BufferSpan& span = item.spans[span_index];
                        const std::size_t available = span.bytes - span_offset;
                        const std::size_t take = room < available ? room : available;
                        const std::uintptr_t buffer = span.address + span_offset;
                        bool merged = false;
                        if (segments.size() > item_begin) {
                            CopySegment& last = segments.back();
                            if (last.group == window.group && last.layer == layer &&
                                last.host + last.bytes == host &&
                                last.buffer + last.bytes == buffer) {
                                last.bytes += take;
                                merged = true;
                            }
                        }
                        if (!merged) {
                            segments.push_back(
                                CopySegment{host, buffer, take, window.group, layer});
                        }
                        host += take;
                        room -= take;
                        span_offset += take;
                        remaining -= take;
                    }
                    if (remaining == 0) {
                        break;
                    }
                }
                if (remaining == 0) {
                    break;
                }
            }
            if (remaining == 0) {
                break;
            }
        }
        if (remaining != 0) {
            detail::Fail(kExceedsWindow);
        }
    }
    return segments;
}

// Host-memory copy of a validated plan. Returns the bytes copied.
inline std::size_t CopySnapshotPagesCpu(const std::vector<CopySegment>& segments,
                                        bool to_host_pages) {
    std::size_t copied = 0;
    for (const CopySegment& segment : segments) {
        void* host = reinterpret_cast<void*>(segment.host);
        void* buffer = reinterpret_cast<void*>(segment.buffer);
        if (to_host_pages) {
            std::memcpy(host, buffer, segment.bytes);
        } else {
            std::memcpy(buffer, host, segment.bytes);
        }
        copied += segment.bytes;
    }
    return copied;
}

}  // namespace batchgen::kv::kda_snapshot
