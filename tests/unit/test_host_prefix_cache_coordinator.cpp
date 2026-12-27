// Standalone CPU test. On Darwin force-include host_prefix_cache_darwin.h.
#include "host_prefix_cache_coordinator.h"

#include <cassert>
#include <chrono>
#include <ctime>
#include <iostream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using namespace batchgen::kv;

namespace {
HostPrefixCacheConfig Config(unsigned nodes, unsigned entries, unsigned block) {
    HostPrefixCacheConfig cfg;
    cfg.shm_name = "prefix-test";
    cfg.max_nodes = nodes;
    cfg.max_group_entries = cfg.max_page_handles = entries;
    cfg.group_specs = {{7, HostKVGroupSemantic::kFullKV, true, block}};
    return cfg;
}

PrefixCommitResult Put(HostPrefixCacheCoordinator& cache, unsigned id,
                       unsigned page) {
    return cache.CommitPrefixPages({id}, std::vector<std::int64_t>(64, id),
                                   64, {{7, {{page}}}});
}

void Lifecycle() {
    HostPrefixCacheCoordinator c(Config(3, 3, 64));
    c.Initialize(true);
    const std::vector<std::int64_t> tokens(64, 1);
    assert(Put(c, 1, 10).inserted_nodes == 1);
    assert(Put(c, 1, 11).existing_nodes == 1);
    auto hit = c.LookupAndAttach({1}, tokens);
    assert(hit.common_cached_tokens == 64);
    assert(hit.materialization_spans.at(0).pages.at(0).page_id == 10);
    Put(c, 2, 10);
    Put(c, 3, 30);
    assert(c.CountReleasablePages(7) == 1);
    try {
        Put(c, 4, 40);
        throw std::logic_error("expected node exhaustion");
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()) == "Host prefix cache node table is full");
    }
    c.BeginAttachmentLoad(hit.attachment_handle);
    c.BeginAttachmentLoad(hit.attachment_handle);
    c.ReleaseAttachment(hit.attachment_handle);
    assert(c.GetStats().pending_load_refs == 2);
    assert(c.EvictUntilFree(1, 1, 1, 0).evicted_nodes == 1);
    assert(c.GetStats().used_group_entries == 2);  // forced compaction
    assert(c.EstimateLookup({2}, std::vector<std::int64_t>(64, 2))
               .common_cached_tokens == 0);
    Put(c, 4, 40);
    c.EndAttachmentLoad(hit.attachment_handle);
    assert(c.GetStats().pending_load_entries == 1);
    assert(c.ClearNamespace({1}).protected_nodes == 1);
    c.EndAttachmentLoad(hit.attachment_handle);
    assert(c.GetStats().pending_load_entries == 0);
    assert(c.CountReleasablePages(7) == 3);
    assert(c.EvictUntilReleasablePages({{7, 1}}, 0).evicted_nodes == 1);
    assert(c.ClearUnprotected().evicted_nodes == 2);
    assert(c.ClearUnprotected().evicted_nodes == 0);
    for (unsigned i = 1; i <= 3; ++i) {
        assert(Put(c, i, i).inserted_nodes == 1);
    }
    for (unsigned i = 0; i < 10000; ++i) {
        auto a = c.LookupAndAttach({1}, tokens);
        assert(a.materialization_spans.at(0).pages.at(0).page_id == 1);
        assert(c.CountReleasablePages(7) == 2);
        c.ReleaseAttachment(a.attachment_handle);
    }
    assert(c.GetStats().active_attachments == 0);
    assert(c.ClearNamespace({1}).evicted_nodes == 1);
    const auto pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
#ifdef __APPLE__
        Put(c, 9, 90);  // inherited MAP_SHARED mapping
#else
        auto cfg = c.config();
        cfg.memfd_creator_pid = getppid();
        cfg.memfd_fd = c.memfd_fd();
        HostPrefixCacheCoordinator peer(cfg);
        peer.Initialize(false);
        Put(peer, 9, 90);
#endif
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(c.GetStats().resident_nodes == 3);
    assert(c.EstimateLookup({9}, std::vector<std::int64_t>(64, 9))
               .common_cached_tokens == 64);
    std::cout << "PASS lifecycle, compaction, 10000 attachments, fork\n";
}

void Rebuild() {
    // Leave one protected entry live while both hash indexes rebuild.
    HostPrefixCacheCoordinator c(Config(2048, 2048, 1));
    c.Initialize(true);
    auto pin = c.CommitPrefixPages({1}, {1}, 1, {{7, {{0}}}}, true);
    std::vector<std::int64_t> tokens(2047, 2);
    std::vector<GroupCommitPages> pages{{7, {}}};
    for (unsigned i = 1; i <= tokens.size(); ++i) {
        pages[0].pages.push_back({i});
    }
    for (unsigned round = 0; round < 3; ++round) {
        auto result = c.CommitPrefixPages({2}, tokens, tokens.size(), pages);
        assert(result.inserted_nodes == tokens.size());
        assert(c.ClearNamespace({2}).evicted_nodes == tokens.size());
        assert(c.CountReleasablePages(7) == 0);
#ifdef A1_INTERNAL
        c.state_->ValidateSharedState();
        assert(c.state_->header->node_tombstones == 0);
        assert(c.state_->header->page_tombstones == 0);
#endif
    }
    c.ReleaseAttachment(pin.active_attachment_handle);
    assert(c.CountReleasablePages(7) == 1);
    assert(c.ClearUnprotected().evicted_nodes == 1);
    std::cout << "PASS rebuild and refill\n";
}

// For white-box checks compile with -fno-access-control -DA1_INTERNAL
// and force-include host_prefix_cache_coordinator.cpp instead of linking it.
#ifdef A1_INTERNAL
void NodeInsertion() {
    constexpr unsigned n = 200000;
    HostPrefixCacheCoordinator c(Config(n, n, 64));
    c.Initialize(true);
    auto& state = *c.state_;
    state.ValidateSharedState();
    ++state.header->abi_version;
    try {
        state.ValidateSharedState();
        throw std::logic_error("accepted an incompatible shared header");
    } catch (const std::runtime_error&) {
        --state.header->abi_version;
    }
    // Isolate allocation and digest index insertion from token hashing,
    // page accounting and result construction in the public benchmark.
    const auto chain = BuildPrefixHashChain(
        {}, std::vector<std::int64_t>(64 * n, 42), 64);
    ScopedPthreadMutexLock lock(&state.header->mutex);
    const auto start = std::chrono::steady_clock::now();
    for (const auto& [end, digest] : chain) {
        const auto index = state.AllocateNodeLocked();
        auto& node = state.nodes[index];
        node.state = static_cast<std::uint32_t>(EntryState::kResident);
        node.raw_start_token = end - 64;
        node.raw_end_token = end;
        node.digest = digest;
        state.InsertNodeIndexLocked(digest, index);
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    assert(state.CountFreeNodeSlotsLocked() == 0);
    for (unsigned i = 0; i < n; ++i) {
        assert(state.FindNodeLocked(chain[i].second) == i);
    }
    std::cout << n << " nodes (allocation + index, prehashed 64-token blocks): "
              << std::chrono::duration<double, std::milli>(elapsed).count()
              << " ms wall" << std::endl;
}
#endif

void Benchmark(unsigned block) {
    constexpr unsigned n = 200000;
    HostPrefixCacheCoordinator c(Config(n, n, block));
    c.Initialize(true);
    std::vector<std::int64_t> tokens(1000 * block, 42);
    std::vector<GroupCommitPages> pages{{7, {}}};
    for (unsigned i = 0; i < 1000; ++i) {
        pages[0].pages.push_back({i});
    }
    const auto cpu = std::clock();
    auto start = std::chrono::steady_clock::now();
    unsigned inserted = 0;
    for (unsigned i = 0; i < n / 1000; ++i) {
        for (auto& page : pages[0].pages) {
            page.page_id += 1000;
        }
        inserted += c.CommitPrefixPages({i}, tokens, tokens.size(), pages)
                        .inserted_nodes;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double cpu_ms = (std::clock() - cpu) * 1000.0 / CLOCKS_PER_SEC;
    assert(inserted == n && c.GetStats().resident_nodes == n);
    assert(c.CountReleasablePages(7) == n);
    std::cout << inserted << " nodes (200 commits x 1000 blocks, "
              << block << " tokens/block): "
              << std::chrono::duration<double, std::milli>(elapsed).count()
              << " ms wall, " << cpu_ms << " ms CPU" << std::endl;
}
}  // namespace

void CloneAndSuffixCommit() {
    HostPrefixCacheCoordinator c(Config(16, 16, 64));
    c.Initialize(true);
    std::vector<std::int64_t> full_i64(256);
    std::vector<std::int32_t> full_i32(256);
    for (std::size_t i = 0; i < full_i64.size(); ++i) {
        full_i64[i] = static_cast<std::int64_t>(i * 7 + 3);
        full_i32[i] = static_cast<std::int32_t>(full_i64[i]);
    }
    // Commit first 2 blocks via int32 span.
    auto base = c.CommitPrefixPagesSpan(
        {42}, full_i32.data(), 128, 128, {{7, {{10}, {11}}}}, true);
    assert(base.inserted_nodes == 2);
    assert(base.existing_nodes == 0);
    assert(base.active_attachment_handle != 0);
    assert(c.AttachmentEndToken(base.active_attachment_handle) == 128);

    // Handle-only lookup returns no materialization spans.
    auto no_spans = c.LookupAndAttachSpan({42}, full_i32.data(), 128, false);
    assert(no_spans.common_cached_tokens == 128);
    assert(no_spans.attachment_handle != 0);
    assert(no_spans.materialization_spans.empty());

    // CloneAttachment bumps refcounts cleanly and survives source release.
    auto cloned = c.CloneAttachment(no_spans.attachment_handle);
    assert(cloned != 0 && cloned != no_spans.attachment_handle);
    assert(c.AttachmentEndToken(cloned) == 128);
    c.ReleaseAttachment(base.active_attachment_handle);
    c.ReleaseAttachment(no_spans.attachment_handle);
    assert(c.CountReleasablePages(7) == 0);  // still pinned by cloned

    // Suffix-only commit when total_commit_tokens <= base_tokens is a fast no-op.
    auto noop = c.CommitPrefixPagesFromAttachmentSpan(
        {42}, cloned, static_cast<const std::int64_t*>(nullptr), 0, 128, {}, true);
    assert(noop.committed_tokens == 128);
    assert(noop.inserted_nodes == 0);
    assert(noop.existing_nodes == 2);
    assert(noop.active_attachment_handle == 0);

    // Suffix-only commit for blocks 2..4 via int64 span produces bit-identical
    // hash chain to full commit from token 0.
    auto suf = c.CommitPrefixPagesFromAttachmentSpan(
        {42}, cloned, full_i64.data() + 128, 128, 256, {{7, {{12}, {13}}}}, true);
    assert(suf.committed_tokens == 256);
    assert(suf.inserted_nodes == 2);
    assert(suf.existing_nodes == 2);
    assert(suf.active_attachment_handle != 0);
    assert(suf.inserted_group_pages.size() == 1);
    assert(suf.inserted_group_pages[0].pages.size() == 2);
    assert(suf.inserted_group_pages[0].pages[0].page_id == 12);
    assert(suf.inserted_group_pages[0].pages[1].page_id == 13);

    // Full lookup from token 0 (int64 & int32) hits all 256 tokens & pages 10..13!
    auto full_hit = c.LookupAndAttachSpan({42}, full_i64.data(), 256, true);
    assert(full_hit.common_cached_tokens == 256);
    assert(full_hit.materialization_spans.size() == 1);
    const auto& pages = full_hit.materialization_spans[0].pages;
    assert(pages.size() == 4);
    assert(pages[0].page_id == 10 && pages[1].page_id == 11 &&
           pages[2].page_id == 12 && pages[3].page_id == 13);

    auto est_i32 = c.EstimateLookupSpan({42}, full_i32.data(), 256);
    assert(est_i32.common_cached_tokens == 256);

    c.ReleaseAttachment(cloned);
    c.ReleaseAttachment(suf.active_attachment_handle);
    c.ReleaseAttachment(full_hit.attachment_handle);
    assert(c.GetStats().active_attachments == 0);
    assert(c.CountReleasablePages(7) == 4);
    std::cout << "PASS clone_attachment, handle-only lookup, suffix commit, int32/int64 parity\n";
}

void ResetAfterOrphanedPinsAndPendingLoads() {
    HostPrefixCacheCoordinator c(Config(8, 8, 64));
    c.Initialize(true);
    const int original_fd = c.memfd_fd();
    const std::vector<std::int64_t> tokens(64, 77);

    // Commit with protect_active=true, attach, and start a pending load,
    // then drop the handles without releasing (simulating dead worker cohort).
    auto committed =
        c.CommitPrefixPages({1}, tokens, 64, {{7, {{10}}}}, /*protect_active=*/true);
    assert(committed.inserted_nodes == 1);
    assert(committed.active_attachment_handle != 0);
    auto attached = c.LookupAndAttach({1}, tokens);
    assert(attached.common_cached_tokens == 64);
    assert(attached.attachment_handle != 0);
    c.BeginAttachmentLoad(attached.attachment_handle);

    assert(c.CountReleasablePages(7) == 0);
    assert(c.ClearUnprotected().evicted_nodes == 0);
    const auto before = c.GetStats();
    assert(before.resident_nodes == 1);
    assert(before.active_attachments == 2);
    assert(before.pending_load_entries == 1);
    assert(before.pending_load_refs == 1);

    // Cohort-boundary reset clears all orphaned pins/loads in-place while
    // preserving the memfd descriptor.
    c.Reset();
    assert(c.memfd_fd() == original_fd);
    const auto after = c.GetStats();
    assert(after.resident_nodes == 0);
    assert(after.active_attachments == 0);
    assert(after.pending_load_entries == 0);
    assert(after.pending_load_refs == 0);
    assert(after.used_group_entries == 0);
    assert(after.used_page_handles == 0);
    assert(c.CountReleasablePages(7) == 0);
    assert(c.EstimateLookup({1}, tokens).common_cached_tokens == 0);
#ifdef A1_INTERNAL
    c.state_->ValidateSharedState();
#endif

    // Fresh cohort commits, looks up, and evicts cleanly after Reset().
    auto fresh = c.CommitPrefixPages({1}, tokens, 64, {{7, {{20}}}}, false);
    assert(fresh.inserted_nodes == 1);
    assert(c.CountReleasablePages(7) == 1);
    assert(c.ClearUnprotected().evicted_nodes == 1);
    assert(c.GetStats().resident_nodes == 0);
    std::cout << "PASS reset after orphaned pins and pending loads\n";
}

#if defined(A1_INTERNAL) && !defined(__APPLE__)
void ResetHealsOwnerDeadMutex() {
    HostPrefixCacheCoordinator c(Config(8, 8, 64));
    c.Initialize(true);
    const int original_fd = c.memfd_fd();
    assert(Put(c, 1, 10).inserted_nodes == 1);

    const auto pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        // Lock the shared robust mutex and die without unlocking -> EOWNERDEAD.
        const int rc = pthread_mutex_lock(&c.state_->header->mutex);
        _exit(rc == 0 ? 0 : 2);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    // Live-cohort fail-fast: GetStats() throws on EOWNERDEAD and again on
    // ENOTRECOVERABLE instead of reading potentially torn tables.
    bool threw_owner_dead = false;
    try {
        (void)c.GetStats();
    } catch (const std::runtime_error&) {
        threw_owner_dead = true;
    }
    assert(threw_owner_dead);

    bool threw_unrecoverable = false;
    try {
        (void)c.GetStats();
    } catch (const std::runtime_error&) {
        threw_unrecoverable = true;
    }
    assert(threw_unrecoverable);

    // Cohort-boundary Reset() re-initializes the robust mutex in-place.
    c.Reset();
    assert(c.memfd_fd() == original_fd);
    c.state_->ValidateSharedState();
    assert(c.GetStats().resident_nodes == 0);
    assert(Put(c, 2, 20).inserted_nodes == 1);

    // Verify a newly forked worker attaches cleanly through the same memfd_fd.
    const auto pid2 = fork();
    assert(pid2 >= 0);
    if (pid2 == 0) {
        auto cfg = c.config();
        cfg.memfd_creator_pid = getppid();
        cfg.memfd_fd = c.memfd_fd();
        HostPrefixCacheCoordinator peer(cfg);
        peer.Initialize(false);
        Put(peer, 3, 30);
        _exit(0);
    }
    assert(waitpid(pid2, &status, 0) == pid2);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(c.GetStats().resident_nodes == 2);
    std::cout << "PASS reset heals EOWNERDEAD / ENOTRECOVERABLE mutex\n";
}
#endif

int main() {
    Lifecycle();
    CloneAndSuffixCommit();
    ResetAfterOrphanedPinsAndPendingLoads();
    Rebuild();
#ifdef A1_INTERNAL
    NodeInsertion();
#ifndef __APPLE__
    ResetHealsOwnerDeadMutex();
#endif
#endif
    Benchmark(1);
    Benchmark(64);
}
