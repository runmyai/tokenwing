#include "llama-qsa-kv-tier.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

// Unit test for decoupled QSA tiered KV page table:
//   - VRAM -> RAM -> Direct-I/O NVMe -> VRAM byte-for-byte roundtrip
//   - Append-only write-once SSD TBW guard (zero duplicate NVMe writes on re-eviction)
//   - Per-QSA-layer LRU hit/miss telemetry & live miss rates
int main() {
    const std::string disk_path = "test_qsa_kv_tier_cold.kv";

    llama_qsa_kv_tier_config cfg;
    cfg.tier           = LLAMA_KV_OFFLOAD_NVME;
    cfg.n_qsa_layers   = 2;
    cfg.n_ctx_tokens   = 16384;
    cfg.vram_tokens    = 4096;   // 256 pages of 16 tokens (or small test below using budget=64)
    cfg.ram_tokens     = 4096;
    cfg.page_tokens    = 16;     // 32 KiB per page (16 tok * 2 KiB/tok per layer in BF16)
    cfg.indexer_budget = 2048;
    cfg.k_row_bytes    = 1024;   // 2 KV heads * 256 * 2B = 1024 B/tok
    cfg.v_row_bytes    = 1024;   // 2 KV heads * 256 * 2B = 1024 B/tok
    cfg.disk_path      = disk_path;

    llama_qsa_kv_tier tier(cfg);
    assert(tier.is_active());
    assert(tier.disk_direct_io_active());
    assert(tier.page_raw_bytes() == 32768u);
    assert(tier.page_aligned_bytes() == 32768u);
    assert(tier.n_vram_pages() == 256u); // 4096 / 16
    assert(tier.n_ram_pages()  == 256u);

    tier.register_layer(3, 0);
    tier.register_layer(7, 1);
    assert(tier.qsa_index_for_layer(3) == 0);
    assert(tier.qsa_index_for_layer(7) == 1);
    assert(tier.qsa_index_for_layer(0) == -1);

    const size_t pb = tier.page_raw_bytes();
    auto make_payload = [&](uint32_t layer, uint32_t pid) {
        std::vector<uint8_t> buf(pb);
        for (size_t i = 0; i < pb; ++i) {
            buf[i] = (uint8_t) ((layer * 131u + pid * 37u + (i & 0xffu) * 7u) & 0xffu);
        }
        return buf;
    };

    // Write 600 pages (> 256 VRAM + 256 RAM = 512), forcing 88 pages into append-only Direct-I/O NVMe!
    for (uint32_t pid = 0; pid < 600u; ++pid) {
        auto buf = make_payload(0, pid);
        const int32_t slot = tier.on_page_write(0, pid, buf.data(), /*is_complete=*/true, /*pin=*/(pid == 0));
        assert(slot >= 0 && slot < (int32_t) tier.n_vram_pages());
    }

    // Page 0 was pinned (sink page) -> MUST remain in VRAM!
    const auto e0 = tier.get_page_entry(0, 0);
    assert(e0.loc == LLAMA_QSA_KV_LOC_VRAM);

    // Page 1 (oldest unpinned) was evicted VRAM -> RAM -> Direct-I/O NVMe!
    const auto e1 = tier.get_page_entry(0, 1);
    assert(e1.loc == LLAMA_QSA_KV_LOC_NVME);
    assert(e1.has_disk_copy == 1);
    assert((e1.nvme_lba % 4096u) == 0);

    // Page 300 should be in warm Host RAM.
    const auto e300 = tier.get_page_entry(0, 300);
    assert(e300.loc == LLAMA_QSA_KV_LOC_RAM);

    // Page 599 (newest) should be in hot VRAM.
    const auto e599 = tier.get_page_entry(0, 599);
    assert(e599.loc == LLAMA_QSA_KV_LOC_VRAM);

    // Resolve [0 (VRAM), 300 (RAM), 1 (NVMe)] and verify bit-exact payload roundtrip!
    const uint32_t req[3] = { 0u, 300u, 1u };
    int32_t slots[3] = { -1, -1, -1 };
    const uint32_t promoted = tier.resolve_pages(0, req, 3, slots);
    assert(promoted == 2u); // 300 from RAM + 1 from NVMe
    assert(slots[0] >= 0 && slots[1] >= 0 && slots[2] >= 0);

    for (int k = 0; k < 3; ++k) {
        std::vector<uint8_t> got(pb, 0);
        assert(tier.read_vram_slot_emulated(0, slots[k], got.data(), pb));
        const auto exp = make_payload(0, req[k]);
        assert(std::memcmp(got.data(), exp.data(), pb) == 0);
    }

    llama_qsa_kv_stats st1{};
    tier.get_stats(&st1);
    assert(st1.vram_hits == 1);
    assert(st1.ram_hits == 1);
    assert(st1.nvme_hits == 1);
    assert(st1.bytes_nvme_read == pb);
    assert(st1.bytes_nvme_written >= 88u * pb);

    // Now force page 1 back out of VRAM -> RAM -> NVMe by writing 600 fresh pages (600..1199):
    // Because page 1 already has has_disk_copy==1, its re-eviction to NVMe MUST skip writing to disk (TBW guard)!
    const uint64_t writes_before = st1.bytes_nvme_written;
    for (uint32_t pid = 600u; pid < 1020u; ++pid) {
        auto buf = make_payload(0, pid);
        const int32_t slot = tier.on_page_write(0, pid, buf.data(), true, false);
        assert(slot >= 0);
    }
    // Touch > 512 distinct pages (480..1019 = 540 pages > 256 VRAM + 256 RAM) so page 1 is evicted VRAM -> RAM -> NVMe!
    std::vector<uint32_t> push_pages;
    for (uint32_t pid = 480u; pid < 1020u; ++pid) {
        if (pid != 1u) push_pages.push_back(pid);
    }
    // Wait: resolve in chunks smaller than n_vram_pages
    for (size_t off = 0; off < push_pages.size(); off += 128u) {
        const uint32_t cnt = (uint32_t) std::min<size_t>(128u, push_pages.size() - off);
        tier.resolve_pages(0, push_pages.data() + off, cnt, nullptr);
    }
    const auto e1_again = tier.get_page_entry(0, 1);
    assert(e1_again.loc == LLAMA_QSA_KV_LOC_NVME);
    assert(e1_again.has_disk_copy == 1);
    assert(e1_again.nvme_lba == e1.nvme_lba); // EXACT SAME LBA — zero write amplification!

    llama_qsa_kv_stats st2{};
    tier.get_stats(&st2);
    assert(st2.disk_writes_skipped_tbw >= 1);
    assert(st2.bytes_nvme_written >= writes_before);

    // Re-read page 1 from NVMe a second time and verify bit-exact payload still intact!
    const uint32_t p1 = 1u;
    int32_t s1 = -1;
    tier.resolve_pages(0, &p1, 1, &s1);
    assert(s1 >= 0);
    std::vector<uint8_t> got1(pb, 0);
    assert(tier.read_vram_slot_emulated(0, s1, got1.data(), pb));
    const auto exp1 = make_payload(0, 1u);
    assert(std::memcmp(got1.data(), exp1.data(), pb) == 0);

    std::remove(disk_path.c_str());
    printf("test-qsa-kv-tier: PASS (vram_hits=%llu ram_hits=%llu nvme_hits=%llu tbw_skipped=%llu ram_miss=%.4f nvme_miss=%.4f)\n",
           (unsigned long long) st2.vram_hits,
           (unsigned long long) st2.ram_hits,
           (unsigned long long) st2.nvme_hits,
           (unsigned long long) st2.disk_writes_skipped_tbw,
           st2.live_ram_miss_rate,
           st2.live_nvme_miss_rate);
    return 0;
}
