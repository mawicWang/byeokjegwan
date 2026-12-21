// High-speed C++17 Native Batched MCTS Tree Engine for 碧蹄馆之战 (Byeokjegwan 1593).
// Arena-allocated flat node/edge pools, exact PUCT + Virtual Loss + Dirichlet root noise
// + native chance-node sampling + subtree reuse + 2-way set-associative POD state cache.
//
// Includes bjg_fast.cpp directly so all engine calls inline at -O3 and libbjg_mcts.dylib
// is completely self-contained (zero risk of touching an already-loaded libbjg_fast.dylib).

#include "bjg_fast.cpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace bjg_mcts {

using namespace bjg;

// ---------------- Fast 64-bit Hash (WyHash-style mix) ----------------

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_bytes(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h ^= tail;
        h *= 0x100000001b3ULL;
    }
    return splitmix64(h);
}

// ---------------- Canonical State Cache ----------------

struct CacheKey {
    EngineState eng;
};

static inline void make_cache_key(const EngineState& src, CacheKey& dst) {
    dst.eng = src;
    if (!dst.eng.combat_active) {
        dst.eng.combat_attacker = -1;
        dst.eng.combat_defender = -1;
        dst.eng.combat_contrib_len = 0;
        std::memset(dst.eng.combat_contribs, 0, sizeof(dst.eng.combat_contribs));
    } else if (dst.eng.combat_contrib_len < 6) {
        std::memset(dst.eng.combat_contribs + dst.eng.combat_contrib_len, 0,
                    6 - dst.eng.combat_contrib_len);
    }
    if (dst.eng.phase != PH_ADVANCE) {
        dst.eng.advance_len = 0;
        dst.eng.advance_cell = -1;
        std::memset(dst.eng.advance_queue, 0, sizeof(dst.eng.advance_queue));
    } else if (dst.eng.advance_len < 6) {
        std::memset(dst.eng.advance_queue + dst.eng.advance_len, 0,
                    6 - dst.eng.advance_len);
    }
    if (dst.eng.phase != PH_BOMBARD) {
        dst.eng.bombard_shots = 0;
        dst.eng.after_bombard_unit = -1;
        dst.eng.after_bombard_target = -1;
        dst.eng.after_bombard_crossed = 0;
    }
}

struct CacheEntry {
    CacheKey key;
    uint64_t hash;
    uint64_t prior_pos;  // monotonic write position in priors_arena
    float val;
    uint16_t n_legal;
    uint8_t occupied;
};

struct StateCache {
    size_t n_buckets = 0;  // power of 2; 2-way set-associative -> 2 * n_buckets entries
    std::vector<CacheEntry> table;
    std::vector<float> priors_arena;
    uint64_t arena_cap = 0;
    uint64_t arena_write_pos = 0;

    void init(int capacity) {
        if (capacity <= 0) {
            n_buckets = 0;
            table.clear();
            priors_arena.clear();
            arena_cap = 0;
            arena_write_pos = 0;
            return;
        }
        size_t b = 1;
        size_t target_buckets = static_cast<size_t>((capacity + 1) / 2);
        while (b < target_buckets) b <<= 1;
        n_buckets = b;
        table.assign(n_buckets * 2, CacheEntry{});
        arena_cap = static_cast<uint64_t>(n_buckets * 2) * 64ULL;
        if (arena_cap < 65536ULL) arena_cap = 65536ULL;
        priors_arena.assign(static_cast<size_t>(arena_cap), 0.0f);
        arena_write_pos = 0;
    }

    void clear() {
        if (n_buckets == 0) return;
        for (auto& e : table) e.occupied = 0;
        arena_write_pos = 0;
    }

    bool lookup(const CacheKey& key, uint64_t h, int n_legal,
                const float*& out_priors, float& out_val) const {
        if (n_buckets == 0) return false;
        size_t base = (h & (n_buckets - 1)) << 1;
        for (size_t w = 0; w < 2; ++w) {
            const CacheEntry& e = table[base + w];
            if (!e.occupied || e.hash != h || e.n_legal != static_cast<uint16_t>(n_legal)) {
                continue;
            }
            if (arena_write_pos - e.prior_pos > arena_cap) {
                continue;
            }
            if (std::memcmp(&e.key, &key, sizeof(CacheKey)) == 0) {
                out_priors = &priors_arena[static_cast<size_t>(e.prior_pos % arena_cap)];
                out_val = e.val;
                return true;
            }
        }
        return false;
    }

    void insert(const CacheKey& key, uint64_t h, const float* priors, int n_legal, float val) {
        if (n_buckets == 0 || n_legal <= 0 || static_cast<uint64_t>(n_legal) > arena_cap) return;
        size_t base = (h & (n_buckets - 1)) << 1;

        // Check if already present; otherwise pick empty or older slot
        size_t victim = base;
        bool found_existing = false;
        for (size_t w = 0; w < 2; ++w) {
            CacheEntry& e = table[base + w];
            if (e.occupied && e.hash == h && e.n_legal == static_cast<uint16_t>(n_legal) &&
                std::memcmp(&e.key, &key, sizeof(CacheKey)) == 0) {
                victim = base + w;
                found_existing = true;
                break;
            }
        }
        if (!found_existing) {
            if (!table[base].occupied) {
                victim = base;
            } else if (!table[base + 1].occupied) {
                victim = base + 1;
            } else {
                victim = (table[base].prior_pos <= table[base + 1].prior_pos) ? base : (base + 1);
            }
        }

        uint64_t mod = arena_write_pos % arena_cap;
        if (mod + static_cast<uint64_t>(n_legal) > arena_cap) {
            arena_write_pos += (arena_cap - mod);
            mod = 0;
        }
        uint64_t pos = arena_write_pos;
        std::memcpy(&priors_arena[static_cast<size_t>(mod)], priors,
                    static_cast<size_t>(n_legal) * sizeof(float));
        arena_write_pos += static_cast<uint64_t>(n_legal);

        CacheEntry& dst = table[victim];
        dst.key = key;
        dst.hash = h;
        dst.prior_pos = pos;
        dst.val = val;
        dst.n_legal = static_cast<uint16_t>(n_legal);
        dst.occupied = 1;
    }
};

// ---------------- MCTS Tree Arena ----------------

struct MCTSNode {
    int32_t first_child = -1;
    int32_t num_children = 0;
    int32_t n = 0;
    double w = 0.0;
    float prior = 0.0f;
    int8_t player = -1;
    uint8_t is_chance = 0;
    uint8_t expanded = 0;
};

struct MCTSEdge {
    int32_t action = -1;
    int32_t child = -1;
};

struct TreeSlot {
    std::vector<MCTSNode> nodes;
    std::vector<MCTSEdge> edges;
    int32_t root_idx = -1;

    FastState root_state;
    int32_t cur_sims = 0;
    int32_t sims_done = 0;
    int32_t in_flight = 0;
    float uct_c = 1.5f;
    float noise_eps = 0.0f;
    float noise_alpha = 0.0f;
    uint8_t is_full = 1;
    uint8_t noise_applied = 0;
    uint64_t generation = 0;

    // Reusable buffers for compaction
    std::vector<MCTSNode> tmp_nodes;
    std::vector<MCTSEdge> tmp_edges;
    std::vector<int32_t> remap;
    std::vector<int32_t> bfs_q;

    void reset() {
        nodes.clear();
        edges.clear();
        root_idx = -1;
        cur_sims = 0;
        sims_done = 0;
        in_flight = 0;
        noise_applied = 0;
        ++generation;
    }

    int32_t alloc_node(int8_t player, float prior, uint8_t is_chance) {
        int32_t idx = static_cast<int32_t>(nodes.size());
        MCTSNode nd;
        nd.player = player;
        nd.prior = prior;
        nd.is_chance = is_chance;
        nodes.push_back(nd);
        return idx;
    }

    void compact_if_needed(size_t threshold = 65536) {
        if (root_idx < 0 || nodes.size() <= threshold) return;
        tmp_nodes.clear();
        tmp_edges.clear();
        remap.assign(nodes.size(), -1);
        bfs_q.clear();

        remap[static_cast<size_t>(root_idx)] = 0;
        tmp_nodes.push_back(nodes[static_cast<size_t>(root_idx)]);
        bfs_q.push_back(root_idx);

        size_t head = 0;
        while (head < bfs_q.size()) {
            int32_t old_u = bfs_q[head++];
            int32_t new_u = remap[static_cast<size_t>(old_u)];
            const MCTSNode& src_u = nodes[static_cast<size_t>(old_u)];
            if (src_u.num_children <= 0 || src_u.first_child < 0) {
                tmp_nodes[static_cast<size_t>(new_u)].first_child = -1;
                tmp_nodes[static_cast<size_t>(new_u)].num_children = 0;
                continue;
            }
            int32_t new_first = static_cast<int32_t>(tmp_edges.size());
            tmp_nodes[static_cast<size_t>(new_u)].first_child = new_first;
            tmp_nodes[static_cast<size_t>(new_u)].num_children = src_u.num_children;

            for (int32_t i = 0; i < src_u.num_children; ++i) {
                const MCTSEdge& e = edges[static_cast<size_t>(src_u.first_child + i)];
                int32_t new_c = -1;
                if (e.child >= 0) {
                    int32_t mapped = remap[static_cast<size_t>(e.child)];
                    if (mapped < 0) {
                        mapped = static_cast<int32_t>(tmp_nodes.size());
                        remap[static_cast<size_t>(e.child)] = mapped;
                        tmp_nodes.push_back(nodes[static_cast<size_t>(e.child)]);
                        bfs_q.push_back(e.child);
                    }
                    new_c = mapped;
                }
                tmp_edges.push_back(MCTSEdge{e.action, new_c});
            }
        }

        nodes.swap(tmp_nodes);
        edges.swap(tmp_edges);
        root_idx = 0;
    }
};

struct PendingLeaf {
    int32_t slot_id = -1;
    uint64_t slot_gen = 0;
    int8_t player = -1;
    uint8_t active = 0;
    uint8_t used_vl = 0;
    CacheKey cache_key;
    uint64_t cache_hash = 0;
    std::vector<int32_t> path;
    std::vector<int32_t> legal;
};

struct FastMCTSPool {
    std::vector<TreeSlot> slots;
    StateCache cache;
    std::mt19937_64 rng;

    std::vector<PendingLeaf> pending_pool;
    std::vector<int32_t> pending_free;

    // Scratch buffers for softmax & Dirichlet
    std::vector<float> scratch_priors;
    std::vector<double> scratch_dir;
    std::vector<int32_t> scratch_path;

    // Counters
    uint64_t total_sims = 0;
    uint64_t cache_hits = 0;
    uint64_t eval_leaves = 0;

    FastMCTSPool(int n_slots, int cache_size, uint64_t seed)
        : slots(static_cast<size_t>(std::max(1, n_slots))), rng(seed) {
        cache.init(cache_size);
        scratch_priors.reserve(1024);
        scratch_dir.reserve(1024);
        scratch_path.reserve(128);
        for (auto& s : slots) {
            s.nodes.reserve(4096);
            s.edges.reserve(4096);
        }
    }

    int32_t alloc_pending() {
        if (!pending_free.empty()) {
            int32_t idx = pending_free.back();
            pending_free.pop_back();
            pending_pool[static_cast<size_t>(idx)].active = 1;
            return idx;
        }
        int32_t idx = static_cast<int32_t>(pending_pool.size());
        pending_pool.emplace_back();
        pending_pool.back().active = 1;
        pending_pool.back().path.reserve(64);
        pending_pool.back().legal.reserve(128);
        return idx;
    }

    void free_pending(int32_t idx) {
        pending_pool[static_cast<size_t>(idx)].active = 0;
        pending_free.push_back(idx);
    }

    void apply_dirichlet(TreeSlot& slot, int32_t node_idx) {
        MCTSNode& nd = slot.nodes[static_cast<size_t>(node_idx)];
        int32_t m = nd.num_children;
        if (m <= 0 || slot.noise_eps <= 0.0f || slot.noise_alpha <= 0.0f) return;

        scratch_dir.resize(static_cast<size_t>(m));
        std::gamma_distribution<double> gamma_dist(static_cast<double>(slot.noise_alpha), 1.0);
        double sum = 0.0;
        for (int32_t i = 0; i < m; ++i) {
            double g = gamma_dist(rng);
            scratch_dir[static_cast<size_t>(i)] = g;
            sum += g;
        }
        double eps = static_cast<double>(slot.noise_eps);
        double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
        double unif = 1.0 / static_cast<double>(m);
        for (int32_t i = 0; i < m; ++i) {
            int32_t ch_idx = slot.edges[static_cast<size_t>(nd.first_child + i)].child;
            double dv = (sum > 0.0) ? (scratch_dir[static_cast<size_t>(i)] * inv_sum) : unif;
            MCTSNode& ch = slot.nodes[static_cast<size_t>(ch_idx)];
            ch.prior = static_cast<float>((1.0 - eps) * static_cast<double>(ch.prior) + eps * dv);
        }
    }

    void expand_node(TreeSlot& slot, int32_t node_idx,
                     const int32_t* legal, const float* priors, int n_legal) {
        int32_t first_edge = static_cast<int32_t>(slot.edges.size());
        int32_t first_node = static_cast<int32_t>(slot.nodes.size());
        int8_t parent_player = slot.nodes[static_cast<size_t>(node_idx)].player;

        slot.nodes.resize(static_cast<size_t>(first_node + n_legal));
        slot.edges.resize(static_cast<size_t>(first_edge + n_legal));

        for (int i = 0; i < n_legal; ++i) {
            int32_t ch_idx = first_node + i;
            MCTSNode& ch = slot.nodes[static_cast<size_t>(ch_idx)];
            ch.first_child = -1;
            ch.num_children = 0;
            ch.n = 0;
            ch.w = 0.0;
            ch.prior = priors[i];
            ch.player = parent_player;
            ch.is_chance = 0;
            ch.expanded = 0;

            slot.edges[static_cast<size_t>(first_edge + i)] = MCTSEdge{legal[i], ch_idx};
        }

        // Re-fetch node ref after possible reallocation of slot.nodes
        MCTSNode& nd = slot.nodes[static_cast<size_t>(node_idx)];
        nd.first_child = first_edge;
        nd.num_children = n_legal;
        nd.expanded = 1;

        if (node_idx == slot.root_idx && slot.is_full && !slot.noise_applied &&
            slot.noise_eps > 0.0f && slot.noise_alpha > 0.0f) {
            apply_dirichlet(slot, node_idx);
            slot.noise_applied = 1;
        }
    }

    static inline void apply_vloss(TreeSlot& slot, const std::vector<int32_t>& path, int sign) {
        for (size_t i = 1; i < path.size(); ++i) {
            MCTSNode& nd = slot.nodes[static_cast<size_t>(path[i])];
            nd.n += sign;
            nd.w -= static_cast<double>(sign);
        }
    }

    static inline void backup(TreeSlot& slot, const std::vector<int32_t>& path, double leaf_val_jp) {
        for (size_t idx = path.size(); idx-- > 0;) {
            MCTSNode& nd = slot.nodes[static_cast<size_t>(path[idx])];
            nd.n += 1;
            if (idx > 0) {
                int8_t parent_p = slot.nodes[static_cast<size_t>(path[idx - 1])].player;
                if (parent_p == SIDE_JP) {
                    nd.w += leaf_val_jp;
                } else if (parent_p == SIDE_MING) {
                    nd.w -= leaf_val_jp;
                }
            }
        }
    }

    int sample_discrete(const double* probs, int n) {
        if (n <= 1) return 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double r = u01(rng);
        double acc = 0.0;
        for (int i = 0; i < n - 1; ++i) {
            acc += probs[i];
            if (r < acc) return i;
        }
        return n - 1;
    }

    void init_slot(int slot_id, const void* fast_state_buf,
                   int cur_sims, int is_full,
                   float uct_c, float noise_eps, float noise_alpha) {
        TreeSlot& slot = slots[static_cast<size_t>(slot_id)];
        std::memcpy(&slot.root_state, fast_state_buf, sizeof(FastState));
        slot.cur_sims = cur_sims;
        slot.is_full = is_full ? 1 : 0;
        slot.uct_c = uct_c;
        slot.noise_eps = noise_eps;
        slot.noise_alpha = noise_alpha;
        slot.in_flight = 0;

        int8_t cur_p = static_cast<int8_t>(bjg_current_player(&slot.root_state));
        uint8_t is_ch = static_cast<uint8_t>(bjg_is_chance_node(&slot.root_state));

        if (slot.root_idx < 0) {
            slot.nodes.clear();
            slot.edges.clear();
            slot.root_idx = slot.alloc_node(cur_p, 1.0f, is_ch);
            slot.sims_done = 0;
            slot.noise_applied = 0;
        } else {
            MCTSNode& root = slot.nodes[static_cast<size_t>(slot.root_idx)];
            root.player = cur_p;
            root.is_chance = is_ch;
            slot.sims_done = std::min(root.n, cur_sims / 2);
            slot.noise_applied = 0;
            if (slot.is_full && root.expanded &&
                slot.noise_eps > 0.0f && slot.noise_alpha > 0.0f) {
                apply_dirichlet(slot, slot.root_idx);
                slot.noise_applied = 1;
            }
        }
    }

    int advance_root(int slot_id, int32_t action) {
        TreeSlot& slot = slots[static_cast<size_t>(slot_id)];
        ++slot.generation;
        slot.in_flight = 0;
        if (slot.root_idx < 0) return 0;

        const MCTSNode& root = slot.nodes[static_cast<size_t>(slot.root_idx)];
        int32_t next_root = -1;
        for (int32_t i = 0; i < root.num_children; ++i) {
            const MCTSEdge& e = slot.edges[static_cast<size_t>(root.first_child + i)];
            if (e.action == action) {
                next_root = e.child;
                break;
            }
        }
        if (next_root >= 0) {
            slot.root_idx = next_root;
            slot.compact_if_needed();
            return 1;
        }
        slot.nodes.clear();
        slot.edges.clear();
        slot.root_idx = -1;
        return 0;
    }

    int collect_leaves(
        const int32_t* slot_ids, int n_slots, int k_per_slot,
        int max_leaves, int max_legal_total,
        float* out_obs_f32,
        int32_t* out_legal_acts,
        int32_t* out_legal_offsets,
        int32_t* out_leaf_tokens
    ) {
        int n_leaves = 0;
        int32_t legal_cursor = 0;
        out_legal_offsets[0] = 0;

        int32_t legal_buf[4096];
        int32_t chance_acts[4];
        double chance_probs[4];
        double ret_buf[2];

        for (int si = 0; si < n_slots; ++si) {
            int slot_id = slot_ids[si];
            TreeSlot& slot = slots[static_cast<size_t>(slot_id)];
            if (slot.root_idx < 0) continue;

            int picked = 0;
            while (picked < k_per_slot) {
                if (slot.sims_done + slot.in_flight >= slot.cur_sims) break;
                if (slot.in_flight > 0 && !slot.nodes[static_cast<size_t>(slot.root_idx)].expanded) {
                    break;
                }
                if (n_leaves >= max_leaves) break;

                FastState st = slot.root_state;
                int32_t node_idx = slot.root_idx;
                scratch_path.clear();
                scratch_path.push_back(node_idx);

                bool yielded_leaf = false;
                bool buffer_full = false;

                while (true) {
                    if (bjg_is_terminal(&st)) {
                        bjg_returns(&st, ret_buf);
                        backup(slot, scratch_path, ret_buf[0]);
                        slot.sims_done += 1;
                        total_sims += 1;
                        break;
                    }

                    if (bjg_is_chance_node(&st)) {
                        int n_out = compute_chance_outcomes(st.chance_req, chance_acts, chance_probs);
                        int cidx = sample_discrete(chance_probs, n_out);
                        int32_t act = chance_acts[cidx];
                        bjg_apply_action(&st, act);

                        if (slot.nodes[static_cast<size_t>(node_idx)].num_children == 0) {
                            int32_t first_e = static_cast<int32_t>(slot.edges.size());
                            slot.edges.resize(static_cast<size_t>(first_e + n_out));
                            for (int i = 0; i < n_out; ++i) {
                                slot.edges[static_cast<size_t>(first_e + i)] =
                                    MCTSEdge{chance_acts[i], -1};
                            }
                            MCTSNode& nd = slot.nodes[static_cast<size_t>(node_idx)];
                            nd.first_child = first_e;
                            nd.num_children = n_out;
                            nd.is_chance = 1;
                            nd.player = -1;
                        }

                        // Find matching outcome edge
                        int32_t first_e = slot.nodes[static_cast<size_t>(node_idx)].first_child;
                        int32_t num_c = slot.nodes[static_cast<size_t>(node_idx)].num_children;
                        int32_t edge_pos = -1;
                        for (int32_t i = 0; i < num_c; ++i) {
                            if (slot.edges[static_cast<size_t>(first_e + i)].action == act) {
                                edge_pos = first_e + i;
                                break;
                            }
                        }
                        int32_t child_idx = slot.edges[static_cast<size_t>(edge_pos)].child;
                        if (child_idx < 0) {
                            bool term = (bjg_is_terminal(&st) != 0);
                            int8_t cp = term ? -1 : static_cast<int8_t>(bjg_current_player(&st));
                            uint8_t cch = (!term && bjg_is_chance_node(&st)) ? 1 : 0;
                            child_idx = slot.alloc_node(cp, static_cast<float>(chance_probs[cidx]), cch);
                            slot.edges[static_cast<size_t>(edge_pos)].child = child_idx;
                        }
                        node_idx = child_idx;
                        scratch_path.push_back(node_idx);
                        continue;
                    }

                    if (!slot.nodes[static_cast<size_t>(node_idx)].expanded) {
                        int player = bjg_current_player(&st);
                        slot.nodes[static_cast<size_t>(node_idx)].player = static_cast<int8_t>(player);
                        int n_legal = compute_legal_actions(st, legal_buf);

                        CacheKey ckey;
                        make_cache_key(st.eng, ckey);
                        uint64_t chash = hash_bytes(&ckey, sizeof(CacheKey));

                        const float* cached_priors = nullptr;
                        float cached_val = 0.0f;
                        if (cache.lookup(ckey, chash, n_legal, cached_priors, cached_val)) {
                            expand_node(slot, node_idx, legal_buf, cached_priors, n_legal);
                            double val_jp = (player == SIDE_JP)
                                                ? static_cast<double>(cached_val)
                                                : -static_cast<double>(cached_val);
                            backup(slot, scratch_path, val_jp);
                            slot.sims_done += 1;
                            total_sims += 1;
                            cache_hits += 1;
                            break;
                        }

                        if (legal_cursor + n_legal > max_legal_total) {
                            buffer_full = true;
                            break;
                        }

                        // Fill observation tensor & legal actions directly into caller buffers
                        fill_observation_tensor(st, player, out_obs_f32 + static_cast<size_t>(n_leaves) * OBS_LEN);
                        std::memcpy(out_legal_acts + legal_cursor, legal_buf,
                                    static_cast<size_t>(n_legal) * sizeof(int32_t));
                        out_legal_offsets[n_leaves] = legal_cursor;
                        legal_cursor += n_legal;
                        out_legal_offsets[n_leaves + 1] = legal_cursor;

                        int32_t tok = alloc_pending();
                        PendingLeaf& leaf = pending_pool[static_cast<size_t>(tok)];
                        leaf.slot_id = slot_id;
                        leaf.slot_gen = slot.generation;
                        leaf.player = static_cast<int8_t>(player);
                        leaf.cache_key = ckey;
                        leaf.cache_hash = chash;
                        leaf.path = scratch_path;
                        leaf.legal.assign(legal_buf, legal_buf + n_legal);
                        leaf.used_vl = 1;

                        apply_vloss(slot, leaf.path, +1);
                        slot.in_flight += 1;

                        out_leaf_tokens[n_leaves] = tok;
                        n_leaves += 1;
                        eval_leaves += 1;
                        yielded_leaf = true;
                        break;
                    }

                    // Expanded decision node: PUCT selection
                    const MCTSNode& nd = slot.nodes[static_cast<size_t>(node_idx)];
                    double sqrt_n = std::sqrt(static_cast<double>(std::max(1, nd.n)));
                    double uct_c = static_cast<double>(slot.uct_c);
                    int32_t best_a = -1;
                    int32_t best_child = -1;
                    double best_score = -1e18;

                    const MCTSEdge* eptr = slot.edges.data() + nd.first_child;
                    for (int32_t i = 0; i < nd.num_children; ++i) {
                        int32_t cidx = eptr[i].child;
                        const MCTSNode& ch = slot.nodes[static_cast<size_t>(cidx)];
                        double q = (ch.n > 0) ? (ch.w / static_cast<double>(ch.n)) : 0.0;
                        double sc = q + uct_c * static_cast<double>(ch.prior) * sqrt_n /
                                            static_cast<double>(ch.n + 1);
                        if (sc > best_score) {
                            best_score = sc;
                            best_a = eptr[i].action;
                            best_child = cidx;
                        }
                    }

                    bjg_apply_action(&st, best_a);
                    if (!bjg_is_terminal(&st)) {
                        MCTSNode& ch = slot.nodes[static_cast<size_t>(best_child)];
                        ch.player = static_cast<int8_t>(bjg_current_player(&st));
                        ch.is_chance = static_cast<uint8_t>(bjg_is_chance_node(&st));
                    }
                    node_idx = best_child;
                    scratch_path.push_back(node_idx);
                }

                if (buffer_full) break;
                if (yielded_leaf) {
                    picked += 1;
                }
            }
            if (n_leaves >= max_leaves) break;
        }

        return n_leaves;
    }

    void apply_evals(
        const int32_t* leaf_tokens, int n_leaves,
        const float* sub_logits_flat,
        const int32_t* legal_offsets,
        const float* values_f32
    ) {
        for (int i = 0; i < n_leaves; ++i) {
            int32_t tok = leaf_tokens[i];
            if (tok < 0 || static_cast<size_t>(tok) >= pending_pool.size()) continue;
            PendingLeaf& leaf = pending_pool[static_cast<size_t>(tok)];
            if (!leaf.active) continue;

            TreeSlot& slot = slots[static_cast<size_t>(leaf.slot_id)];
            if (leaf.slot_gen != slot.generation) {
                free_pending(tok);
                continue;
            }

            if (leaf.used_vl) {
                apply_vloss(slot, leaf.path, -1);
                leaf.used_vl = 0;
            }

            int32_t off0 = legal_offsets[i];
            int32_t off1 = legal_offsets[i + 1];
            int n_legal = off1 - off0;
            const float* logits = sub_logits_flat + off0;

            // Numerically stable softmax
            scratch_priors.resize(static_cast<size_t>(n_legal));
            float max_l = logits[0];
            for (int j = 1; j < n_legal; ++j) {
                if (logits[j] > max_l) max_l = logits[j];
            }
            double sum_e = 0.0;
            for (int j = 0; j < n_legal; ++j) {
                double e = std::exp(static_cast<double>(logits[j] - max_l));
                scratch_priors[static_cast<size_t>(j)] = static_cast<float>(e);
                sum_e += e;
            }
            double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(n_legal));
            for (int j = 0; j < n_legal; ++j) {
                scratch_priors[static_cast<size_t>(j)] =
                    static_cast<float>(static_cast<double>(scratch_priors[static_cast<size_t>(j)]) * inv_sum);
            }

            float val = values_f32[i];
            cache.insert(leaf.cache_key, leaf.cache_hash, scratch_priors.data(), n_legal, val);

            int32_t leaf_idx = leaf.path.back();
            if (!slot.nodes[static_cast<size_t>(leaf_idx)].expanded) {
                expand_node(slot, leaf_idx, leaf.legal.data(), scratch_priors.data(), n_legal);
            }

            double val_jp = (leaf.player == SIDE_JP)
                                ? static_cast<double>(val)
                                : -static_cast<double>(val);
            backup(slot, leaf.path, val_jp);
            slot.sims_done += 1;
            slot.in_flight -= 1;
            total_sims += 1;

            free_pending(tok);
        }
    }
};

}  // namespace bjg_mcts

// ---------------- C ABI Exports ----------------

extern "C" {

void* mcts_pool_create(int n_slots, int cache_size, uint64_t seed) {
    return new bjg_mcts::FastMCTSPool(n_slots, cache_size, seed);
}

void mcts_pool_destroy(void* pool_ptr) {
    delete static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
}

void mcts_pool_clear_cache(void* pool_ptr) {
    static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr)->cache.clear();
}

void mcts_pool_stats(void* pool_ptr, uint64_t* out_total_sims,
                     uint64_t* out_cache_hits, uint64_t* out_eval_leaves) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    if (out_total_sims) *out_total_sims = p->total_sims;
    if (out_cache_hits) *out_cache_hits = p->cache_hits;
    if (out_eval_leaves) *out_eval_leaves = p->eval_leaves;
}

void mcts_init_slot(void* pool_ptr, int slot, const void* fast_state_buf,
                    int cur_sims, int is_full,
                    float uct_c, float noise_eps, float noise_alpha) {
    static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr)->init_slot(
        slot, fast_state_buf, cur_sims, is_full, uct_c, noise_eps, noise_alpha);
}

void mcts_reset_slot(void* pool_ptr, int slot) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    p->slots[static_cast<size_t>(slot)].reset();
}

int mcts_advance_root(void* pool_ptr, int slot, int32_t action) {
    return static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr)->advance_root(slot, action);
}

int mcts_is_ready(void* pool_ptr, int slot) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    const auto& s = p->slots[static_cast<size_t>(slot)];
    return (s.root_idx >= 0 && s.sims_done >= s.cur_sims && s.in_flight == 0) ? 1 : 0;
}

int mcts_sims_done(void* pool_ptr, int slot) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    return p->slots[static_cast<size_t>(slot)].sims_done;
}

int mcts_root_visits(void* pool_ptr, int slot) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    const auto& s = p->slots[static_cast<size_t>(slot)];
    if (s.root_idx < 0) return 0;
    return s.nodes[static_cast<size_t>(s.root_idx)].n;
}

int mcts_collect_leaves(
    void* pool_ptr,
    const int32_t* slot_ids, int n_slots, int k_per_slot,
    int max_leaves, int max_legal_total,
    float* out_obs_f32,
    int32_t* out_legal_acts,
    int32_t* out_legal_offsets,
    int32_t* out_leaf_tokens
) {
    return static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr)->collect_leaves(
        slot_ids, n_slots, k_per_slot, max_leaves, max_legal_total,
        out_obs_f32, out_legal_acts, out_legal_offsets, out_leaf_tokens);
}

void mcts_apply_evals(
    void* pool_ptr,
    const int32_t* leaf_tokens, int n_leaves,
    const float* sub_logits_flat,
    const int32_t* legal_offsets,
    const float* values_f32
) {
    static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr)->apply_evals(
        leaf_tokens, n_leaves, sub_logits_flat, legal_offsets, values_f32);
}

int mcts_get_root_policy(void* pool_ptr, int slot,
                         int32_t* out_acts, int32_t* out_counts) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    const auto& s = p->slots[static_cast<size_t>(slot)];
    if (s.root_idx < 0) return 0;
    const auto& root = s.nodes[static_cast<size_t>(s.root_idx)];
    int n = root.num_children;
    for (int i = 0; i < n; ++i) {
        const auto& e = s.edges[static_cast<size_t>(root.first_child + i)];
        out_acts[i] = e.action;
        out_counts[i] = (e.child >= 0) ? s.nodes[static_cast<size_t>(e.child)].n : 0;
    }
    return n;
}

int mcts_get_root_details(void* pool_ptr, int slot,
                          int32_t* out_acts, int32_t* out_counts,
                          double* out_ws, float* out_priors) {
    auto* p = static_cast<bjg_mcts::FastMCTSPool*>(pool_ptr);
    const auto& s = p->slots[static_cast<size_t>(slot)];
    if (s.root_idx < 0) return 0;
    const auto& root = s.nodes[static_cast<size_t>(s.root_idx)];
    int n = root.num_children;
    for (int i = 0; i < n; ++i) {
        const auto& e = s.edges[static_cast<size_t>(root.first_child + i)];
        out_acts[i] = e.action;
        if (e.child >= 0) {
            const auto& ch = s.nodes[static_cast<size_t>(e.child)];
            out_counts[i] = ch.n;
            out_ws[i] = ch.w;
            out_priors[i] = ch.prior;
        } else {
            out_counts[i] = 0;
            out_ws[i] = 0.0;
            out_priors[i] = 0.0f;
        }
    }
    return n;
}

}  // extern "C"
