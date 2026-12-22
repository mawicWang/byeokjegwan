// High-speed C++17 native engine for 碧蹄馆之战 (Byeokjegwan 1593).
// Bit-for-bit identical to core/bjg_core/ + rl/bjg_env.py + rl/bjg_spiel.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace bjg {

static constexpr int ROWS = 6;
static constexpr int COLS = 8;
static constexpr int N_CELLS = ROWS * COLS;  // 48
static constexpr int N_UNITS = 15;
static constexpr int MAX_ACTIONS = 32768;
static constexpr int MAX_ENTRIES_PER_SIDE = 4;
static constexpr int MAX_PENDING_DICE = 8;

static constexpr int N_PLANES = 33;
static constexpr int N_GLOBAL = 19 + 5 * N_UNITS;  // 94
static constexpr int OBS_LEN = N_PLANES * N_CELLS + N_GLOBAL;  // 1678

// Sides (match OpenSpiel player IDs: 0=JP, 1=MING)
static constexpr int8_t SIDE_JP = 0;
static constexpr int8_t SIDE_MING = 1;

// Faces
static constexpr int8_t FACE_FORMED = 0;
static constexpr int8_t FACE_DISRUPTED = 1;

// Unit status
static constexpr int8_t ST_OFFBOARD = 0;
static constexpr int8_t ST_ONBOARD = 1;
static constexpr int8_t ST_DEAD = 2;

// Weather
static constexpr int8_t WEATHER_CLEAR = 0;
static constexpr int8_t WEATHER_RAIN = 1;

// Phases (exact order of rl/bjg_spiel.py _PHASES)
static constexpr int8_t PH_SETUP = 0;
static constexpr int8_t PH_BOMBARD = 1;
static constexpr int8_t PH_ACT = 2;
static constexpr int8_t PH_COMBAT = 3;
static constexpr int8_t PH_ADVANCE = 4;
static constexpr int8_t PH_OVER = 5;

// Action kinds
static constexpr uint8_t ACT_SETUP = 1;
static constexpr uint8_t ACT_BOMBARD = 2;
static constexpr uint8_t ACT_BOMBARD_SKIP = 3;
static constexpr uint8_t ACT_WAIT = 4;
static constexpr uint8_t ACT_RALLY = 5;
static constexpr uint8_t ACT_ATTACK = 6;
static constexpr uint8_t ACT_MOVE = 7;
static constexpr uint8_t ACT_MOVE_ATTACK = 8;
static constexpr uint8_t ACT_COMBAT_FLIP = 9;
static constexpr uint8_t ACT_COMBAT_ELIM = 10;
static constexpr uint8_t ACT_COMBAT_RETREAT = 11;
static constexpr uint8_t ACT_ADVANCE = 12;
static constexpr uint8_t ACT_ADVANCE_SKIP = 13;

// Dice kinds
static constexpr uint8_t DICE_NONE = 0;
static constexpr uint8_t DICE_WEATHER = 1;
static constexpr uint8_t DICE_COMBAT = 2;
static constexpr uint8_t DICE_RALLY = 3;
static constexpr uint8_t DICE_BOMBARD = 4;

// Combat terrain
static constexpr int8_t TERRAIN_NONE = 0;
static constexpr int8_t TERRAIN_ADV = 1;
static constexpr int8_t TERRAIN_DIS = 2;

// Win reasons
static constexpr int8_t WIN_NONE = 0;
static constexpr int8_t WIN_MORALE_BELOW_1 = 1;
static constexpr int8_t WIN_TAKAKAGE_DEAD = 2;
static constexpr int8_t WIN_UKITA_DEAD = 3;
static constexpr int8_t WIN_MORALE_ABOVE_8 = 4;
static constexpr int8_t WIN_LIRUSONG_DEAD = 5;
static constexpr int8_t WIN_TURN8_TRACK = 6;

// Event kinds (for optional UI/log event recording; zero overhead when EventBuf* == nullptr)
static constexpr uint8_t EV_SETUP = 1;
static constexpr uint8_t EV_TURN = 2;
static constexpr uint8_t EV_WEATHER = 3;
static constexpr uint8_t EV_REINFORCE = 4;
static constexpr uint8_t EV_ACTION_PHASE = 5;
static constexpr uint8_t EV_PASS = 6;
static constexpr uint8_t EV_END_PHASE = 7;
static constexpr uint8_t EV_ENTER = 8;
static constexpr uint8_t EV_MOVE = 9;
static constexpr uint8_t EV_FLIP = 10;
static constexpr uint8_t EV_MORALE = 11;
static constexpr uint8_t EV_ELIMINATE = 12;
static constexpr uint8_t EV_GAME_OVER = 13;
static constexpr uint8_t EV_COMBAT = 14;
static constexpr uint8_t EV_RETREAT = 15;
static constexpr uint8_t EV_ADVANCE = 16;
static constexpr uint8_t EV_ADVANCE_SKIP = 17;
static constexpr uint8_t EV_WAIT = 18;
static constexpr uint8_t EV_RALLY = 19;
static constexpr uint8_t EV_BOMBARD_ROLL = 20;
static constexpr uint8_t EV_BOMBARD = 21;
static constexpr uint8_t EV_BOMBARD_SKIP = 22;

// Event reasons
static constexpr int8_t RSN_NONE = 0;
static constexpr int8_t RSN_HILL = 1;
static constexpr int8_t RSN_RALLY = 2;
static constexpr int8_t RSN_COMBAT = 3;
static constexpr int8_t RSN_HILL_MOVE = 4;
static constexpr int8_t RSN_RETREAT = 5;
static constexpr int8_t RSN_RETREAT_HILL = 6;
static constexpr int8_t RSN_STAR_RING6 = 7;
static constexpr int8_t RSN_STAR_EMPTY2 = 8;
static constexpr int8_t RSN_COMBAT_DISRUPTED = 9;
static constexpr int8_t RSN_NO_OPTIONS = 10;
static constexpr int8_t RSN_CELL_OCCUPIED = 11;

struct EngineEvent {
    uint8_t kind;
    int8_t a;
    int8_t b;
    int8_t c;
    int8_t d;
    int8_t e;
    int8_t f;
    int8_t g;
    int8_t h;
    int8_t i;
    int8_t j;
    int8_t k;
    int8_t l;
    int8_t m;
    int8_t pad[2];
};

struct EventBuf {
    EngineEvent* items;
    int cap;
    int count;

    inline void push(const EngineEvent& ev) {
        if (count < cap) {
            items[count++] = ev;
        }
    }
};

// Direct dice callback for non-chance-node callers (e.g., Godot UI / seeded RNG / dice_hook)
typedef int (*DiceCallback)(
    uint8_t kind, int n,
    int unit_or_att, int def,
    int total, int defense, int terrain,
    int need, int df, int friends, int turn,
    int* out_dice, void* user_data
);

// Hex odd-r offsets: W, E, NW, NE, SW, SE
static constexpr int DR_EVEN[6] = {0, 0, -1, -1, 1, 1};
static constexpr int DC_EVEN[6] = {-1, 1, -1, 0, -1, 0};
static constexpr int DR_ODD[6] = {0, 0, -1, -1, 1, 1};
static constexpr int DC_ODD[6] = {-1, 1, 0, 1, 0, 1};

// Retreat direction bitmasks: JP={W(0),NW(2),SW(4)}, MING={E(1),NE(3),SE(5)}
static constexpr uint8_t RETREAT_MASK[2] = {
    (1u << 0) | (1u << 2) | (1u << 4),
    (1u << 1) | (1u << 3) | (1u << 5),
};

struct UnitSpec {
    int8_t side;
    int8_t f_atk;
    int8_t f_def;
    int8_t d_atk;
    int8_t d_def;
    int8_t entry;
    int8_t shake;       // -1 if null
    int8_t cavalry;     // 0 or 1
    int8_t key_target;  // 0 or 1
};

struct ActionDesc {
    uint8_t kind;
    int8_t unit;
    int8_t target;
    int8_t cell;
    uint8_t path_len;
    int8_t path[2];
};

struct EntryPoint {
    int8_t r;
    int8_t c;
    int8_t cell;  // 0..47 if in-bounds, -1 if off-board
    uint8_t nb_count;
    int8_t nb_cells[6];
};

struct Config {
    bool initialized = false;
    UnitSpec units[N_UNITS];
    int8_t uid_zhadashou = -1;
    int8_t uid_tachibana = -1;
    int8_t uid_yangyuan = -1;
    int8_t uid_lirusong = -1;
    int8_t uid_takakage = -1;
    int8_t uid_ukita = -1;

    int8_t init_morale = 5;
    int8_t init_zhadashou_cell = 18;
    int8_t tachibana_opt_count = 0;
    int8_t tachibana_opts[8];

    int8_t star_cell = 18;
    uint8_t is_hill[N_CELLS];
    uint8_t is_stream[N_CELLS][N_CELLS];
    uint8_t is_bridge[N_CELLS][N_CELLS];

    uint8_t nb_count[N_CELLS];
    int8_t nb_cell[N_CELLS][6];
    int8_t nb_dir[N_CELLS][6];
    int8_t dir_nb[N_CELLS][6];
    int8_t cell_dir[N_CELLS][N_CELLS];  // dir from a to b, or -1
    uint8_t dist[N_CELLS][N_CELLS];

    uint64_t star_ring6_mask = 0;
    uint64_t star_within2_mask = 0;
    uint64_t threat_r2[N_CELLS];
    uint64_t threat_r3[N_CELLS];
    uint64_t entry_obs_mask[2] = {0, 0};

    EntryPoint entries[2][MAX_ENTRIES_PER_SIDE];
    int8_t entry_count[2] = {0, 0};

    float static_planes[17][N_CELLS];

    // Rally 2d6 lookup (need 0..15)
    int8_t rally_count[16];
    int8_t rally_ok[16][2];
    int8_t rally_bad[16][2];

    // Action table & O(1) reverse lookup
    int32_t n_actions = 0;
    ActionDesc actions[MAX_ACTIONS];
    int32_t id_setup[N_CELLS];
    int32_t id_bombard[N_UNITS];
    int32_t id_bombard_skip = -1;
    int32_t id_wait[N_UNITS];
    int32_t id_rally[N_UNITS];
    int32_t id_attack[N_UNITS][N_UNITS];
    int32_t id_move1[N_UNITS][N_CELLS];
    int32_t id_move2[N_UNITS][N_CELLS][6];
    int32_t id_move_attack1[N_UNITS][N_CELLS][N_UNITS];
    int32_t id_move_attack2[N_UNITS][N_CELLS][6][N_UNITS];
    int32_t id_combat_flip = -1;
    int32_t id_combat_elim = -1;
    int32_t id_combat_retreat[N_CELLS];
    int32_t id_advance[N_UNITS][N_CELLS];
    int32_t id_advance_skip[N_UNITS];
};

static Config G;

static inline int hex_dist_rc(int r1, int c1, int r2, int c2) {
    int q1 = c1 - ((r1 - (r1 & 1)) >> 1);
    int q2 = c2 - ((r2 - (r2 & 1)) >> 1);
    int dq = q1 - q2;
    int dr = r1 - r2;
    return (std::abs(dq) + std::abs(dr) + std::abs(dq + dr)) >> 1;
}

static inline void compute_rc_neighbors(int r, int c, uint8_t& count,
                                        int8_t out_cells[6], int8_t out_dirs[6]) {
    count = 0;
    const int* dr = (r & 1) ? DR_ODD : DR_EVEN;
    const int* dc = (r & 1) ? DC_ODD : DC_EVEN;
    for (int d = 0; d < 6; ++d) {
        int nr = r + dr[d];
        int nc = c + dc[d];
        if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
            out_cells[count] = static_cast<int8_t>(nr * COLS + nc);
            if (out_dirs) out_dirs[count] = static_cast<int8_t>(d);
            ++count;
        }
    }
}

// Compact POD EngineState (~116 bytes)
struct EngineState {
    int8_t turn;
    int8_t weather;
    int8_t morale;
    int8_t phase;
    int8_t side_to_move;
    int8_t winner;      // -1 none, 0 JP, 1 MING
    int8_t win_reason;  // WIN_* enum
    uint8_t passed_mask;
    uint8_t opt_bombard;

    int8_t unit_face[N_UNITS];
    int8_t unit_status[N_UNITS];
    int8_t unit_cell[N_UNITS];      // 0..47 or -1
    uint8_t unit_activated[N_UNITS];

    int8_t occ[N_CELLS];            // unit idx 0..14 or -1

    // Combat context
    uint8_t combat_active;
    int8_t combat_attacker;
    int8_t combat_defender;
    uint8_t combat_contrib_len;
    int8_t combat_contribs[6];

    // Advance context
    uint8_t advance_len;
    int8_t advance_queue[6];
    int8_t advance_cell;

    // Bombard context
    int8_t bombard_shots;
    int8_t after_bombard_unit;
    int8_t after_bombard_target;
    uint8_t after_bombard_crossed;
};

struct ChanceReq {
    uint8_t kind;     // DICE_NONE if not a chance node
    int8_t total;     // for combat
    int8_t defense;   // for combat
    int8_t terrain;   // for combat
    int8_t need;      // for rally
};

// Full OpenSpiel-equivalent POD state (flat memcpy clone!)
struct FastState {
    EngineState eng;
    int32_t pending_action;  // -1 if none
    uint8_t pending_dice_len;
    int8_t pending_dice[MAX_PENDING_DICE][2];
    ChanceReq chance_req;
};

// ---------------- Engine Helpers ----------------

static inline int unit_atk(const EngineState& s, int u) {
    return (s.unit_face[u] == FACE_FORMED) ? G.units[u].f_atk : G.units[u].d_atk;
}

static inline int unit_def(const EngineState& s, int u) {
    return (s.unit_face[u] == FACE_FORMED) ? G.units[u].f_def : G.units[u].d_def;
}

static inline bool is_fear(const EngineState& s, int u) {
    return G.units[u].side == SIDE_JP &&
           (s.morale == 2 || s.morale == 3) &&
           G.units[u].shake == s.morale;
}

static inline void set_unit_cell(EngineState& s, int u, int8_t cell) {
    int8_t old = s.unit_cell[u];
    if (old >= 0 && s.occ[old] == u) {
        s.occ[old] = -1;
    }
    if (cell >= 0) {
        s.occ[cell] = static_cast<int8_t>(u);
    }
    s.unit_cell[u] = cell;
}

static inline void check_victory(EngineState& s, EventBuf* ev = nullptr) {
    if (s.winner >= 0) return;
    if (s.morale < 1) {
        s.winner = SIDE_MING;
        s.win_reason = WIN_MORALE_BELOW_1;
    } else if (s.unit_status[G.uid_takakage] == ST_DEAD) {
        s.winner = SIDE_MING;
        s.win_reason = WIN_TAKAKAGE_DEAD;
    } else if (s.unit_status[G.uid_ukita] == ST_DEAD) {
        s.winner = SIDE_MING;
        s.win_reason = WIN_UKITA_DEAD;
    } else if (s.morale > 8) {
        s.winner = SIDE_JP;
        s.win_reason = WIN_MORALE_ABOVE_8;
    } else if (s.unit_status[G.uid_lirusong] == ST_DEAD) {
        s.winner = SIDE_JP;
        s.win_reason = WIN_LIRUSONG_DEAD;
    }
    if (s.winner >= 0) {
        s.phase = PH_OVER;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_GAME_OVER;
            e.a = s.winner;
            e.c = s.win_reason;
            ev->push(e);
        }
    }
}

static inline void morale_shift(EngineState& s, int delta,
                                int8_t reason = RSN_NONE, EventBuf* ev = nullptr) {
    s.morale = static_cast<int8_t>(s.morale + delta);
    if (ev) {
        EngineEvent e{};
        e.kind = EV_MORALE;
        e.b = s.morale;
        e.c = reason;
        e.d = static_cast<int8_t>(delta);
        ev->push(e);
    }
    check_victory(s, ev);
}

static inline void eliminate_unit(EngineState& s, int u,
                                  int8_t reason = RSN_COMBAT_DISRUPTED, EventBuf* ev = nullptr) {
    s.unit_status[u] = ST_DEAD;
    set_unit_cell(s, u, -1);
    if (ev) {
        EngineEvent e{};
        e.kind = EV_ELIMINATE;
        e.a = static_cast<int8_t>(u);
        e.c = reason;
        ev->push(e);
    }
    check_victory(s, ev);
}

// Dice hook for pending-action replay (OpenSpiel chance chain) or direct callback (UI/seeded RNG)
struct DiceReplay {
    const int8_t (*confirmed)[2] = nullptr;
    int confirmed_len = 0;
    int req_count = 0;
    ChanceReq first_unconfirmed = {DICE_NONE, 0, 0, 0, 0};
    DiceCallback cb = nullptr;
    void* cb_user = nullptr;
    int cb_error = 0;

    void roll(uint8_t kind, int n, int8_t total, int8_t defense,
              int8_t terrain, int8_t need, int out_dice[2],
              int unit_or_att = -1, int def = -1,
              int df = 0, int friends = 0, int turn = 0) {
        if (cb != nullptr) {
            if (cb_error != 0) {
                out_dice[0] = 1;
                out_dice[1] = (n > 1) ? 1 : 0;
                return;
            }
            int rc = cb(kind, n, unit_or_att, def, total, defense, terrain,
                        need, df, friends, turn, out_dice, cb_user);
            if (rc != 0) {
                cb_error = rc;
                out_dice[0] = 1;
                out_dice[1] = (n > 1) ? 1 : 0;
            }
            return;
        }
        int idx = req_count++;
        if (idx < confirmed_len) {
            out_dice[0] = confirmed[idx][0];
            out_dice[1] = (n > 1) ? confirmed[idx][1] : 0;
        } else {
            if (idx == confirmed_len) {
                first_unconfirmed.kind = kind;
                first_unconfirmed.total = total;
                first_unconfirmed.defense = defense;
                first_unconfirmed.terrain = terrain;
                first_unconfirmed.need = need;
            }
            // Probe dice: [1] * n (exact match to rl/bjg_spiel.py)
            out_dice[0] = 1;
            out_dice[1] = (n > 1) ? 1 : 0;
        }
    }
};

// Forward declarations
static void begin_turn(EngineState& s, DiceReplay& dr, EventBuf* ev = nullptr);
static void auto_skip_if_needed(EngineState& s, DiceReplay& dr, EventBuf* ev = nullptr);
static void end_action(EngineState& s, DiceReplay& dr, EventBuf* ev = nullptr);
static void finish_activation(EngineState& s, int u, DiceReplay& dr, EventBuf* ev = nullptr);
static void do_attack(EngineState& s, int att, int def, int8_t frm,
                      bool move_crossed, DiceReplay& dr, EventBuf* ev = nullptr);
static void prune_advance(EngineState& s, DiceReplay& dr, EventBuf* ev = nullptr);

static bool has_active_options(const EngineState& s, int8_t side) {
    for (int u = 0; u < N_UNITS; ++u) {
        if (!s.unit_activated[u] && G.units[u].side == side) {
            if (s.unit_status[u] == ST_ONBOARD ||
                (s.unit_status[u] == ST_OFFBOARD && G.units[u].entry <= s.turn)) {
                return true;
            }
        }
    }
    return false;
}

static void apply_move(EngineState& s, int u, const int8_t* path, int path_len,
                       EventBuf* ev = nullptr) {
    int8_t frm = s.unit_cell[u];
    if (s.unit_status[u] == ST_OFFBOARD) {
        s.unit_status[u] = ST_ONBOARD;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_ENTER;
            e.a = static_cast<int8_t>(u);
            e.b = path[0];
            ev->push(e);
        }
    }
    set_unit_cell(s, u, path[path_len - 1]);
    if (ev) {
        EngineEvent e{};
        e.kind = EV_MOVE;
        e.a = static_cast<int8_t>(u);
        e.d = static_cast<int8_t>(path_len);
        e.e = (path_len >= 1) ? path[0] : -1;
        e.f = (path_len >= 2) ? path[1] : -1;
        ev->push(e);
    }
    for (int i = 0; i < path_len; ++i) {
        int8_t step = path[i];
        if (G.is_hill[step] && (frm < 0 || !G.is_hill[frm])) {
            if (s.unit_face[u] == FACE_FORMED) {
                s.unit_face[u] = FACE_DISRUPTED;
                if (ev) {
                    EngineEvent e{};
                    e.kind = EV_FLIP;
                    e.a = static_cast<int8_t>(u);
                    e.c = RSN_HILL;
                    ev->push(e);
                }
            } else {
                morale_shift(s, (G.units[u].side == SIDE_MING) ? 1 : -1, RSN_HILL_MOVE, ev);
                if (s.winner >= 0) return;
            }
        }
        frm = step;
    }
}

static int8_t move_start_cell(const EngineState& s, int u, const int8_t* path, int path_len) {
    if (s.unit_status[u] != ST_OFFBOARD) return s.unit_cell[u];
    if (path_len == 0) return -1;
    int8_t p0 = path[0];
    int8_t side = G.units[u].side;
    for (int i = 0; i < G.entry_count[side]; ++i) {
        const EntryPoint& ep = G.entries[side][i];
        if (ep.cell >= 0 && p0 == ep.cell) return -1;
        for (int j = 0; j < ep.nb_count; ++j) {
            if (ep.nb_cells[j] == p0) return ep.cell;  // -1 if off-board entry
        }
    }
    return -1;
}

static bool path_crossed_stream(int8_t start, const int8_t* path, int path_len) {
    int8_t prev = start;
    for (int i = 0; i < path_len; ++i) {
        int8_t step = path[i];
        if (prev >= 0 && G.is_stream[prev][step] && !G.is_bridge[prev][step]) {
            return true;
        }
        prev = step;
    }
    return false;
}

static int compute_flank_bonus(const EngineState& s, int att, int def, int8_t out_contribs[6]) {
    int8_t dcell = s.unit_cell[def];
    uint64_t ring_mask = 0;
    for (int i = 0; i < G.nb_count[dcell]; ++i) {
        ring_mask |= (1ULL << G.nb_cell[dcell][i]);
    }
    int8_t att_side = G.units[att].side;
    int8_t def_side = G.units[def].side;
    int count = 0;
    for (int f = 0; f < N_UNITS; ++f) {
        if (f == att || G.units[f].side != att_side || s.unit_status[f] != ST_ONBOARD)
            continue;
        int8_t fcell = s.unit_cell[f];
        if (fcell < 0 || !(ring_mask & (1ULL << fcell))) continue;
        bool negated = false;
        for (int g = 0; g < N_UNITS; ++g) {
            if (g == def || G.units[g].side != def_side || s.unit_status[g] != ST_ONBOARD)
                continue;
            int8_t gcell = s.unit_cell[g];
            if (gcell >= 0 && (ring_mask & (1ULL << gcell)) && G.dist[fcell][gcell] == 1) {
                negated = true;
                break;
            }
        }
        if (!negated) {
            out_contribs[count++] = static_cast<int8_t>(f);
        }
    }
    return count;
}

static bool resolve_attack_core(const EngineState& s, int att, int def, int8_t frm,
                                bool move_crossed, DiceReplay& dr, EventBuf* ev,
                                int& out_bonus, int8_t out_contribs[6]) {
    int bonus = compute_flank_bonus(s, att, def, out_contribs);
    out_bonus = bonus;
    int8_t dcell = s.unit_cell[def];
    bool crossed = move_crossed || (G.is_stream[frm][dcell] && !G.is_bridge[frm][dcell]);
    int base = unit_atk(s, att);
    int total = base + bonus - (crossed ? 1 : 0);
    int df = unit_def(s, def);
    bool a_hill = G.is_hill[frm] != 0;
    bool d_hill = G.is_hill[dcell] != 0;

    int dice[2] = {0, 0};
    int dice_len = 1;
    int die = 0;
    int8_t terrain = TERRAIN_NONE;
    if (a_hill && !d_hill) {
        dice_len = 2;
        terrain = TERRAIN_ADV;
        dr.roll(DICE_COMBAT, 2, static_cast<int8_t>(total), static_cast<int8_t>(df),
                TERRAIN_ADV, 0, dice, att, def, df, 0, s.turn);
        die = (dice[0] > dice[1]) ? dice[0] : dice[1];
    } else if (d_hill && !a_hill) {
        dice_len = 2;
        terrain = TERRAIN_DIS;
        dr.roll(DICE_COMBAT, 2, static_cast<int8_t>(total), static_cast<int8_t>(df),
                TERRAIN_DIS, 0, dice, att, def, df, 0, s.turn);
        die = (dice[0] < dice[1]) ? dice[0] : dice[1];
    } else {
        dice_len = 1;
        terrain = TERRAIN_NONE;
        dr.roll(DICE_COMBAT, 1, static_cast<int8_t>(total), static_cast<int8_t>(df),
                TERRAIN_NONE, 0, dice, att, def, df, 0, s.turn);
        die = dice[0];
    }
    bool win = (total + die >= df);
    if (ev && dr.cb_error == 0) {
        EngineEvent e{};
        e.kind = EV_COMBAT;
        e.a = static_cast<int8_t>(att);
        e.b = static_cast<int8_t>(def);
        e.c = static_cast<int8_t>(base);
        e.d = static_cast<int8_t>(bonus);
        e.e = crossed ? 1 : 0;
        e.f = static_cast<int8_t>(total);
        e.g = terrain;
        e.h = static_cast<int8_t>(die);
        e.i = static_cast<int8_t>(df);
        e.j = static_cast<int8_t>(dice[0]);
        e.k = static_cast<int8_t>(dice[1]);
        e.l = static_cast<int8_t>(dice_len);
        e.m = win ? 1 : 0;
        ev->push(e);
    }
    return win;
}

static void do_attack(EngineState& s, int att, int def, int8_t frm,
                      bool move_crossed, DiceReplay& dr, EventBuf* ev) {
    int8_t contribs[6];
    int bonus = 0;
    bool win = resolve_attack_core(s, att, def, frm, move_crossed, dr, ev, bonus, contribs);
    if (dr.cb_error != 0 || s.winner >= 0) return;

    if (win) {
        s.combat_active = 1;
        s.combat_attacker = static_cast<int8_t>(att);
        s.combat_defender = static_cast<int8_t>(def);
        s.combat_contrib_len = static_cast<uint8_t>(bonus);
        for (int i = 0; i < bonus; ++i) s.combat_contribs[i] = contribs[i];
        s.phase = PH_COMBAT;
        s.side_to_move = G.units[def].side;
    } else {
        finish_activation(s, att, dr, ev);
    }
}

static bool maybe_bombard(EngineState& s, int u, int8_t attack_target,
                          bool crossed_stream, DiceReplay& dr, EventBuf* ev = nullptr) {
    if (u != G.uid_yangyuan || !s.opt_bombard) return false;
    int dice[2] = {0, 0};
    dr.roll(DICE_BOMBARD, 1, 0, 0, 0, 0, dice, u, -1, 0, 0, s.turn);
    if (dr.cb_error != 0) return false;
    s.bombard_shots = static_cast<int8_t>(dice[0] / 2);
    if (ev) {
        EngineEvent e{};
        e.kind = EV_BOMBARD_ROLL;
        e.a = static_cast<int8_t>(dice[0]);
        e.b = s.bombard_shots;
        ev->push(e);
    }
    if (s.bombard_shots <= 0) return false;
    s.after_bombard_unit = static_cast<int8_t>(u);
    s.after_bombard_target = attack_target;
    s.after_bombard_crossed = crossed_stream ? 1 : 0;
    s.phase = PH_BOMBARD;
    s.side_to_move = SIDE_MING;
    return true;
}

static void prune_advance(EngineState& s, DiceReplay& dr, EventBuf* ev) {
    while (s.phase == PH_ADVANCE && s.winner < 0 && s.advance_len > 0) {
        if (s.occ[s.advance_cell] < 0) {
            s.side_to_move = G.units[s.advance_queue[0]].side;
            return;
        }
        int8_t skipped = s.advance_queue[0];
        // pop front
        for (int i = 1; i < s.advance_len; ++i) {
            s.advance_queue[i - 1] = s.advance_queue[i];
        }
        --s.advance_len;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_ADVANCE_SKIP;
            e.a = skipped;
            e.c = RSN_CELL_OCCUPIED;
            ev->push(e);
        }
    }
    if (s.phase == PH_ADVANCE) {
        int att = s.combat_attacker;
        s.combat_active = 0;
        s.phase = PH_ACT;
        finish_activation(s, att, dr, ev);
    }
}

static void end_action(EngineState& s, DiceReplay& dr, EventBuf* ev) {
    bool ming_near = false;
    bool ming_far = false;
    for (int u = 0; u < N_UNITS; ++u) {
        if (G.units[u].side == SIDE_MING && s.unit_status[u] == ST_ONBOARD) {
            int8_t c = s.unit_cell[u];
            if (c >= 0) {
                uint64_t bit = (1ULL << c);
                if (G.star_ring6_mask & bit) ming_near = true;
                if (G.star_within2_mask & bit) ming_far = true;
            }
        }
    }
    if (ev) {
        EngineEvent e{};
        e.kind = EV_END_PHASE;
        e.a = s.turn;
        ev->push(e);
    }
    if (ming_near) {
        morale_shift(s, -1, RSN_STAR_RING6, ev);
    } else if (!ming_far) {
        morale_shift(s, 1, RSN_STAR_EMPTY2, ev);
    }
    if (s.winner >= 0) return;
    if (s.turn >= 8) {
        s.winner = (s.morale <= 4) ? SIDE_MING : SIDE_JP;
        s.win_reason = WIN_TURN8_TRACK;
        s.phase = PH_OVER;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_GAME_OVER;
            e.a = s.winner;
            e.c = s.win_reason;
            ev->push(e);
        }
        return;
    }
    ++s.turn;
    if (ev) {
        EngineEvent e{};
        e.kind = EV_TURN;
        e.a = s.turn;
        ev->push(e);
    }
    begin_turn(s, dr, ev);
}

static void auto_skip_if_needed(EngineState& s, DiceReplay& dr, EventBuf* ev) {
    for (int iter = 0; iter < 2; ++iter) {
        if (s.winner >= 0 || s.phase != PH_ACT) return;
        if (s.passed_mask & (1u << s.side_to_move)) {
            s.side_to_move ^= 1;
        } else if (!has_active_options(s, s.side_to_move)) {
            int8_t side = s.side_to_move;
            s.passed_mask |= static_cast<uint8_t>(1u << side);
            if (ev) {
                EngineEvent e{};
                e.kind = EV_PASS;
                e.a = side;
                e.c = RSN_NO_OPTIONS;
                ev->push(e);
            }
            s.side_to_move ^= 1;
        } else {
            return;
        }
    }
    end_action(s, dr, ev);
}

static void begin_turn(EngineState& s, DiceReplay& dr, EventBuf* ev) {
    s.passed_mask = 0;
    std::memset(s.unit_activated, 0, sizeof(s.unit_activated));
    if (s.turn == 1) {
        s.weather = WEATHER_CLEAR;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_WEATHER;
            e.a = 1;
            e.b = WEATHER_CLEAR;
            e.d = 0;
            ev->push(e);
        }
    } else {
        int dice[2] = {0, 0};
        dr.roll(DICE_WEATHER, 2, 0, 0, 0, 0, dice, -1, -1, 0, 0, s.turn);
        if (dr.cb_error != 0) return;
        s.weather = (dice[0] == dice[1]) ? WEATHER_RAIN : WEATHER_CLEAR;
        if (ev) {
            EngineEvent e{};
            e.kind = EV_WEATHER;
            e.a = s.turn;
            e.b = s.weather;
            e.d = 2;
            e.g = static_cast<int8_t>(dice[0]);
            e.h = static_cast<int8_t>(dice[1]);
            ev->push(e);
        }
    }
    if (ev) {
        bool has_reinforce = false;
        for (int u = 0; u < N_UNITS; ++u) {
            if (G.units[u].entry == s.turn) {
                has_reinforce = true;
                break;
            }
        }
        if (has_reinforce) {
            EngineEvent e{};
            e.kind = EV_REINFORCE;
            e.a = s.turn;
            ev->push(e);
        }
    }
    s.phase = PH_ACT;
    s.side_to_move = (s.turn == 1) ? SIDE_JP : ((s.morale <= 4) ? SIDE_JP : SIDE_MING);
    if (ev) {
        EngineEvent e{};
        e.kind = EV_ACTION_PHASE;
        e.a = s.turn;
        e.b = s.side_to_move;
        ev->push(e);
    }
    auto_skip_if_needed(s, dr, ev);
}

static void finish_activation(EngineState& s, int u, DiceReplay& dr, EventBuf* ev) {
    s.unit_activated[u] = 1;
    s.side_to_move = G.units[u].side ^ 1;
    auto_skip_if_needed(s, dr, ev);
}

static void apply_engine_action(EngineState& s, const ActionDesc& a, DiceReplay& dr,
                                EventBuf* ev = nullptr) {
    if (s.phase == PH_SETUP) {
        set_unit_cell(s, G.uid_tachibana, a.cell);
        if (ev) {
            EngineEvent e1{};
            e1.kind = EV_SETUP;
            e1.a = G.uid_tachibana;
            e1.b = a.cell;
            ev->push(e1);
            EngineEvent e2{};
            e2.kind = EV_TURN;
            e2.a = 1;
            ev->push(e2);
        }
        begin_turn(s, dr, ev);
        if (s.winner >= 0) s.phase = PH_OVER;
        return;
    }
    if (s.phase == PH_BOMBARD) {
        if (a.kind == ACT_BOMBARD) {
            s.unit_face[a.target] = FACE_DISRUPTED;
            --s.bombard_shots;
            if (ev) {
                EngineEvent e{};
                e.kind = EV_BOMBARD;
                e.a = a.target;
                e.c = s.bombard_shots;
                ev->push(e);
            }
        } else {
            s.bombard_shots = 0;
            if (ev) {
                EngineEvent e{};
                e.kind = EV_BOMBARD_SKIP;
                ev->push(e);
            }
        }
        if (s.bombard_shots <= 0) {
            int u = s.after_bombard_unit;
            int8_t tgt = s.after_bombard_target;
            bool crossed = s.after_bombard_crossed != 0;
            s.after_bombard_unit = -1;
            s.after_bombard_target = -1;
            s.after_bombard_crossed = 0;
            s.phase = PH_ACT;
            if (tgt >= 0) {
                do_attack(s, u, tgt, s.unit_cell[u], crossed, dr, ev);
            } else {
                finish_activation(s, u, dr, ev);
            }
        }
        if (s.winner >= 0) s.phase = PH_OVER;
        return;
    }
    if (s.phase == PH_COMBAT) {
        int att = s.combat_attacker;
        int def = s.combat_defender;
        if (a.kind == ACT_COMBAT_FLIP) {
            s.unit_face[def] = FACE_DISRUPTED;
            if (ev) {
                EngineEvent e{};
                e.kind = EV_FLIP;
                e.a = static_cast<int8_t>(def);
                e.c = RSN_COMBAT;
                ev->push(e);
            }
            s.combat_active = 0;
            if (s.winner < 0) {
                s.phase = PH_ACT;
                finish_activation(s, att, dr, ev);
            }
        } else if (a.kind == ACT_COMBAT_ELIM) {
            int8_t old = s.unit_cell[def];
            eliminate_unit(s, def, RSN_COMBAT_DISRUPTED, ev);
            if (s.winner >= 0) {
                s.combat_active = 0;
                s.phase = PH_OVER;
                return;
            }
            s.advance_len = static_cast<uint8_t>(1 + s.combat_contrib_len);
            s.advance_queue[0] = static_cast<int8_t>(att);
            for (int i = 0; i < s.combat_contrib_len; ++i) {
                s.advance_queue[1 + i] = s.combat_contribs[i];
            }
            s.advance_cell = old;
            s.phase = PH_ADVANCE;
            s.side_to_move = G.units[att].side;
            prune_advance(s, dr, ev);
        } else if (a.kind == ACT_COMBAT_RETREAT) {
            int8_t old = s.unit_cell[def];
            bool extra = G.is_hill[a.cell] != 0;
            set_unit_cell(s, def, a.cell);
            if (ev) {
                EngineEvent e{};
                e.kind = EV_RETREAT;
                e.a = static_cast<int8_t>(def);
                e.b = old;
                e.c = a.cell;
                ev->push(e);
            }
            morale_shift(s, (G.units[def].side == SIDE_MING) ? 1 : -1, RSN_RETREAT, ev);
            if (extra && s.winner < 0) {
                morale_shift(s, (G.units[def].side == SIDE_MING) ? 1 : -1, RSN_RETREAT_HILL, ev);
            }
            if (s.winner >= 0) {
                s.combat_active = 0;
                s.phase = PH_OVER;
                return;
            }
            s.advance_len = static_cast<uint8_t>(1 + s.combat_contrib_len);
            s.advance_queue[0] = static_cast<int8_t>(att);
            for (int i = 0; i < s.combat_contrib_len; ++i) {
                s.advance_queue[1 + i] = s.combat_contribs[i];
            }
            s.advance_cell = old;
            s.phase = PH_ADVANCE;
            s.side_to_move = G.units[att].side;
            prune_advance(s, dr, ev);
        }
        if (s.winner >= 0) s.phase = PH_OVER;
        return;
    }
    if (s.phase == PH_ADVANCE) {
        if (a.kind == ACT_ADVANCE) {
            if (ev) {
                EngineEvent e{};
                e.kind = EV_ADVANCE;
                e.a = a.unit;
                e.b = s.advance_cell;
                ev->push(e);
            }
            int8_t step[1] = {s.advance_cell};
            apply_move(s, a.unit, step, 1, ev);
            if (s.winner >= 0) {
                s.phase = PH_OVER;
                return;
            }
        } else {
            if (ev) {
                EngineEvent e{};
                e.kind = EV_ADVANCE_SKIP;
                e.a = a.unit;
                e.c = RSN_NONE;
                ev->push(e);
            }
        }
        // pop front
        for (int i = 1; i < s.advance_len; ++i) {
            s.advance_queue[i - 1] = s.advance_queue[i];
        }
        --s.advance_len;
        prune_advance(s, dr, ev);
        if (s.winner >= 0) s.phase = PH_OVER;
        return;
    }

    // PH_ACT
    int u = a.unit;
    if (a.kind == ACT_WAIT) {
        if (ev) {
            EngineEvent e{};
            e.kind = EV_WAIT;
            e.a = static_cast<int8_t>(u);
            ev->push(e);
        }
        finish_activation(s, u, dr, ev);
    } else if (a.kind == ACT_RALLY) {
        int8_t ucell = s.unit_cell[u];
        int friends = 0;
        int8_t uside = G.units[u].side;
        for (int i = 0; i < G.nb_count[ucell]; ++i) {
            int8_t nb = G.nb_cell[ucell][i];
            int8_t f = s.occ[nb];
            if (f >= 0 && G.units[f].side == uside) ++friends;
        }
        int df = unit_def(s, u);
        int need = df + friends;
        int dice[2] = {0, 0};
        dr.roll(DICE_RALLY, 2, 0, 0, 0, static_cast<int8_t>(need), dice,
                u, -1, df, friends, s.turn);
        if (dr.cb_error != 0) return;
        bool ok = (dice[0] + dice[1] <= need);
        if (ev) {
            EngineEvent e{};
            e.kind = EV_RALLY;
            e.a = static_cast<int8_t>(u);
            e.c = static_cast<int8_t>(friends);
            e.d = static_cast<int8_t>(need);
            e.e = ok ? 1 : 0;
            e.g = static_cast<int8_t>(dice[0]);
            e.h = static_cast<int8_t>(dice[1]);
            ev->push(e);
        }
        if (ok) {
            s.unit_face[u] = FACE_FORMED;
            if (ev) {
                EngineEvent e{};
                e.kind = EV_FLIP;
                e.a = static_cast<int8_t>(u);
                e.c = RSN_RALLY;
                ev->push(e);
            }
        }
        finish_activation(s, u, dr, ev);
    } else if (a.kind == ACT_MOVE) {
        bool entering = (s.unit_status[u] == ST_OFFBOARD);
        apply_move(s, u, a.path, a.path_len, ev);
        if (s.winner >= 0) {
            s.phase = PH_OVER;
            return;
        }
        if (entering && maybe_bombard(s, u, -1, false, dr, ev)) {
            return;
        }
        if (dr.cb_error != 0) return;
        finish_activation(s, u, dr, ev);
    } else if (a.kind == ACT_ATTACK) {
        do_attack(s, u, a.target, s.unit_cell[u], false, dr, ev);
    } else if (a.kind == ACT_MOVE_ATTACK) {
        bool entering = (s.unit_status[u] == ST_OFFBOARD);
        int8_t start = move_start_cell(s, u, a.path, a.path_len);
        bool crossed = path_crossed_stream(start, a.path, a.path_len);
        apply_move(s, u, a.path, a.path_len, ev);
        if (s.winner >= 0) {
            s.phase = PH_OVER;
            return;
        }
        if (entering && maybe_bombard(s, u, a.target, crossed, dr, ev)) {
            return;
        }
        if (dr.cb_error != 0) return;
        do_attack(s, u, a.target, s.unit_cell[u], crossed, dr, ev);
    }
    if (s.winner >= 0) s.phase = PH_OVER;
}

// ---------------- OpenSpiel Chance Chain ----------------

static void resolve_pending(FastState& fs) {
    EngineState trial = fs.eng;
    DiceReplay dr;
    dr.confirmed = fs.pending_dice;
    dr.confirmed_len = fs.pending_dice_len;
    dr.req_count = 0;
    dr.first_unconfirmed = {DICE_NONE, 0, 0, 0, 0};

    apply_engine_action(trial, G.actions[fs.pending_action], dr);

    if (dr.req_count > fs.pending_dice_len) {
        fs.chance_req = dr.first_unconfirmed;
    } else {
        fs.eng = trial;
        fs.pending_action = -1;
        fs.pending_dice_len = 0;
        fs.chance_req = {DICE_NONE, 0, 0, 0, 0};
    }
}

static double combat_win_prob(int total, int defense, int terrain) {
    int need = defense - total;
    if (need <= 1) return 1.0;
    if (need > 6) return 0.0;
    if (terrain == TERRAIN_ADV) {
        double x = (need - 1) / 6.0;
        return 1.0 - x * x;
    }
    if (terrain == TERRAIN_DIS) {
        double x = (7 - need) / 6.0;
        return x * x;
    }
    return (7 - need) / 6.0;
}

static int compute_chance_outcomes(const ChanceReq& req, int32_t out_acts[4], double out_probs[4]) {
    int n = 0;
    if (req.kind == DICE_WEATHER) {
        out_acts[0] = 0; out_probs[0] = 5.0 / 6.0;
        out_acts[1] = 1; out_probs[1] = 1.0 / 6.0;
        return 2;
    }
    if (req.kind == DICE_COMBAT) {
        double p = combat_win_prob(req.total, req.defense, req.terrain);
        double q = 1.0 - p;
        if (q > 0.0) { out_acts[n] = 0; out_probs[n] = q; ++n; }
        if (p > 0.0) { out_acts[n] = 1; out_probs[n] = p; ++n; }
        return n;
    }
    if (req.kind == DICE_RALLY) {
        int nd = req.need;
        int cnt = (nd < 0) ? 0 : ((nd > 15) ? 36 : G.rally_count[nd]);
        double p = cnt / 36.0;
        double q = 1.0 - p;
        if (q > 0.0) { out_acts[n] = 0; out_probs[n] = q; ++n; }
        if (p > 0.0) { out_acts[n] = 1; out_probs[n] = p; ++n; }
        return n;
    }
    if (req.kind == DICE_BOMBARD) {
        out_acts[0] = 0; out_probs[0] = 1.0 / 6.0;
        out_acts[1] = 1; out_probs[1] = 2.0 / 6.0;
        out_acts[2] = 2; out_probs[2] = 2.0 / 6.0;
        out_acts[3] = 3; out_probs[3] = 1.0 / 6.0;
        return 4;
    }
    return 0;
}

static void outcome_to_dice(const ChanceReq& req, int outcome, int8_t out_dice[2]) {
    if (req.kind == DICE_WEATHER) {
        if (outcome == 1) { out_dice[0] = 1; out_dice[1] = 1; }
        else              { out_dice[0] = 1; out_dice[1] = 2; }
        return;
    }
    if (req.kind == DICE_COMBAT) {
        int need = req.defense - req.total;
        int d = (outcome == 1) ? need : (need - 1);
        if (d < 1) d = 1;
        if (d > 6) d = 6;
        out_dice[0] = static_cast<int8_t>(d);
        out_dice[1] = (req.terrain != TERRAIN_NONE) ? static_cast<int8_t>(d) : 0;
        return;
    }
    if (req.kind == DICE_RALLY) {
        int nd = req.need;
        if (nd < 0) nd = 0;
        if (nd > 15) nd = 15;
        if (outcome == 1) {
            out_dice[0] = G.rally_ok[nd][0];
            out_dice[1] = G.rally_ok[nd][1];
        } else {
            out_dice[0] = G.rally_bad[nd][0];
            out_dice[1] = G.rally_bad[nd][1];
        }
        return;
    }
    if (req.kind == DICE_BOMBARD) {
        static constexpr int8_t MAP[4] = {1, 2, 4, 6};
        out_dice[0] = MAP[outcome & 3];
        out_dice[1] = 0;
    }
}

// ---------------- Legal Actions ----------------

static inline void emit_move1_and_attacks(const EngineState& s, int u, int8_t n1,
                                          int8_t enemy_side, int32_t* out, int& cnt) {
    out[cnt++] = G.id_move1[u][n1];
    for (int k = 0; k < G.nb_count[n1]; ++k) {
        int8_t adj = G.nb_cell[n1][k];
        int8_t t = s.occ[adj];
        if (t >= 0 && G.units[t].side == enemy_side) {
            out[cnt++] = G.id_move_attack1[u][n1][t];
        }
    }
}

static inline void emit_move2_and_attacks(const EngineState& s, int u, int8_t n1, int8_t d12,
                                          int8_t n2, bool can_atk2, int8_t enemy_side,
                                          int32_t* out, int& cnt) {
    out[cnt++] = G.id_move2[u][n1][d12];
    if (can_atk2) {
        for (int k = 0; k < G.nb_count[n2]; ++k) {
            int8_t adj = G.nb_cell[n2][k];
            int8_t t = s.occ[adj];
            if (t >= 0 && G.units[t].side == enemy_side) {
                out[cnt++] = G.id_move_attack2[u][n1][d12][t];
            }
        }
    }
}

static int compute_legal_actions(const FastState& fs, int32_t* out) {
    if (fs.chance_req.kind != DICE_NONE) {
        int32_t acts[4];
        double probs[4];
        int n = compute_chance_outcomes(fs.chance_req, acts, probs);
        for (int i = 0; i < n; ++i) out[i] = acts[i];
        return n;
    }
    const EngineState& s = fs.eng;
    int cnt = 0;
    if (s.phase == PH_OVER) return 0;

    if (s.phase == PH_SETUP) {
        for (int i = 0; i < G.tachibana_opt_count; ++i) {
            out[cnt++] = G.id_setup[G.tachibana_opts[i]];
        }
        std::sort(out, out + cnt);
        return cnt;
    }
    if (s.phase == PH_BOMBARD) {
        for (int u = 0; u < N_UNITS; ++u) {
            if (G.units[u].side == SIDE_JP && s.unit_status[u] == ST_ONBOARD &&
                s.unit_face[u] == FACE_FORMED) {
                out[cnt++] = G.id_bombard[u];
            }
        }
        out[cnt++] = G.id_bombard_skip;
        std::sort(out, out + cnt);
        return cnt;
    }
    if (s.phase == PH_COMBAT) {
        int d = s.combat_defender;
        if (s.unit_face[d] == FACE_FORMED) {
            out[cnt++] = G.id_combat_flip;
        } else {
            out[cnt++] = G.id_combat_elim;
        }
        if (s.weather == WEATHER_CLEAR) {
            int8_t dcell = s.unit_cell[d];
            uint8_t rmask = RETREAT_MASK[G.units[d].side];
            for (int i = 0; i < G.nb_count[dcell]; ++i) {
                if (rmask & (1u << G.nb_dir[dcell][i])) {
                    int8_t nb = G.nb_cell[dcell][i];
                    if (s.occ[nb] < 0) {
                        out[cnt++] = G.id_combat_retreat[nb];
                    }
                }
            }
        }
        std::sort(out, out + cnt);
        return cnt;
    }
    if (s.phase == PH_ADVANCE) {
        int u = s.advance_queue[0];
        if (s.occ[s.advance_cell] < 0) {
            out[cnt++] = G.id_advance[u][s.advance_cell];
        }
        out[cnt++] = G.id_advance_skip[u];
        std::sort(out, out + cnt);
        return cnt;
    }

    // PH_ACT
    int8_t side = s.side_to_move;
    int8_t enemy_side = side ^ 1;
    uint64_t occ_mask = 0;
    uint64_t enemy_mask = 0;
    for (int u = 0; u < N_UNITS; ++u) {
        if (s.unit_status[u] == ST_ONBOARD && s.unit_cell[u] >= 0) {
            uint64_t bit = (1ULL << s.unit_cell[u]);
            occ_mask |= bit;
            if (G.units[u].side == enemy_side) enemy_mask |= bit;
        }
    }

    for (int u = 0; u < N_UNITS; ++u) {
        if (G.units[u].side != side || s.unit_activated[u] || s.unit_status[u] == ST_DEAD)
            continue;

        bool can_atk2 = (G.units[u].cavalry != 0) && (s.weather == WEATHER_CLEAR);

        if (s.unit_status[u] == ST_OFFBOARD) {
            if (G.units[u].entry > s.turn) continue;
            out[cnt++] = G.id_wait[u];
            if (is_fear(s, u)) continue;

            // Entry paths (deduplicate across multiple entry points via sort+unique at end)
            for (int ei = 0; ei < G.entry_count[side]; ++ei) {
                const EntryPoint& ep = G.entries[side][ei];
                if (ep.cell >= 0) {
                    uint64_t ebit = (1ULL << ep.cell);
                    if (enemy_mask & ebit) continue;
                    if (!(occ_mask & ebit)) {
                        emit_move1_and_attacks(s, u, ep.cell, enemy_side, out, cnt);
                    }
                }
                for (int i = 0; i < ep.nb_count; ++i) {
                    int8_t n1 = ep.nb_cells[i];
                    uint64_t b1 = (1ULL << n1);
                    if (enemy_mask & b1) continue;
                    if (!(occ_mask & b1)) {
                        emit_move1_and_attacks(s, u, n1, enemy_side, out, cnt);
                    }
                    for (int j = 0; j < G.nb_count[n1]; ++j) {
                        int8_t n2 = G.nb_cell[n1][j];
                        if (n2 == ep.cell) continue;
                        uint64_t b2 = (1ULL << n2);
                        if (enemy_mask & b2) continue;
                        if (!(occ_mask & b2)) {
                            emit_move2_and_attacks(s, u, n1, G.nb_dir[n1][j], n2,
                                                   can_atk2, enemy_side, out, cnt);
                        }
                    }
                }
            }
            continue;
        }

        // ONBOARD
        out[cnt++] = G.id_wait[u];
        if (is_fear(s, u)) continue;

        if (s.unit_face[u] == FACE_DISRUPTED) {
            out[cnt++] = G.id_rally[u];
        }

        int8_t ucell = s.unit_cell[u];
        uint64_t occ_other = occ_mask & ~(1ULL << ucell);

        for (int i = 0; i < G.nb_count[ucell]; ++i) {
            int8_t n1 = G.nb_cell[ucell][i];
            uint64_t b1 = (1ULL << n1);
            if (enemy_mask & b1) {
                // Standing attack on adjacent enemy
                int8_t t = s.occ[n1];
                if (t >= 0) out[cnt++] = G.id_attack[u][t];
                continue;
            }
            if (!(occ_other & b1)) {
                emit_move1_and_attacks(s, u, n1, enemy_side, out, cnt);
            }
            for (int j = 0; j < G.nb_count[n1]; ++j) {
                int8_t n2 = G.nb_cell[n1][j];
                if (n2 == ucell) continue;
                uint64_t b2 = (1ULL << n2);
                if (enemy_mask & b2) continue;
                if (!(occ_other & b2)) {
                    emit_move2_and_attacks(s, u, n1, G.nb_dir[n1][j], n2,
                                           can_atk2, enemy_side, out, cnt);
                }
            }
        }
    }

    std::sort(out, out + cnt);
    cnt = static_cast<int>(std::unique(out, out + cnt) - out);
    return cnt;
}

// ---------------- Observation Tensor ----------------

static void fill_observation_tensor(const FastState& fs, int player, float* out) {
    const EngineState& s = fs.eng;
    int8_t pov = (player == 1) ? SIDE_MING : SIDE_JP;
    int8_t enemy = pov ^ 1;

    std::memset(out, 0, OBS_LEN * sizeof(float));

    // Planes 0..16: static terrain
    std::memcpy(out, G.static_planes, 17 * N_CELLS * sizeof(float));

    // Planes 17..18: pov/enemy entry cells
    uint64_t m_pov = G.entry_obs_mask[pov];
    while (m_pov) {
        int c = __builtin_ctzll(m_pov);
        out[17 * N_CELLS + c] = 1.0f;
        m_pov &= m_pov - 1;
    }
    uint64_t m_ene = G.entry_obs_mask[enemy];
    while (m_ene) {
        int c = __builtin_ctzll(m_ene);
        out[18 * N_CELLS + c] = 1.0f;
        m_ene &= m_ene - 1;
    }

    // Planes 19..29: dynamic unit planes + enemy threat
    uint64_t threat_mask = 0;
    for (int u = 0; u < N_UNITS; ++u) {
        if (s.unit_status[u] != ST_ONBOARD || s.unit_cell[u] < 0) continue;
        int c = s.unit_cell[u];
        bool own = (G.units[u].side == pov);
        bool formed = (s.unit_face[u] == FACE_FORMED);
        bool fear = is_fear(s, u);

        int p_unit = own ? (formed ? 19 : 20) : (formed ? 21 : 22);
        out[p_unit * N_CELLS + c] = 1.0f;
        out[23 * N_CELLS + c] = static_cast<float>(unit_atk(s, u)) / 3.0f;
        out[24 * N_CELLS + c] = static_cast<float>(unit_def(s, u)) / 9.0f;
        out[25 * N_CELLS + c] = s.unit_activated[u] ? 1.0f : 0.0f;
        out[26 * N_CELLS + c] = G.units[u].cavalry ? 1.0f : 0.0f;
        out[27 * N_CELLS + c] = fear ? 1.0f : 0.0f;
        out[28 * N_CELLS + c] = G.units[u].key_target ? 1.0f : 0.0f;

        if (!own && !s.unit_activated[u] && !fear) {
            bool raid = (G.units[u].cavalry != 0) && (s.weather == WEATHER_CLEAR);
            threat_mask |= raid ? G.threat_r3[c] : G.threat_r2[c];
        }
    }
    while (threat_mask) {
        int c = __builtin_ctzll(threat_mask);
        out[29 * N_CELLS + c] = 1.0f;
        threat_mask &= threat_mask - 1;
    }

    // Planes 30..32: follow-up context
    if (s.phase == PH_COMBAT && s.combat_active) {
        int du = s.combat_defender;
        if (du >= 0 && s.unit_cell[du] >= 0) {
            out[30 * N_CELLS + s.unit_cell[du]] = 1.0f;
        }
    }
    if (s.phase == PH_ADVANCE) {
        if (s.advance_len > 0) {
            int au = s.advance_queue[0];
            if (au >= 0 && s.unit_cell[au] >= 0) {
                out[31 * N_CELLS + s.unit_cell[au]] = 1.0f;
            }
        }
        if (s.advance_cell >= 0) {
            out[32 * N_CELLS + s.advance_cell] = 1.0f;
        }
    }

    // Global features (94 floats)
    float* g = out + N_PLANES * N_CELLS;
    g[0] = static_cast<float>(s.turn) / 8.0f;
    g[1] = (s.weather == WEATHER_CLEAR) ? 1.0f : 0.0f;
    g[2] = (pov == SIDE_JP)
               ? (static_cast<float>(s.morale - 1) / 7.0f)
               : (static_cast<float>(8 - s.morale) / 7.0f);
    g[3 + s.phase] = 1.0f;
    g[9] = (pov == SIDE_JP) ? 1.0f : 0.0f;
    g[10] = (s.advance_len > 0)
                ? (static_cast<float>(s.advance_queue[0] + 1) / static_cast<float>(N_UNITS))
                : 0.0f;
    g[11] = static_cast<float>(s.advance_len) / 3.0f;

    int off_pov = 0, off_ene = 0;
    for (int u = 0; u < N_UNITS; ++u) {
        if (s.unit_status[u] == ST_OFFBOARD && G.units[u].entry <= s.turn) {
            if (G.units[u].side == pov) ++off_pov;
            else ++off_ene;
        }
    }
    g[12] = static_cast<float>(off_pov) / 6.0f;
    g[13] = static_cast<float>(off_ene) / 6.0f;

    int emp_pov = 0, emp_ene = 0;
    for (int i = 0; i < G.entry_count[pov]; ++i) {
        int8_t ec = G.entries[pov][i].cell;
        if (ec < 0 || s.occ[ec] < 0) ++emp_pov;
    }
    for (int i = 0; i < G.entry_count[enemy]; ++i) {
        int8_t ec = G.entries[enemy][i].cell;
        if (ec < 0 || s.occ[ec] < 0) ++emp_ene;
    }
    g[14] = static_cast<float>(emp_pov) / static_cast<float>(G.entry_count[pov]);
    g[15] = static_cast<float>(emp_ene) / static_cast<float>(G.entry_count[enemy]);
    g[16] = static_cast<float>(s.bombard_shots) / 3.0f;
    g[17] = (s.passed_mask & (1u << pov)) ? 1.0f : 0.0f;
    g[18] = (s.passed_mask & (1u << enemy)) ? 1.0f : 0.0f;

    int off = 19;
    for (int u = 0; u < N_UNITS; ++u) {
        g[off + 0] = (s.unit_status[u] == ST_OFFBOARD && G.units[u].entry <= s.turn) ? 1.0f : 0.0f;
        g[off + 1] = (s.unit_status[u] == ST_DEAD) ? 1.0f : 0.0f;
        g[off + 2] = is_fear(s, u) ? 1.0f : 0.0f;
        g[off + 3] = (s.unit_status[u] == ST_ONBOARD) ? 1.0f : 0.0f;
        g[off + 4] = (s.unit_face[u] == FACE_FORMED) ? 1.0f : 0.0f;
        off += 5;
    }
}

}  // namespace bjg

// ---------------- C ABI Exports ----------------

extern "C" {

int bjg_state_size() {
    return static_cast<int>(sizeof(bjg::FastState));
}

int bjg_obs_len() {
    return bjg::OBS_LEN;
}

// Initialize static config from Python (zero hardcoded drift).
// unit_data: N_UNITS * 9 int8: [side, f_atk, f_def, d_atk, d_def, entry, shake, cavalry, key_target]
// special_uids: 6 int8: [zhadashou, tachibana, yangyuan, lirusong, takakage, ukita]
// hill_cells: n_hills int8 (cell indices 0..47)
// stream_edges: n_streams * 2 int8 (pairs of cell indices)
// bridge_edges: n_bridges * 2 int8 (pairs of cell indices)
// jp_entries: n_jp_entries * 2 int8 (r, c)
// ming_entries: n_ming_entries * 2 int8 (r, c)
// tachibana_opts: n_tachibana_opts int8 (cell indices)
// actions_flat: n_actions * 7 int8: [kind, unit, target, cell, path_len, p0, p1]
int bjg_init(
    const int8_t* unit_data,
    const int8_t* special_uids,
    int init_morale,
    int init_zhadashou_cell,
    int star_cell,
    const int8_t* hill_cells, int n_hills,
    const int8_t* stream_edges, int n_streams,
    const int8_t* bridge_edges, int n_bridges,
    const int8_t* jp_entries, int n_jp_entries,
    const int8_t* ming_entries, int n_ming_entries,
    const int8_t* tachibana_opts, int n_tachibana_opts,
    const int8_t* actions_flat, int n_actions
) {
    using namespace bjg;
    std::memset(&G, 0, sizeof(G));

    for (int u = 0; u < N_UNITS; ++u) {
        const int8_t* p = unit_data + u * 9;
        G.units[u] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
    }
    G.uid_zhadashou = special_uids[0];
    G.uid_tachibana = special_uids[1];
    G.uid_yangyuan = special_uids[2];
    G.uid_lirusong = special_uids[3];
    G.uid_takakage = special_uids[4];
    G.uid_ukita = special_uids[5];

    G.init_morale = static_cast<int8_t>(init_morale);
    G.init_zhadashou_cell = static_cast<int8_t>(init_zhadashou_cell);
    G.star_cell = static_cast<int8_t>(star_cell);
    G.tachibana_opt_count = static_cast<int8_t>(n_tachibana_opts);
    for (int i = 0; i < n_tachibana_opts; ++i) {
        G.tachibana_opts[i] = tachibana_opts[i];
    }

    for (int i = 0; i < n_hills; ++i) {
        G.is_hill[hill_cells[i]] = 1;
    }
    for (int i = 0; i < n_streams; ++i) {
        int a = stream_edges[2 * i], b = stream_edges[2 * i + 1];
        G.is_stream[a][b] = 1;
        G.is_stream[b][a] = 1;
    }
    for (int i = 0; i < n_bridges; ++i) {
        int a = bridge_edges[2 * i], b = bridge_edges[2 * i + 1];
        G.is_bridge[a][b] = 1;
        G.is_bridge[b][a] = 1;
    }

    // Hex geometry tables
    std::memset(G.dir_nb, -1, sizeof(G.dir_nb));
    std::memset(G.cell_dir, -1, sizeof(G.cell_dir));
    for (int c = 0; c < N_CELLS; ++c) {
        int r = c / COLS, col = c % COLS;
        compute_rc_neighbors(r, col, G.nb_count[c], G.nb_cell[c], G.nb_dir[c]);
        for (int i = 0; i < G.nb_count[c]; ++i) {
            int nb = G.nb_cell[c][i];
            int d = G.nb_dir[c][i];
            G.dir_nb[c][d] = static_cast<int8_t>(nb);
            G.cell_dir[c][nb] = static_cast<int8_t>(d);
        }
        for (int c2 = 0; c2 < N_CELLS; ++c2) {
            int r2 = c2 / COLS, col2 = c2 % COLS;
            uint8_t dist = static_cast<uint8_t>(hex_dist_rc(r, col, r2, col2));
            G.dist[c][c2] = dist;
            if (dist <= 2) G.threat_r2[c] |= (1ULL << c2);
            if (dist <= 3) G.threat_r3[c] |= (1ULL << c2);
        }
    }

    // Star masks
    G.star_ring6_mask = (1ULL << G.star_cell);
    for (int i = 0; i < G.nb_count[G.star_cell]; ++i) {
        G.star_ring6_mask |= (1ULL << G.nb_cell[G.star_cell][i]);
    }
    G.star_within2_mask = G.threat_r2[G.star_cell];

    // Entry points
    auto init_entries = [](int side, const int8_t* raw, int n) {
        G.entry_count[side] = static_cast<int8_t>(n);
        G.entry_obs_mask[side] = 0;
        for (int i = 0; i < n; ++i) {
            EntryPoint& ep = G.entries[side][i];
            ep.r = raw[2 * i];
            ep.c = raw[2 * i + 1];
            if (ep.r >= 0 && ep.r < ROWS && ep.c >= 0 && ep.c < COLS) {
                ep.cell = static_cast<int8_t>(ep.r * COLS + ep.c);
                G.entry_obs_mask[side] |= (1ULL << ep.cell);
            } else {
                ep.cell = -1;
            }
            compute_rc_neighbors(ep.r, ep.c, ep.nb_count, ep.nb_cells, nullptr);
            if (ep.cell < 0) {
                for (int j = 0; j < ep.nb_count; ++j) {
                    G.entry_obs_mask[side] |= (1ULL << ep.nb_cells[j]);
                }
            }
        }
    };
    init_entries(SIDE_JP, jp_entries, n_jp_entries);
    init_entries(SIDE_MING, ming_entries, n_ming_entries);

    // Static observation planes 0..16
    for (int c = 0; c < N_CELLS; ++c) {
        uint64_t bit = (1ULL << c);
        if (G.is_hill[c]) G.static_planes[0][c] = 1.0f;
        if (c == G.star_cell) G.static_planes[1][c] = 1.0f;
        if (G.star_ring6_mask & bit) G.static_planes[2][c] = 1.0f;
        if (G.star_within2_mask & bit) G.static_planes[3][c] = 1.0f;
        bool has_bridge = false;
        for (int i = 0; i < G.nb_count[c]; ++i) {
            int nb = G.nb_cell[c][i];
            int d = G.nb_dir[c][i];
            if (G.is_stream[c][nb]) G.static_planes[5 + d][c] = 1.0f;
            if (G.is_bridge[c][nb]) {
                G.static_planes[11 + d][c] = 1.0f;
                has_bridge = true;
            }
        }
        if (has_bridge) G.static_planes[4][c] = 1.0f;
    }

    // Rally 2d6 tables
    for (int nd = 0; nd < 16; ++nd) {
        int cnt = 0;
        bool got_ok = false, got_bad = false;
        for (int a = 1; a <= 6; ++a) {
            for (int b = 1; b <= 6; ++b) {
                if (a + b <= nd) {
                    ++cnt;
                    if (!got_ok) { G.rally_ok[nd][0] = a; G.rally_ok[nd][1] = b; got_ok = true; }
                } else {
                    if (!got_bad) { G.rally_bad[nd][0] = a; G.rally_bad[nd][1] = b; got_bad = true; }
                }
            }
        }
        G.rally_count[nd] = static_cast<int8_t>(cnt);
    }

    // Action tables
    if (n_actions > MAX_ACTIONS) return -1;
    G.n_actions = n_actions;
    std::memset(G.id_setup, -1, sizeof(G.id_setup));
    std::memset(G.id_bombard, -1, sizeof(G.id_bombard));
    G.id_bombard_skip = -1;
    std::memset(G.id_wait, -1, sizeof(G.id_wait));
    std::memset(G.id_rally, -1, sizeof(G.id_rally));
    std::memset(G.id_attack, -1, sizeof(G.id_attack));
    std::memset(G.id_move1, -1, sizeof(G.id_move1));
    std::memset(G.id_move2, -1, sizeof(G.id_move2));
    std::memset(G.id_move_attack1, -1, sizeof(G.id_move_attack1));
    std::memset(G.id_move_attack2, -1, sizeof(G.id_move_attack2));
    G.id_combat_flip = -1;
    G.id_combat_elim = -1;
    std::memset(G.id_combat_retreat, -1, sizeof(G.id_combat_retreat));
    std::memset(G.id_advance, -1, sizeof(G.id_advance));
    std::memset(G.id_advance_skip, -1, sizeof(G.id_advance_skip));

    for (int id = 0; id < n_actions; ++id) {
        const int8_t* p = actions_flat + id * 7;
        ActionDesc& a = G.actions[id];
        a.kind = static_cast<uint8_t>(p[0]);
        a.unit = p[1];
        a.target = p[2];
        a.cell = p[3];
        a.path_len = static_cast<uint8_t>(p[4]);
        a.path[0] = p[5];
        a.path[1] = p[6];

        switch (a.kind) {
            case ACT_SETUP:
                G.id_setup[a.cell] = id;
                break;
            case ACT_BOMBARD:
                G.id_bombard[a.target] = id;
                break;
            case ACT_BOMBARD_SKIP:
                G.id_bombard_skip = id;
                break;
            case ACT_WAIT:
                G.id_wait[a.unit] = id;
                break;
            case ACT_RALLY:
                G.id_rally[a.unit] = id;
                break;
            case ACT_ATTACK:
                G.id_attack[a.unit][a.target] = id;
                break;
            case ACT_MOVE:
                if (a.path_len == 1) {
                    G.id_move1[a.unit][a.path[0]] = id;
                } else if (a.path_len == 2) {
                    int d = G.cell_dir[a.path[0]][a.path[1]];
                    if (d < 0) return -2;
                    G.id_move2[a.unit][a.path[0]][d] = id;
                }
                break;
            case ACT_MOVE_ATTACK:
                if (a.path_len == 1) {
                    G.id_move_attack1[a.unit][a.path[0]][a.target] = id;
                } else if (a.path_len == 2) {
                    int d = G.cell_dir[a.path[0]][a.path[1]];
                    if (d < 0) return -3;
                    G.id_move_attack2[a.unit][a.path[0]][d][a.target] = id;
                }
                break;
            case ACT_COMBAT_FLIP:
                G.id_combat_flip = id;
                break;
            case ACT_COMBAT_ELIM:
                G.id_combat_elim = id;
                break;
            case ACT_COMBAT_RETREAT:
                G.id_combat_retreat[a.cell] = id;
                break;
            case ACT_ADVANCE:
                G.id_advance[a.unit][a.cell] = id;
                break;
            case ACT_ADVANCE_SKIP:
                G.id_advance_skip[a.unit] = id;
                break;
            default:
                return -4;
        }
    }

    G.initialized = true;
    return 0;
}

void bjg_reset(bjg::FastState* fs, int bombard_opt) {
    using namespace bjg;
    std::memset(fs, 0, sizeof(FastState));
    EngineState& s = fs->eng;
    s.turn = 1;
    s.weather = WEATHER_CLEAR;
    s.morale = G.init_morale;
    s.phase = PH_SETUP;
    s.side_to_move = SIDE_JP;
    s.winner = -1;
    s.win_reason = WIN_NONE;
    s.passed_mask = 0;
    s.opt_bombard = bombard_opt ? 1 : 0;

    for (int u = 0; u < N_UNITS; ++u) {
        s.unit_face[u] = FACE_FORMED;
        s.unit_status[u] = ST_OFFBOARD;
        s.unit_cell[u] = -1;
        s.unit_activated[u] = 0;
    }
    std::memset(s.occ, -1, sizeof(s.occ));

    s.unit_status[G.uid_zhadashou] = ST_ONBOARD;
    set_unit_cell(s, G.uid_zhadashou, G.init_zhadashou_cell);
    s.unit_status[G.uid_tachibana] = ST_ONBOARD;
    s.unit_cell[G.uid_tachibana] = -1;

    s.combat_active = 0;
    s.combat_attacker = -1;
    s.combat_defender = -1;
    s.advance_len = 0;
    s.advance_cell = -1;
    s.bombard_shots = 0;
    s.after_bombard_unit = -1;
    s.after_bombard_target = -1;
    s.after_bombard_crossed = 0;

    fs->pending_action = -1;
    fs->pending_dice_len = 0;
    fs->chance_req = {DICE_NONE, 0, 0, 0, 0};
}

void bjg_clone(const bjg::FastState* src, bjg::FastState* dst) {
    std::memcpy(dst, src, sizeof(bjg::FastState));
}

int bjg_is_terminal(const bjg::FastState* fs) {
    return (fs->eng.phase == bjg::PH_OVER) ? 1 : 0;
}

int bjg_is_chance_node(const bjg::FastState* fs) {
    return (fs->eng.phase != bjg::PH_OVER && fs->chance_req.kind != bjg::DICE_NONE) ? 1 : 0;
}

// Returns 0=JP, 1=MING, -1=CHANCE, -4=TERMINAL (matches OpenSpiel PlayerId)
int bjg_current_player(const bjg::FastState* fs) {
    if (fs->eng.phase == bjg::PH_OVER) return -4;
    if (fs->chance_req.kind != bjg::DICE_NONE) return -1;
    return fs->eng.side_to_move;
}

void bjg_returns(const bjg::FastState* fs, double out_ret[2]) {
    if (fs->eng.winner == bjg::SIDE_JP) {
        out_ret[0] = 1.0;
        out_ret[1] = -1.0;
    } else if (fs->eng.winner == bjg::SIDE_MING) {
        out_ret[0] = -1.0;
        out_ret[1] = 1.0;
    } else {
        out_ret[0] = 0.0;
        out_ret[1] = 0.0;
    }
}

int bjg_legal_actions(const bjg::FastState* fs, int32_t* out_ids) {
    return bjg::compute_legal_actions(*fs, out_ids);
}

int bjg_chance_outcomes(const bjg::FastState* fs, int32_t* out_acts, double* out_probs) {
    return bjg::compute_chance_outcomes(fs->chance_req, out_acts, out_probs);
}

int bjg_apply_action(bjg::FastState* fs, int32_t action) {
    using namespace bjg;
    if (fs->chance_req.kind != DICE_NONE) {
        int32_t acts[4];
        double probs[4];
        int n = compute_chance_outcomes(fs->chance_req, acts, probs);
        bool valid = false;
        for (int i = 0; i < n; ++i) {
            if (acts[i] == action) { valid = true; break; }
        }
        if (!valid) return -1;
        if (fs->pending_dice_len >= MAX_PENDING_DICE) return -2;
        outcome_to_dice(fs->chance_req, action, fs->pending_dice[fs->pending_dice_len]);
        ++fs->pending_dice_len;
        resolve_pending(*fs);
        return 0;
    } else {
        if (action < 0 || action >= G.n_actions) return -3;
        fs->pending_action = action;
        fs->pending_dice_len = 0;
        resolve_pending(*fs);
        return 0;
    }
}

void bjg_observation_tensor(const bjg::FastState* fs, int player, float* out_obs) {
    bjg::fill_observation_tensor(*fs, player, out_obs);
}

// Helper for testing: load arbitrary EngineState fields directly (for targeted edge-case shadow tests)
void bjg_load_engine_state(
    bjg::FastState* fs,
    int turn, int weather, int morale, int phase, int side_to_move, int winner,
    int passed_mask, int opt_bombard,
    const int8_t* unit_face, const int8_t* unit_status,
    const int8_t* unit_cell, const uint8_t* unit_activated,
    int combat_active, int combat_attacker, int combat_defender,
    const int8_t* combat_contribs, int combat_contrib_len,
    const int8_t* advance_queue, int advance_len, int advance_cell,
    int bombard_shots, int after_bombard_unit, int after_bombard_target, int after_bombard_crossed
) {
    using namespace bjg;
    std::memset(fs, 0, sizeof(FastState));
    EngineState& s = fs->eng;
    s.turn = static_cast<int8_t>(turn);
    s.weather = static_cast<int8_t>(weather);
    s.morale = static_cast<int8_t>(morale);
    s.phase = static_cast<int8_t>(phase);
    s.side_to_move = static_cast<int8_t>(side_to_move);
    s.winner = static_cast<int8_t>(winner);
    s.passed_mask = static_cast<uint8_t>(passed_mask);
    s.opt_bombard = opt_bombard ? 1 : 0;

    std::memset(s.occ, -1, sizeof(s.occ));
    for (int u = 0; u < N_UNITS; ++u) {
        s.unit_face[u] = unit_face[u];
        s.unit_status[u] = unit_status[u];
        s.unit_cell[u] = unit_cell[u];
        s.unit_activated[u] = unit_activated[u];
        if (s.unit_status[u] == ST_ONBOARD && s.unit_cell[u] >= 0) {
            s.occ[s.unit_cell[u]] = static_cast<int8_t>(u);
        }
    }
    s.combat_active = combat_active ? 1 : 0;
    s.combat_attacker = static_cast<int8_t>(combat_attacker);
    s.combat_defender = static_cast<int8_t>(combat_defender);
    s.combat_contrib_len = static_cast<uint8_t>(combat_contrib_len);
    for (int i = 0; i < combat_contrib_len; ++i) s.combat_contribs[i] = combat_contribs[i];

    s.advance_len = static_cast<uint8_t>(advance_len);
    for (int i = 0; i < advance_len; ++i) s.advance_queue[i] = advance_queue[i];
    s.advance_cell = static_cast<int8_t>(advance_cell);

    s.bombard_shots = static_cast<int8_t>(bombard_shots);
    s.after_bombard_unit = static_cast<int8_t>(after_bombard_unit);
    s.after_bombard_target = static_cast<int8_t>(after_bombard_target);
    s.after_bombard_crossed = after_bombard_crossed ? 1 : 0;

    fs->pending_action = -1;
    fs->pending_dice_len = 0;
    fs->chance_req = {DICE_NONE, 0, 0, 0, 0};
}

void bjg_set_win_reason(bjg::FastState* fs, int win_reason) {
    fs->eng.win_reason = static_cast<int8_t>(win_reason);
}

int bjg_event_size() {
    return static_cast<int>(sizeof(bjg::EngineEvent));
}

void bjg_dump_engine_state(
    const bjg::FastState* fs,
    int* out_scalars,           // [turn, weather, morale, phase, side_to_move, winner, win_reason,
                                //  passed_mask, opt_bombard, combat_active, combat_attacker,
                                //  combat_defender, combat_contrib_len, advance_len, advance_cell,
                                //  bombard_shots, after_bombard_unit, after_bombard_target,
                                //  after_bombard_crossed] (19 ints)
    int8_t* out_unit_face,      // N_UNITS
    int8_t* out_unit_status,    // N_UNITS
    int8_t* out_unit_cell,      // N_UNITS
    uint8_t* out_unit_activated,// N_UNITS
    int8_t* out_combat_contribs,// 6
    int8_t* out_advance_queue   // 6
) {
    using namespace bjg;
    const EngineState& s = fs->eng;
    out_scalars[0] = s.turn;
    out_scalars[1] = s.weather;
    out_scalars[2] = s.morale;
    out_scalars[3] = s.phase;
    out_scalars[4] = s.side_to_move;
    out_scalars[5] = s.winner;
    out_scalars[6] = s.win_reason;
    out_scalars[7] = s.passed_mask;
    out_scalars[8] = s.opt_bombard;
    out_scalars[9] = s.combat_active;
    out_scalars[10] = s.combat_attacker;
    out_scalars[11] = s.combat_defender;
    out_scalars[12] = s.combat_contrib_len;
    out_scalars[13] = s.advance_len;
    out_scalars[14] = s.advance_cell;
    out_scalars[15] = s.bombard_shots;
    out_scalars[16] = s.after_bombard_unit;
    out_scalars[17] = s.after_bombard_target;
    out_scalars[18] = s.after_bombard_crossed;

    std::memcpy(out_unit_face, s.unit_face, N_UNITS);
    std::memcpy(out_unit_status, s.unit_status, N_UNITS);
    std::memcpy(out_unit_cell, s.unit_cell, N_UNITS);
    std::memcpy(out_unit_activated, s.unit_activated, N_UNITS);
    std::memcpy(out_combat_contribs, s.combat_contribs, 6);
    std::memcpy(out_advance_queue, s.advance_queue, 6);
}

// Direct single-pass step with real dice callback and structured event recording.
// Returns 0 on success, -1 on illegal action, or non-zero DiceCallback error code.
int bjg_step_direct(
    bjg::FastState* fs,
    int32_t action,
    bjg::DiceCallback cb,
    void* user_data,
    bjg::EngineEvent* out_events,
    int max_events,
    int* out_n_events
) {
    using namespace bjg;
    if (out_n_events) *out_n_events = 0;
    if (action < 0 || action >= G.n_actions) return -1;

    int32_t legal[4096];
    int n_legal = compute_legal_actions(*fs, legal);
    if (!std::binary_search(legal, legal + n_legal, action)) {
        return -1;
    }

    EngineState trial = fs->eng;
    DiceReplay dr;
    dr.cb = cb;
    dr.cb_user = user_data;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;

    apply_engine_action(trial, G.actions[action], dr, ev_ptr);
    if (dr.cb_error != 0) {
        return dr.cb_error;
    }

    fs->eng = trial;
    fs->pending_action = -1;
    fs->pending_dice_len = 0;
    fs->chance_req = {DICE_NONE, 0, 0, 0, 0};
    if (out_n_events) *out_n_events = eb.count;
    return 0;
}

int bjg_is_fear(const bjg::FastState* fs, int unit) {
    return bjg::is_fear(fs->eng, unit) ? 1 : 0;
}

int bjg_is_fear_raw(int morale, int unit) {
    return (bjg::G.units[unit].side == bjg::SIDE_JP &&
            (morale == 2 || morale == 3) &&
            bjg::G.units[unit].shake == morale) ? 1 : 0;
}

int bjg_first_player(const bjg::FastState* fs) {
    const bjg::EngineState& s = fs->eng;
    return (s.turn == 1) ? bjg::SIDE_JP : ((s.morale <= 4) ? bjg::SIDE_JP : bjg::SIDE_MING);
}

int bjg_flank_bonus(const bjg::FastState* fs, int att, int def, int8_t out_contribs[6]) {
    return bjg::compute_flank_bonus(fs->eng, att, def, out_contribs);
}

int bjg_retreat_cells(const bjg::FastState* fs, int unit, int8_t out_cells[6]) {
    using namespace bjg;
    const EngineState& s = fs->eng;
    int8_t ucell = s.unit_cell[unit];
    if (ucell < 0) return 0;
    uint8_t rmask = RETREAT_MASK[G.units[unit].side];
    int cnt = 0;
    for (int i = 0; i < G.nb_count[ucell]; ++i) {
        if (rmask & (1u << G.nb_dir[ucell][i])) {
            int8_t nb = G.nb_cell[ucell][i];
            if (s.occ[nb] < 0) {
                out_cells[cnt++] = nb;
            }
        }
    }
    return cnt;
}

void bjg_apply_move_direct(
    bjg::FastState* fs, int unit, const int8_t* path, int path_len,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    apply_move(fs->eng, unit, path, path_len, ev_ptr);
    if (out_n_events) *out_n_events = eb.count;
}

int bjg_resolve_attack_direct(
    const bjg::FastState* fs, int att, int def, int frm, int move_crossed,
    bjg::DiceCallback cb, void* user_data,
    int* out_win, int8_t out_contribs[6], int* out_n_contribs,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    DiceReplay dr;
    dr.cb = cb;
    dr.cb_user = user_data;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    int bonus = 0;
    bool win = resolve_attack_core(fs->eng, att, def, static_cast<int8_t>(frm),
                                   move_crossed != 0, dr, ev_ptr, bonus, out_contribs);
    if (dr.cb_error != 0) return dr.cb_error;
    if (out_win) *out_win = win ? 1 : 0;
    if (out_n_contribs) *out_n_contribs = bonus;
    if (out_n_events) *out_n_events = eb.count;
    return 0;
}

int bjg_begin_turn_direct(
    bjg::FastState* fs, bjg::DiceCallback cb, void* user_data,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    DiceReplay dr;
    dr.cb = cb;
    dr.cb_user = user_data;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    begin_turn(fs->eng, dr, ev_ptr);
    if (dr.cb_error != 0) return dr.cb_error;
    if (out_n_events) *out_n_events = eb.count;
    return 0;
}

int bjg_end_action_direct(
    bjg::FastState* fs, bjg::DiceCallback cb, void* user_data,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    DiceReplay dr;
    dr.cb = cb;
    dr.cb_user = user_data;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    end_action(fs->eng, dr, ev_ptr);
    if (dr.cb_error != 0) return dr.cb_error;
    if (out_n_events) *out_n_events = eb.count;
    return 0;
}

int bjg_prune_advance_direct(
    bjg::FastState* fs, bjg::DiceCallback cb, void* user_data,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    DiceReplay dr;
    dr.cb = cb;
    dr.cb_user = user_data;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    prune_advance(fs->eng, dr, ev_ptr);
    if (dr.cb_error != 0) return dr.cb_error;
    if (out_n_events) *out_n_events = eb.count;
    return 0;
}

void bjg_morale_shift_direct(
    bjg::FastState* fs, int delta, int reason,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    morale_shift(fs->eng, delta, static_cast<int8_t>(reason), ev_ptr);
    if (out_n_events) *out_n_events = eb.count;
}

void bjg_eliminate_direct(
    bjg::FastState* fs, int unit, int reason,
    bjg::EngineEvent* out_events, int max_events, int* out_n_events
) {
    using namespace bjg;
    EventBuf eb{out_events, max_events, 0};
    EventBuf* ev_ptr = (out_events != nullptr && max_events > 0) ? &eb : nullptr;
    eliminate_unit(fs->eng, unit, static_cast<int8_t>(reason), ev_ptr);
    if (out_n_events) *out_n_events = eb.count;
}

}  // extern "C"
