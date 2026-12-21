// Thin WebAssembly wrapper around core/bjg_fast/bjg_fast.cpp.
// Does NOT modify bjg_fast.cpp so desktop training/league/tests remain untouched.

#include "../../core/bjg_fast/bjg_fast.cpp"

extern "C" {

// Writes a compact int32 snapshot of EngineState into out_buf (length >= 96).
// Layout:
//   [0] turn
//   [1] weather (0=clear, 1=rain)
//   [2] morale
//   [3] phase (0=setup,1=bombard,2=act,3=combat,4=advance,5=over)
//   [4] side_to_move (0=JP, 1=MING)
//   [5] winner (-1, 0, 1)
//   [6] passed_mask
//   [7] opt_bombard
//   [8] bombard_shots
//   [9] combat_active
//   [10] combat_attacker
//   [11] combat_defender
//   [12] advance_len
//   [13] advance_cell
//   [14..19] advance_queue[0..5]
//   [20] chance_kind (0=none,1=weather,2=combat,3=rally,4=bombard)
//   [21] chance_total
//   [22] chance_defense
//   [23] chance_terrain
//   [24] chance_need
//   For u = 0..14 (base = 25 + u * 4):
//     [base+0] unit_face[u]
//     [base+1] unit_status[u]
//     [base+2] unit_cell[u]
//     [base+3] unit_activated[u]
//   Total: 25 + 60 = 85 int32 values.
//   Plus [85] combat_contrib_len, [86..91] combat_contribs[0..5],
//   [92] after_bombard_unit, [93] after_bombard_target, [94] after_bombard_crossed.
//   Total: 95 int32 values.
void bjg_get_state_summary(const bjg::FastState* fs, int32_t* out_buf) {
    const bjg::EngineState& s = fs->eng;
    out_buf[0] = s.turn;
    out_buf[1] = s.weather;
    out_buf[2] = s.morale;
    out_buf[3] = s.phase;
    out_buf[4] = s.side_to_move;
    out_buf[5] = s.winner;
    out_buf[6] = s.passed_mask;
    out_buf[7] = s.opt_bombard;
    out_buf[8] = s.bombard_shots;
    out_buf[9] = s.combat_active;
    out_buf[10] = s.combat_attacker;
    out_buf[11] = s.combat_defender;
    out_buf[12] = s.advance_len;
    out_buf[13] = s.advance_cell;
    for (int i = 0; i < 6; ++i) out_buf[14 + i] = s.advance_queue[i];
    out_buf[20] = fs->chance_req.kind;
    out_buf[21] = fs->chance_req.total;
    out_buf[22] = fs->chance_req.defense;
    out_buf[23] = fs->chance_req.terrain;
    out_buf[24] = fs->chance_req.need;
    for (int u = 0; u < bjg::N_UNITS; ++u) {
        int base = 25 + u * 4;
        out_buf[base + 0] = s.unit_face[u];
        out_buf[base + 1] = s.unit_status[u];
        out_buf[base + 2] = s.unit_cell[u];
        out_buf[base + 3] = s.unit_activated[u];
    }
    out_buf[85] = s.combat_contrib_len;
    for (int i = 0; i < 6; ++i) out_buf[86 + i] = s.combat_contribs[i];
    out_buf[92] = s.after_bombard_unit;
    out_buf[93] = s.after_bombard_target;
    out_buf[94] = s.after_bombard_crossed;
}

// Restores a full FastState from raw bytes (size = bjg_state_size()).
void bjg_get_raw_bytes(const bjg::FastState* fs, uint8_t* out_bytes) {
    std::memcpy(out_bytes, fs, sizeof(bjg::FastState));
}

void bjg_set_raw_bytes(bjg::FastState* fs, const uint8_t* in_bytes) {
    std::memcpy(fs, in_bytes, sizeof(bjg::FastState));
}

// Returns unit's effective atk/def for current face (out_buf length = 2*15 = 30).
void bjg_get_unit_stats(const bjg::FastState* fs, int32_t* out_stats) {
    for (int u = 0; u < bjg::N_UNITS; ++u) {
        const bjg::UnitSpec& sp = bjg::G.units[u];
        if (fs->eng.unit_face[u] == bjg::FACE_FORMED) {
            out_stats[u * 2 + 0] = sp.f_atk;
            out_stats[u * 2 + 1] = sp.f_def;
        } else {
            out_stats[u * 2 + 0] = sp.d_atk;
            out_stats[u * 2 + 1] = sp.d_def;
        }
    }
}

}  // extern "C"
