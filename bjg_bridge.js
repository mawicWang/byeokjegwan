/**
 * 碧蹄馆之战 · Web Bridge (Godot 4 Web <-> WASM Rule Engine <-> ONNX Runtime Web AI)
 *
 * Implements the exact same JSON-lines protocol as core/server.py so Godot's
 * main.gd can run in a browser on GitHub Pages with zero backend server and
 * no COOP/COEP (SharedArrayBuffer) requirement.
 */
(function () {
  "use strict";

  const DATA_BASE = "./data/";
  const PHASES = ["setup", "bombard", "act", "combat", "advance", "over"];
  const SIDES = ["JP", "MING"];
  const WEATHERS = ["clear", "rain"];
  const FACES = ["formed", "disrupted"];
  const STATUSES = ["offboard", "onboard", "dead"];
  const MAX_LEGAL = 4096;
  const OBS_N_PLANES = 33;
  const OBS_ROWS = 6;
  const OBS_COLS = 8;
  const OBS_N_BOARD = OBS_N_PLANES * OBS_ROWS * OBS_COLS; // 1584
  const OBS_N_GLOBAL = 94;

  function b64ToUint8(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function actionKey(a) {
    const kind = a.kind || "";
    const unit = a.unit || "";
    const target = a.target || "";
    const choice = a.choice || "";
    const cell = Array.isArray(a.cell) ? `${a.cell[0]},${a.cell[1]}` : "";
    const path = Array.isArray(a.path)
      ? a.path.map((p) => `${p[0]},${p[1]}`).join(";")
      : "";
    return `${kind}|${unit}|${path}|${target}|${cell}|${choice}`;
  }

  function arrayActionToObj(arr) {
    return {
      kind: arr[0],
      unit: arr[1],
      path: arr[2],
      target: arr[3],
      cell: arr[4],
      choice: arr[5],
    };
  }

  function cellIdxToRC(idx) {
    if (idx < 0) return null;
    return [Math.floor(idx / OBS_COLS), idx % OBS_COLS];
  }

  class BJGBridge {
    constructor() {
      this.ready = false;
      this.initPromise = null;
      this.responses = [];
      this.mod = null;
      this.statePtr = 0;
      this.stateSize = 0;
      this.obsLen = 0;
      this.obsPtr = 0;
      this.legalPtr = 0;
      this.summaryPtr = 0;
      this.statsPtr = 0;
      this.chanceActsPtr = 0;
      this.chanceProbsPtr = 0;
      this.staticData = null;
      this.unitIds = [];
      this.actions = [];
      this.actionObjs = [];
      this.actionKeyToId = new Map();
      this.modelMeta = null;
      this.ortSession = null;
      this.ortLoading = false;
      this.ortError = null;
      this.statusText = "正在加载规则引擎…";

      // Mode: "hotseat" | "ai_jp" | "ai_ming"
      this.mode = "ai_jp";
      this.aiSims = 1; // 1 = pure policy net (fast); >1 = lightweight PUCT
      this.aiBusy = false;
      this.lastAiValue = null;
      this.lastAiInfo = "";
      this.onStatusChange = null;
      this.helloPending = false;
      this.helloSeed = 0;
    }

    _emitStatus(msg) {
      this.statusText = msg;
      if (typeof this.onStatusChange === "function") {
        try {
          this.onStatusChange(this);
        } catch (_) {}
      }
    }

    async init() {
      if (this.initPromise) return this.initPromise;
      this.initPromise = this._doInit();
      return this.initPromise;
    }

    async _doInit() {
      this._emitStatus("加载静态数据与 WASM 规则引擎…");
      const [staticResp, initResp, actionsResp, metaResp] = await Promise.all([
        fetch(DATA_BASE + "static.json"),
        fetch(DATA_BASE + "init_data.json"),
        fetch(DATA_BASE + "actions.json"),
        fetch(DATA_BASE + "model_meta.json"),
      ]);
      this.staticData = await staticResp.json();
      const initData = await initResp.json();
      this.actions = await actionsResp.json();
      this.modelMeta = await metaResp.json();
      this.unitIds = initData.unit_ids;

      this.actionObjs = this.actions.map(arrayActionToObj);
      this.actionKeyToId = new Map();
      for (let i = 0; i < this.actionObjs.length; i++) {
        this.actionKeyToId.set(actionKey(this.actionObjs[i]), i);
      }

      if (typeof createBJGFast !== "function") {
        throw new Error("createBJGFast WASM loader not found");
      }
      this.mod = await createBJGFast({
        locateFile: (file) => DATA_BASE + file,
      });

      // Push init arrays into WASM heap and call _bjg_init
      const allocBytes = (b64) => {
        const bytes = b64ToUint8(b64);
        const ptr = this.mod._malloc(bytes.length);
        this.mod.HEAPU8.set(bytes, ptr);
        return ptr;
      };
      const ptrs = [
        allocBytes(initData.unit_data_b64),
        allocBytes(initData.special_uids_b64),
        allocBytes(initData.hill_cells_b64),
        allocBytes(initData.stream_edges_b64),
        allocBytes(initData.bridge_edges_b64),
        allocBytes(initData.jp_entries_b64),
        allocBytes(initData.ming_entries_b64),
        allocBytes(initData.tachibana_opts_b64),
        allocBytes(initData.actions_flat_b64),
      ];
      const rc = this.mod._bjg_init(
        ptrs[0],
        ptrs[1],
        initData.init_morale,
        initData.init_zhadashou_cell,
        initData.star_cell,
        ptrs[2],
        initData.n_hills,
        ptrs[3],
        initData.n_streams,
        ptrs[4],
        initData.n_bridges,
        ptrs[5],
        initData.n_jp_entries,
        ptrs[6],
        initData.n_ming_entries,
        ptrs[7],
        initData.n_tachibana_opts,
        ptrs[8],
        initData.n_actions
      );
      for (const p of ptrs) this.mod._free(p);
      if (rc !== 0) {
        throw new Error(`bjg_init failed with code ${rc}`);
      }

      this.stateSize = this.mod._bjg_state_size();
      this.obsLen = this.mod._bjg_obs_len();
      this.statePtr = this.mod._malloc(this.stateSize);
      this.obsPtr = this.mod._malloc(this.obsLen * 4);
      this.legalPtr = this.mod._malloc(MAX_LEGAL * 4);
      this.summaryPtr = this.mod._malloc(96 * 4);
      this.statsPtr = this.mod._malloc(30 * 4);
      this.chanceActsPtr = this.mod._malloc(8 * 4);
      this.chanceProbsPtr = this.mod._malloc(8 * 8);

      this.mod._bjg_reset(this.statePtr, 0);
      this.ready = true;
      this._emitStatus("规则引擎就绪，正在加载 AI 模型…");

      // Load ONNX model in parallel without blocking board display
      this._loadOrtModel();

      if (this.helloPending) {
        this.helloPending = false;
        this._pushHello();
      }
    }

    async _loadOrtModel() {
      if (this.ortLoading || this.ortSession) return;
      this.ortLoading = true;
      try {
        if (typeof ort === "undefined") {
          throw new Error("onnxruntime-web (ort) not loaded");
        }
        // Single-threaded WASM works everywhere on GitHub Pages (no COOP/COEP needed)
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
        console.log("[BJGBridge] Creating ORT session...");
        const tLoad = performance.now();
        this.ortSession = await ort.InferenceSession.create(
          DATA_BASE + "model.onnx",
          {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
          }
        );
        console.log("[BJGBridge] ORT session created in", Math.round(performance.now() - tLoad), "ms");
        const m = this.modelMeta || {};
        this._emitStatus(
          `AI 已就绪 · ${m.name || "model"} (Elo ${Number(m.elo || 0).toFixed(1)})`
        );
        this._maybeTriggerAi();
      } catch (e) {
        this.ortError = String(e);
        console.error("[BJGBridge] ONNX load error:", e);
        this._emitStatus("AI 模型加载失败: " + this.ortError);
      } finally {
        this.ortLoading = false;
      }
    }

    setMode(mode) {
      this.mode = mode;
      this._emitStatus(this.statusText);
      this._maybeTriggerAi();
    }

    setAiSims(sims) {
      this.aiSims = Math.max(1, parseInt(sims, 10) || 1);
      this._emitStatus(this.statusText);
    }

    _pushResponse(obj) {
      this.responses.push(JSON.stringify(obj));
    }

    _pushHello() {
      this.mod._bjg_reset(this.statePtr, 0);
      this.lastAiValue = null;
      this._pushResponse({
        ok: true,
        static: this.staticData,
        obs: this.getObs(),
        model: this.modelMeta,
      });
      this._maybeTriggerAi();
    }

    request(jsonStr) {
      let req;
      try {
        req = JSON.parse(jsonStr);
      } catch (e) {
        this._pushResponse({ ok: false, error: "bad json: " + String(e) });
        return;
      }
      const cmd = req.cmd;
      if (!this.ready) {
        if (cmd === "hello") {
          this.helloPending = true;
          this.helloSeed = req.seed || 0;
        }
        return;
      }

      if (cmd === "hello") {
        this._pushHello();
        return;
      }
      if (cmd === "new") {
        const bombard = req.opts && req.opts.bombard ? 1 : 0;
        this.aiBusy = false;
        this.lastAiValue = null;
        this.lastAiInfo = "";
        this.mod._bjg_reset(this.statePtr, bombard);
        this._pushResponse({ ok: true, obs: this.getObs() });
        this._maybeTriggerAi();
        return;
      }
      if (cmd === "obs") {
        this._pushResponse({ ok: true, obs: this.getObs() });
        return;
      }
      if (cmd === "act") {
        if (this.aiBusy) {
          this._pushResponse({ ok: false, error: "AI 思考中，请稍候" });
          return;
        }
        const a = req.action;
        const key = actionKey(a);
        const aid = this.actionKeyToId.get(key);
        if (aid === undefined) {
          this._pushResponse({
            ok: false,
            error: "unknown action: " + key,
            obs: this.getObs(),
          });
          return;
        }
        const events = this._applyWithChance(this.statePtr, aid, false);
        if (events === null) {
          this._pushResponse({
            ok: false,
            error: "illegal action: " + key,
            obs: this.getObs(),
          });
          return;
        }
        this._pushResponse({ ok: true, events, obs: this.getObs() });
        this._maybeTriggerAi();
        return;
      }
      if (cmd === "serialize") {
        const bufPtr = this.mod._malloc(this.stateSize);
        this.mod._bjg_get_raw_bytes(this.statePtr, bufPtr);
        const bytes = new Uint8Array(
          this.mod.HEAPU8.subarray(bufPtr, bufPtr + this.stateSize)
        );
        this.mod._free(bufPtr);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        this._pushResponse({
          ok: true,
          state: { wasm_state_b64: btoa(bin) },
        });
        return;
      }
      if (cmd === "load") {
        const st = req.state;
        if (st && st.wasm_state_b64) {
          const bytes = b64ToUint8(st.wasm_state_b64);
          if (bytes.length === this.stateSize) {
            const bufPtr = this.mod._malloc(this.stateSize);
            this.mod.HEAPU8.set(bytes, bufPtr);
            this.mod._bjg_set_raw_bytes(this.statePtr, bufPtr);
            this.mod._free(bufPtr);
            this.aiBusy = false;
            this._pushResponse({ ok: true, obs: this.getObs() });
            this._maybeTriggerAi();
            return;
          }
        }
        this._pushResponse({ ok: false, error: "Web 端存档格式不匹配" });
        return;
      }
      if (cmd === "quit") {
        this._pushResponse({ ok: true, bye: true });
        return;
      }
      this._pushResponse({ ok: false, error: "unknown cmd " + cmd });
    }

    pollResponses() {
      if (this.responses.length === 0) return [];
      const out = this.responses;
      this.responses = [];
      return out;
    }

    _readSummary(sPtr) {
      this.mod._bjg_get_state_summary(sPtr, this.summaryPtr);
      const base = this.summaryPtr >> 2;
      const H = this.mod.HEAP32;
      return {
        turn: H[base + 0],
        weather: H[base + 1],
        morale: H[base + 2],
        phase: H[base + 3],
        side: H[base + 4],
        winner: H[base + 5],
        opt_bombard: H[base + 7],
        bombard_shots: H[base + 8],
        combat_active: H[base + 9],
        combat_attacker: H[base + 10],
        combat_defender: H[base + 11],
        advance_len: H[base + 12],
        advance_cell: H[base + 13],
        advance_queue: Array.from(H.subarray(base + 14, base + 14 + H[base + 12])),
        chance_kind: H[base + 20],
        chance_total: H[base + 21],
        chance_defense: H[base + 22],
        chance_terrain: H[base + 23],
        chance_need: H[base + 24],
        unitsRaw: H.subarray(base + 25, base + 85),
      };
    }

    getObs() {
      const s = this._readSummary(this.statePtr);
      this.mod._bjg_get_unit_stats(this.statePtr, this.statsPtr);
      const stBase = this.statsPtr >> 2;
      const H = this.mod.HEAP32;

      const units = {};
      for (let u = 0; u < this.unitIds.length; u++) {
        const uid = this.unitIds[u];
        const uSpec = this.staticData.units[uid];
        const ub = u * 4;
        const face = s.unitsRaw[ub + 0];
        const status = s.unitsRaw[ub + 1];
        const cellIdx = s.unitsRaw[ub + 2];
        const activated = s.unitsRaw[ub + 3] !== 0;
        units[uid] = {
          side: uSpec.side,
          face: FACES[face] || "formed",
          status: STATUSES[status] || "offboard",
          cell: cellIdx >= 0 ? cellIdxToRC(cellIdx) : null,
          activated,
          atk: H[stBase + u * 2 + 0],
          def: H[stBase + u * 2 + 1],
          entry: uSpec.entry,
        };
      }

      let legal = [];
      if (s.phase !== 5) {
        const nLegal = this.mod._bjg_legal_actions(this.statePtr, this.legalPtr);
        const lBase = this.legalPtr >> 2;
        legal = new Array(nLegal);
        for (let i = 0; i < nLegal; i++) {
          const aid = H[lBase + i];
          legal[i] = this.actionObjs[aid];
        }
      }

      let winner = null;
      let win_reason = null;
      if (s.winner === 0 || s.winner === 1) {
        winner = SIDES[s.winner];
        win_reason = s.phase === 5 ? "游戏结束" : "";
      }

      return {
        turn: s.turn,
        weather: WEATHERS[s.weather] || "clear",
        morale: s.morale,
        phase: PHASES[s.phase] || "act",
        side_to_move: SIDES[s.side] || "JP",
        winner,
        win_reason,
        units,
        advance_queue: s.advance_queue.map((idx) => this.unitIds[idx]),
        bombard_shots: s.bombard_shots,
        legal,
      };
    }

    _sampleChance(sPtr) {
      const n = this.mod._bjg_chance_outcomes(
        sPtr,
        this.chanceActsPtr,
        this.chanceProbsPtr
      );
      if (n <= 0) return -1;
      const aBase = this.chanceActsPtr >> 2;
      const pBase = this.chanceProbsPtr >> 3;
      const r = Math.random();
      let acc = 0;
      for (let i = 0; i < n; i++) {
        acc += this.mod.HEAPF64[pBase + i];
        if (r <= acc || i === n - 1) {
          return this.mod.HEAP32[aBase + i];
        }
      }
      return this.mod.HEAP32[aBase + n - 1];
    }

    _applyWithChance(sPtr, aid, silent) {
      const before = this._readSummary(sPtr);
      const rc = this.mod._bjg_apply_action(sPtr, aid);
      if (rc !== 0) return null;

      const events = [];
      const aObj = this.actionObjs[aid];
      if (!silent && aObj) {
        if (aObj.kind === "move" || aObj.kind === "move_attack") {
          events.push({ kind: "move", unit: aObj.unit, path: aObj.path });
        } else if (aObj.kind === "rally") {
          events.push({ kind: "rally_req", unit: aObj.unit });
        } else if (aObj.kind === "wait") {
          events.push({ kind: "wait", unit: aObj.unit });
        } else if (aObj.kind === "setup") {
          events.push({ kind: "setup", cell: aObj.cell });
        } else if (aObj.kind === "combat") {
          events.push({ kind: "combat_choice", choice: aObj.choice, cell: aObj.cell });
        } else if (aObj.kind === "advance") {
          events.push({ kind: "advance", unit: aObj.unit, cell: aObj.cell });
        } else if (aObj.kind === "bombard") {
          events.push({ kind: "bombard_req", target: aObj.target });
        }
      }

      let guard = 0;
      while (this.mod._bjg_is_chance_node(sPtr) && guard++ < 16) {
        const cInfo = this._readSummary(sPtr);
        const outcome = this._sampleChance(sPtr);
        if (outcome < 0) break;
        this.mod._bjg_apply_action(sPtr, outcome);
        if (!silent) {
          if (cInfo.chance_kind === 1) {
            events.push({
              kind: "weather",
              turn: cInfo.turn,
              weather: outcome === 1 ? "rain" : "clear",
            });
          } else if (cInfo.chance_kind === 2) {
            const atkId = aObj && aObj.unit ? aObj.unit : "";
            const defId = aObj && aObj.target ? aObj.target : "";
            const dieEst = Math.max(1, outcome + 1);
            const atkWin = cInfo.chance_total + dieEst >= cInfo.chance_defense;
            events.push({
              kind: "combat",
              attacker: atkId,
              defender: defId,
              total: cInfo.chance_total,
              defense: cInfo.chance_defense,
              die: outcome,
              attacker_win: atkWin,
            });
          } else if (cInfo.chance_kind === 3) {
            events.push({
              kind: "rally",
              unit: aObj && aObj.unit ? aObj.unit : "",
              dice: [],
              success: outcome === 1,
            });
          } else if (cInfo.chance_kind === 4) {
            events.push({
              kind: "bombard",
              hit: outcome === 1,
            });
          }
        }
      }

      const after = this._readSummary(sPtr);
      if (!silent && after.phase === 5 && before.phase !== 5 && after.winner >= 0) {
        events.push({ kind: "game_over", winner: SIDES[after.winner] });
      }
      return events;
    }

    _shouldAiAct(ignoreBusy = false) {
      if (!this.ready || !this.ortSession || (!ignoreBusy && this.aiBusy)) return false;
      if (this.mode === "hotseat") return false;
      if (this.mod._bjg_is_terminal(this.statePtr)) return false;
      const cur = this.mod._bjg_current_player(this.statePtr); // 0=JP, 1=MING
      if (this.mode === "ai_jp" && cur === 0) return true;
      if (this.mode === "ai_ming" && cur === 1) return true;
      return false;
    }

    _maybeTriggerAi() {
      if (!this._shouldAiAct()) return;
      this.aiBusy = true;
      this._emitStatus("AI 思考中…");
      // Defer one frame so Godot renders the human move immediately
      setTimeout(() => this._runAiTurn(), 40);
    }

    async _evalState(sPtr) {
      const player = this.mod._bjg_current_player(sPtr);
      this.mod._bjg_observation_tensor(sPtr, player, this.obsPtr);
      const oBase = this.obsPtr >> 2;
      const obsArr = this.mod.HEAPF32.subarray(oBase, oBase + this.obsLen);

      const boardData = new Float32Array(OBS_N_BOARD);
      boardData.set(obsArr.subarray(0, OBS_N_BOARD));
      const globData = new Float32Array(OBS_N_GLOBAL);
      globData.set(obsArr.subarray(OBS_N_BOARD, OBS_N_BOARD + OBS_N_GLOBAL));

      const boardTensor = new ort.Tensor("float32", boardData, [
        1,
        OBS_N_PLANES,
        OBS_ROWS,
        OBS_COLS,
      ]);
      const globTensor = new ort.Tensor("float32", globData, [1, OBS_N_GLOBAL]);

      const out = await this.ortSession.run({ board: boardTensor, glob: globTensor });
      const logits = out.logits.data;
      const value = out.value.data[0];
      return { logits, value };
    }

    async _chooseActionWithPolicy(sPtr, legalIds) {
      const { logits, value } = await this._evalState(sPtr);
      let bestId = legalIds[0];
      let bestLogit = -Infinity;
      for (let i = 0; i < legalIds.length; i++) {
        const aid = legalIds[i];
        const l = logits[aid];
        if (l > bestLogit) {
          bestLogit = l;
          bestId = aid;
        }
      }
      return { actionId: bestId, value, logits };
    }

    async _chooseActionWithPUCT(sPtr, legalIds, nSims) {
      const t0 = performance.now();
      const rootPlayer = this.mod._bjg_current_player(sPtr);
      const { logits, value: rootVal } = await this._evalState(sPtr);

      // Compute softmax priors over legal actions
      let maxL = -Infinity;
      for (let i = 0; i < legalIds.length; i++) {
        const l = logits[legalIds[i]];
        if (l > maxL) maxL = l;
      }
      const priors = new Float32Array(legalIds.length);
      let sumP = 0;
      for (let i = 0; i < legalIds.length; i++) {
        const e = Math.exp(logits[legalIds[i]] - maxL);
        priors[i] = e;
        sumP += e;
      }
      for (let i = 0; i < legalIds.length; i++) priors[i] /= sumP;

      const N = new Float32Array(legalIds.length);
      const W = new Float32Array(legalIds.length);
      const cPuct = 1.5;

      // Scratch state buffers for simulations
      const simPtr = this.mod._malloc(this.stateSize);
      try {
        for (let sim = 0; sim < nSims; sim++) {
          let totalN = 1;
          for (let i = 0; i < legalIds.length; i++) totalN += N[i];
          const sqrtN = Math.sqrt(totalN);

          let bestIdx = 0;
          let bestScore = -Infinity;
          for (let i = 0; i < legalIds.length; i++) {
            const q = N[i] > 0 ? W[i] / N[i] : rootVal;
            const u = cPuct * priors[i] * (sqrtN / (1 + N[i]));
            const score = q + u;
            if (score > bestScore) {
              bestScore = score;
              bestIdx = i;
            }
          }

          this.mod._bjg_clone(sPtr, simPtr);
          this._applyWithChance(simPtr, legalIds[bestIdx], true);

          let leafVal = 0;
          if (this.mod._bjg_is_terminal(simPtr)) {
            const retPtr = this.mod._malloc(16);
            this.mod._bjg_returns(simPtr, retPtr);
            leafVal = this.mod.HEAPF64[(retPtr >> 3) + rootPlayer];
            this.mod._free(retPtr);
          } else {
            const nextP = this.mod._bjg_current_player(simPtr);
            const ev = await this._evalState(simPtr);
            leafVal = nextP === rootPlayer ? ev.value : -ev.value;
          }

          N[bestIdx] += 1;
          W[bestIdx] += leafVal;
        }
      } finally {
        this.mod._free(simPtr);
      }

      let pickIdx = 0;
      let bestN = -1;
      for (let i = 0; i < legalIds.length; i++) {
        if (N[i] > bestN) {
          bestN = N[i];
          pickIdx = i;
        }
      }
      const dtMs = Math.round(performance.now() - t0);
      const qEst = N[pickIdx] > 0 ? W[pickIdx] / N[pickIdx] : rootVal;
      return {
        actionId: legalIds[pickIdx],
        value: qEst,
        info: `${nSims} sims · ${dtMs}ms`,
      };
    }

    async _runAiTurn() {
      try {
        if (!this._shouldAiAct(true)) {
          this.aiBusy = false;
          return;
        }
        const nLegal = this.mod._bjg_legal_actions(this.statePtr, this.legalPtr);
        if (nLegal <= 0) {
          this.aiBusy = false;
          return;
        }
        const lBase = this.legalPtr >> 2;
        const legalIds = new Int32Array(nLegal);
        for (let i = 0; i < nLegal; i++) legalIds[i] = this.mod.HEAP32[lBase + i];

        let res;
        if (nLegal === 1) {
          res = { actionId: legalIds[0], value: this.lastAiValue || 0, info: "唯一合法" };
        } else if (this.aiSims <= 1) {
          const t0 = performance.now();
          res = await this._chooseActionWithPolicy(this.statePtr, legalIds);
          res.info = `策略直出 · ${Math.round(performance.now() - t0)}ms`;
        } else {
          res = await this._chooseActionWithPUCT(this.statePtr, legalIds, this.aiSims);
        }

        // Guard against user pressing New Game or switching mode while AI was thinking
        if (!this._shouldAiAct(true)) {
          this.aiBusy = false;
          return;
        }

        const side = SIDES[this.mod._bjg_current_player(this.statePtr)];
        const events = this._applyWithChance(this.statePtr, res.actionId, false) || [];
        this.lastAiValue = res.value;
        this.lastAiInfo = res.info || "";

        const m = this.modelMeta || {};
        const wrPct = ((res.value + 1) * 50).toFixed(0);
        const banner = `AI(${side === "JP" ? "日" : "明"} · ${m.name || "model"}) 估值胜率 ${wrPct}% · ${this.lastAiInfo}`;
        this._emitStatus(banner);
        this._pushResponse({ ok: true, events, obs: this.getObs(), banner });
      } catch (e) {
        console.error("[BJGBridge] AI error:", e);
        this._emitStatus("AI 推理出错: " + String(e));
      } finally {
        this.aiBusy = false;
        if (this._shouldAiAct()) {
          this._maybeTriggerAi();
        }
      }
    }
  }

  window.BJGBridge = new BJGBridge();
})();
