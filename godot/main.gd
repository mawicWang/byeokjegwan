extends Node2D
## 碧蹄馆 UI 层：只通过 TCP JSON-lines API 与核心交互，不含任何规则逻辑。
## 高亮/按钮全部由核心返回的 legal 动作驱动。

const PY_CANDIDATES := [
	"/opt/homebrew/bin/python3.13",
	"/opt/homebrew/bin/python3",
	"/usr/bin/python3",
]
const MAP_PATH := "res://assets/map.jpg"
const COUNTER_DIR := "res://assets/counters/"

var web_mode := false
var peer := StreamPeerTCP.new()
var pid := -1
var port := 0
var buf := ""
var connected := false
var connect_retry := 0
var static_data := {}
var obs := {}
var pixel_fn_ok := false
var hex_size := 164.0
var row0_y := 184.0
var col0_x_even := 233.0
var col0_x_odd := 375.0
var rows := 6
var cols := 8

var map_tex: Texture2D
var cjk_font: FontFile
var overlay: CanvasLayer
var overlay_node: Node2D
var counter_tex := {}          # uid -> {front, back}
var marker_tex := {}
var unit_nodes := {}           # uid -> Sprite2D
var reserve_nodes := {}        # uid -> Sprite2D（棋盘下方候场区）
var morale_sprite: Sprite2D
var turn_sprite: Sprite2D

var smoke := false
var smoke_rng := RandomNumberGenerator.new()
var smoke_steps := 0
var smoke_saved_obs := ""
var uitest := false
var uitest_stage := 0
var uitest_ticks := 0
var uitest_block := false
var block_shot_done := false
var block_entry_uid := ""
var selected_unit := ""
var entry_anchor: Array = []   # 候场进场：锁定的进场线首格（空=两条线都可用）
var path_best := {}            # cell_key -> 该落点的最优动作（悬停画路径用）
var hover_cell: Array = []
var mouse_trail: Array = []    # 拿起棋子后鼠标划过的格子轨迹（玩家以此选移动路线）
var last_combat := {}          # 最近一次战斗事件（combat 相位提示用）
var flash_text := ""           # 无效点击等瞬时反馈（显示在提示条）
var flash_until := 0.0
var replay_banner := ""        # 回放客户端推送的顶部剧透/阵营横幅
var quit_fallback_at := -1.0   # 自动化测试：quit 后若引擎未退出的兜底时刻
var prompt_label: Label        # 棋盘底部"现在该干什么"提示条
var status_text := "启动中…"
var log_lines: Array[String] = []
var show_help := false
var ov_grid := false
var ov_hills := false
var ov_streams := false
var ov_bridges := false
var ov_star := false
var ov_entry := false
var ov_checks := {}            # key -> CheckBox

# 布局：棋盘整体缩进左侧，保证最右列进场格(2,8)完整可见可点
const PANEL_X := 1310.0
var board_scale := 0.478
var board_origin := Vector2(6, 6)

var side_label: Label
var phase_label: Label
var info_label: Label
var action_box: VBoxContainer
var log_label: RichTextLabel
var help_panel: PanelContainer
var new_game_dialog: ConfirmationDialog
var seed_spin: SpinBox
var bombard_check: CheckBox


func _ready() -> void:
	smoke = "--smoke" in OS.get_cmdline_user_args()
	uitest = "--uitest" in OS.get_cmdline_user_args()
	uitest_block = "--uitest-block" in OS.get_cmdline_user_args()
	smoke_rng.seed = 12345
	if uitest or uitest_block:
		# headless 默认窗口尺寸不定，合成鼠标事件会被 stretch 变换放大；
		# 强制等于项目基准分辨率（窗口调大后仍保证事件坐标=画布坐标）
		get_window().size = Vector2i(
			int(ProjectSettings.get_setting("display/window/size/viewport_width")),
			int(ProjectSettings.get_setting("display/window/size/viewport_height")))
	_load_font()
	_load_textures()
	_build_ui()
	overlay = CanvasLayer.new()
	overlay.layer = 2
	add_child(overlay)
	overlay_node = Node2D.new()
	overlay.add_child(overlay_node)
	overlay_node.draw.connect(_draw_overlay)
	_start_server()
	set_process(true)


func _load_font() -> void:
	# Godot 默认字体不含 CJK，右侧面板会乱码；内嵌简体中文字体并设为全局主题默认。
	var f := load("res://assets/font/cjk.ttf") as FontFile
	if f == null:
		push_warning("中文字体加载失败")
		return
	cjk_font = f
	var th := Theme.new()
	th.default_font = f
	th.default_font_size = 16
	get_tree().root.theme = th


func _load_textures() -> void:
	map_tex = load(MAP_PATH)
	var ids := ["lirusong","lirumei","lirubai","zhangshijue","yangyuan","zhadashou",
		"tachibana","kuroda","takakage","hidekane","inoue","awaya","kikkawa","ishida","ukita"]
	for uid in ids:
		counter_tex[uid] = {
			"front": load(COUNTER_DIR + uid + "_front.png"),
			"back": load(COUNTER_DIR + uid + "_back.png"),
		}
	marker_tex["morale"] = load(COUNTER_DIR + "morale_marker_front.png")
	marker_tex["turn"] = load(COUNTER_DIR + "turn_marker_front.png")
	marker_tex["turn_rain"] = load(COUNTER_DIR + "turn_marker_back.png")


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var panel := PanelContainer.new()
	panel.position = Vector2(PANEL_X, 0)
	panel.size = Vector2(1600 - PANEL_X, 1000)
	layer.add_child(panel)
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 6)
	panel.add_child(vb)

	side_label = Label.new()
	side_label.add_theme_font_size_override("font_size", 26)
	vb.add_child(side_label)
	phase_label = Label.new()
	phase_label.add_theme_font_size_override("font_size", 16)
	vb.add_child(phase_label)
	info_label = Label.new()
	info_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	info_label.custom_minimum_size = Vector2(272, 64)
	vb.add_child(info_label)

	var hb := HBoxContainer.new()
	vb.add_child(hb)
	var btn_new := Button.new()
	btn_new.text = "新对局"
	btn_new.pressed.connect(_on_new_game)
	hb.add_child(btn_new)
	var btn_help := Button.new()
	btn_help.text = "规则摘要"
	btn_help.pressed.connect(func(): show_help = not show_help; help_panel.visible = show_help)
	hb.add_child(btn_help)
	var btn_save := Button.new()
	btn_save.text = "保存"
	btn_save.pressed.connect(_on_save)
	hb.add_child(btn_save)
	var btn_load := Button.new()
	btn_load.text = "读取"
	btn_load.pressed.connect(_on_load)
	hb.add_child(btn_load)

	# 地形叠层核对工具栏（配合手动调整 terrain.json）
	var ov_hdr := HBoxContainer.new()
	vb.add_child(ov_hdr)
	var ov_lbl := Label.new()
	ov_lbl.text = "地形叠层"
	ov_lbl.add_theme_font_size_override("font_size", 14)
	ov_hdr.add_child(ov_lbl)
	var btn_ov_all := Button.new()
	btn_ov_all.text = "全开/关"
	btn_ov_all.add_theme_font_size_override("font_size", 12)
	btn_ov_all.pressed.connect(_on_toggle_all_overlays)
	ov_hdr.add_child(btn_ov_all)
	var btn_reload := Button.new()
	btn_reload.text = "重载地形"
	btn_reload.add_theme_font_size_override("font_size", 12)
	btn_reload.pressed.connect(func(): _send({"cmd": "reload_terrain"}))
	ov_hdr.add_child(btn_reload)

	var ov_grid_box := GridContainer.new()
	ov_grid_box.columns = 3
	ov_grid_box.add_theme_constant_override("h_separation", 4)
	ov_grid_box.add_theme_constant_override("v_separation", 2)
	vb.add_child(ov_grid_box)
	for item in [
		["grid", "网格坐标"],
		["hills", "山丘"],
		["streams", "溪流"],
		["bridges", "石桥"],
		["star", "胜利区"],
		["entry", "入场点"],
	]:
		var cb := CheckBox.new()
		cb.text = item[1]
		cb.add_theme_font_size_override("font_size", 13)
		var k: String = item[0]
		cb.toggled.connect(func(on: bool): _set_overlay_flag(k, on))
		ov_grid_box.add_child(cb)
		ov_checks[k] = cb

	action_box = VBoxContainer.new()
	action_box.add_theme_constant_override("separation", 4)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(272, 300)
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.add_child(action_box)
	vb.add_child(scroll)

	log_label = RichTextLabel.new()
	log_label.custom_minimum_size = Vector2(272, 220)
	log_label.size_flags_vertical = Control.SIZE_EXPAND_FILL
	log_label.scroll_following = true
	vb.add_child(log_label)

	# 棋盘底部提示条：任何时刻都告诉玩家现在该干什么
	var prompt_panel := PanelContainer.new()
	prompt_panel.position = Vector2(6, 898)
	prompt_panel.size = Vector2(PANEL_X - 12, 96)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.08, 0.08, 0.1, 0.88)
	sb.set_corner_radius_all(8)
	sb.set_content_margin_all(12)
	prompt_panel.add_theme_stylebox_override("panel", sb)
	layer.add_child(prompt_panel)
	prompt_label = Label.new()
	prompt_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	prompt_label.add_theme_font_size_override("font_size", 18)
	prompt_label.add_theme_color_override("font_color", Color(1.0, 0.95, 0.75))
	prompt_panel.add_child(prompt_label)

	help_panel = PanelContainer.new()
	help_panel.position = Vector2(300, 60)
	help_panel.size = Vector2(700, 640)
	help_panel.visible = false
	layer.add_child(help_panel)
	var help_text := RichTextLabel.new()
	help_text.text = HELP_TEXT
	help_panel.add_child(help_text)

	new_game_dialog = ConfirmationDialog.new()
	new_game_dialog.title = "新对局"
	var dvb := VBoxContainer.new()
	seed_spin = SpinBox.new()
	seed_spin.min_value = 0
	seed_spin.max_value = 999999
	seed_spin.value = randi() % 100000
	dvb.add_child(seed_spin)
	bombard_check = CheckBox.new()
	bombard_check.text = "启用可选规则：车营炮击"
	dvb.add_child(bombard_check)
	new_game_dialog.add_child(dvb)
	new_game_dialog.confirmed.connect(func():
		_send({"cmd": "new", "seed": int(seed_spin.value),
			"opts": {"bombard": bombard_check.button_pressed}}))
	layer.add_child(new_game_dialog)


func _start_server() -> void:
	web_mode = OS.has_feature("web")
	if web_mode:
		connected = true
		status_text = "正在加载 Web 规则引擎与 AI…"
		_send({"cmd": "hello", "seed": randi() % 100000})
		return
	var probe := TCPServer.new()
	probe.listen(0, "127.0.0.1")
	port = probe.get_local_port()
	probe.stop()
	var py := ""
	for c in PY_CANDIDATES:
		if FileAccess.file_exists(c):
			py = c
			break
	if py == "":
		status_text = "未找到 Python 解释器"
		return
	var project_dir := ProjectSettings.globalize_path("res://")
	var server_path := project_dir.path_join("../core/server.py")
	# 经 shell 包装启动：本机实测直接 create_process 传长参数会导致子进程瞬死。
	var cmd := "'%s' -u '%s' --port %d" % [py, server_path, port]
	pid = OS.create_process("/bin/zsh", ["-c", cmd])
	if pid <= 0:
		status_text = "核心服务启动失败"
		return
	status_text = "连接核心服务…"


func _process(_delta: float) -> void:
	if quit_fallback_at > 0.0 and Time.get_ticks_msec() / 1000.0 > quit_fallback_at:
		# headless 下 SceneTree.quit() 偶发不退出主循环：断言已全部通过，
		# 强制结束进程（日志全 OK 即视为通过）
		OS.kill(OS.get_process_id())
		return
	if web_mode:
		var bridge = JavaScriptBridge.get_interface("BJGBridge")
		if bridge != null:
			var raw = JavaScriptBridge.eval("window.BJGBridge ? JSON.stringify(window.BJGBridge.pollResponses()) : '[]'")
			if typeof(raw) == TYPE_STRING and raw != "[]":
				var arr = JSON.parse_string(raw)
				if typeof(arr) == TYPE_ARRAY:
					for line in arr:
						if typeof(line) == TYPE_STRING and line != "":
							_on_message(JSON.parse_string(line))
			var st = JavaScriptBridge.eval("window.BJGBridge ? window.BJGBridge.statusText : ''")
			if typeof(st) == TYPE_STRING and st != "":
				status_text = st
		if flash_text != "" and Time.get_ticks_msec() / 1000.0 > flash_until:
			flash_text = ""
			_update_prompt()
		queue_redraw()
		if overlay_node:
			overlay_node.queue_redraw()
		return
	peer.poll()
	if not connected:
		var st := peer.get_status()
		if st == StreamPeerTCP.STATUS_CONNECTED:
			connected = true
			status_text = "已连接"
			peer.set_no_delay(true)
			var hseed := randi() % 100000
			if uitest_block:
				hseed = 1  # 固定种子：候场拿起+进场高亮+非法点击flash场景
			_send({"cmd": "hello", "seed": hseed})
		elif st == StreamPeerTCP.STATUS_ERROR:
			peer.disconnect_from_host()
			connect_retry += 1
			if connect_retry > 60:
				status_text = "核心服务连接失败（重试超限）"
				set_process(false)
				return
			status_text = "等待核心服务…(%d)" % connect_retry
		elif st == StreamPeerTCP.STATUS_NONE:
			# 服务启动需要时间，隔约0.25秒再发起连接
			connect_retry += 1
			if connect_retry > 240:
				status_text = "核心服务连接失败（重试超限）"
				set_process(false)
				return
			# 关键：connect_to_host失败后状态回到NONE，必须无条件重试；
			# 之前按retry%15节流会漏掉服务就绪窗口导致永久卡死。
			peer.connect_to_host("127.0.0.1", port)
	else:
		# 非阻塞收包：服务端会主动广播其他客户端（脚本）推进的 obs/events
		if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			connected = false
			status_text = "核心服务已断开"
			_update_prompt()
			set_process(false)
			return
		var n := peer.get_available_bytes()
		if n > 0:
			var rd := peer.get_partial_data(n)
			if rd[0] == OK:
				buf += (rd[1] as PackedByteArray).get_string_from_utf8()
			while buf.contains("\n"):
				var idx := buf.find("\n")
				var line := buf.substr(0, idx)
				buf = buf.substr(idx + 1)
				if line.strip_edges() != "":
					_on_message(JSON.parse_string(line))
	if flash_text != "" and Time.get_ticks_msec() / 1000.0 > flash_until:
		flash_text = ""
		_update_prompt()
	queue_redraw()
	if overlay_node:
		overlay_node.queue_redraw()


func _send(req: Dictionary) -> void:
	if web_mode:
		var bridge = JavaScriptBridge.get_interface("BJGBridge")
		if bridge != null:
			bridge.request(JSON.stringify(req))
		return
	if connected:
		peer.put_data((JSON.stringify(req) + "\n").to_utf8_buffer())


func _on_message(msg) -> void:
	if msg == null:
		return
	if not msg.get("ok", false):
		_push_log("错误: " + str(msg.get("error", "?")))
		return
	if msg.has("static"):
		static_data = msg["static"]
		var p: Dictionary = static_data["pixel"]
		hex_size = p["size"]
		row0_y = p["row0_y"]
		col0_x_even = p["col0_x_even"]
		col0_x_odd = p["col0_x_odd"]
		rows = static_data["rows"]
		cols = static_data["cols"]
		pixel_fn_ok = true
		if msg.has("warnings"):
			var ws: Array = msg["warnings"]
			if ws.is_empty():
				_push_log("已重载 terrain.json（校验无误）")
				_flash("已重载 terrain.json")
			else:
				for w in ws:
					_push_log("地形警告: " + str(w))
				_flash("terrain.json 有 %d 条警告，详见日志" % ws.size())
	if msg.has("banner"):
		var btxt := str(msg["banner"])
		if btxt != replay_banner:
			replay_banner = btxt
			if btxt != "":
				_push_log(btxt)
	if msg.has("obs"):
		obs = msg["obs"]
		selected_unit = ""
		entry_anchor = []
		hover_cell = []
		mouse_trail = []
		_refresh()
		if smoke:
			_smoke_tick()
		if uitest and uitest_stage == 0:
			uitest_stage = 1
			get_tree().create_timer(0.6).timeout.connect(_uitest_pick)
		if uitest_block and not block_shot_done:
			uitest_ticks += 1
			if uitest_ticks % 25 == 0:
				print("UITEST DBG tick=%d phase=%s legal=%d" % [
					uitest_ticks, obs.get("phase"), obs.get("legal", []).size()])
			if uitest_ticks > 400:
				print("UITEST FAIL block scenario never reached")
				_send({"cmd": "quit"})
				return
			# 新进场语义场景：行动相位轮到某方且存在可进场的候场单位
			var ready_uid := ""
			if obs.get("phase") == "act":
				for a in obs.get("legal", []):
					if a["kind"] == "move" and obs["units"][a["unit"]]["status"] == "offboard":
						ready_uid = a["unit"]
						break
			if ready_uid != "":
				block_shot_done = true
				block_entry_uid = ready_uid
				get_tree().create_timer(0.5).timeout.connect(_block_shot)
			else:
				# 自动推进：行动相位优先让过，保留候场单位供场景使用
				var lg: Array = obs.get("legal", [])
				if lg.is_empty():
					print("UITEST FAIL no legal in phase %s turn=%s winner=%s reason=%s morale=%s" % [
						obs.get("phase"), obs.get("turn"), obs.get("winner"),
						obs.get("win_reason"), obs.get("morale")])
					get_tree().quit(1)
					return
				var pick = lg[0]
				if obs.get("phase") == "act":
					for a in lg:
						if a.get("kind") == "pass":
							pick = a
							break
				get_tree().create_timer(0.15).timeout.connect(func():
					_send({"cmd": "act", "action": pick}))
	if msg.has("events"):
		for e in msg["events"]:
			if e.get("kind") == "combat":
				last_combat = e
			_push_log(_event_text(e))
	if msg.has("state"):
		var f := FileAccess.open("user://save.json", FileAccess.WRITE)
		f.store_string(JSON.stringify(msg["state"]))
		_push_log("已保存")
		if smoke:
			_send({"cmd": "load", "state": msg["state"]})
			return
	if msg.get("bye", false):
		if uitest or uitest_block or smoke:
			quit_fallback_at = Time.get_ticks_msec() / 1000.0 + 1.5
		get_tree().quit()


func _refresh() -> void:
	_sync_sprites()
	_sync_reserve()
	_refresh_panel()
	_update_prompt()


func _flash(text: String) -> void:
	flash_text = text
	flash_until = Time.get_ticks_msec() / 1000.0 + 3.0
	_update_prompt()


func _update_prompt() -> void:
	if prompt_label == null:
		return
	if flash_text != "":
		prompt_label.text = "⚠ " + flash_text
		prompt_label.add_theme_color_override("font_color", Color(1.0, 0.6, 0.4))
		return
	if replay_banner != "":
		prompt_label.text = replay_banner
		prompt_label.add_theme_color_override("font_color", Color(0.55, 0.95, 1.0))
		return
	prompt_label.add_theme_color_override("font_color", Color(1.0, 0.95, 0.75))
	if obs.is_empty():
		prompt_label.text = status_text
		return
	var side: String = "日军" if obs.get("side_to_move") == "JP" else "明军"
	var legal: Array = obs.get("legal", [])
	match obs.get("phase"):
		"setup":
			prompt_label.text = "【初始布置】点击绿色高亮格，放置立花统虎（小丸山两格之一）"
		"bombard":
			prompt_label.text = "【车营炮击】点击任意日军列阵棋子翻至散乱（剩 %d 次），或右侧跳过" % obs.get("bombard_shots", 0)
		"combat":
			var has_ret := false
			for a in legal:
				if a.get("choice") == "retreat":
					has_ret = true
					break
			var rtxt := "，或点橙格撤退（士气-1；日军限左侧3邻格、明军限右侧3邻格）" if has_ret \
				else ("；暴雨双方禁止撤退，只能翻面/阵亡" if obs.get("weather") == "rain" \
					else "；左侧3邻格均被占或出界，无路可退，只能翻面/阵亡")
			prompt_label.text = "【%s·战斗结算】%s 战败：右侧选翻面/阵亡%s" % [
				side, _uname(last_combat.get("defender", "")), rtxt]
		"advance":
			var uid2: String = obs["advance_queue"][0] if obs["advance_queue"].size() > 0 else ""
			prompt_label.text = "【%s·进占】%s 可点绿格进入守方原格，或右侧跳过" % [side, _uname(uid2)]
		"act":
			if selected_unit != "":
				if obs["units"][selected_unit]["status"] == "offboard":
					if entry_anchor.is_empty():
						prompt_label.text = "【%s·进场】%s：第一步——点绿格选定入场点（上/下两条进场线任选，该格为起点·0步）；右键取消" % [
							side, _uname(selected_unit)]
					else:
						prompt_label.text = "【%s·进场】%s：已选定入场点 %s(0步)；从这走1-2格点蓝格入场，红敌人=进场并攻击（可划轨迹选路线）；再点绿格换线/取消，右键取消" % [
							side, _uname(selected_unit), _cell_name(entry_anchor)]
				else:
					prompt_label.text = "【%s·行动】已拿起 %s：蓝格=纯移动；红敌人=攻击（就地或走过去打，明军骑兵可2格奔袭）；先用鼠标划过要走的格子选路线，再点蓝格/红敌人执行；右键放下" % [
						side, _uname(selected_unit)]
			else:
				prompt_label.text = "【%s·行动】双方轮流各激活1个单位（含进场）。点白描边己方棋子或候场区绿框棋子拿起，再点高亮格执行；或右侧「放弃行动」让过" % side
		"gameover":
			prompt_label.text = "【对局结束】%s 胜（%s）。可点「新对局」再来一局" % [
				"日军" if obs.get("winner") == "JP" else "明军", obs.get("win_reason", "")]
		_:
			prompt_label.text = ""
	# 进场时机预告：下一回合有谁进场
	if obs.get("phase") != "gameover" and static_data.has("units"):
		var nt: int = obs.get("turn", 1) + 1
		if nt <= 8:
			var jp_n := []
			var ming_n := []
			for uid in static_data["unit_ids"]:
				var spec: Dictionary = static_data["units"][uid]
				if spec["entry"] == nt and obs["units"][uid]["status"] == "offboard":
					if spec["side"] == "JP":
						jp_n.append(spec["name"])
					else:
						ming_n.append(spec["name"])
			var parts := []
			if not jp_n.is_empty():
				parts.append("日军:" + "、".join(jp_n))
			if not ming_n.is_empty():
				parts.append("明军:" + "、".join(ming_n))
			if not parts.is_empty():
				prompt_label.text += " ｜ 下回合进场 " + "；".join(parts)


func _smoke_tick() -> void:
	if smoke_saved_obs != "":
		if JSON.stringify(obs) != smoke_saved_obs:
			print("SMOKE FAIL save/load obs mismatch")
			var fb := FileAccess.open("/tmp/bjg_obs_before.json", FileAccess.WRITE)
			fb.store_string(smoke_saved_obs)
			var fa := FileAccess.open("/tmp/bjg_obs_after.json", FileAccess.WRITE)
			fa.store_string(JSON.stringify(obs))
			get_tree().quit(1)
			return
		print("SMOKE SAVE/LOAD OK")
		smoke_saved_obs = ""
	if obs.get("phase") == "gameover":
		print("SMOKE OK winner=%s reason=%s steps=%d" % [
			obs.get("winner"), obs.get("win_reason"), smoke_steps])
		_send({"cmd": "quit"})
		return
	var legal: Array = obs.get("legal", [])
	if legal.is_empty():
		print("SMOKE FAIL no legal actions")
		get_tree().quit(1)
		return
	smoke_steps += 1
	if smoke_steps > 3000:
		print("SMOKE FAIL too many steps")
		get_tree().quit(1)
		return
	if smoke_steps == 10:
		smoke_saved_obs = JSON.stringify(obs)
		_send({"cmd": "serialize"})
		return
	_send({"cmd": "act", "action": legal[smoke_rng.randi() % legal.size()]})


func _block_shot() -> void:
	# 从候场区点击拿起候场棋子（新进场交互入口）
	var rn: Sprite2D = reserve_nodes.get(block_entry_uid)
	if rn == null or not rn.visible:
		print("UITEST FAIL reserve node missing for %s" % block_entry_uid)
		get_tree().quit(1)
		return
	_uitest_click(rn.position)
	get_tree().create_timer(0.5).timeout.connect(_block_shot_check)


func _block_shot_check() -> void:
	if selected_unit != block_entry_uid:
		print("UITEST FAIL reserve pick: selected=%s expect=%s" % [selected_unit, block_entry_uid])
		get_tree().quit(1)
		return
	await _wait_draw()
	_grab_shot("/tmp/bjg_ui_blocked.png")
	print("UITEST BLOCK-SHOT OK (reserve pick + entry highlights)")
	# 点进场线首格锁定该线，验证 entry_anchor 生效
	var em: Dictionary = static_data.get("terrain", {}).get("entry", {})
	var heads: Array = em.get(obs["units"][block_entry_uid]["side"], [])
	if heads.is_empty():
		print("UITEST FAIL no entry heads")
		get_tree().quit(1)
		return
	_uitest_click(_board_to_screen(_cell_center(heads[0])))
	get_tree().create_timer(0.4).timeout.connect(func(): _block_anchor_check(heads[0]))


func _block_anchor_check(head: Array) -> void:
	if entry_anchor.is_empty() or _ck(entry_anchor) != _ck(head):
		print("UITEST FAIL anchor lock: anchor=%s expect=%s" % [str(entry_anchor), str(head)])
		get_tree().quit(1)
		return
	print("UITEST ANCHOR OK %s" % _ck(head))
	await _wait_draw()
	if path_best.is_empty():
		print("UITEST FAIL no entry destinations after anchor lock")
		get_tree().quit(1)
		return
	print("UITEST ANCHOR DEST OK %d cells" % path_best.size())
	_grab_shot("/tmp/bjg_ui_anchor.png")
	# 模拟乱点：点一个远离进场线的格子，应出现提示条反馈而不是无响应
	_uitest_click(_board_to_screen(_cell_center([5, 8])))
	get_tree().create_timer(0.4).timeout.connect(_block_shot_flash)


func _block_shot_flash() -> void:
	if flash_text == "":
		print("UITEST FAIL no flash on invalid entry click")
		get_tree().quit(1)
		return
	print("UITEST FLASH OK: %s" % flash_text)
	_grab_shot("/tmp/bjg_ui_flash.png")
	get_tree().create_timer(0.3).timeout.connect(_block_entry_trail)


var ming_auto_tries := 0

func _block_ming_auto() -> void:
	# 明军唯一入场点：拿起候场棋子应自动选定，无需点绿格
	# 黑田进场后先让过推进到明军行动回合再测
	ming_auto_tries += 1
	if ming_auto_tries > 12:
		print("UITEST FAIL ming auto: MING act phase never reached")
		get_tree().quit(1)
		return
	if obs.get("phase") != "act" or obs.get("side_to_move") != "MING":
		var lg: Array = obs.get("legal", [])
		if lg.is_empty():
			print("UITEST FAIL ming auto: no legal in phase %s" % str(obs.get("phase")))
			get_tree().quit(1)
			return
		var pick = lg[0]
		for a in lg:
			if a.get("kind") == "pass":
				pick = a
				break
		_send({"cmd": "act", "action": pick})
		get_tree().create_timer(0.4).timeout.connect(_block_ming_auto)
		return
	var muid := ""
	for uid in reserve_nodes.keys():
		if static_data["units"][uid]["side"] == "MING" \
				and obs["units"][uid]["status"] == "offboard" \
				and reserve_nodes[uid].visible:
			for a in obs.get("legal", []):
				if a.get("unit") == uid and (a["kind"] == "move" or a["kind"] == "wait"):
					muid = uid
					break
		if muid != "":
			break
	if muid == "":
		print("UITEST FAIL ming auto: no pickable MING reserve in act phase")
		get_tree().quit(1)
		return
	_uitest_click(reserve_nodes[muid].position)
	get_tree().create_timer(0.4).timeout.connect(func():
		var heads: Array = static_data.get("terrain", {}).get("entry", {}).get("MING", [])
		if selected_unit != muid or entry_anchor.is_empty() \
				or _ck(entry_anchor) != _ck(heads[0]):
			print("UITEST FAIL ming auto anchor: sel=%s anchor=%s" % [selected_unit, str(entry_anchor)])
			get_tree().quit(1)
			return
		print("UITEST MING-AUTO OK %s anchor=%s" % [muid, _ck(entry_anchor)])
		_uitest_click(reserve_nodes[muid].position)
		get_tree().create_timer(0.3).timeout.connect(func(): _send({"cmd": "quit"})))


func _block_entry_trail() -> void:
	# 进场轨迹回归：鼠标甩过非相邻格不得记入轨迹；沿路线逐格划应精确记录并按轨迹入场
	if mouse_trail.size() != 0:
		print("UITEST FAIL entry trail polluted by far swipe: %s" % str(mouse_trail))
		get_tree().quit(1)
		return
	var act := {}
	for a in obs.get("legal", []):
		if a.get("unit") == block_entry_uid and a["kind"] == "move" \
				and a["path"].size() == 2 and _anchor_ok(a["path"]):
			act = a
			break
	if act.is_empty():
		print("UITEST ENTRY-TRAIL-SKIP (no 2-step entry)")
		_send({"cmd": "quit"})
		return
	# 远格乱划：直接跳到与首格不相邻的第二格，必须被忽略
	_uitest_motion(_board_to_screen(_cell_center(act["path"][1])))
	get_tree().create_timer(0.2).timeout.connect(func():
		# 斜划跳到第二格：允许被记为另一条合法1步路线的起点，但必须恰1格（不得多格串记）
		if mouse_trail.size() > 1:
			print("UITEST FAIL entry trail first-cell jump: %s" % str(mouse_trail))
			get_tree().quit(1)
			return
		if mouse_trail.size() == 1 and _ck(mouse_trail[0]) != _ck(act["path"][1]):
			print("UITEST FAIL entry trail unexpected cell: %s" % str(mouse_trail))
			get_tree().quit(1)
			return
		print("UITEST ENTRY-TRAIL GUARD OK (no multi-cell jump)")
		# 点首格解锁→再点锁定：真实操作路径，同时清空残留轨迹
		var hd := entry_anchor.duplicate()
		_uitest_click(_board_to_screen(_cell_center(hd)))
		get_tree().create_timer(0.3).timeout.connect(func():
			_uitest_click(_board_to_screen(_cell_center(hd)))
			get_tree().create_timer(0.3).timeout.connect(func():
				if mouse_trail.size() != 0 or _ck(entry_anchor) != _ck(hd):
					print("UITEST FAIL anchor relock: trail=%s anchor=%s" % [
						str(mouse_trail), str(entry_anchor)])
					get_tree().quit(1)
					return
				_block_entry_lead(act, []))))


func _block_entry_lead(act: Dictionary, lead: Array) -> void:
	# 首格与路线首步不相邻时（左下入场点），先沿真实相邻格滑入再划路线
	if lead.is_empty():
		var hd := entry_anchor.duplicate()
		if _ck(act["path"][0]) != _ck(hd):
			var adj := false
			for nb in _hex_neighbors(hd):
				if _ck(nb) == _ck(act["path"][0]):
					adj = true
					break
			if not adj:
				for nb in _hex_neighbors(hd):
					if _unit_at(nb) == "":
						lead = [nb]
						break
	if lead.is_empty():
		_block_entry_step(act, 0)
		return
	_block_entry_lead_step(act, lead, 0)


func _block_entry_lead_step(act: Dictionary, lead: Array, i: int) -> void:
	if i >= lead.size():
		_block_entry_step(act, 0)
		return
	_uitest_motion(_board_to_screen(_cell_center(lead[i])))
	get_tree().create_timer(0.15).timeout.connect(func(): _block_entry_lead_step(act, lead, i + 1))


func _block_entry_step(act: Dictionary, i: int) -> void:
	if i >= act["path"].size():
		get_tree().create_timer(0.2).timeout.connect(func():
			if mouse_trail.size() < act["path"].size():
				print("UITEST FAIL entry trail record: %s expect %s" % [
					str(mouse_trail), str(act["path"])])
				get_tree().quit(1)
				return
			var off: int = mouse_trail.size() - act["path"].size()
			for ti in range(act["path"].size()):
				if _ck(mouse_trail[off + ti]) != _ck(act["path"][ti]):
					print("UITEST FAIL entry trail mismatch: %s expect %s" % [
						str(mouse_trail), str(act["path"])])
					get_tree().quit(1)
					return
			_uitest_click(_board_to_screen(_cell_center(act["path"][-1])))
			get_tree().create_timer(0.8).timeout.connect(func():
				var uc = obs["units"][block_entry_uid]["cell"]
				if uc == null or _ck(uc) != _ck(act["path"][-1]):
					print("UITEST FAIL entry trail move: cell=%s expect=%s" % [
						str(uc), _ck(act["path"][-1])])
					get_tree().quit(1)
					return
				print("UITEST ENTRY-TRAIL OK %s via %s" % [
					block_entry_uid, _path_str(act["path"])])
				get_tree().create_timer(0.4).timeout.connect(_block_ming_auto)))
		return
	_uitest_motion(_board_to_screen(_cell_center(act["path"][i])))
	get_tree().create_timer(0.15).timeout.connect(func(): _block_entry_step(act, i + 1))


func _grab_shot(path: String) -> void:
	# headless(dummy渲染)下视口纹理为空：跳过截图，避免引擎告警
	if RenderingServer.get_rendering_device() == null:
		return
	var img := get_viewport().get_texture().get_image()
	if img != null:
		img.save_png(path)


func _wait_draw() -> void:
	# headless 下 frame_post_draw / process_frame 信号可能不触发：
	# 用定时器轮询兜底（定时器已验证可靠），最多等约1.2秒
	var done := false
	RenderingServer.frame_post_draw.connect(func(): done = true, CONNECT_ONE_SHOT)
	for i in range(12):
		if done:
			return
		await get_tree().create_timer(0.1).timeout


func _uitest_click(pos: Vector2) -> void:
	var ev := InputEventMouseButton.new()
	ev.button_index = MOUSE_BUTTON_LEFT
	ev.pressed = true
	ev.position = pos
	ev.global_position = pos
	Input.parse_input_event(ev)


func _uitest_pick() -> void:
	# 非行动相位（布置/进场/结算等）直接用 API 推进，鼠标测试聚焦行动相位
	uitest_ticks += 1
	if uitest_ticks > 60:
		print("UITEST FAIL stuck in phase %s" % obs.get("phase"))
		get_tree().quit(1)
		return
	if obs.get("phase") != "act":
		var lg: Array = obs.get("legal", [])
		if lg.is_empty():
			print("UITEST FAIL no legal in phase %s" % obs.get("phase"))
			get_tree().quit(1)
			return
		_send({"cmd": "act", "action": lg[0]})
		get_tree().create_timer(0.3).timeout.connect(_uitest_pick)
		return
	var side: String = obs.get("side_to_move", "JP")
	for uid in obs["units"].keys():
		var u: Dictionary = obs["units"][uid]
		if u["side"] == side and u["status"] == "onboard" and not u["activated"] and u["cell"]:
			_uitest_click(_board_to_screen(_cell_center(u["cell"])))
			get_tree().create_timer(0.8).timeout.connect(func(): _uitest_check(uid))
			return
	print("UITEST FAIL no pickable unit")
	get_tree().quit(1)


func _uitest_check(uid: String) -> void:
	if selected_unit != uid:
		print("UITEST FAIL pick: selected=%s expect=%s" % [selected_unit, uid])
		get_tree().quit(1)
		return
	print("UITEST PICK OK %s" % uid)
	# 截图（拿起状态：放大上浮+高亮可下格）
	await _wait_draw()
	_grab_shot("/tmp/bjg_ui_pick.png")
	# 找一个纯移动目标格点击落子
	var dest := []
	for a in obs.get("legal", []):
		if a.get("unit") == uid and a["kind"] == "move" and a["path"].size() == 1:
			dest = a["path"][-1]
			break
	if dest.is_empty():
		print("UITEST MOVE-SKIP (no 1-step move)")
		_send({"cmd": "quit"})
		return
	var before: String = _ck(obs["units"][uid]["cell"])
	_uitest_click(_board_to_screen(_cell_center(dest)))
	get_tree().create_timer(0.8).timeout.connect(func():
		var after = obs["units"][uid]["cell"]
		if after == null or _ck(after) != _ck(dest):
			print("UITEST FAIL move: %s -> %s expect %s" % [before, str(after), _ck(dest)])
			get_tree().quit(1)
			return
		print("UITEST MOVE OK %s -> %s" % [before, _ck(dest)])
		_grab_shot("/tmp/bjg_ui_moved.png")
		get_tree().create_timer(0.4).timeout.connect(_uitest_trail_attack))


func _uitest_motion(pos: Vector2) -> void:
	var ev := InputEventMouseMotion.new()
	ev.position = pos
	ev.global_position = pos
	Input.parse_input_event(ev)


func _uitest_trail_attack() -> void:
	# 轨迹选路验证：拿起有2步移动攻击的单位，鼠标划过 path 后点敌人，应按轨迹执行
	if obs.get("phase") != "act":
		print("UITEST TRAIL-SKIP (phase %s)" % obs.get("phase"))
		_send({"cmd": "quit"})
		return
	var side: String = obs.get("side_to_move", "JP")
	var pick := ""
	var act := {}
	for a in obs.get("legal", []):
		if a["kind"] == "move_attack" and a["path"].size() == 2 \
				and obs["units"][a["unit"]]["side"] == side \
				and obs["units"][a["unit"]]["status"] == "onboard":
			pick = a["unit"]
			act = a
			break
	if pick == "":
		print("UITEST TRAIL-SKIP (no 2-step move_attack)")
		_send({"cmd": "quit"})
		return
	_uitest_click(_board_to_screen(_cell_center(obs["units"][pick]["cell"])))
	get_tree().create_timer(0.5).timeout.connect(func():
		if selected_unit != pick:
			print("UITEST FAIL trail pick: selected=%s expect=%s" % [selected_unit, pick])
			get_tree().quit(1)
			return
		var lead := []
		var uc0: Array = obs["units"][pick]["cell"]
		var adj0 := false
		for nb in _hex_neighbors(uc0):
			if _ck(nb) == _ck(act["path"][0]):
				adj0 = true
				break
		if not adj0:
			for nb in _hex_neighbors(uc0):
				if _unit_at(nb) == "":
					lead = [nb]
					break
		_trail_lead(act, pick, lead, 0))


func _trail_lead(act: Dictionary, pick: String, lead: Array, i: int) -> void:
	if lead.is_empty() or i >= lead.size():
		_trail_step(act, pick, 0)
		return
	_uitest_motion(_board_to_screen(_cell_center(lead[i])))
	get_tree().create_timer(0.15).timeout.connect(func(): _trail_lead(act, pick, lead, i + 1))


func _trail_step(act: Dictionary, pick: String, i: int) -> void:
	# headless 合成鼠标移动要等一帧才派发：逐格划、逐格等
	if i >= act["path"].size():
		get_tree().create_timer(0.2).timeout.connect(func():
			if mouse_trail.size() < act["path"].size():
				print("UITEST FAIL trail record: %s expect %s" % [str(mouse_trail), str(act["path"])])
				get_tree().quit(1)
				return
			var off: int = mouse_trail.size() - act["path"].size()
			for ti in range(act["path"].size()):
				if _ck(mouse_trail[off + ti]) != _ck(act["path"][ti]):
					print("UITEST FAIL trail mismatch: %s expect %s" % [str(mouse_trail), str(act["path"])])
					get_tree().quit(1)
					return
			var tc = obs["units"][act["target"]]["cell"]
			_uitest_click(_board_to_screen(_cell_center(tc)))
			get_tree().create_timer(0.8).timeout.connect(func():
				var uc = obs["units"][pick]["cell"]
				var moved_ok: bool = uc != null and _ck(uc) == _ck(act["path"][-1])
				var combat_ok: bool = last_combat.get("attacker") == pick \
					and last_combat.get("defender") == act["target"]
				if not moved_ok or not combat_ok:
					print("UITEST FAIL trail attack: cell=%s expect=%s combat=%s" % [
						str(uc), _ck(act["path"][-1]), str(last_combat)])
					get_tree().quit(1)
					return
				print("UITEST TRAIL-ATTACK OK %s -> %s via %s" % [pick, act["target"], _path_str(act["path"])])
				_send({"cmd": "quit"})))
		return
	_uitest_motion(_board_to_screen(_cell_center(act["path"][i])))
	get_tree().create_timer(0.15).timeout.connect(func(): _trail_step(act, pick, i + 1))


func _cell_center(cell: Array) -> Vector2:
	var r: int = cell[0]
	var c: int = cell[1]
	var x0 := col0_x_odd if r % 2 == 1 else col0_x_even
	return Vector2(x0 + c * sqrt(3.0) * hex_size, row0_y + r * 1.5 * hex_size)


func _board_to_screen(p: Vector2) -> Vector2:
	return board_origin + p * board_scale


func _screen_to_cell(pos: Vector2) -> Array:
	if not pixel_fn_ok:
		return []
	var best := []
	var best_d := 1e18
	for r in range(rows):
		for c in range(cols):
			var d := _board_to_screen(_cell_center([r, c])).distance_to(pos)
			if d < best_d:
				best_d = d
				best = [r, c]
	# 兼容场外半格入场点（如 [5,-1] / [2,8]），让玩家可直接点击选定
	var entry_map: Dictionary = static_data.get("terrain", {}).get("entry", {})
	for side_cells in entry_map.values():
		for ec in side_cells:
			var d2 := _board_to_screen(_cell_center(ec)).distance_to(pos)
			if d2 < best_d:
				best_d = d2
				best = [int(ec[0]), int(ec[1])]
	if best_d <= hex_size * board_scale * 0.95:
		return best
	return []


func _sync_sprites() -> void:
	for uid in obs.get("units", {}).keys():
		var u: Dictionary = obs["units"][uid]
		var node: Sprite2D = unit_nodes.get(uid)
		if u["status"] != "onboard" or u["cell"] == null:
			if node:
				node.visible = false
			continue
		if node == null:
			node = Sprite2D.new()
			add_child(node)
			unit_nodes[uid] = node
		var tex: Texture2D = counter_tex[uid]["front"] if u["face"] == "formed" else counter_tex[uid]["back"]
		node.texture = tex
		node.visible = true
		# 贴图四周含阴影留白，按整图宽度定标（可视面略小于一格，像摆在格上的纸板）
		var s := (hex_size * 1.25 * board_scale) / tex.get_width()
		var base_pos := _board_to_screen(_cell_center(u["cell"]))
		if uid == selected_unit:
			# “拿起”效果：放大、上移、提层、微亮
			node.position = base_pos + Vector2(0, -12)
			node.scale = Vector2(s * 1.16, s * 1.16)
			node.z_index = 10
			node.modulate = Color(1.12, 1.12, 1.12, 1.0)
		else:
			node.position = base_pos
			node.scale = Vector2(s, s)
			node.z_index = int(u["cell"][0])
			# 已行动=压暗但保持不透明（半透明会看不清棋子）
			node.modulate = Color(0.62, 0.62, 0.62, 1.0) if u["activated"] else Color(1, 1, 1, 1)
	# 战意标记 & 回合标记（统一放在综合记录条下方；同格时左右错开避免遮挡）
	if morale_sprite == null:
		morale_sprite = Sprite2D.new()
		add_child(morale_sprite)
	if turn_sprite == null:
		turn_sprite = Sprite2D.new()
		add_child(turn_sprite)
	var track: Array = static_data.get("terrain", {}).get("record_track_x", [])
	var ty: float = static_data.get("terrain", {}).get("record_track_y", 1585)
	if track.size() == 8:
		var mi: int = clampi(obs.get("morale", 5) - 1, 0, 7)
		var ti: int = clampi(obs.get("turn", 1) - 1, 0, 7)
		var same_slot := mi == ti
		var dx := 56.0 if same_slot else 0.0
		morale_sprite.texture = marker_tex["morale"]
		morale_sprite.position = _board_to_screen(Vector2(track[mi] + dx, ty))
		var ms: float = (135.0 * board_scale) / marker_tex["morale"].get_width()
		morale_sprite.scale = Vector2(ms, ms)
		morale_sprite.z_index = 8

		var is_rain: bool = obs.get("weather") == "rain"
		var ttex: Texture2D = marker_tex["turn_rain"] if (is_rain and marker_tex.get("turn_rain") != null) else marker_tex["turn"]
		turn_sprite.texture = ttex
		turn_sprite.position = _board_to_screen(Vector2(track[ti] - dx, ty))
		var ts: float = (135.0 * board_scale) / ttex.get_width()
		turn_sprite.scale = Vector2(ts, ts)
		turn_sprite.z_index = 8
		turn_sprite.modulate = Color(1, 1, 1)


func _sync_reserve() -> void:
	# 棋盘下方候场区：未上场棋子按阵营两行摆放，显示数值与进场回合
	if not static_data.has("units") or obs.is_empty():
		return
	var turn: int = obs.get("turn", 1)
	var jp_x := 130.0
	var ming_x := 740.0
	for uid in static_data["unit_ids"]:
		var u: Dictionary = obs["units"][uid]
		var node: Sprite2D = reserve_nodes.get(uid)
		if u["status"] == "onboard":
			if node:
				node.visible = false
			continue
		if node == null:
			node = Sprite2D.new()
			add_child(node)
			reserve_nodes[uid] = node
		var spec: Dictionary = static_data["units"][uid]
		node.texture = counter_tex[uid]["front"]
		node.visible = true
		var eliminated: bool = u["status"] == "dead"
		var entry: int = spec["entry"]
		# 新进场语义：entry<=turn 即可进场（未进场以后回合仍可进，无"错过"）
		var can_enter: bool = (not eliminated) and entry <= turn
		if spec["side"] == "JP":
			node.position = Vector2(jp_x, 826)
			jp_x += 62
		else:
			node.position = Vector2(ming_x, 826)
			ming_x += 62
		var rs := 58.0 / node.texture.get_width()
		node.scale = Vector2(rs, rs)
		node.z_index = 1
		if eliminated:
			node.modulate = Color(0.35, 0.35, 0.35, 0.8)
		elif uid == selected_unit:
			# 候场棋子被拿起：放大上浮提亮
			node.position += Vector2(0, -10)
			node.scale = Vector2(rs * 1.16, rs * 1.16)
			node.z_index = 10
			node.modulate = Color(1.15, 1.15, 1.1, 1.0)
		elif can_enter:
			node.modulate = Color(1.1, 1.1, 1.05, 1.0)
		else:
			node.modulate = Color(0.8, 0.8, 0.8, 1.0)


func _draw_overlay() -> void:
	# 棋子之上绘制：高亮格 + 状态环 + 名称标签（覆盖层保证不被棋子遮住）
	if cjk_font == null or obs.is_empty() or not pixel_fn_ok:
		return
	var ov: Node2D = overlay_node
	var legal: Array = obs.get("legal", [])
	var phase: String = obs.get("phase", "")
	# ---- 可点击目标格高亮（拿起棋子后才显示移动/攻击位置）----
	var fills := {}      # cell_key -> Color
	var marks := {}      # cell_key -> Color（描边）
	path_best = {}
	for a in legal:
		match phase:
			"setup":
				if a["kind"] == "setup":
					fills[_ck(a["cell"])] = Color(0.2, 0.9, 0.3, 0.22)
					marks[_ck(a["cell"])] = Color(0.3, 1.0, 0.4, 0.9)
			"combat":
				if a.get("choice") == "retreat":
					fills[_ck(a["cell"])] = Color(0.95, 0.55, 0.1, 0.25)
					marks[_ck(a["cell"])] = Color(1.0, 0.65, 0.2, 0.9)
			"advance":
				if a["kind"] == "advance":
					fills[_ck(a["cell"])] = Color(0.2, 0.9, 0.3, 0.22)
					marks[_ck(a["cell"])] = Color(0.3, 1.0, 0.4, 0.9)
			"act":
				if selected_unit != "" and a.get("unit") == selected_unit:
					if a["kind"] == "move" or a["kind"] == "move_attack":
						var path: Array = a.get("path", [])
						if path.is_empty():
							continue
						if obs["units"][selected_unit]["status"] == "offboard":
							# 必须先点绿格选定入场点，才显示从该点出发的落点/攻击目标
							if entry_anchor.is_empty() or not _anchor_ok(path):
								continue
						var dst: Array = path[-1]
						var dk := _ck(dst)
						if a["kind"] == "move":
							fills[dk] = Color(0.2, 0.75, 1.0, 0.25)
							marks[dk] = Color(0.35, 0.85, 1.0, 0.9)
						# 红=攻击：标在敌人棋子格（点击=沿鼠标轨迹走过去攻击）
						var tk := _ck(obs["units"][a["target"]]["cell"]) if a["kind"] == "move_attack" else ""
						var bk := tk if a["kind"] == "move_attack" else dk
						if a["kind"] == "move_attack":
							fills[tk] = Color(1.0, 0.3, 0.2, 0.25)
							marks[tk] = Color(1.0, 0.45, 0.3, 0.9)
						# 记录该键最优动作（就地攻击>1步>2步）供悬停画路径
						if not path_best.has(bk) \
								or _atk_rank(a) < _atk_rank(path_best[bk]):
							path_best[bk] = a
					elif a["kind"] == "attack":
						var tc = obs["units"][a["target"]]["cell"]
						if tc:
							var tk2 := _ck(tc)
							fills[tk2] = Color(1.0, 0.3, 0.2, 0.25)
							marks[tk2] = Color(1.0, 0.25, 0.2, 1.0)
							path_best[tk2] = a
	for key in fills.keys():
		_ov_hex(ov, _unck(key), fills[key])
	for key in marks.keys():
		_ov_hex_outline(ov, _unck(key), marks[key], 2.5)
	# 选中棋子原格黄描边；候场棋子则绿描边标出进场线首格（隐式移动起点）
	if selected_unit != "" and obs["units"].has(selected_unit):
		var sc = obs["units"][selected_unit]["cell"]
		if sc:
			_ov_hex_outline(ov, sc, Color(1, 0.9, 0.2, 0.95), 3.0)
		elif obs["units"][selected_unit]["status"] == "offboard":
			var entry_map: Dictionary = static_data.get("terrain", {}).get("entry", {})
			for c in entry_map.get(obs["units"][selected_unit]["side"], []):
				var locked: bool = not entry_anchor.is_empty() and _ck(c) == _ck(entry_anchor)
				var dim: bool = not entry_anchor.is_empty() and not locked
				_ov_hex_outline(ov, c,
					Color(0.3, 1.0, 0.4, 0.25) if dim else Color(0.3, 1.0, 0.4, 0.9),
					4.0 if locked else 2.0)
				# 起点标注：告诉玩家"从这格出发，这格不计步"
				var hp := _board_to_screen(_cell_center(c))
				var single: bool = entry_map.get(obs["units"][selected_unit]["side"], []).size() == 1
				var htxt := ("入场点·已自动选定" if single else "入场点·点选") if entry_anchor.is_empty() else ("已选定·0步" if locked else "入场点·点选")
				var hw := cjk_font.get_string_size(htxt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12).x
				var hpos := hp + Vector2(-hw / 2.0, -hex_size * 0.35 * board_scale)
				ov.draw_rect(Rect2(hpos + Vector2(-3, -11), Vector2(hw + 6, 15)),
					Color(0, 0, 0, 0.7 if not dim else 0.35))
				ov.draw_string(cjk_font, hpos, htxt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12,
					Color(0.5, 1.0, 0.6, 1.0 if not dim else 0.4))
	# 悬停格 + 火焰纹章式实时路径预览（亮青粗线 + 步数点 + 红攻击箭头）
	if selected_unit != "" and obs.get("units", {}).has(selected_unit):
		var u0: Dictionary = obs["units"][selected_unit]
		var start_cell: Array = []
		if u0["status"] == "offboard":
			if not entry_anchor.is_empty():
				start_cell = entry_anchor
		elif u0["cell"] != null:
			start_cell = u0["cell"]
		# 1. 画当前模拟移动路径 mouse_trail（从起点出发，实时跟随鼠标追加/回退/最短路重算）
		if not start_cell.is_empty() and mouse_trail.size() > 0:
			var pts := PackedVector2Array()
			pts.append(_board_to_screen(_cell_center(start_cell)))
			for pc in mouse_trail:
				pts.append(_board_to_screen(_cell_center(pc)))
			if pts.size() >= 2:
				ov.draw_polyline(pts, Color(0.2, 0.95, 1.0, 0.96), 4.5, true)
				for i in range(pts.size()):
					var pcol2 := Color(1.0, 0.9, 0.2) if i == 0 else Color(0.2, 0.95, 1.0)
					ov.draw_circle(pts[i], 6.0 if i == pts.size() - 1 else 4.5, pcol2)
					if i > 0:
						ov.draw_string(cjk_font, pts[i] + Vector2(7, -7), str(i),
							HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color(1.0, 1.0, 0.7))
		# 2. 若悬停在敌军格上，画亮红攻击箭头（优先沿当前 mouse_trail 攻击，无轨迹则原地/最短路攻击）
		if not hover_cell.is_empty():
			_ov_hex_outline(ov, hover_cell, Color(1, 1, 1, 0.55), 1.5)
			var h_occ := _unit_at(hover_cell)
			if h_occ != "" and obs["units"][h_occ]["side"] != u0["side"]:
				var chosen_atk := _resolve_attack_preview(h_occ, legal)
				if not chosen_atk.is_empty():
					var pth_a: Array = chosen_atk.get("path", [])
					var from_c: Array = pth_a[-1] if not pth_a.is_empty() else start_cell
					if not from_c.is_empty():
						# 若自动选了最短路且与 mouse_trail 不同，也画出该移动段
						if not pth_a.is_empty() and not start_cell.is_empty() \
								and (mouse_trail.is_empty() or _ck(mouse_trail[-1]) != _ck(from_c)):
							var apts := PackedVector2Array([_board_to_screen(_cell_center(start_cell))])
							for pc2 in pth_a:
								apts.append(_board_to_screen(_cell_center(pc2)))
							ov.draw_polyline(apts, Color(1.0, 0.55, 0.3, 0.9), 3.5, true)
						var p_from := _board_to_screen(_cell_center(from_c))
						var p_to := _board_to_screen(_cell_center(hover_cell))
						var dvec := (p_to - p_from).normalized()
						var tip := p_to - dvec * 12.0
						var perp := dvec.orthogonal() * 8.0
						ov.draw_line(p_from, tip, Color(1.0, 0.25, 0.2, 0.98), 5.0, true)
						ov.draw_colored_polygon(PackedVector2Array([
							p_to, tip - dvec * 5.0 + perp, tip - dvec * 5.0 - perp]),
							Color(1.0, 0.25, 0.2, 0.98))
						var mid := (p_from + p_to) * 0.5
						var stxt := "原地攻击" if chosen_atk["kind"] == "attack" else "%d步攻击" % pth_a.size()
						var sw := cjk_font.get_string_size(stxt, HORIZONTAL_ALIGNMENT_LEFT, -1, 14).x
						ov.draw_rect(Rect2(mid + Vector2(-sw / 2.0 - 4, -14), Vector2(sw + 8, 19)),
							Color(0, 0, 0, 0.82))
						ov.draw_string(cjk_font, mid + Vector2(-sw / 2.0, 0), stxt,
							HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(1.0, 0.45, 0.35))
	elif not hover_cell.is_empty():
		_ov_hex_outline(ov, hover_cell, Color(1, 1, 1, 0.55), 1.5)
	# 鼠标轨迹在后台记录（mouse_trail），不画白线；悬停预览线即所见路线
	# ---- 可动提示 + 名称标签（不再画绿/橙状态圈，正反面靠边框色+标签区分）----
	var actable := {}
	if phase == "act":
		for a in legal:
			if a["kind"] == "wait":
				actable[a["unit"]] = true
	elif phase == "setup":
		actable["tachibana"] = true
	for uid in obs.get("units", {}).keys():
		var u: Dictionary = obs["units"][uid]
		if u["status"] != "onboard" or u["cell"] == null:
			continue
		var lifted: bool = uid == selected_unit
		var c := _board_to_screen(_cell_center(u["cell"]))
		if lifted:
			c += Vector2(0, -12)
			_ov_hex_outline(ov, u["cell"], Color(1, 0.9, 0.25, 0.95), 3.0)
		elif actable.has(uid) and (phase == "setup" or u["side"] == obs.get("side_to_move")):
			# 当前可拿起的棋子：淡白描边提示"点我"
			_ov_hex_outline(ov, u["cell"], Color(1, 1, 1, 0.4), 2.0)
		var disrupted: bool = u["face"] != "formed"
		var feared: bool = _is_feared(uid)
		var txt := "%s·%s%s" % [_uname(uid), "散乱" if disrupted else "列阵", "·畏战" if feared else ""]
		var fs := 13
		var tw := cjk_font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x
		var tp := c + Vector2(-tw / 2.0, hex_size * 0.78 * board_scale)
		ov.draw_rect(Rect2(tp + Vector2(-3, -fs + 1), Vector2(tw + 6, fs + 5)),
			Color(0, 0, 0, 0.72))
		ov.draw_string(cjk_font, tp, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, fs,
			Color(1.0, 0.35, 0.3) if feared else (Color(1, 0.85, 0.4) if disrupted else Color(0.8, 1, 0.85)))
	# 棋子之上：若开启网格坐标叠层，在每格上方绘制 (r,c) 标签（不被棋子遮挡）
	if ov_grid:
		for r in range(rows):
			for c in range(cols):
				var ctr := _board_to_screen(_cell_center([r, c]))
				var lbl := "%d,%d" % [r, c]
				var fs_c := 12
				var tw_c := cjk_font.get_string_size(lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, fs_c).x
				var pos_c := ctr + Vector2(-tw_c / 2.0, -hex_size * 0.56 * board_scale)
				ov.draw_rect(Rect2(pos_c + Vector2(-3, -fs_c + 1), Vector2(tw_c + 6, fs_c + 4)),
					Color(0, 0, 0, 0.72))
				ov.draw_string(cjk_font, pos_c, lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, fs_c,
					Color(0.95, 0.98, 1.0, 0.95))
	# ---- 候场区：阵营抬头 + 每枚棋子的数值/进场回合 ----
	if static_data.has("units"):
		var turn2: int = obs.get("turn", 1)
		ov.draw_string(cjk_font, Vector2(8, 800), "日军候场",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(1.0, 0.5, 0.45))
		ov.draw_string(cjk_font, Vector2(640, 800), "明军候场",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(1.0, 0.85, 0.4))
		for uid in reserve_nodes.keys():
			var rn: Sprite2D = reserve_nodes[uid]
			if not rn.visible:
				continue
			var spec: Dictionary = static_data["units"][uid]
			var st: String = obs["units"][uid]["status"]
			var entry: int = spec["entry"]
			var l1 := "%s %d/%d" % [spec["name"], spec["f_atk"], spec["f_def"]]
			var l2 := ""
			var col2 := Color(0.75, 0.75, 0.75)
			if st == "dead":
				l2 = "已阵亡"
				col2 = Color(0.6, 0.4, 0.4)
			elif entry <= turn2:
				l2 = "可进场"
				col2 = Color(0.4, 1.0, 0.5)
				_ov_rect_outline(ov, rn.position, 62, Color(0.3, 1.0, 0.4, 0.9))
				if phase == "act" and actable.has(uid) \
						and obs["units"][uid]["side"] == obs.get("side_to_move"):
					_ov_rect_outline(ov, rn.position, 68, Color(1, 1, 1, 0.55))
			else:
				l2 = "第%d回合进场" % entry
			var fs2 := 11
			var w1 := cjk_font.get_string_size(l1, HORIZONTAL_ALIGNMENT_LEFT, -1, fs2).x
			ov.draw_string(cjk_font, rn.position + Vector2(-w1 / 2.0, 42), l1,
				HORIZONTAL_ALIGNMENT_LEFT, -1, fs2, Color(0.95, 0.95, 0.9))
			var w2 := cjk_font.get_string_size(l2, HORIZONTAL_ALIGNMENT_LEFT, -1, fs2).x
			ov.draw_string(cjk_font, rn.position + Vector2(-w2 / 2.0, 56), l2,
				HORIZONTAL_ALIGNMENT_LEFT, -1, fs2, col2)


func _ov_rect_outline(ov: Node2D, c: Vector2, size: float, color: Color) -> void:
	var r := Rect2(c - Vector2(size / 2, size / 2), Vector2(size, size))
	ov.draw_rect(r, color, false, 2.0)


func _ck(cell) -> String:
	return "%d,%d" % [int(cell[0]), int(cell[1])]


func _unck(key: String) -> Array:
	var p := key.split(",")
	return [int(p[0]), int(p[1])]


func _ov_hex(ov: Node2D, cell: Array, color: Color) -> void:
	ov.draw_colored_polygon(_hex_points(cell), color)


func _ov_hex_outline(ov: Node2D, cell: Array, color: Color, width: float) -> void:
	var pts := _hex_points(cell)
	pts.append(pts[0])
	ov.draw_polyline(pts, color, width)


func _refresh_panel() -> void:
	var side: String = obs.get("side_to_move", "JP")
	side_label.text = ("日军行动" if side == "JP" else "明军行动")
	side_label.add_theme_color_override("font_color",
		Color(0.85, 0.2, 0.2) if side == "JP" else Color(0.9, 0.75, 0.2))
	var weather: String = "晴" if obs.get("weather") == "clear" else "暴雨"
	phase_label.text = "回合 %d/8 · %s · 战意轨 %d · %s" % [
		obs.get("turn", 1), weather, obs.get("morale", 5),
		_phase_name(obs.get("phase", ""))]
	info_label.text = _phase_hint()
	for c in action_box.get_children():
		c.queue_free()
	var legal: Array = obs.get("legal", [])
	if obs.get("phase") == "gameover":
		var l := Label.new()
		l.text = "对局结束：%s 胜（%s）" % [
			"日军" if obs.get("winner") == "JP" else "明军", obs.get("win_reason", "")]
		action_box.add_child(l)
		return
	match obs.get("phase"):
		"setup":
			_add_button("立花统虎放小丸山(1,2)", {"kind": "setup", "cell": [1, 2]})
			_add_button("立花统虎放小丸山(1,3)", {"kind": "setup", "cell": [1, 3]})
		"bombard":
			_add_button("跳过炮击", {"kind": "bombard_skip"})
			info_label.text = "车营炮击：点击日军列阵棋子翻面（剩 %d 次）" % obs.get("bombard_shots", 0)
		"combat":
			for a in legal:
				if a["choice"] == "flip":
					_add_button("翻面（列阵→散乱）", a)
				elif a["choice"] == "eliminate":
					_add_button("阵亡移出", a)
			var dname := _uname(last_combat.get("defender", ""))
			var n_ret := 0
			for a in legal:
				if a.get("choice") == "retreat":
					n_ret += 1
			var rtxt2 := "；撤退点橙格（士气-1，限%s侧3邻格）" % ("左" if obs.get("side_to_move") == "JP" else "右") \
				if n_ret > 0 else ("；暴雨禁止撤退" if obs.get("weather") == "rain" else "；无路可退")
			info_label.text = "%s 战败（总攻%d+骰%d vs 防%d）：翻面/阵亡%s" % [
				dname, last_combat.get("total", 0), last_combat.get("die", 0),
				last_combat.get("defense", 0), rtxt2]
		"advance":
			var uid2: String = obs["advance_queue"][0] if obs["advance_queue"].size() > 0 else ""
			_add_button("跳过进占", {"kind": "advance_skip", "unit": uid2})
			info_label.text = "进占：%s 可进入守方原格（点击高亮格）" % _uname(uid2)
		"act":
			if selected_unit == "":
				_add_button("放弃行动（让过）", {"kind": "pass"})
				info_label.text = "点击己方未行动棋子选择行动；候场区绿框棋子可点选进场"
			else:
				_build_unit_actions(legal)


func _build_unit_actions(legal: Array) -> void:
	var u: Dictionary = obs["units"][selected_unit]
	var offboard: bool = u["status"] == "offboard"
	if offboard:
		var single: bool = static_data.get("terrain", {}).get("entry", {}).get(u["side"], []).size() == 1
		var anchor_txt := ("唯一入场点已自动选定" if single else "先点棋盘绿格选定入场点（上/下两条线任选）") if entry_anchor.is_empty() \
			else "入场点 %s(0步)已选定：走1-2格入场%s" % [_cell_name(entry_anchor), "" if single else "，再点绿格换线"]
		info_label.text = "已选候场：%s 攻%d/防%d ｜ %s" % [
			_uname(selected_unit), u["atk"], u["def"], anchor_txt]
	else:
		info_label.text = "已选：%s（%s） 攻%d/防%d" % [
			_uname(selected_unit), "列阵" if u["face"] == "formed" else "散乱", u["atk"], u["def"]]
	_add_button("取消选择", null)
	var seen_btn := {}
	for a in legal:
		if a.get("unit") != selected_unit:
			continue
		if offboard and (a["kind"] == "move" or a["kind"] == "move_attack") \
				and (entry_anchor.is_empty() or not _anchor_ok(a["path"])):
			continue
		match a["kind"]:
			"wait":
				_add_button("待命（本回合不进场，以后仍可进）" if offboard else "待命", a)
			"rally":
				_add_button("重整（掷2骰<=防御）", a)
			"attack":
				_add_button("攻击 %s" % _uname(a["target"]), a)
			"move":
				var mtxt: String
				if offboard:
					var hd := _entry_head_for(a["path"])
					var hp := (_cell_name(hd) + "→") if not hd.is_empty() else ""
					mtxt = "进场 %s%s（%d步）" % [hp, _path_str(a["path"]), a["path"].size()]
				else:
					mtxt = "移动到 %s" % _cell_name(a["path"][-1])
				if seen_btn.has(mtxt):
					continue
				seen_btn[mtxt] = true
				_add_button(mtxt, a)
			"move_attack":
				var atxt: String
				if offboard:
					var hd2 := _entry_head_for(a["path"])
					var hp2 := (_cell_name(hd2) + "→") if not hd2.is_empty() else ""
					atxt = "进场 %s%s 攻击%s" % [hp2, _path_str(a["path"]), _uname(a["target"])]
				else:
					# 带完整路径：同落点不同路线（奔袭）各保留一个按钮供选择
					atxt = "移动 %s 攻击 %s" % [_path_str(a["path"]), _uname(a["target"])]
				var akey := atxt + "|" + _path_str(a["path"])
				if seen_btn.has(akey):
					continue
				seen_btn[akey] = true
				_add_button(atxt, a)


func _auto_anchor() -> void:
	# 只有一条进场线的阵营（明军）拿起候场棋子时自动选定入场点，无需先点绿格
	var em: Dictionary = static_data.get("terrain", {}).get("entry", {})
	var heads: Array = em.get(obs["units"][selected_unit]["side"], [])
	if heads.size() == 1:
		entry_anchor = heads[0].duplicate()


func _trail_push(c: Array) -> void:
	# 火焰纹章式增量游标路径：
	# 1) 回到起点 -> 清空轨迹（可原地攻击或重新画线）
	# 2) 回到轨迹已有格 -> 回退裁切并合并
	# 3) 与末端相邻且未超 2 步 -> 直接追加
	# 4) 超步数或跨格跳跃，但目标格在合法移动可达范围内 -> 自动用最短合法路径替换并合并
	if c.is_empty() or selected_unit == "" or not obs.get("units", {}).has(selected_unit):
		return
	var u: Dictionary = obs["units"][selected_unit]
	var off: bool = u["status"] == "offboard"
	var occ := _unit_at(c)
	# 敌军格不污染移动轨迹（悬停敌军时直接沿当前 mouse_trail 预览攻击箭头）
	if occ != "" and obs["units"][occ]["side"] != u["side"]:
		return
	var k := _ck(c)
	# 回到起点：清空轨迹
	if off and _is_entry_head(c):
		mouse_trail = []
		return
	if not off and u["cell"] != null and k == _ck(u["cell"]):
		mouse_trail = []
		return
	# 回退裁切：回到已有轨迹任意格（含尾格），截断其后路径
	for i in range(mouse_trail.size()):
		if _ck(mouse_trail[i]) == k:
			mouse_trail = mouse_trail.slice(0, i + 1)
			return
	var prev: Array
	if mouse_trail.size() > 0:
		prev = mouse_trail[-1]
	elif off:
		if entry_anchor.is_empty():
			return
		prev = entry_anchor
	else:
		prev = u["cell"] if u["cell"] != null else []
	if prev.is_empty():
		return
	var adj := false
	for nb in _hex_neighbors(prev):
		if _ck(nb) == k:
			adj = true
			break
	if adj and mouse_trail.size() < 2:
		mouse_trail.append(c.duplicate())
		return
	# 超步数或跨格跳跃：查当前合法移动动作，若目标格可达则取最短合法路径替换
	var legal: Array = obs.get("legal", [])
	var best_p: Array = []
	for a in _sel_move_actions(legal):
		if a["kind"] == "move" and not a["path"].is_empty() and _ck(a["path"][-1]) == k:
			if best_p.is_empty() or a["path"].size() < best_p.size():
				best_p = a["path"]
	if not best_p.is_empty():
		mouse_trail = []
		for pc in best_p:
			mouse_trail.append(pc.duplicate())


func _resolve_attack_preview(target_uid: String, legal: Array) -> Dictionary:
	# 按火焰纹章式逻辑决定点击敌军 target_uid 时的动作：
	# - 若当前有 mouse_trail 且存在匹配轨迹的 move_attack，则优先沿轨迹移动并攻击（支持「走1步再打身边敌军」！）
	# - 若无轨迹（或轨迹无法攻击该目标），则优先原地 attack，其次最短 move_attack
	var ma := []
	var stationary := {}
	for a in legal:
		if a.get("unit") != selected_unit or a.get("target") != target_uid:
			continue
		if a["kind"] == "attack":
			stationary = a
	for a in _sel_move_actions(legal):
		if a["kind"] == "move_attack" and a.get("target") == target_uid:
			ma.append(a)
	if mouse_trail.size() > 0 and not ma.is_empty():
		var sel := {}
		for a in ma:
			if _ck(a["path"][-1]) != _ck(mouse_trail[-1]):
				continue
			if sel.is_empty():
				sel = a
			if a["path"].size() == mouse_trail.size():
				var all_eq := true
				for ti in range(mouse_trail.size()):
					if _ck(a["path"][ti]) != _ck(mouse_trail[ti]):
						all_eq = false
						break
				if all_eq:
					return a
		if not sel.is_empty():
			return sel
	if not stationary.is_empty():
		return stationary
	if not ma.is_empty():
		ma.sort_custom(func(x, y): return x["path"].size() < y["path"].size())
		return ma[0]
	return {}


func _trail_reset() -> void:
	mouse_trail = []


func _atk_rank(a: Dictionary) -> int:
	# 攻击动作优先级：就地攻击0 > 走1步打1 > 走2步奔袭2
	if a["kind"] == "attack":
		return 0
	return a["path"].size()


func _path_str(path: Array) -> String:
	var parts := []
	for p in path:
		parts.append(_cell_name(p))
	return "→".join(parts)


func _add_button(text: String, action) -> void:
	var b := Button.new()
	b.text = text
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	if action == null:
		b.pressed.connect(func(): selected_unit = ""; entry_anchor = []; _trail_reset(); _refresh())
	else:
		b.pressed.connect(func(): _send({"cmd": "act", "action": action}))
	action_box.add_child(b)


func _input(event: InputEvent) -> void:
	# 悬停格跟踪（鼠标移动）
	if event is InputEventMouseMotion:
		if event.position.x < PANEL_X:
			var hc := _screen_to_cell(event.position)
			if _ck_safe(hc) != _ck_safe(hover_cell):
				hover_cell = hc
				_trail_push(hc)
		elif not hover_cell.is_empty():
			hover_cell = []
		return
	# ESC / 右键：取消拿起
	if event is InputEventKey and event.pressed and event.keycode == KEY_ESCAPE:
		if selected_unit != "":
			selected_unit = ""
			entry_anchor = []
			_trail_reset()
			_refresh()
		return
	if not (event is InputEventMouseButton and event.pressed):
		return
	if event.position.x >= PANEL_X:
		return
	if event.button_index == MOUSE_BUTTON_RIGHT:
		if selected_unit != "":
			selected_unit = ""
			entry_anchor = []
			_trail_reset()
			_refresh()
		return
	if event.button_index != MOUSE_BUTTON_LEFT:
		return
	var legal: Array = obs.get("legal", [])
	var phase: String = obs.get("phase", "")
	# 候场区点击（棋盘下方）：行动阶段拿起/放下可进场的候场棋子
	if event.position.y > 790 and phase == "act":
		for uid in reserve_nodes.keys():
			var rn: Sprite2D = reserve_nodes[uid]
			if not rn.visible:
				continue
			if absf(event.position.x - rn.position.x) > 34 \
					or absf(event.position.y - rn.position.y) > 44:
				continue
			var ru: Dictionary = obs["units"][uid]
			if ru["status"] != "offboard":
				continue
			if uid == selected_unit:
				selected_unit = ""
				entry_anchor = []
				_trail_reset()
				_refresh()
				return
			var pickable := false
			for a in legal:
				if a.get("unit") == uid and a["kind"] == "wait":
					pickable = true
			if pickable:
				selected_unit = uid
				entry_anchor = []
				_auto_anchor()
				_trail_reset()
				_refresh()
			elif ru["side"] != obs.get("side_to_move"):
				_flash("刚才是对方行动，现在轮到%s：双方轮流各激活1个单位，请拿%s棋子（或右侧让过）" % [
					"日军" if obs.get("side_to_move") == "JP" else "明军",
					"日军" if obs.get("side_to_move") == "JP" else "明军"])
			elif ru.get("entry", 99) > obs.get("turn", 1):
				_flash("%s 第%d回合才能进场" % [_uname(uid), int(ru.get("entry", 0))])
			else:
				_flash("%s 本回合已行动或无法进场" % _uname(uid))
			return
	var cell := _screen_to_cell(event.position)
	if cell.is_empty():
		# 点空白=取消拿起
		if selected_unit != "":
			selected_unit = ""
			entry_anchor = []
			_trail_reset()
			_refresh()
		return
	var ck := _ck(cell)
	# ---- 各相位的目标格点击 ----
	if phase == "setup":
		for a in legal:
			if a["kind"] == "setup" and _ck(a["cell"]) == ck:
				_send({"cmd": "act", "action": a})
				return
		_flash("初始布置只能点绿色高亮的小丸山格")
		return
	elif phase == "combat":
		for a in legal:
			if a.get("choice") == "retreat" and _ck(a["cell"]) == ck:
				_send({"cmd": "act", "action": a})
				return
		_flash("撤退只能点橙格；翻面/阵亡用右侧按钮（雨天禁止撤退）")
		return
	elif phase == "advance":
		for a in legal:
			if a["kind"] == "advance" and _ck(a["cell"]) == ck:
				_send({"cmd": "act", "action": a})
				return
		_flash("进占只能点绿格（守方原格），或右侧跳过")
		return
	elif phase == "bombard":
		var t := _unit_at(cell)
		if t != "":
			for a in legal:
				if a["kind"] == "bombard" and a["target"] == t:
					_send({"cmd": "act", "action": a})
					return
		_flash("炮击只能点日军列阵(米白边)棋子，或右侧跳过")
		return
	elif phase == "act":
		var clicked_unit := _unit_at(cell)
		# 候场进场：点进场线首格=锁定；若已锁定且该首格本身允许停留（场内首格如 (2,0)），再点一次直接落子停留
		if selected_unit != "" and obs["units"][selected_unit]["status"] == "offboard" \
				and _is_entry_head(cell):
			if not entry_anchor.is_empty() and _ck(entry_anchor) == ck:
				for a in _sel_move_actions(legal):
					if a["kind"] == "move" and a["path"].size() == 1 and _ck(a["path"][0]) == ck:
						_send({"cmd": "act", "action": a})
						return
				entry_anchor = []
				_flash("已解锁：两条进场线都可选")
			else:
				entry_anchor = cell.duplicate()
				var in_board := int(cell[0]) >= 0 and int(cell[0]) < rows and int(cell[1]) >= 0 and int(cell[1]) < cols
				var extra := "，或再点本格直接停留" if in_board else ""
				_flash("已选定入场点 %s：从这格出发走1-2格（这格不计步）%s" % [_cell_name(cell), extra])
			_trail_reset()
			_refresh()
			return
		# 已拿起：点击红敌人=攻击（与悬停预览完全一致：有合法移动攻击轨迹则沿轨迹走过去打，否则原地攻击/最短路攻击）
		if selected_unit != "" and clicked_unit != "" \
				and obs["units"][clicked_unit]["side"] != obs.get("side_to_move"):
			var chosen_atk := _resolve_attack_preview(clicked_unit, legal)
			if not chosen_atk.is_empty():
				_send({"cmd": "act", "action": chosen_atk})
				return
			if _is_feared(selected_unit):
				_flash("%s 当前处于【畏战】状态（日军战意=%d 等于动摇值），本回合只能点右侧「待命」" % [
					_uname(selected_unit), int(obs.get("morale", 0))])
			elif obs["units"][selected_unit]["status"] == "offboard" and entry_anchor.is_empty():
				_flash("先点绿格选定入场点，再从那里走过去攻击")
			else:
				_flash("该敌人不在 %s 的攻击范围内（含移动并攻击）" % _uname(selected_unit))
			return
		# 已拿起：点击蓝空格=纯移动（攻击一律点红敌人）
		if selected_unit != "" and clicked_unit == "":
			var moves := []
			for a in _sel_move_actions(legal):
				if a["kind"] == "move" and _ck(a["path"][-1]) == ck:
					moves.append(a)
			if not moves.is_empty():
				var selm: Dictionary = moves[0]
				if mouse_trail.size() > 0:
					# 优先整条轨迹完全一致的路线（途经格地形按实际路线结算），其次末端一致
					var endm := {}
					for a in moves:
						if _ck(a["path"][-1]) != _ck(mouse_trail[-1]):
							continue
						if endm.is_empty():
							endm = a
						if a["path"].size() == mouse_trail.size():
							var all_eq := true
							for ti in range(mouse_trail.size()):
								if _ck(a["path"][ti]) != _ck(mouse_trail[ti]):
									all_eq = false
									break
							if all_eq:
								endm = a
								break
					if not endm.is_empty():
						selm = endm
				_send({"cmd": "act", "action": selm})
				return
			if obs["units"][selected_unit]["status"] == "offboard":
				if not entry_anchor.is_empty():
					_flash("该格从已锁定的进场线 %s 走不到（1-2格）；再点绿格可换线/解锁" % _cell_name(entry_anchor))
				else:
					_flash("先点绿格选定入场点（日军上/下两条线任选），选定后才显示可走落点；右键取消")
			else:
				_flash("该格不是合法落点：移动点蓝格，攻击点红敌人（可先划轨迹选路线）")
			return
		# 候场棋子拿起后点自己原格（非进场线格）=放下
		if selected_unit != "" and clicked_unit == selected_unit \
				and obs["units"][selected_unit]["status"] == "offboard":
			selected_unit = ""
			entry_anchor = []
			_trail_reset()
			_refresh()
			return
		# 点击己方未行动棋子=拿起（可切换）；点已拿起棋子=放下
		if clicked_unit != "" and obs["units"][clicked_unit]["side"] == obs.get("side_to_move") \
				and not obs["units"][clicked_unit]["activated"]:
			selected_unit = "" if clicked_unit == selected_unit else clicked_unit
			entry_anchor = []
			if selected_unit != "" and obs["units"][selected_unit]["status"] == "offboard":
				_auto_anchor()
			_trail_reset()
			_refresh()
			return
		# 点其他位置=取消拿起
		if selected_unit != "":
			selected_unit = ""
			entry_anchor = []
			_trail_reset()
			_refresh()
			return
		if clicked_unit != "":
			var cu: Dictionary = obs["units"][clicked_unit]
			if cu["side"] != obs.get("side_to_move"):
				_flash("现在是%s行动，只能拿己方棋子" % ("日军" if obs.get("side_to_move") == "JP" else "明军"))
			elif cu["activated"]:
				_flash("%s 本回合已行动" % _uname(clicked_unit))
			else:
				_flash("该棋子当前无可用行动（可能受畏战限制）")


func _ck_safe(cell: Array) -> String:
	return "" if cell.is_empty() else _ck(cell)


func _is_entry_head(cell: Array) -> bool:
	if selected_unit == "" or not obs.get("units", {}).has(selected_unit):
		return false
	var u: Dictionary = obs["units"][selected_unit]
	if u["status"] != "offboard":
		return false
	var em: Dictionary = static_data.get("terrain", {}).get("entry", {})
	for c in em.get(u["side"], []):
		if _ck(c) == _ck(cell):
			return true
	return false


func _sel_move_actions(legal: Array) -> Array:
	# 选中单位的移动/移动攻击动作；候场单位按锁定的进场线首格过滤
	var out := []
	if selected_unit == "" or not obs.get("units", {}).has(selected_unit):
		return out
	var off: bool = obs["units"][selected_unit]["status"] == "offboard"
	for a in legal:
		if a.get("unit") != selected_unit:
			continue
		if a["kind"] != "move" and a["kind"] != "move_attack":
			continue
		var p: Array = a.get("path", [])
		if p.is_empty():
			continue
		if off and (entry_anchor.is_empty() or not _anchor_ok(p)):
			continue
		out.append(a)
	return out


func _hex_neighbors(cell: Array) -> Array:
	# odd-r 偏移六角邻格（与 _cell_center 几何一致：奇数行 row 1/3/5 右偏半格）
	var r: int = int(cell[0])
	var c: int = int(cell[1])
	if r % 2 == 0:
		return [[r - 1, c - 1], [r - 1, c], [r, c - 1], [r, c + 1], [r + 1, c - 1], [r + 1, c]]
	return [[r - 1, c], [r - 1, c + 1], [r, c - 1], [r, c + 1], [r + 1, c], [r + 1, c + 1]]


func _anchor_ok(path: Array) -> bool:
	# 锁定进场线后：路径第一步须落在首格本身（场内首格允许停留）或其相邻格，且首格不被敌军占用
	if entry_anchor.is_empty():
		return true
	var occ := _unit_at(entry_anchor)
	if occ != "" and obs["units"][occ]["side"] != obs.get("side_to_move"):
		return false
	if _ck(path[0]) == _ck(entry_anchor):
		return true
	for nb in _hex_neighbors(entry_anchor):
		if _ck(nb) == _ck(path[0]):
			return true
	return false


func _entry_head_for(path: Array) -> Array:
	# 推断该路径的进场线首格（隐式起点，0步）：锁定优先，否则取首个兼容首格
	if not entry_anchor.is_empty():
		return entry_anchor
	if selected_unit == "" or not obs.get("units", {}).has(selected_unit):
		return []
	var em: Dictionary = static_data.get("terrain", {}).get("entry", {})
	var side: String = obs["units"][selected_unit]["side"]
	for c in em.get(side, []):
		var occ := _unit_at(c)
		if occ != "" and obs["units"][occ]["side"] != side:
			continue
		if _ck(c) == _ck(path[0]):
			return c
		for nb in _hex_neighbors(c):
			if _ck(nb) == _ck(path[0]):
				return c
	return []


func _unit_at(cell: Array) -> String:
	# 注意：GDScript 的 Array == 是引用比较，且 JSON 数字是 float，
	# 必须转成规范化字符串键比较，否则点击永远匹配不上。
	var ck := _ck(cell)
	for uid in obs.get("units", {}).keys():
		var u: Dictionary = obs["units"][uid]
		if u["status"] == "onboard" and u["cell"] != null and _ck(u["cell"]) == ck:
			return uid
	return ""


func _draw() -> void:
	if map_tex:
		draw_texture_rect(map_tex, Rect2(board_origin, Vector2(2520, 1648) * board_scale), false)
	if pixel_fn_ok and static_data.has("terrain"):
		_draw_terrain_layers()


func _set_overlay_flag(key: String, on: bool) -> void:
	match key:
		"grid": ov_grid = on
		"hills": ov_hills = on
		"streams": ov_streams = on
		"bridges": ov_bridges = on
		"star": ov_star = on
		"entry": ov_entry = on
	queue_redraw()
	if overlay_node:
		overlay_node.queue_redraw()


func _on_toggle_all_overlays() -> void:
	var any_off := not (ov_grid and ov_hills and ov_streams and ov_bridges and ov_star and ov_entry)
	for k in ov_checks.keys():
		(ov_checks[k] as CheckBox).button_pressed = any_off


func _hex_dist(a: Array, b: Array) -> int:
	var ar := int(a[0])
	var ac := int(a[1])
	var br := int(b[0])
	var bc := int(b[1])
	var aq: int = ac - int((ar - (ar & 1)) / 2)
	var bq: int = bc - int((br - (br & 1)) / 2)
	var dq: int = aq - bq
	var dr: int = ar - br
	return int((abs(dq) + abs(dr) + abs(dq + dr)) / 2)


func _shared_hex_edge(a: Array, b: Array) -> PackedVector2Array:
	# 返回两相邻六角格的共享边两端点（屏幕坐标）；不相邻返回空数组
	if _hex_dist(a, b) != 1:
		return PackedVector2Array()
	var pts_a := _hex_points(a)
	var cb := _board_to_screen(_cell_center(b))
	var thresh := hex_size * board_scale * 1.15
	var shared := PackedVector2Array()
	for p in pts_a:
		if p.distance_to(cb) <= thresh:
			shared.append(p)
	return shared


func _draw_badge(pos: Vector2, text: String, col: Color, fs: int = 12) -> void:
	if cjk_font == null:
		return
	var tw := cjk_font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x
	var p := pos + Vector2(-tw / 2.0, fs * 0.35)
	draw_rect(Rect2(p + Vector2(-4, -fs + 1), Vector2(tw + 8, fs + 4)), Color(0, 0, 0, 0.72))
	draw_string(cjk_font, p, text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, col)


func _draw_terrain_layers() -> void:
	var ter: Dictionary = static_data.get("terrain", {})
	# 1. 山丘叠层
	if ov_hills and ter.has("hills"):
		var hills: Dictionary = ter["hills"]
		for gname in hills.keys():
			for cell in hills[gname]:
				var pts := _hex_points(cell)
				draw_colored_polygon(pts, Color(0.62, 0.38, 0.12, 0.38))
				var out := pts.duplicate()
				out.append(pts[0])
				draw_polyline(out, Color(0.98, 0.68, 0.22, 0.92), 2.5)
				var ctr := _board_to_screen(_cell_center(cell))
				_draw_badge(ctr + Vector2(0, hex_size * 0.35 * board_scale),
					str(gname), Color(1.0, 0.82, 0.4), 11)
	# 2. 黄星 / 胜利区叠层（本体+周边6格=-1区；距离2=+1边界）
	if ov_star and ter.has("star"):
		var star: Array = ter["star"]
		for r in range(rows):
			for c in range(cols):
				var cell := [r, c]
				var d := _hex_dist(star, cell)
				if d == 2:
					var pts2 := _hex_points(cell)
					draw_colored_polygon(pts2, Color(0.9, 0.9, 0.2, 0.09))
					var out2 := pts2.duplicate()
					out2.append(pts2[0])
					draw_polyline(out2, Color(0.9, 0.9, 0.3, 0.5), 1.6)
				elif d == 1:
					var pts1 := _hex_points(cell)
					draw_colored_polygon(pts1, Color(1.0, 0.85, 0.1, 0.24))
					var out1 := pts1.duplicate()
					out1.append(pts1[0])
					draw_polyline(out1, Color(1.0, 0.88, 0.2, 0.85), 2.4)
				elif d == 0:
					var pts0 := _hex_points(cell)
					draw_colored_polygon(pts0, Color(1.0, 0.92, 0.15, 0.36))
					var out0 := pts0.duplicate()
					out0.append(pts0[0])
					draw_polyline(out0, Color(1.0, 0.98, 0.3, 1.0), 3.5)
					_draw_badge(_board_to_screen(_cell_center(cell)),
						"★黄星", Color(1.0, 0.95, 0.3), 13)
	# 3. 入场点叠层
	if ov_entry and ter.has("entry"):
		var entry: Dictionary = ter["entry"]
		for cell in entry.get("JP", []):
			var pts := _hex_points(cell)
			draw_colored_polygon(pts, Color(0.95, 0.2, 0.2, 0.34))
			var out := pts.duplicate()
			out.append(pts[0])
			draw_polyline(out, Color(1.0, 0.32, 0.32, 0.98), 3.5)
			_draw_badge(_board_to_screen(_cell_center(cell)) + Vector2(0, hex_size * 0.25 * board_scale),
				"日入场", Color(1.0, 0.55, 0.5), 12)
		for cell in entry.get("MING", []):
			var pts := _hex_points(cell)
			draw_colored_polygon(pts, Color(1.0, 0.82, 0.15, 0.34))
			var out := pts.duplicate()
			out.append(pts[0])
			draw_polyline(out, Color(1.0, 0.9, 0.25, 0.98), 3.5)
			_draw_badge(_board_to_screen(_cell_center(cell)) + Vector2(0, hex_size * 0.25 * board_scale),
				"明入场", Color(1.0, 0.92, 0.45), 12)
	# 4. 网格线叠层
	if ov_grid:
		for r in range(rows):
			for c in range(cols):
				var pts := _hex_points([r, c])
				pts.append(pts[0])
				draw_polyline(pts, Color(1.0, 1.0, 1.0, 0.45), 1.3)
	# 5. 溪流格边叠层
	if ov_streams and ter.has("stream_edges"):
		for pair in ter["stream_edges"]:
			var a: Array = pair[0]
			var b: Array = pair[1]
			var edge := _shared_hex_edge(a, b)
			if edge.size() == 2:
				draw_line(edge[0], edge[1], Color(0.0, 0.18, 0.35, 0.85), 8.5, true)
				draw_line(edge[0], edge[1], Color(0.15, 0.85, 1.0, 0.98), 4.5, true)
			else:
				# 非相邻误配：画红线警示
				draw_line(_board_to_screen(_cell_center(a)),
					_board_to_screen(_cell_center(b)), Color(1.0, 0.15, 0.15, 0.95), 4.0, true)
	# 6. 石桥格边叠层
	if ov_bridges and ter.has("bridge_edges"):
		for pair in ter["bridge_edges"]:
			var a: Array = pair[0]
			var b: Array = pair[1]
			var edge := _shared_hex_edge(a, b)
			if edge.size() == 2:
				var p1 := edge[0]
				var p2 := edge[1]
				var mid := (p1 + p2) * 0.5
				var normal := (p2 - p1).orthogonal().normalized() * 11.0
				draw_line(p1, p2, Color(0.35, 0.18, 0.0, 0.9), 11.0, true)
				draw_line(p1, p2, Color(1.0, 0.78, 0.15, 1.0), 6.0, true)
				draw_line(mid - normal, mid + normal, Color(1.0, 0.95, 0.65, 1.0), 3.5, true)
				_draw_badge(mid, "石桥", Color(1.0, 0.9, 0.35), 11)
			else:
				draw_line(_board_to_screen(_cell_center(a)),
					_board_to_screen(_cell_center(b)), Color(1.0, 0.15, 0.15, 0.95), 4.0, true)


func _hex_points(cell: Array) -> PackedVector2Array:
	var c := _board_to_screen(_cell_center(cell))
	var pts := PackedVector2Array()
	for i in range(6):
		var ang := deg_to_rad(60 * i - 30)
		pts.append(c + Vector2(cos(ang), sin(ang)) * hex_size * board_scale)
	return pts


func _uname(uid: String) -> String:
	if uid == "" or not static_data.has("units"):
		return uid
	return static_data["units"][uid]["name"]


func _is_feared(uid: String) -> bool:
	if uid == "" or not static_data.get("units", {}).has(uid):
		return false
	var spec: Dictionary = static_data["units"][uid]
	if spec.get("side") != "JP":
		return false
	var m: int = int(obs.get("morale", 5))
	var sh = spec.get("shake")
	return (m == 2 or m == 3) and sh != null and int(sh) == m


func _cell_name(cell: Array) -> String:
	return "(%d,%d)" % [cell[0], cell[1]]


func _phase_name(p: String) -> String:
	match p:
		"setup": return "初始布置"
		"bombard": return "车营炮击"
		"act": return "行动阶段"
		"combat": return "战斗结算"
		"advance": return "进占"
		"gameover": return "结束"
	return p


func _phase_hint() -> String:
	match obs.get("phase"):
		"setup": return "点击绿色高亮格，选择立花统虎的初始位置（小丸山两格之一）"
		"act": return "点击己方棋子拿起 → 蓝格=移动，红敌人=攻击（划轨迹选路线）；右键取消"
	return ""


func _event_text(e: Dictionary) -> String:
	var k: String = e.get("kind", "")
	match k:
		"combat":
			return "战斗：%s→%s 总攻%d 骰%d %s" % [
				_uname(e.get("attacker", "")), _uname(e.get("defender", "")),
				e.get("total", 0), e.get("die", 0),
				"攻方胜" if e.get("attacker_win") else "守方胜"]
		"morale":
			return "战意轨 → %d（%s）" % [e.get("value", 0), e.get("reason", "")]
		"rally":
			return "重整 %s：骰%s %s" % [_uname(e.get("unit", "")),
				str(e.get("dice", [])), "成功" if e.get("success") else "失败"]
		"eliminate":
			return "%s 阵亡" % _uname(e.get("unit", ""))
		"flip":
			return "%s 翻面" % _uname(e.get("unit", ""))
		"weather":
			return "回合%d 天气：%s" % [e.get("turn", 0), "暴雨" if e.get("weather") == "rain" else "晴"]
		"game_over":
			return "对局结束：%s 胜" % ("日军" if e.get("winner") == "JP" else "明军")
		"pass":
			return "%s 让过" % ("日军" if e.get("side") == "JP" else "明军")
		"setup":
			return "布置：立花统虎 → %s" % _cell_name(e.get("cell", [0, 0]))
		"enter":
			return "进场：%s 从进场线进入 %s" % [_uname(e.get("unit", "")), _cell_name(e.get("cell", [0, 0]))]
		"move":
			var mp: Array = e.get("path", [])
			return "移动：%s → %s" % [_uname(e.get("unit", "")),
				_cell_name(mp[-1]) if not mp.is_empty() else "?"]
		"wait":
			return "待命：%s" % _uname(e.get("unit", ""))
		"advance":
			return "进占：%s → %s" % [_uname(e.get("unit", "")), _cell_name(e.get("cell", [0, 0]))]
		"advance_skip":
			if e.get("reason") == "cell_occupied":
				return "进占跳过：%s（格已被占，自动）" % _uname(e.get("unit", ""))
			return "进占放弃：%s" % _uname(e.get("unit", ""))
		"turn":
			var tn: int = e.get("turn", 0)
			var names := []
			if static_data.has("units"):
				for uid in static_data["unit_ids"]:
					if static_data["units"][uid]["entry"] == tn \
							and obs["units"][uid]["status"] == "offboard":
						names.append(static_data["units"][uid]["name"])
			if names.is_empty():
				return "—— 回合 %d ——" % tn
			return "—— 回合 %d —— 本回合进场：%s" % [tn, "、".join(names)]
		"reinforce":
			var names := []
			for u in e.get("units", []):
				names.append(_uname(u))
			return "增援待进场：%s" % "、".join(names)
		"action_phase":
			return "行动开始：%s先手" % ("日军" if e.get("first") == "JP" else "明军")
		"bombard_roll":
			return "车营炮击：骰%d → %d次" % [e.get("die", 0), e.get("shots", 0)]
		"bombard":
			return "炮击翻面：%s" % _uname(e.get("target", ""))
		"end_phase", "game_start":
			return ""
	return k


func _push_log(text: String) -> void:
	if text == "":
		return
	log_lines.append(text)
	if log_lines.size() > 200:
		log_lines.pop_front()
	log_label.text = "\n".join(log_lines)


func _on_new_game() -> void:
	new_game_dialog.popup_centered(Vector2i(360, 180))


func _on_save() -> void:
	_send({"cmd": "serialize"})


func _on_load() -> void:
	if not FileAccess.file_exists("user://save.json"):
		_push_log("无存档")
		return
	var f := FileAccess.open("user://save.json", FileAccess.READ)
	var st = JSON.parse_string(f.get_as_text())
	if st:
		_send({"cmd": "load", "state": st})


func _notification(what: int) -> void:
	if web_mode:
		return
	if what == NOTIFICATION_WM_CLOSE_REQUEST or what == NOTIFICATION_PREDELETE:
		if connected:
			_send({"cmd": "quit"})
		if pid > 0:
			OS.kill(pid)
			pid = -1
		if port > 0:
			# shell 包装启动时 pid 是 zsh，python 子进程按端口特征清理
			OS.create_process("/bin/zsh", ["-c",
				"pkill -f 'core/server.py --port %d' 2>/dev/null" % port])


const HELP_TEXT := """[b]碧蹄馆 · 规则摘要[/b]
8回合，每回合：天气→增援→行动→结束。
[b]行动[/b]：移动(<=2格)/移动并攻击(1格；骑兵晴天可2格奔袭)/攻击(相邻)/重整/待命。每单位每回合激活一次。
[b]进场[/b]：增援只是把棋子摆到候场区；入场=行动阶段拿起候场棋子做一次正常移动（从进场线首格走1-2格入战场）。日军两条进场线（左上/左下），明军右侧高阳。未进场的棋子以后回合仍可进场。
[b]地形[/b]：列阵上山翻面；散乱上山士气-1；山→山无效果。穿溪攻击-1（石桥无视）。
[b]战斗[/b]：总攻=战斗力+侧翼-溪流；山上攻山下掷2取大，山下攻山上取小，其余1骰；总攻+骰>=守防则攻方胜。
[b]败方[/b]：翻面/撤退(-1士气，退山再-1；雨天禁退)/散乱再翻=阵亡。攻方及侧翼友军可进占。
[b]结束阶段(勘误)[/b]：黄星周边6格有明军→日军战意-1；黄星2格内无明军→+1。
[b]胜利[/b]：战意<1或隆景/宇喜多阵亡→明军胜；战意>8或李如松阵亡→日军胜；8回合后轨<=4明军胜，>=5日军胜。
[b]勘误[/b]：初始战意=5；第一回合日军强制先手。
[b]畏战[/b]：战意2/3时，动摇值等于战意的日军单位只能待命。
[b]视觉标识[/b]：米白边=列阵面(正面)，蓝灰边=散乱面(背面)；白描边=当前可拿起的棋子；棋子压暗=本回合已行动；底部提示条始终说明现在该干什么。
[b]操作[/b]：点击己方棋子=拿起(放大上浮)→蓝格=纯移动、红敌人=攻击(就地或走过去打)。
选路线：先用鼠标依次划过要走的格子（悬停时蓝/橙线预览路线），再点蓝格/红敌人执行，按划过的路线结算地形；未划轨迹默认最短路线；右侧按钮可逐条选路线。
右键/ESC/点空白=放下取消。进场=点下方候场区绿框棋子拿起→日军先点绿格选定入场点（上/下两条线任选，0步起点），明军唯一入场点自动选定→从该点走1-2格点蓝格入场（红敌人=进场并攻击）；再点绿格换线/取消选定；撤退/进占直接点高亮格。"""