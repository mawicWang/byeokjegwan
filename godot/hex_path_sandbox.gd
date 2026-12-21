extends Node2D
## 六角格移动路径调试沙盒（火焰纹章式增量游标路径 + 回退裁切 + 最短路重算）
##
## 启动：./run_sandbox.sh
## 操作：
## - 移动鼠标：实时观察「原始鼠标轨迹（灰紫细线）」与「模拟路径（亮青粗线 / 红攻击箭头）」
## - 右键任意非起点格：循环切换 空地 → 敌军(红) → 友军(绿,可穿不可停) → 障碍(灰)
## - 左键可达格/敌军：确认执行并在右侧日志打印最终动作与路径

const ROWS := 9
const COLS := 11
const START := [4, 5]
const HEX_R := 48.0
const ORIGIN := Vector2(96.0, 96.0)
const PANEL_X := 1120.0

var cjk_font: FontFile
var max_mp := 2
var max_attack_move := 1       # 移动并攻击允许的最大移动步数（步兵=1，骑兵晴天=2）

# 地图占位：key "r,c" -> "enemy" | "friend" | "wall"
var obstacles := {}

# 预计算 Dijkstra：key -> {cost: int, parent: Array}
var reach_cost := {}
var reach_parent := {}

# 路径状态机
var sim_path: Array = [START]  # 当前模拟出的合法移动路径（始终以 START 开头）
var raw_trail: Array = [START] # 原始鼠标划过的格子轨迹（用于可视化对比）
var attack_target: Array = []  # 当前瞄准的敌军格（空=纯移动）
var hover_cell: Array = []
var last_rule := "就绪"

# UI 控件
var mp_spin: SpinBox
var atk_spin: SpinBox
var status_label: Label
var log_box: RichTextLabel
var log_lines: Array[String] = []


func _ready() -> void:
	_load_font()
	# 默认放几个测试棋子，方便一打开就能试「走一步绕位打身边敌人」与「穿友军/绕障碍」
	obstacles[_ck([4, 6])] = "enemy"   # 起点右边紧挨的敌军（测试原地打 vs 走一步再打）
	obstacles[_ck([3, 6])] = "friend"  # 友军（测试可穿越不可停留）
	obstacles[_ck([5, 4])] = "wall"    # 障碍（测试绕路最短路径）
	_build_ui()
	_recompute_dijkstra()
	_push_log("沙盒启动：起点=%s，移动力=%d，移动攻击上限=%d" % [_cstr(START), max_mp, max_attack_move])
	_push_log("提示：右键格子可切换 空地/敌军/友军/障碍；先划到 (3,5) 再指 (4,6) 可测试「走1步再攻击身边敌军」")
	queue_redraw()


func _load_font() -> void:
	var f := load("res://assets/font/cjk.ttf") as FontFile
	if f == null:
		return
	cjk_font = f
	var th := Theme.new()
	th.default_font = f
	th.default_font_size = 15
	get_tree().root.theme = th


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var panel := PanelContainer.new()
	panel.position = Vector2(PANEL_X, 0)
	panel.size = Vector2(1600 - PANEL_X, 1000)
	layer.add_child(panel)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 8)
	panel.add_child(vb)

	var title := Label.new()
	title.text = "六角格路径交互沙盒（FE 风格）"
	title.add_theme_font_size_override("font_size", 22)
	title.add_theme_color_override("font_color", Color(1.0, 0.9, 0.5))
	vb.add_child(title)

	# 预设按钮
	var hb_pre := HBoxContainer.new()
	vb.add_child(hb_pre)
	for pre in [["步兵 2/1", 2, 1], ["骑兵 2/2", 2, 2], ["中距 4/2", 4, 2], ["长距 6/3", 6, 3]]:
		var b := Button.new()
		b.text = pre[0]
		var pm: int = pre[1]
		var pa: int = pre[2]
		b.pressed.connect(func():
			mp_spin.value = pm
			atk_spin.value = pa)
		hb_pre.add_child(b)

	# 移动力 SpinBox
	var hb_mp := HBoxContainer.new()
	vb.add_child(hb_mp)
	var l_mp := Label.new()
	l_mp.text = "最大移动力 (MP): "
	hb_mp.add_child(l_mp)
	mp_spin = SpinBox.new()
	mp_spin.min_value = 1
	mp_spin.max_value = 6
	mp_spin.value = max_mp
	mp_spin.value_changed.connect(func(v: float):
		max_mp = int(v)
		_reset_path("调整移动力=%d" % max_mp)
		_recompute_dijkstra()
		queue_redraw())
	hb_mp.add_child(mp_spin)

	# 移动攻击步数上限 SpinBox
	var hb_atk := HBoxContainer.new()
	vb.add_child(hb_atk)
	var l_atk := Label.new()
	l_atk.text = "移动并攻击上限: "
	hb_atk.add_child(l_atk)
	atk_spin = SpinBox.new()
	atk_spin.min_value = 0
	atk_spin.max_value = 6
	atk_spin.value = max_attack_move
	atk_spin.value_changed.connect(func(v: float):
		max_attack_move = int(v)
		_reset_path("调整移动攻击上限=%d" % max_attack_move)
		queue_redraw())
	hb_atk.add_child(atk_spin)

	# 操作按钮
	var hb_btn := HBoxContainer.new()
	vb.add_child(hb_btn)
	var b_clr := Button.new()
	b_clr.text = "重置路径"
	b_clr.pressed.connect(func(): _reset_path("手动重置路径"); queue_redraw())
	hb_btn.add_child(b_clr)
	var b_emp := Button.new()
	b_emp.text = "清空棋子"
	b_emp.pressed.connect(func():
		obstacles.clear()
		_reset_path("清空障碍/棋子")
		_recompute_dijkstra()
		queue_redraw())
	hb_btn.add_child(b_emp)
	var b_log := Button.new()
	b_log.text = "清空日志"
	b_log.pressed.connect(func():
		log_lines.clear()
		log_box.text = "")
	hb_btn.add_child(b_log)

	# 图例说明
	var legend := Label.new()
	legend.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	legend.add_theme_font_size_override("font_size", 13)
	legend.add_theme_color_override("font_color", Color(0.8, 0.85, 0.9))
	legend.text = "交互说明：移动鼠标画路径 | 右键格切换 空地/敌军/友军/障碍 | 左键确认动作\n" + \
		"颜色：亮青粗线=模拟路径 | 灰紫细线=原始鼠标轨迹 | 红箭头=攻击目标"
	vb.add_child(legend)

	# 实时状态
	status_label = Label.new()
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	status_label.custom_minimum_size = Vector2(440, 90)
	status_label.add_theme_color_override("font_color", Color(0.6, 0.95, 1.0))
	vb.add_child(status_label)

	# 实时日志
	log_box = RichTextLabel.new()
	log_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	log_box.scroll_following = true
	log_box.add_theme_font_size_override("normal_font_size", 13)
	vb.add_child(log_box)


# ======================================================================
# odd-r 六角格几何（与正式游戏 core/bjg_core/hex.py 完全一致）
# ======================================================================
func _ck(c: Array) -> String:
	return "%d,%d" % [int(c[0]), int(c[1])]


func _cstr(c: Array) -> String:
	return "(%d,%d)" % [int(c[0]), int(c[1])]


func _pstr(p: Array) -> String:
	var parts: Array[String] = []
	for c in p:
		parts.append(_cstr(c))
	return "→".join(parts)


func _in_bounds(c: Array) -> bool:
	return c[0] >= 0 and c[0] < ROWS and c[1] >= 0 and c[1] < COLS


func _neighbors(cell: Array) -> Array:
	var r: int = cell[0]
	var c: int = cell[1]
	var offs := [[-1, -1], [-1, 0], [0, -1], [0, 1], [1, -1], [1, 0]] if r % 2 == 0 \
		else [[-1, 0], [-1, 1], [0, -1], [0, 1], [1, 0], [1, 1]]
	var out := []
	for o in offs:
		var nr: int = r + o[0]
		var nc: int = c + o[1]
		if nr >= 0 and nr < ROWS and nc >= 0 and nc < COLS:
			out.append([nr, nc])
	return out


func _is_adjacent(a: Array, b: Array) -> bool:
	for nb in _neighbors(a):
		if nb[0] == b[0] and nb[1] == b[1]:
			return true
	return false


func _cell_center(cell: Array) -> Vector2:
	var r: int = cell[0]
	var c: int = cell[1]
	var w := sqrt(3.0) * HEX_R
	var x0 := ORIGIN.x + (w * 0.5 if r % 2 == 1 else 0.0)
	return Vector2(x0 + c * w, ORIGIN.y + r * 1.5 * HEX_R)


func _hex_points(cell: Array) -> PackedVector2Array:
	var ctr := _cell_center(cell)
	var pts := PackedVector2Array()
	for i in range(6):
		var ang := deg_to_rad(60 * i - 30)
		pts.append(ctr + Vector2(cos(ang), sin(ang)) * HEX_R)
	return pts


func _screen_to_cell(pos: Vector2) -> Array:
	var best := []
	var best_d := 1e18
	for r in range(ROWS):
		for c in range(COLS):
			var d := _cell_center([r, c]).distance_to(pos)
			if d < best_d:
				best_d = d
				best = [r, c]
	return best if best_d <= HEX_R * 0.95 else []


func _can_pass(cell: Array) -> bool:
	var k := _ck(cell)
	var t: String = obstacles.get(k, "")
	return t != "enemy" and t != "wall"


func _can_stop(cell: Array) -> bool:
	if cell[0] == START[0] and cell[1] == START[1]:
		return true
	var k := _ck(cell)
	return not obstacles.has(k)


# ======================================================================
# Phase 1: Dijkstra / BFS 预计算从 START 到所有可达格的最短路径
# ======================================================================
func _recompute_dijkstra() -> void:
	reach_cost.clear()
	reach_parent.clear()
	var sk := _ck(START)
	reach_cost[sk] = 0
	reach_parent[sk] = []
	var q: Array = [START]
	while not q.is_empty():
		var cur: Array = q.pop_front()
		var ck := _ck(cur)
		var d: int = reach_cost[ck]
		if d >= max_mp:
			continue
		for nb in _neighbors(cur):
			if not _can_pass(nb):
				continue
			var nk := _ck(nb)
			if not reach_cost.has(nk) or d + 1 < reach_cost[nk]:
				reach_cost[nk] = d + 1
				reach_parent[nk] = cur
				q.append(nb)


func _shortest_path(dst: Array) -> Array:
	var dk := _ck(dst)
	if not reach_cost.has(dk):
		return []
	var rev := []
	var cur := dst
	while not cur.is_empty():
		rev.append(cur)
		cur = reach_parent.get(_ck(cur), [])
	rev.reverse()
	return rev


# ======================================================================
# Phase 2: 火焰纹章式增量路径状态机（核心逻辑）
# ======================================================================
func _reset_path(reason: String) -> void:
	sim_path = [START]
	raw_trail = [START]
	attack_target = []
	last_rule = reason
	_update_status()


func _find_in_path(p: Array, cell: Array) -> int:
	for i in range(p.size()):
		if p[i][0] == cell[0] and p[i][1] == cell[1]:
			return i
	return -1


func _on_hover_cell(cell: Array) -> void:
	if cell.is_empty():
		return
	if not hover_cell.is_empty() and hover_cell[0] == cell[0] and hover_cell[1] == cell[1]:
		return
	hover_cell = cell

	var ck := _ck(cell)
	var obs_type: String = obstacles.get(ck, "")

	# 情况 A：鼠标移到敌军格 -> 尝试沿当前 sim_path 发起攻击，或自动找最近攻击位（不把敌军格塞进移动轨迹 raw_trail）
	if obs_type == "enemy":
		attack_target = []
		var tail: Array = sim_path[-1]
		var steps := sim_path.size() - 1
		if _is_adjacent(tail, cell) and steps <= max_attack_move and _can_stop(tail):
			attack_target = cell
			last_rule = "沿当前路径攻击 %s（移动%d步）" % [_cstr(cell), steps]
			_push_log("[攻击瞄准] 沿当前路径 %s → 攻击 %s（%d步）" % [_pstr(sim_path), _cstr(cell), steps])
		else:
			# 找合法攻击发起格：优先最短路距离当前 tail 最近、且满足 <= max_attack_move
			var best_att: Array = []
			var best_key := [999, 999]
			for nb in _neighbors(cell):
				var nk := _ck(nb)
				if not reach_cost.has(nk):
					continue
				var c_start: int = reach_cost[nk]
				if c_start > max_attack_move or not _can_stop(nb):
					continue
				# 距离当前鼠标停留点最近的攻击发起格优先，其次步数少优先
				var dist_tail := int(round(_cell_center(nb).distance_to(_cell_center(tail))))
				var key := [dist_tail, c_start]
				if key[0] < best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1]):
					best_key = key
					best_att = nb
			if not best_att.is_empty():
				sim_path = _shortest_path(best_att)
				raw_trail = sim_path.duplicate()
				attack_target = cell
				last_rule = "自动重算最短路至 %s 攻击 %s" % [_cstr(best_att), _cstr(cell)]
				_push_log("[攻击重算] 当前尾格 %s 无法直接攻击，重算路径 %s → 攻击 %s" % [
					_cstr(tail), _pstr(sim_path), _cstr(cell)])
			else:
				last_rule = "敌军 %s 超出攻击范围（移动攻击上限 %d）" % [_cstr(cell), max_attack_move]
				_push_log("[不可攻击] %s 超出范围" % _cstr(cell))
		_update_status()
		queue_redraw()
		return

	# 非敌军格：清除攻击瞄准
	attack_target = []

	# 情况 B：不可通行格（障碍）-> 忽略，保持原模拟路径（不污染 raw_trail）
	if not _can_pass(cell):
		last_rule = "障碍格 %s 不可通行，保持原路径" % _cstr(cell)
		_update_status()
		queue_redraw()
		return

	# 记录原始鼠标轨迹（仅记录可通行格）
	if raw_trail.is_empty() or _ck(raw_trail[-1]) != _ck(cell):
		raw_trail.append(cell)
		if raw_trail.size() > 20:
			raw_trail = raw_trail.slice(raw_trail.size() - 20)

	# 情况 C：回退裁切 —— 鼠标回到模拟路径上任意格（含起点 START 与当前尾格）
	var idx := _find_in_path(sim_path, cell)
	if idx != -1:
		if idx < sim_path.size() - 1:
			var old_s := _pstr(sim_path)
			sim_path = sim_path.slice(0, idx + 1)
			last_rule = "回退裁切至 %s（合并轨迹，剩余%d步）" % [_cstr(cell), sim_path.size() - 1]
			_push_log("[回退裁切] %s 裁切合并 → %s" % [old_s, _pstr(sim_path)])
		raw_trail = sim_path.duplicate()
		_update_status()
		queue_redraw()
		return

	# 情况 D：相邻且移动力足够 -> 直接追加到模拟路径
	var tail2: Array = sim_path[-1]
	if _is_adjacent(tail2, cell) and (sim_path.size() - 1) < max_mp:
		sim_path.append(cell)
		last_rule = "相邻追加 %s（%d/%d步）" % [_cstr(cell), sim_path.size() - 1, max_mp]
		_push_log("[相邻追加] → %s（%d/%d步）" % [_pstr(sim_path), sim_path.size() - 1, max_mp])
		_update_status()
		queue_redraw()
		return

	# 情况 E：超移动力或跳跃不相邻，但目标格本身可达 -> 用 Dijkstra 最短路替换并合并轨迹
	if reach_cost.has(ck):
		var sp := _shortest_path(cell)
		var reason := "超移动力" if _is_adjacent(tail2, cell) else "跨格跳跃"
		sim_path = sp
		raw_trail = sp.duplicate()
		last_rule = "%s → 最短路重算为 %s" % [reason, _pstr(sim_path)]
		_push_log("[最短路重算·%s] 替换为 %s（%d/%d步）" % [
			reason, _pstr(sim_path), sim_path.size() - 1, max_mp])
	else:
		last_rule = "目标 %s 超出最大移动力 %d（保持当前路径）" % [_cstr(cell), max_mp]

	_update_status()
	queue_redraw()


func _input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		if event.position.x < PANEL_X:
			_on_hover_cell(_screen_to_cell(event.position))
	elif event is InputEventMouseButton and event.pressed:
		if event.position.x >= PANEL_X:
			return
		var cell := _screen_to_cell(event.position)
		if cell.is_empty():
			return
		if event.button_index == MOUSE_BUTTON_RIGHT:
			if cell[0] == START[0] and cell[1] == START[1]:
				return
			var k := _ck(cell)
			var cur: String = obstacles.get(k, "")
			var nxt := "enemy" if cur == "" else ("friend" if cur == "enemy" else ("wall" if cur == "friend" else ""))
			if nxt == "":
				obstacles.erase(k)
			else:
				obstacles[k] = nxt
			_recompute_dijkstra()
			_reset_path("修改 %s = %s" % [_cstr(cell), nxt if nxt != "" else "空地"])
			_push_log("[编辑地图] %s 设为 %s" % [_cstr(cell), nxt if nxt != "" else "空地"])
			queue_redraw()
		elif event.button_index == MOUSE_BUTTON_LEFT:
			if not attack_target.is_empty():
				var steps := sim_path.size() - 1
				var kind := "原地攻击" if steps == 0 else "移动%d步并攻击" % steps
				_push_log("★ [确认执行·%s] 路径=%s 目标=%s" % [kind, _pstr(sim_path), _cstr(attack_target)])
			elif sim_path.size() > 1 and _can_stop(sim_path[-1]):
				_push_log("★ [确认执行·移动] 路径=%s（%d步）" % [_pstr(sim_path), sim_path.size() - 1])
			else:
				_push_log("⚠ [无效落点] 当前终点 %s 不可停留（起点或友军格）" % _cstr(sim_path[-1]))


func _update_status() -> void:
	if status_label == null:
		return
	var tail: Array = sim_path[-1]
	var atk_s := _cstr(attack_target) if not attack_target.is_empty() else "无"
	status_label.text = "模拟路径(%d/%d步): %s\n攻击目标: %s | 悬停: %s\n最近规则: %s" % [
		sim_path.size() - 1, max_mp, _pstr(sim_path),
		atk_s, _cstr(hover_cell) if not hover_cell.is_empty() else "-", last_rule]


func _push_log(msg: String) -> void:
	log_lines.append(msg)
	if log_lines.size() > 80:
		log_lines = log_lines.slice(log_lines.size() - 80)
	if log_box:
		log_box.text = "\n".join(log_lines)


# ======================================================================
# 渲染：底格 + 可达范围 + 棋子 + 原始鼠标轨迹 + 模拟路径箭头
# ======================================================================
func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, Vector2(PANEL_X, 1000)), Color(0.11, 0.13, 0.16))

	# 1. 画所有六角格与可达/障碍底色
	for r in range(ROWS):
		for c in range(COLS):
			var cell := [r, c]
			var k := _ck(cell)
			var pts := _hex_points(cell)
			var fill := Color(0.17, 0.19, 0.23)
			var outline := Color(0.35, 0.4, 0.48)
			var owidth := 1.4
			if r == START[0] and c == START[1]:
				fill = Color(0.45, 0.38, 0.12)
				outline = Color(1.0, 0.88, 0.25)
				owidth = 3.0
			elif obstacles.has(k):
				match obstacles[k]:
					"enemy":
						fill = Color(0.55, 0.16, 0.16)
						outline = Color(1.0, 0.35, 0.3)
						owidth = 2.5
					"friend":
						fill = Color(0.15, 0.42, 0.22)
						outline = Color(0.35, 0.9, 0.45)
						owidth = 2.0
					"wall":
						fill = Color(0.28, 0.28, 0.3)
						outline = Color(0.55, 0.55, 0.6)
						owidth = 2.0
			elif reach_cost.has(k):
				fill = Color(0.14, 0.32, 0.46)
				outline = Color(0.3, 0.72, 0.95)
				owidth = 1.8

			draw_colored_polygon(pts, fill)
			var loop := pts.duplicate()
			loop.append(pts[0])
			draw_polyline(loop, outline, owidth)

			# 坐标与类型标签
			if cjk_font:
				var ctr := _cell_center(cell)
				var clbl := "%d,%d" % [r, c]
				var tw := cjk_font.get_string_size(clbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 11).x
				draw_string(cjk_font, ctr + Vector2(-tw / 2.0, -HEX_R * 0.48), clbl,
					HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(0.85, 0.88, 0.92, 0.75))
				var tag := ""
				var tcol := Color.WHITE
				if r == START[0] and c == START[1]:
					tag = "起点"; tcol = Color(1.0, 0.92, 0.4)
				elif obstacles.has(k):
					match obstacles[k]:
						"enemy": tag = "敌军"; tcol = Color(1.0, 0.6, 0.55)
						"friend": tag = "友军"; tcol = Color(0.55, 1.0, 0.65)
						"wall": tag = "障碍"; tcol = Color(0.75, 0.75, 0.8)
				elif reach_cost.has(k):
					tag = "d=%d" % reach_cost[k]; tcol = Color(0.65, 0.88, 1.0, 0.8)
				if tag != "":
					var tw2 := cjk_font.get_string_size(tag, HORIZONTAL_ALIGNMENT_LEFT, -1, 13).x
					draw_string(cjk_font, ctr + Vector2(-tw2 / 2.0, 6), tag,
						HORIZONTAL_ALIGNMENT_LEFT, -1, 13, tcol)

	# 2. 原始鼠标轨迹（灰紫细线，偏移 4px 方便与模拟路径同时观察）
	if raw_trail.size() >= 2:
		var rpts := PackedVector2Array()
		for c in raw_trail:
			rpts.append(_cell_center(c) + Vector2(4, 4))
		draw_polyline(rpts, Color(0.85, 0.65, 1.0, 0.55), 2.2, true)
		for p in rpts:
			draw_circle(p, 3.5, Color(0.85, 0.65, 1.0, 0.7))

	# 3. 模拟路径（亮青粗线 + 步数圆点）
	if sim_path.size() >= 2:
		var spts := PackedVector2Array()
		for c in sim_path:
			spts.append(_cell_center(c))
		draw_polyline(spts, Color(0.2, 0.95, 1.0, 0.98), 5.0, true)
		for i in range(spts.size()):
			var col := Color(1.0, 0.9, 0.2) if i == 0 else Color(0.2, 0.95, 1.0)
			draw_circle(spts[i], 7.0 if i == spts.size() - 1 else 5.0, col)
			if i > 0 and cjk_font:
				draw_string(cjk_font, spts[i] + Vector2(8, -8), str(i),
					HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(1.0, 1.0, 0.7))

	# 4. 攻击箭头（亮红粗线 + 箭头三角形）
	if not attack_target.is_empty():
		var p_from := _cell_center(sim_path[-1])
		var p_to := _cell_center(attack_target)
		var dir := (p_to - p_from).normalized()
		var tip := p_to - dir * 14.0
		var perp := dir.orthogonal() * 10.0
		draw_line(p_from, tip, Color(1.0, 0.25, 0.2, 0.98), 6.0, true)
		draw_colored_polygon(PackedVector2Array([p_to, tip - dir * 6.0 + perp, tip - dir * 6.0 - perp]),
			Color(1.0, 0.25, 0.2, 0.98))
		if cjk_font:
			var mid := (p_from + p_to) * 0.5
			var atxt := "原地攻击" if sim_path.size() == 1 else "%d步攻击" % (sim_path.size() - 1)
			var aw := cjk_font.get_string_size(atxt, HORIZONTAL_ALIGNMENT_LEFT, -1, 14).x
			draw_rect(Rect2(mid + Vector2(-aw / 2.0 - 4, -14), Vector2(aw + 8, 20)), Color(0, 0, 0, 0.8))
			draw_string(cjk_font, mid + Vector2(-aw / 2.0, 1), atxt,
				HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(1.0, 0.45, 0.35))
