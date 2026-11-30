"""Explain what the training audit and the held-out formula test established."""


from reprlib import repr as short_repr


FORMULA_NAMES = {"constant": "常数公式", "affine": "线性公式", "chebyshev2": "二次多项式",
                 "chebyshev3": "三次多项式", "pysr": "PySR 公式"}


def polynomial_comparison(floor):
    """Summarize the held-out change relative to the affine formula."""
    rows = (floor or {}).get("witnesses", {})
    affine = rows.get("affine", {}).get("empirical_r2")
    scores = {name: rows[name]["empirical_r2"] for name in ("chebyshev2", "chebyshev3")
              if rows.get(name, {}).get("empirical_r2") is not None}
    if not scores or affine is None:
        return ""
    best = max(scores, key=scores.get)
    return f"已测低阶多项式中，{FORMULA_NAMES[best]}达到 R² {scores[best]:.5f}，相对线性公式 ΔR² {scores[best] - affine:+.5f}。"


def _simple_scores(pysr):
    baselines = pysr.get("baselines", {})
    scores = {name: baselines[key] for name, key in (("constant", "train_mean_r2"), ("affine", "affine_r2"))
              if baselines.get(key) is not None}
    rows = (pysr.get("formula_floor") or {}).get("witnesses", {})
    scores.update((name, row["empirical_r2"]) for name, row in rows.items()
                  if name != "pysr" and row.get("empirical_r2") is not None)
    return scores


def describe_pipeline(steps):
    """Name a pipeline with the parameters that distinguish its candidates."""
    names = []
    for step in steps:
        op = step["op"]
        if op == "node_mean":
            names.append("节点均值")
        elif op == "group_mean":
            labels = step.get("labels")
            names.append(f"按 {labels} 分组取均值" if isinstance(labels, str) else "按标签分组取均值")
        elif op == "sample_nodes" and "count" in step:
            names.append(f"抽取 {step['count']} 个节点（种子 {step.get('seed', 0)}）")
        elif op == "spatial_bins" and "bins" in step:
            names.append(f"空间分箱（{step['bins']}）")
        elif op == "causal_narrowband" and {"period", "half_life"} <= step.keys():
            names.append(f"因果窄带滤波（周期 {step['period']} 帧，半衰期 {step['half_life']} 帧，{step.get('stages', 1)} 级）")
        else:
            params = ", ".join(f"{k}={short_repr(v)}" for k, v in step.items() if k != "op")
            names.append(f"{op}({params})" if params else op)
    return " → ".join(names) or "原始输入"


def _test_result(pysr):
    status = pysr["status"]
    if status != "ok":
        if status == "disabled":
            return "本次只评估了训练段，尚无公式的留出测试成绩。"
        if status == "pending":
            return "训练段评估已锁定，正在等待公式的留出测试成绩。"
        return f"留出测试未完成。{pysr.get('reason') or status}"

    score = pysr["test_r2"]
    baselines = pysr.get("baselines", {})
    if "train_mean_r2" in baselines:
        reference = baselines["train_mean_r2"]
        reference_name = "每次都预测训练段平均增量"
    else:
        reference = 0.
        reference_name = "每次都预测测试段平均增量（R² 的零分参照）"
    reduction = 100 * (score - reference) / (1 - reference)
    if abs(reduction) < .005:
        change = "平方误差相差不到 0.005%"
    else:
        direction = "低" if reduction > 0 else "高"
        change = f"平方误差{direction} {abs(reduction):.2f}%"
    text = f"留出测试中，用公式预测下一帧的变化，与{reference_name}相比，{change}（PySR R² {score:.4f}）。"
    if "affine_r2" in baselines:
        affine = baselines["affine_r2"]
        text += f" 同一测试段上，训练出的线性公式 R² 为 {affine:.4f}。"
    simple = _simple_scores(pysr)
    if simple and max(simple.values()) >= score:
        best = max(simple, key=simple.get)
        text += f" 按本次测试误差，{FORMULA_NAMES[best]}也达到了至少同样的 R²。"
    return text


def _ceiling_result(ceiling, pysr):
    status = ceiling["status"]
    cap = ceiling["conservative_upper"]
    if status == "supported":
        if cap == 1.:
            return "复访检查通过了，但估出的上界仍是 1，无法缩小可达到的 R² 范围。"
        text = f"在更细尺度继续遵循已观测趋势的条件下，复访支持这个方案的 R² 上界为 {cap:.4f}。"
        if pysr["status"] == "ok":
            gap = cap - pysr["test_r2"]
            if gap < 0:
                text += f" 这次测试高出上界估计 {-gap:.4f}，用它筛除此方案需重新核查。"
            else:
                text += f" 这次公式低于该估计 {gap:.4f}。"
        simple = _simple_scores(pysr)
        if simple and max(simple.values()) > cap:
            best = max(simple, key=simple.get)
            text += f" {FORMULA_NAMES[best]}在测试段已达到 {simple[best]:.4f}，超过这项上界估计，暂缓用它筛除此方案。"
        return text
    if status == "inconclusive":
        reason = f"复访数据不足以确认筛查估计 {ceiling['screened_upper']:.4f}"
    elif status == "predictor_challenges_tail":
        reason = "训练段内已有跨时段预测证据质疑这次外推"
    elif status == "visible_layer_missed":
        reason = "较粗尺度的外推没能覆盖藏起的细尺度"
    else:
        reason = "训练段缺少完成复访检查所需的证据"
    return f"{reason}。保守上界回到 1，这次无法据此排除得分更高的公式。"


def _formula_floor_result(training, pysr):
    floor = pysr.get("formula_floor") or {}
    if floor.get("empirical_lower") is None:
        trial = training.get("training_formula_floor") or {}
        if trial.get("empirical_lower") is None:
            return None
        return (f"{FORMULA_NAMES[trial['empirical_witness']]}在训练内审核块已做到 R² ≈ {trial['empirical_lower']:.5f}。"
                "这个下界只描述搜索时用过的那些样本。")
    name = FORMULA_NAMES[floor["empirical_witness"]]
    line = f"留出段已有明确公式做到 R² ≈ {floor['empirical_lower']:.5f}（{name}），同一批样本上的最佳公式至少可以做到这个水平。"
    comparison = polynomial_comparison(floor)
    if comparison:
        line += " " + comparison
    lower = floor["population_lower"]
    if lower is None:
        return line + " 现有时间块不足以可靠估计总体下限。"
    row = floor["witnesses"][floor["population_witness"]]
    line += (f" 在时段有代表性且各块近似独立的条件下，{row['n_blocks']} 个间隔块给出的"
             f"名义单侧 {floor['confidence']:.0%} 总体下限约为 {lower:.5f}（{FORMULA_NAMES[floor['population_witness']]}）。")
    if lower <= 0:
        line += " 见证公式尚未支持正的总体下限；若允许任意常数，最佳总体 R² 自有零分保底。"
    return line


def describe_revisit_result(training, pysr, *, steps=(), original=None, candidates=()):
    """Summarize a frozen winner; candidates are the finite-score records in result.json."""
    steps = list(steps)
    candidates = list(candidates)
    round_id = next((row["round"] for row in candidates if row["steps"] == steps), None)
    text = f"训练中排名第一的是「{describe_pipeline(steps)}」"
    if candidates:
        text += f"（共 {len(candidates)} 项有效配置）"
    if round_id == 0:
        text += "，来自第 0 轮的起点方案"
        if any(row["round"] > 0 for row in candidates):
            text += "，后续提案都没有超过这个起点"
    elif round_id and round_id > 0:
        text += f"，来自第 {round_id} 轮提案"
    text += "。"
    if len(candidates) > 1 and all(
        (row["details"].get("witness") or {}).get("method") == "constant" for row in candidates
    ):
        text += " 所有配置的训练预测器都选择了同一个策略，对每个状态都给出该配置的平均增量。"
    elif (training.get("witness") or {}).get("method") == "constant":
        text += " 训练中选出的预测器对每个状态都给出同一个平均增量。"
    elif training.get("witness_r2") is not None:
        text += f" 跨时段预测 R² 为 {training['witness_r2']:.4f}"
        if steps and original and original.get("witness_r2") is not None:
            text += f"（原始输入 {original['witness_r2']:.4f}）"
        text += "。"
    lines = [_test_result(pysr), text, _ceiling_result(training["ceiling"], pysr)]
    floor_result = _formula_floor_result(training, pysr)
    if floor_result:
        lines.insert(1, floor_result)

    if len(candidates) > 1:
        bounds = []
        winner_scores = (pysr.get("test_r2"), *_simple_scores(pysr).values())
        for row in candidates:
            ceiling = row["details"].get("ceiling") or {}
            if ceiling.get("status") == "supported" and ceiling["conservative_upper"] < 1.:
                if row["steps"] == steps and any(s is not None and s > ceiling["conservative_upper"] for s in winner_scores):
                    continue
                bounds.append((ceiling["conservative_upper"], describe_pipeline(row["steps"])))
        if bounds:
            examples = "、".join(f"「{name}」{cap:.4f}" for cap, name in sorted(bounds)[:2])
            lines.append(f"筛查时有 {len(bounds)}/{len(candidates)} 项配置得到低于 1 的受支持上界，"
                         f"例如{examples}。若更细尺度延续已见趋势，目标高于这些上界时可优先搜索其他配置。")
        else:
            lines.append(f"这 {len(candidates)} 项有效配置中，没有可用来筛除方案的上界。")
    if any(s["op"] == "causal_narrowband" for s in steps):
        unfiltered = [row["score"] for row in candidates
                      if not any(s["op"] in {"causal_narrowband", "smooth"} for s in row["steps"])]
        control = pysr.get("time_shuffle_control", {})
        line = "以上分数针对滤波后的信号，滤波器本身就会引入振荡。"
        if unfiltered:
            line += f" 未做这类时间滤波的方案最高训练 R² 为 {max(unfiltered):.4f}。"
        if control.get("status") == "ok" and pysr["status"] == "ok":
            lo, hi = control["min_r2"], control["max_r2"]
            line += (f" 将原始测试帧打乱再经过同一流程，用同一公式预测，{control['n']} 次的 R² "
                     f"范围为 [{lo:.4f}, {hi:.4f}]。")
            if pysr["test_r2"] > hi:
                line += " 真实时序的得分超过这些打乱对照。"
            else:
                line += " 打乱时序也出现了至少同样高的分数。"
        elif pysr["status"] == "ok":
            line += " 没有可用的打乱时序对照，无法判断保留原始时间顺序带来了多少增益。"
        lines.append(line)
    return "\n".join(lines)
