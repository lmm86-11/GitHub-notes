"""Summarize the frozen experiment without tuning on the held-out results."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("nominal", "marginal_tuned", "scenario", "joint", "sse_proxy")
NAMES = {"nominal": "点估计", "marginal_tuned": "调优逐项", "scenario": "相关场景",
         "joint": "联合校准", "sse_proxy": "SSE 代理"}
REGIMES = ("ordinary", "front", "delay", "gust")
REGIME_NAMES = {"ordinary": "常态", "front": "锋面偏移",
                "delay": "传感延迟", "gust": "脉冲阵风"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def signed(value):
    return f"{100 * value:+.2f}"


def link(path, label):
    relative = path.as_posix()
    return f"[{label}](../{relative})"


def validate_core(run, files):
    checks = []
    for path in files:
        report = read(path)
        raw = path.with_name(path.stem + "_windows.csv")
        counts = Counter()
        with raw.open(newline="", encoding="utf-8") as inp:
            for row in csv.DictReader(inp):
                key = (row["regime"], row["risk_target"], row["method"])
                counts[key + ("n",)] += 1
                counts[key + ("valid",)] += row["valid"] == "True"
                counts[key + ("violation",)] += row["violation"] == "True"
        for (regime, risk, method, key), n in counts.items():
            expected = report[regime][risk][method]
            count = counts[(regime, risk, method, "n")]
            assert count == expected["count"]
            if key == "valid":
                assert abs(n / count - expected["valid_rate"]) < 1e-12
            if key == "violation":
                assert abs(n / count - expected["window_violation_rate"]) < 1e-12
        checks.append({"file": raw.name, "rows": sum(n for k, n in counts.items() if k[-1] == "n")})
    return checks


def plot_risk(run, cores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex=True, sharey=True)
    methods = {"marginal_tuned": ("Marginal, tuned", "#00785c"),
               "scenario": ("Correlated scenarios", "#ae6627"),
               "joint": ("Joint calibration", "#1c50a2")}
    for regime, axis in zip(REGIMES, axes.ravel()):
        for path_index, table in enumerate(cores):
            for method, (name, color) in methods.items():
                points = [
                    (table[regime][risk][method]["window_violation_rate"] * 100,
                     table[regime][risk][method]["valid_rate"] * 100)
                    for risk in ("0.005", "0.01", "0.02", "0.05")
                ]
                x, y = zip(*sorted(points))
                axis.plot(x, y, ":o" if path_index else "-o", markersize=3.4,
                          color=color, label=name if not path_index else None)
        axis.set_title(regime.capitalize())
        axis.grid(color="0.87", linewidth=.6)
        axis.set_xlabel("Observed constraint violation (%)")
        axis.set_ylabel("Useful decisions (%)")
    fig.legend(*axes.ravel()[0].get_legend_handles_labels(), loc="upper center",
               ncol=3, frameon=False)
    fig.text(.5, .014, "Solid: repeat 1. Dotted: repeat 2. Points are frozen risk settings.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .91))
    fig.savefig(run / "E1_risk_yield.png", dpi=170)
    plt.close(fig)


def report(run, weather):
    synthetic_paths = sorted(p for p in run.glob("E1_a*_t*_r*.json")
                             if not p.stem.endswith("_frozen"))
    cores = [read(run / f"E1_a9_t3_r{i}.json") for i in (0, 1)]
    assert len(synthetic_paths) == 10
    checks = validate_core(run, synthetic_paths)
    windows = sum(r["rows"] for r in checks)
    qualifying = []
    for path in synthetic_paths:
        for regime, grid in read(path).items():
            for risk, row in grid.items():
                if risk == "nominal_coverage_grid":
                    continue
                if all(v["valid_delta"] >= .05 and v["valid_ci95"][0] > 0
                       and v["risk_delta_upper95"] <= .01
                       for v in row["paired_vs"].values()):
                    qualifying.append((path.stem, regime, risk))
    e0 = read(run / "E0_sanity.json")
    assert e0["status"] == "PASS"
    backup = read(run / "backup_energy_reserve.json")
    weather_table = read(run / "E2_public_weather.json")
    weather_sources = read(weather / "weather_sources.json")
    closed = read(run / "E3_closed_loop.json")
    cpu = read(run / "E4_runtime.json")
    assert all(group.get("full") for group in weather_table.values())
    with (weather / "matched_profiles.csv").open(encoding="utf-8") as f:
        profiles = list(csv.DictReader(f))
    unique_dates = len({a["date"] for a in profiles})
    unique_sites_dates = len({(a["date"], a["site"]) for a in profiles})
    max_offset = max(abs(float(a["layer_time_delta_min"])) for a in profiles)
    common_sites = {a["site"] for a in profiles}
    assert len(common_sites) == 2
    for row in profiles:
        valid = datetime.fromisoformat(row["forecast_valid_utc"])
        initialization = datetime.fromisoformat(row["forecast_initialization_utc"])
        available = datetime.fromisoformat(row["native_index_last_modified_utc"])
        release = datetime.fromisoformat(row["sounding_release_utc"])
        assert valid.hour == valid.minute == 0
        assert valid - initialization == timedelta(hours=int(row["lead_h"]))
        assert initialization <= available <= release
        assert abs(float(row["layer_time_delta_min"])) <= 60
    wind_errors = {}
    for lead in ("6", "12"):
        subset = [r for r in profiles if r["lead_h"] == lead]
        observed = np.array([float(r["obs_speed_mps"]) for r in subset])
        forecast = np.array([float(r["forecast_speed_mps"]) for r in subset])
        delta = np.deg2rad([float(r["obs_direction"]) - float(r["forecast_direction"])
                            for r in subset])
        vector_error_sq = np.maximum(observed**2 + forecast**2 -
                                     2 * observed * forecast * np.cos(delta), 0)
        wind_errors[lead] = float(np.sqrt(vector_error_sq.mean()))
    endings = Counter()
    with (run / "E3_trajectory_endpoints.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["regime"], row["variant"])
            assert 0 <= float(row["elapsed_s"]) <= 5100 + 1e-8
            endings[key + ("n",)] += 1
            endings[key + ("valid",)] += row["valid"] == "True"
            endings[key + ("risk",)] += row["violation"] == "True"
    for key, number in endings.items():
        regime, variant, metric = key
        stat = closed[regime][variant]
        n = endings[(regime, variant, "n")]
        assert n == stat["count"]
        if metric != "n":
            main_field = "success_rate" if metric == "valid" else "any_battery_or_corridor_violation"
            assert abs(number / n - stat[main_field]) < 1e-12
    reason = Counter(r["why"] for r in weather_sources["omitted"])
    stages = ["E0", "E1", "E2", "E3", "E4", "备用"]
    plot_risk(run, cores)
    audit = {
        "raw_e1_checks": checks, "weather_dates": unique_dates, "weather_site_days": unique_sites_dates,
        "weather_record_count": len(profiles), "max_layer_time_offset_min": max_offset, "stages": stages,
        "weather_horizontal_vector_rmse_mps": wind_errors,
        "planned_gate_cells_passing": qualifying,
        "closed_loop_endpoint_rows_verified": sum(i for k, i in endings.items() if k[-1] == "n"),
    }
    (run / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 实验结果｜太阳能固定翼爬升航迹规划",
        "",
        "**结论**　当前证据不支持联合校准优于调优逐项校准和相关场景法。两次冻结构型的首要比较中，它均未达到预设的 +5 个百分点门槛，且相对场景法的风险差上界超出 1 个百分点。按原计划运行了时间相关性备选，结果清楚显示忽略误差持续性会低估储备需求。",
        "",
        "本轮 E0–E4 均有本地 CPU 结果。E2 和 E3 作为诊断证据保留。这里的功率、阵风、云层、传感器误差和固定翼动力学使用仿真模型。只有 E2 水平风背景使用公开预报与探空资料。SWAIO 使用剩余能量目标的同候选代理，其完整解析算法复现未获得验证。",
        "",
        "## E0 物理与程序校验",
        "",
        f"15 项检查通过。标准大气、Wh 单位换算、电池饱和、常风对地速与真空速的影响、参考航段段内裕度、非共线候选、重复候选负对照、阵风影响真空速均有检查。候选敏感性第二与第一奇异值之比 {e0['relative_candidate_sensitivity_singular_values'][1]:.4f}。重跑原两类 pilot 的四个 CSV/JSON 并与归档逐字节对照一致。",
        "",
        link(run/"E0_envelope.png","标准大气功率包线") + " · " + link(run/"E0_sanity.json","校验记录"),
        "",
        "## E1 冻结短窗与强基线",
        "",
        "主构型为 9 个候选、3 个检查点、360 s。两次独立拟合/校准，每次四种工况 × 540 个测试块。另完成候选与检查点的八个扫描配置。开发集匹配 0.5%、1%、2%、5% 目标，测试的实际风险分别报告。下表为预先指定的 2% 开发预算、常态测试，有效选择率和实测违例率均以全部窗口为分母。",
        "",
        "| 重复 | 方法 | 有效选择率 | 实测储备或走廊违例 | 已执行条件违例 |",
        "|---|---|---:|---:|---:|",
    ]
    for i, d in enumerate(cores):
        stat = d["ordinary"]["0.02"]
        for name in METHODS:
            a = stat[name]
            lines.append(f"| {i+1} | {NAMES[name]} | {pct(a['valid_rate'])} | "
                         f"{pct(a['window_violation_rate'])} | {pct(a['violation_given_dispatch'])} |")
    lines += ["", "| 重复 | 联合相比 | 有效率差（百分点） | 95% 配对区间 | 风险差单侧上界 |",
              "|---|---|---:|---:|---:|"]
    for i, d in enumerate(cores):
        for name, v in d["ordinary"]["0.02"]["paired_vs"].items():
            lo, hi = v["valid_ci95"]
            lines.append(f"| {i+1} | {NAMES[name]} | {signed(v['valid_delta'])} | "
                         f"[{signed(lo)}, {signed(hi)}] | {pct(v['risk_delta_upper95'])} |")
    lines += [
        "",
        "相同开发目标固定了阈值选择规则。测试中部分方法实测风险高于目标，联合校准对场景法的小幅有效率提升同时伴随更多违例。曲线显示各冻结设置的实测风险和有效率，配对区间反映样本不确定性。",
        "",
        f"10 个配置 × 4 种工况 × 4 个风险预算共 160 个组合，同时通过两个强基线门槛的组合为 {len(qualifying)}。原始逐块执行与违例复算覆盖 {windows:,} 行。相同实测风险的诊断例子是 0.5% 开发预算的重复一，联合与逐项均违例一次，有效块数分别为 67 和 92。",
        "",
        link(run/"E1_a9_t3_r0.json","重复一") + " · " + link(run/"E1_a9_t3_r1.json","重复二") +
        " · " + link(run/"E1_risk_yield.png","实测风险—有效率图"),
        "",
        "## E2 公开水平风背景回放",
        "",
        f"使用 GFS 固定初始化的 6/12 h 预报和 NOAA IGRA 名义 00 UTC 探空。共 {weather_sources['paired_profiles']} 段已配对预报剖面，覆盖 {unique_sites_dates} 个站日、{unique_dates} 个日期和两站，有 {len(profiles)} 条压强层对照记录。相对预报有效时刻的逐层最大偏移 {max_offset:.1f} 分钟。两个提前量的共同站日按一个观测来源计数。早晚日期和地点分层。",
        f"各提前量的三层水平风矢量 RMSE 为 {wind_errors['6']:.2f} m/s（6 h）与 {wind_errors['12']:.2f} m/s（12 h），均按各自实际配对样本，样本组成可能不同。",
        "",
        "| 地点 / 日期 / 提前量 | 测试块 | 联合 / 逐项 / 场景 有效率 | 联合 / 逐项 / 场景 实测违例 |",
        "|---|---:|---|---|",
    ]
    for name, d in weather_table.items():
        results = d["full"]["0.02"]
        count = results["joint"]["count"]
        ordered = [results[m] for m in ("joint", "marginal_tuned", "scenario")]
        useful = " / ".join(pct(m["valid_rate"]) for m in ordered)
        risk = " / ".join(pct(m["window_violation_rate"]) for m in ordered)
        lines.append(f"| {name} | {count} | {useful} | {risk} |")
    lines += [
        "",
        f"剔除 {sum(reason.values())} 个有完整候选探空层但未满足配对条件的请求，逐项原因随来源文件保存。四种感知设置全部记录。本轮采用 GFS＋IGRA 路径，替代计划最初的 TIGGE＋ERA5 配对。公开水平风证据来自观测剖面，仿真照度与局地扰动仍为代理。",
        "",
        link(weather/"matched_profiles.csv","配对原始 CSV") + " · " +
        link(weather/"weather_sources.json","数据来源与排除记录") + " · " +
        link(run/"E2_public_weather.json","分层与感知消融"),
        "",
        "## E3 闭环爬升、回退与消融",
        "",
        "每种工况 120 个随机任务。任务共同出口为 12 km、至少 50 km 向前进度和横向约束，统一 85 min 截止。保留无备份、超时、出口未达、物理限幅、能量与走廊违例。四种工况下共用参考动力学和回退条件。",
        "",
        "| 工况 | 点估计 / 逐项 / 场景 / 联合完成率 | 同序的整任务储备或走廊违例 |",
        "|---|---|---|",
    ]
    for regime in REGIMES:
        systems = [closed[regime][m] for m in ("nominal", "marginal_tuned", "scenario", "joint")]
        useful = " / ".join(pct(m["success_rate"]) for m in systems)
        risks = " / ".join(pct(m["any_battery_or_corridor_violation"]) for m in systems)
        lines.append(f"| {REGIME_NAMES[regime]} | {useful} | {risks} |")
    lines += [
        "",
        "完整结果还含去电池约束、去走廊约束、开始电量和规划时域消融。常态去电池约束后，联合方法的整任务电池或走廊违例率从 18.33% 上升到 48.33%，说明储备筛查在该仿真中有作用。闭环风险来自任务终态与轨迹统计，每层为探索规模，区间不能支撑 1 个百分点的整航程风险非劣保证。",
        "",
        link(run/"E3_closed_loop.json","汇总和配对区间") + " · " +
        link(run/"E3_trajectory_endpoints.csv","逐任务终态") + " · " +
        link(run/"E3_trajectory_steps.csv","执行轨迹"),
        "",
        "## E4 本机 CPU 开销",
        "",
        "| 方法 | 中位数 ms | P95 ms | P99 ms | 超过 100ms | Python 分配峰值 KiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        x = cpu[m]
        lines.append(f"| {NAMES[m]} | {x['median_ms']:.2f} | {x['p95_ms']:.2f} | "
                     f"{x['p99_ms']:.2f} | {pct(x['miss_over_100ms'])} | {x['peak_traced_bytes']/1024:.1f} |")
    lines += [
        "",
        "AMD Ryzen 7 5800H，单线程设定。每法 72 次，测量观测处理、候选生成与传播、筛查和必要时的备份检查。场景法批量传播 32 个成员，8 个小批次核对均与逐成员计算的违例分数完全一致。内存项为 Python tracemalloc 跟踪的分配峰值。计时只适用于本模型和设备。",
        "",
        link(run/"E4_runtime.json","批量实现计时汇总") + " · " +
        link(run/"E4_scenario_equivalence.json","两种场景实现等价核对"),
        "",
        "## 备选检验｜时间相关误差与累计储备",
        "",
        "固定单步总体 RMS 为 170 W，每步 120 s，比较 3、9、18 步，误差自相关取 0、0.55、0.85。每格独立拟合、校准和测试。在 18 步、相关系数 0.85 下的 95% 储备结果如下。",
        "",
        "| 储备法 | 储备 Wh | 实际累计误差超过储备 |",
        "|---|---:|---:|",
    ]
    e = backup["results"]["rho0.85_steps18"]["methods"]
    for m, desc in (("independent", "独立误差假设"), ("ar1", "AR(1) 累加方差"),
                    ("empirical_cumulative", "直接经验累计分位数")):
        row = e[m]
        lines.append(f"| {desc} | {row['reserve_wh']:.2f} | {pct(row['exceeds_reserve_rate'])} |")
    lines += [
        "",
        "这个受控检验识别了独立误差假设的失准。AR(1) 与累计经验分位数表现相近，真实飞行预测残差与更强时间相关基线仍决定备选方向的可发表增量。",
        "",
        link(run/"backup_energy_reserve.json","九个设定及测试结果") + " · " +
        link(run/"verification.json","原始表复核"),
        "",
        "## 实施与审查",
        "",
        "本轮完成 5 组正式仿真与 1 组备选诊断。代码与复审由独立上下文 GPT-6.2-Astra xhigh 完成，同家族临时意见。独立结果检查回执单列。完整运行参数、代码与工作区证据可重现。",
        "",
        "[实验代码审查](EXPERIMENT_CODE_REVIEW.md) · [实验跟踪](EXPERIMENT_TRACKER.md) · "
        "[复现指令](../experiments/README.md)",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--weather", type=Path, required=True)
    args = p.parse_args()
    text = report(args.run, args.weather)
    dest = Path("refine-logs")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    version = dest / f"EXPERIMENT_RESULTS_{stamp}.md"
    version.write_text(text, encoding="utf-8")
    (dest / "EXPERIMENT_RESULTS.md").write_bytes(version.read_bytes())
    print(version)

if __name__ == "__main__":
    main()
