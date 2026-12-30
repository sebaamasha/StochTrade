"""StochTrade POC on real data: python scripts/run_poc.py --provider yfinance

Downloads SPY, TLT and GLD for 2005-2019 only (the 2020-2025 holdout is never fetched), stores an
immutable snapshot, validates it, runs the pre-registered configurations of one round (docs/POC.md,
Section 4) on the training folds 2013-2019, and writes a Markdown report, a JSON summary and figures
to --out.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stochtrade import __version__  # noqa: E402
from stochtrade.config import ExperimentConfig  # noqa: E402
from stochtrade.data import SnapshotStore, SyntheticProvider, build_panel  # noqa: E402
from stochtrade.holdout import HoldoutLedger  # noqa: E402
from stochtrade.pipeline import decision_table, run_experiment  # noqa: E402
from stochtrade.states import assign_categories, context_at, joint_codes, make_periods, quantile_boundaries  # noqa: E402

HOLDOUT_START = dt.date(2020, 1, 1)

#: Pre-registered configurations by round. Round 1 was fixed before any real-data result was seen;
#: round 2 after the results of round 1 and before any result of its own. The first is the main one.
ROUNDS = {1: {
    "A": dict(name="A: 3 ETFs, s = 3 (SPY, TLT, GLD)", symbols=("SPY", "TLT", "GLD"), categories=3),
    "B": dict(name="B: 3 ETFs, s = 2 (SPY, TLT, GLD)", symbols=("SPY", "TLT", "GLD"), categories=2),
    "C": dict(name="C: 2 ETFs, s = 3 (SPY, TLT; SRS default)", symbols=("SPY", "TLT"), categories=3),
}, 2: {
    "D": dict(name="D: weekly, 2 ETFs, s = 2 (SPY, TLT; main)", symbols=("SPY", "TLT"), categories=2, period=5),
    "E": dict(name="E: weekly, 3 ETFs, s = 2 (SPY, TLT, GLD)", symbols=("SPY", "TLT", "GLD"), categories=2, period=5),
    "F": dict(name="F: daily, 2 ETFs, s = 2 (SPY, TLT)", symbols=("SPY", "TLT"), categories=2),
}}


def pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{d}f}%"


def num(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(c, f=num):
    return f"[{f(c[0])}, {f(c[1])}]"


def pval(p):
    return "n/a" if p is None else "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def feasibility_grid(panel, symbols, period=1, n_min=100, n_floor=30):
    """Actual support per context on the whole snapshot (preview semantics of FR-02; no evaluation)."""
    periods = make_periods(panel, period)
    rows = []
    for s in (2, 3):
        bounds = [quantile_boundaries(periods.returns[:, a], s) for a in range(len(symbols))]
        C = np.column_stack([assign_categories(periods.returns[:, a], bounds[a]) for a in range(len(symbols))])
        codes = joint_codes(C, s)
        for k in (1, 2, 3):
            counts = {}
            for q in range(k + 1, periods.Q):
                ctx = context_at(codes, q, k)
                if ctx is not None and codes[q] >= 0:
                    counts[ctx] = counts.get(ctx, 0) + 1
            possible = s ** (len(symbols) * k)
            supports = np.array(list(counts.values()) + [0] * (possible - len(counts)))
            rows.append({"s": s, "k": k, "possible_contexts": possible, "observed_contexts": len(counts),
                         "transitions": int(supports.sum()), "min": int(supports.min()),
                         "median": float(np.median(supports)),
                         "share_supported": float((supports >= n_min).mean()),
                         "share_unsupported": float((supports < n_floor).mean())})
    return rows


def figures(out: Path, key: str, res: dict, cfg: ExperimentConfig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=130)
    colors = {"markov": "#1F3864", "B1": "#8A8F98", "B2": "#2E8B57", "B3": "#C08A3E", "B4": "#7FB79E", "B5": "#B07AA1"}
    for s, ser in res["series"].items():
        d = np.array(ser["dates"], dtype="datetime64[D]")
        ax.plot(d, ser["equity"], lw=2.0 if s == "markov" else 1.1, color=colors[s], label=res["strategies"][s]["name"])
    ax.set_title(f"{cfg.name}: equity on the training folds 2013-2019 (after costs)", fontsize=11)
    ax.set_ylabel("Equity (USD)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, frameon=False)
    fig.tight_layout()
    f = out / f"equity_{key}.png"
    fig.savefig(f)
    plt.close(fig)
    files.append(f.name)

    chain = res["last_fold_chain"]
    ctx = chain["contexts"]
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130)
    names = [c["context"] for c in ctx]
    ns = [c["n_c"] for c in ctx]
    ax.bar(range(len(ns)), ns, color=["#C0504D" if n < cfg.n_floor else "#E9A23B" if n < cfg.n_min else "#2E7D5B" for n in ns])
    ax.axhline(cfg.n_min, ls="--", color="#555", lw=1)
    ax.text(len(ns) - 0.5, cfg.n_min, f" n_min = {cfg.n_min}", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels(names, rotation=90 if len(ns) > 12 else 0, fontsize=7)
    ax.set_ylabel("Training transitions")
    ax.set_title(f"{cfg.name}: transitions per context, {chain['fold']} (green >= n_min, amber low, red back-off)", fontsize=10)
    fig.tight_layout()
    f = out / f"support_{key}.png"
    fig.savefig(f)
    plt.close(fig)
    files.append(f.name)

    states = list(chain["pi"].keys())
    mat = np.array([[c["p"][j] for j in states] for c in ctx])
    fig, ax = plt.subplots(figsize=(min(12, 2 + 0.38 * len(states)), min(10, 1.5 + 0.32 * len(ctx))), dpi=130)
    im = ax.imshow(mat, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(states, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ctx)))
    ax.set_yticklabels([f"{c['context']} (n={c['n_c']})" for c in ctx], fontsize=7)
    ax.set_xlabel("Next joint state j")
    ax.set_ylabel("Context c")
    ax.set_title(f"{cfg.name}: empirical p(j | c), {chain['fold']}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    f = out / f"transitions_{key}.png"
    fig.savefig(f)
    plt.close(fig)
    files.append(f.name)
    return files


def report(meta, snap, quality, results, grids, leakage, figs) -> str:
    L = []
    L.append(f"# StochTrade POC: results of round {meta['round']}" + (" on synthetic data (pipeline check)" if snap["provider"] == "synthetic"
                                            else " on real market data") + "\n")
    L.append(f"Generated {meta['generated_at']} by `scripts/run_poc.py` (stochtrade {meta['version']}, Python {meta['python']}).")
    L.append(f"Data provider: **{snap['provider']}** {snap['provider_version']}. "
             + ("**SYNTHETIC DATA: this report checks the pipeline only and must not be cited.**" if snap["provider"] == "synthetic" else ""))
    L.append("\n> Every number below comes from the **training folds 2013-2019**. The holdout (2020-2025) was not "
             "downloaded and not evaluated; the hypotheses H1-H5 are tested once on it, later (SRS FR-11, Table 7). "
             "These are development diagnostics, not results of the study.\n")
    L.append("## 1. Data\n")
    L.append(f"Snapshot `{snap['id']}`, retrieved {snap['retrieved_at']}, SHA-256 `{snap['sha256'][:16]}...`, "
             f"{snap['rows']} rows. Terms of use: {snap['terms_url']}.\n")
    L.append("| Symbol | First session | Last session | Rows |\n|---|---|---|---|")
    for s, c in snap["coverage"].items():
        L.append(f"| {s} | {c['first']} | {c['last']} | {c['rows']} |")
    L.append(f"\nQuality checks (FR-04): {quality['issue_count']} issues; duplicates {len(quality['duplicates'])}, "
             f"non-positive prices {len(quality['non_positive'])}, missing sessions {len(quality['missing'])}, "
             f"inconsistent adjustment factors {len(quality['inconsistent_adjustment'])}; "
             f"sessions excluded from the panel: {len(quality['excluded_sessions'])}.")
    if quality["adjustment_summary"]:
        L.append("\nSize of the inconsistent adjustment factors, which is the error each can put into the return of one "
                 "day (1 bp = 0.01%):\n")
        L.append("| Symbol | Issues | Median (bps) | Largest (bps) | Date of the largest |\n|---|---|---|---|---|")
        for a in quality["adjustment_summary"]:
            L.append(f"| {a['symbol']} | {a['issues']} | {a['median_bps']:.3f} | {a['max_bps']:.3f} | {a['max_date']} |")
    if quality["missing"][:5]:
        L.append("First missing sessions: " + ", ".join(f"{m['symbol']} {m['date']}" for m in quality["missing"][:5]) + ".")
    L.append("\n## 2. Enough transitions per context (FR-02 preview, FR-07)\n")
    L.append("Actual transitions per context over the whole 2005-2019 snapshot. Supported: n_c >= 100; "
             "unsupported (back-off): n_c < 30. Training folds have fewer transitions than these totals.\n")
    for group, rows in grids.items():
        L.append(f"**{group}**\n")
        L.append("| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |\n|---|---|---|---|---|---|---|---|")
        for r in rows:
            L.append(f"| {r['s']} | {r['k']} | {r['possible_contexts']} | {r['observed_contexts']} | {r['min']} | "
                     f"{r['median']:.0f} | {pct(r['share_supported'], 0)} | {pct(r['share_unsupported'], 0)} |")
        L.append("")
    L.append("## 3. Walk-forward on the training folds 2013-2019\n")
    L.append("Decision at the close, fill at the next open, held for P sessions, costs 5 bps fees + 5 bps slippage, "
             "no-trade band 2 points, empirical frequencies, long-only, no cap. Each fold refits on an expanding window "
             "with purging (FR-11).\n")
    for key, res in results.items():
        cfg = res["config"]
        L.append(f"### {cfg['name']}\n")
        L.append(f"P = {cfg['period']} session{'s' if cfg['period'] > 1 else ''}. Run time: {res['runtime_seconds']:.1f} s. Config hash `{res['config_hash'][:16]}`.\n")
        L.append("| Strategy | Annual return | Before costs | Volatility | Sharpe | Sharpe before costs | Max drawdown | "
                 "Turnover / year | Costs (USD) |\n|---|---|---|---|---|---|---|---|---|")
        for s, v in res["strategies"].items():
            L.append(f"| {v['name']} | {pct(v['annual_return'])} | {pct(v['before_costs']['annual_return'])} | "
                     f"{pct(v['annual_volatility'])} | {num(v['sharpe'], 2)} | {num(v['before_costs']['sharpe'], 2)} | "
                     f"{pct(v['max_drawdown'], 1)} | {v['turnover_per_year']:.1f}x | {v['total_costs']:,.0f} |")
        fq = res["forecast_quality"]
        dg = res["diagnostics"]
        L.append(f"\nForecast quality over {fq['decisions_scored']} decisions (reference: order-0 distribution of each fold):\n")
        L.append("| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |\n|---|---|---|---|")
        L.append(f"| Order-0 reference | {num(fq['brier_reference'], 4)} | 0 | - |")
        for s, label in (("markov", "Joint-state chain"), ("B4", "Separate chains per asset"), ("B5", "Placebo (shuffled days)")):
            if s in fq:
                L.append(f"| {label} | {num(fq[s]['brier'], 4)} | {num(fq[s]['bss'], 4)} | {ci(dg[f'bss_{s}']['ci95'], lambda x: num(x, 4))} |")
        L.append(f"| Persistence | {num(fq['persistence']['brier'], 4)} | {num(fq['persistence']['bss'], 4)} | - |")
        L.append("\nSharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):\n")
        L.append("| Baseline | Difference | 95% CI |\n|---|---|---|")
        for s in ("B1", "B2", "B3", "B4", "B5"):
            k2 = f"sharpe_difference_vs_{s}"
            if k2 in dg:
                L.append(f"| {res['strategies'][s]['name']} | {num(dg[k2]['estimate'], 3)} | {ci(dg[k2]['ci95'])} |")
        chi, o = res["chi_square"], res["chi_square"]["overall"]
        if o:
            L.append(f"\nDoes the next state depend on the current one? Chi-square on the {o['transitions']} training transitions "
                     f"of {chi['fold']}: statistic {o['statistic']:.1f}, {o['df']} degrees of freedom, p {pval(o['p_value'])}"
                     + (f" (approximate: {pct(o['share_expected_below_5'], 0)} of the cells expect fewer than 5)"
                        if o["share_expected_below_5"] > 0.2 else "")
                     + ". A small p means dependence of any kind, for example clustered volatility, not that the "
                       "direction can be predicted.\n")
            L.append("| Context | Transitions | Chi-square against order 0 | p | p (Holm) |\n|---|---|---|---|---|")
            for r in sorted(chi["contexts"], key=lambda r: r["p_value"])[:9]:
                L.append(f"| {r['context']} | {r['n_c']} | {r['statistic']:.1f} | {pval(r['p_value'])} | {pval(r['p_value_holm'])} |")
            if len(chi["contexts"]) > 9:
                L.append(f"\nThe 9 contexts with the smallest p of {len(chi['contexts'])}; all are in `summary.json`.")
        sup = res["support_all_test_decisions"]
        L.append(f"\nSupport (FR-07), last fold: {sup['observed_contexts']} of {sup['possible_contexts']} contexts observed, "
                 f"minimum {sup['support_min']}, median {sup['support_median']:.0f}, {pct(sup['share_contexts_below_n_min'], 0)} "
                 f"below n_min. Test decisions: {pct(sup['share_decisions_low_support'], 1)} in low-support and "
                 f"{pct(sup['share_decisions_unsupported'], 1)} in unsupported contexts ({sup['backoff_events']} back-off events).")
        per_fold = ", ".join(f"{n}: {pct(v['share_decisions_unsupported'], 0)}" for n, v in res["support"].items())
        L.append(f"Share of test decisions that backed off, per fold: {per_fold}.")
        unsettled = [d for f in res["folds"] for d in f["unsettled_decisions"]]
        if unsettled:
            L.append(f"\nNot settled: {', '.join(unsettled)} (the holding period ends in January 2020, inside the locked holdout).")
        L.append("")
        for f in figs[key]:
            L.append(f"![{f}]({f})")
        L.append("")
    L.append("## 4. No look-ahead on real data (FR-11-C)\n")
    L.append(f"Each configuration was run on the full snapshot and on the snapshot truncated at {leakage['cut']}, and the "
             "decisions up to the cut-off were compared.\n")
    L.append("| Configuration | Decisions compared | Different |\n|---|---|---|")
    for key, c in leakage["by_configuration"].items():
        L.append(f"| {key} | {c['compared']} | {c['differences']} |")
    key, first = next(iter(results.items()))
    L.append(f"\n## 5. Fold dates (configuration {key})\n")
    L.append("| Fold | Training decisions | Purged | Test decisions |\n|---|---|---|---|")
    for f in first["folds"]:
        L.append(f"| {f['fold']} | {f['train_first']} to {f['train_last']} | {', '.join(f['purged'])} | {f['test_first']} to {f['test_last']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=["yfinance", "synthetic"], default="yfinance")
    ap.add_argument("--start", default="2005-01-03")
    ap.add_argument("--end", default="2019-12-31")
    ap.add_argument("--round", type=int, choices=sorted(ROUNDS), default=2, help="pre-registered round to run")
    ap.add_argument("--out", default="poc_results")
    ap.add_argument("--snapshot-dir", default="snapshots")
    ap.add_argument("--snapshot-id", default=None, help="reuse an existing snapshot, or 'latest' (no download)")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--ledger", default="holdout_ledger.json", help="ledger that counts the configurations (FR-11)")
    args = ap.parse_args(argv)
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    if end >= HOLDOUT_START:
        ap.error("the POC must not use data from the 2020-2025 holdout: --end must be before 2020-01-01")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(args.snapshot_dir)
    symbols = ["SPY", "TLT", "GLD"]
    if args.snapshot_id:
        sid = store.latest() if args.snapshot_id == "latest" else args.snapshot_id
        if sid is None:
            ap.error("no snapshot to reuse: run once without --snapshot-id")
        snap = store.get(sid)
    else:
        if args.provider == "yfinance":
            from stochtrade.data_yfinance import YFinanceProvider
            provider = YFinanceProvider()
        else:
            provider = SyntheticProvider(seed=2026)
        snap = store.create(provider, symbols, start, end)
    print(f"snapshot {snap.id} ({snap.manifest['provider']}), {snap.manifest['rows']} rows", flush=True)
    prices = snap.prices
    prices = prices[prices["date"] <= np.datetime64(end)]       # a reused snapshot may reach into the holdout
    configs = ROUNDS[args.round]
    pre_registered = sum(len(c) for r, c in ROUNDS.items() if r <= args.round)
    # Configurations tried on real data are counted in the ledger (FR-11); a synthetic check is not a trial.
    ledger = None if snap.manifest["provider"] == "synthetic" else HoldoutLedger(args.ledger)

    results, figs, grids = {}, {}, {}
    quality = build_panel(prices, symbols).report.to_dict()
    for group in (("SPY", "TLT", "GLD"), ("SPY", "TLT")):
        for period in sorted({c.get("period", 1) for c in configs.values()}):
            title = f"{' + '.join(group)}, P = {period}"
            grids[title] = feasibility_grid(build_panel(prices, group), group, period)
    for key, spec in configs.items():
        cfg = ExperimentConfig(**spec, start=start, end=end, bootstrap_resamples=args.resamples, snapshot_id=snap.id)
        panel = build_panel(prices, cfg.symbols, end=end, start=start)
        t0 = time.perf_counter()
        res = run_experiment(panel, cfg, ledger=ledger)
        print(f"{key}: {cfg.name} done in {time.perf_counter() - t0:.1f} s; Sharpe "
              f"{num(res['strategies']['markov']['sharpe'])}, BSS {num(res['forecast_quality']['markov']['bss'], 4)}", flush=True)
        results[key] = res
        figs[key] = figures(out, key, res, cfg)
        (out / f"details_{key}.json").write_text(json.dumps(res, default=float))

    cut = "2016-06-30"
    checks = {}
    for key, spec in configs.items():
        cfg = ExperimentConfig(**spec, start=start, end=end)
        panel = build_panel(prices, cfg.symbols, end=end, start=start)
        i = int(np.searchsorted(panel.dates, np.datetime64(cut), side="right") - 1)
        full, short = decision_table(panel, cfg), decision_table(panel.truncated(i), cfg)
        checks[key] = {"compared": len(short), "differences": sum(full[d] != w for d, w in short.items())}
    leakage = {"cut": cut, "by_configuration": checks, "differences": sum(c["differences"] for c in checks.values())}

    meta = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "version": __version__,
            "round": args.round, "configurations_pre_registered": pre_registered,
            "configurations_in_ledger": ledger.configurations_evaluated() if ledger else None,
            "python": platform.python_version()}
    md = report(meta, snap.manifest, quality, results, grids, leakage, figs)
    (out / "POC_RESULTS.md").write_text(md)
    slim = {k: {kk: vv for kk, vv in v.items() if kk not in ("series", "decisions")} for k, v in results.items()}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "snapshot": snap.manifest, "quality": quality,
                                                  "feasibility": grids, "leakage_check": leakage, "results": slim},
                                                 indent=2, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(md.split("## 5.")[0])
    print(f"report written to {out / 'POC_RESULTS.md'}")
    return 0 if leakage["differences"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
