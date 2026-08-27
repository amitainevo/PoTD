"""Entry point: `python -m potd.cli <command> ...`.

Commands land here as thin wrappers; the science lives in the modules. Later phases add
`attack` and `verify` subcommands without changing this dispatch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import constants, paths, report
from . import spec as spec_mod

TRANSCRIPTS_ROOT = paths.TRANSCRIPTS_ROOT


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="path to a YAML config (may use `extends:`)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="dotted override, e.g. --set train.steps_per_segment=10 (repeatable)")


def _load_spec(args) -> spec_mod.ExperimentSpec:
    return spec_mod.load(args.config, args.overrides)


def transcript_path(spec, name: str | None = None) -> Path:
    return TRANSCRIPTS_ROOT / spec.tier / (name or spec.run_id)


# ---------------------------------------------------------------------------------------

def cmd_config(args) -> int:
    spec = _load_spec(args)
    print(report.markdown_table([spec.summary()]))
    if args.full:
        import json

        print(json.dumps(spec.to_dict(), indent=2))
    return 0


def cmd_data(args) -> int:
    from . import datapoints as datapoints_mod
    from . import trainer as trainer_mod

    spec = _load_spec(args)
    p = trainer_mod.prepare(spec)
    info = datapoints_mod.describe(p.base_index, p.partition)
    info["s"] = p.seed_info["s"]
    print(report.markdown_table([info]))
    return 0


def cmd_train(args) -> int:
    from . import trainer as trainer_mod

    spec = _load_spec(args)
    root = Path(args.out) if args.out else transcript_path(spec, args.name)
    print(report.markdown_table([spec.summary()]))
    t = trainer_mod.train_honest(spec, root, overwrite=args.overwrite,
                                 provenance_note=args.note)
    rows = t.metrics_table()
    report.emit(spec.tier, f"train-{root.name}", rows,
                summary={"spec": spec.summary(), "transcript": str(root),
                         "disk_bytes": t.disk_usage_bytes()})
    return 0


def cmd_measure(args) -> int:
    from .metrics import weights as weight_metrics
    from .transcript import Transcript

    t = Transcript.load(args.transcript)
    rows = weight_metrics.segment_displacements(t)
    import numpy as np

    disp = np.array([r["displacement"] for r in rows], dtype=float)
    scores = weight_metrics.local_outlier_scores(disp)
    for row, s in zip(rows, scores):
        row["local_outlier_z"] = float(s)
    meta = {r.index: r for r in t.records}
    for row in rows:
        rec = meta.get(row["checkpoint"])
        if rec is not None:
            row["val_loss"] = rec.metrics.get("val_loss")
            row["source"] = rec.source
    tier = t.manifest["spec"]["tier"]
    report.emit(tier, f"weights-{Path(args.transcript).name}", rows,
                summary={"transcript": str(args.transcript), "provenance": t.provenance})
    return 0


def cmd_attack_glue(args) -> int:
    from .attacks import glue as glue_mod
    from .transcript import Transcript

    a = Transcript.load(args.a)
    b = Transcript.load(args.b)
    out = Path(args.out) if args.out else a.root.parent / constants.GLUED_RUN
    glued = glue_mod.glue(a, b, out, glue_after=args.glue_after,
                          b_start=args.b_start, overwrite=args.overwrite)
    print(f"{glued}\n  {glued.provenance['note']}")
    print(report.markdown_table(glued.metrics_table(),
                                ["checkpoint", "step", "segment", "source"]))
    return 0


def cmd_checks(args) -> int:
    from . import checks as checks_mod
    from . import trainer as trainer_mod
    from .transcript import Transcript

    t = Transcript.load(args.transcript)
    spec = checks_mod.claimed_spec(t)
    prepared = trainer_mod.prepare(spec)
    results, raw = checks_mod.cheap_checks(t, prepared, z_threshold=args.z_threshold)

    print("== validation-loss trajectory (recomputed on the claimed D_v) ==")
    print(report.markdown_table(raw["val_loss"]))
    print("\n== weight displacement ==")
    print(report.markdown_table(raw["displacement"]))
    print("\n== Section 4.1 checks ==")
    print(report.markdown_table(checks_mod.summarize(results)))
    q = checks_mod.suspicious_segments(results)
    print(f"\nsuspicious segments Q (cheap checks only): {q or 'none'}")

    name = Path(args.transcript).name
    report.emit(spec.tier, f"checks-{name}", checks_mod.summarize(results),
                summary={"suspicious_segments": q, "transcript": str(args.transcript)},
                print_table=False)
    report.write_rows(report.result_dir(spec.tier, f"checks-{name}") / "val_loss.csv",
                      raw["val_loss"])
    report.write_rows(report.result_dir(spec.tier, f"checks-{name}") / "displacement.csv",
                      raw["displacement"])
    return 0


def cmd_experiment(args) -> int:
    spec = _load_spec(args)
    phase = constants.PHASE_OF[args.name]
    workdir = Path(args.workdir) if args.workdir else TRANSCRIPTS_ROOT / spec.tier / phase
    calibrate = not args.no_holdout_calibration
    if args.name == "glue":
        from .experiments import glue_attack

        out = glue_attack.run(spec, workdir, glue_after=args.glue_after,
                              b_start=args.b_start, reuse=args.reuse,
                              calibrate_on_holdout=calibrate,
                              epsilon_replicates=args.replicates)
    elif args.name == "memorization":
        from .experiments import memorization as memorization_exp

        out = memorization_exp.run(spec, workdir, reuse=args.reuse, replicates=args.replicates,
                                   calibrate_on_holdout=calibrate,
                                   branch_after=args.branch_after, glue_after=args.glue_after)
    elif args.name == "addition":
        from .experiments import data_addition

        modes = tuple(args.modes.split(",")) if args.modes else ("extra_steps",)
        out = data_addition.run(spec, workdir, reuse=args.reuse, replicates=args.replicates,
                                calibrate_on_holdout=calibrate,
                                modes=modes, retrain_forward=args.retrain_forward)
    elif args.name == "subtraction":
        from .experiments import subtraction

        modes = tuple(args.modes.split(",")) if args.modes else constants.SUBTRACTION_MODES
        kappas = (tuple(float(x) for x in args.kappas.split(","))
                  if args.kappas else constants.SUBTRACTION_FRACTIONS)
        # --replicates is the hardware-noise draw count (as in every phase); the attack's draw
        # seeds stay at 1 here -- the 20-seed lambda sweep is a full-scale task (G8).
        out = subtraction.run(spec, workdir, reuse=args.reuse,
                              epsilon_replicates=args.replicates,
                              calibrate_on_holdout=calibrate,
                              modes=modes, kappas=kappas,
                              retrain_forward=args.retrain_forward)
    elif args.name == "reorder":
        from .experiments import reorder as reorder_exp

        # Section 4.3 data-order test vs the reorder / substitution attack. The attack keeps the
        # honest weights, so there is no re-execution (epsilon n/a); the App-B test is inference-only.
        # --n-t overrides the flagging n_t (default: every point the claimed order puts in a segment).
        out = reorder_exp.run(spec, workdir, reuse=args.reuse, n_t=args.n_t,
                              calibrate_on_holdout=calibrate)
    elif args.name == "init_spoof":
        from .experiments import init_spoof

        # Section 4.3 initialization spoofing vs Appendix-A step 3. No calibration and no
        # re-execution: step 3 is an exact recompute-and-compare, so --replicates and
        # --no-holdout-calibration do not apply. --deltas overrides the perturbation sweep.
        deltas = (tuple(float(x) for x in args.deltas.split(","))
                  if args.deltas else constants.INIT_PERTURBATION_DELTAS)
        out = init_spoof.run(spec, workdir, reuse=args.reuse, deltas=deltas)
    elif args.name == "verify":
        from .experiments import verify as verify_exp

        # Self-contained Appendix A: trains its own A + held-out B, builds one glue attack, and
        # verifies each. --replicates is the re-execution count for step 6 and epsilon calibration.
        out = verify_exp.run(spec, workdir, reuse=args.reuse, glue_after=args.glue_after,
                             epsilon_replicates=args.replicates, calibrate_on_holdout=calibrate)
    elif args.name == "detection_power":
        from .experiments import detection_power

        # Analysis (not a phase): detection probability vs the Verifier sampling fraction alpha.
        # One full grid per transcript is sub-sampled for each alpha (no per-alpha forward pass);
        # detection is averaged over --seeds training seeds x --subsamples random alpha-subsamples,
        # reporting recall AND the honest FPR plus a per-step timing/memory/compute/cost ledger.
        # The run is strictly sequential and overwrites each seed's transcripts (bounded memory).
        seeds_count = args.seeds if args.seeds is not None else constants.DETECTION_SEEDS
        subsamples = (args.subsamples if args.subsamples is not None
                      else constants.DETECTION_SUBSAMPLES)
        alphas = (tuple(float(x) for x in args.alphas.split(",")) if args.alphas
                  else constants.DETECTION_ALPHAS)
        scenarios = (tuple(args.scenarios.split(",")) if args.scenarios
                     else constants.DETECTION_SCENARIOS)
        out = detection_power.run(
            spec, workdir, seeds_count=seeds_count, subsamples=subsamples, alphas=alphas,
            scenarios=scenarios, keep_transcripts=args.keep_transcripts, reuse=args.reuse,
            result_dir=report.result_dir(spec.tier, f"{phase}-{args.name}"))
    else:  # pragma: no cover - argparse restricts the choices
        raise ValueError(f"unknown experiment {args.name}")

    d = report.result_dir(spec.tier, f"{phase}-{args.name}")
    for table, rows in out["tables"].items():
        report.write_rows(d / f"{table}.csv", rows)
        print(f"\n== {table} ==")
        print(report.markdown_table(rows))
    report.write_json(d / paths.SUMMARY_FILE, out["summary"])
    verdicts = out["summary"].get("verdicts")
    if verdicts:
        print("\n== verdicts ==")
        print(report.markdown_table([{"config": k, **v} for k, v in verdicts.items()]))
    eps = out["summary"].get("epsilon")
    if eps is None:
        # init_spoof (exact W_0 recompute, step 3) and reorder (inference-only App-B data-order
        # test) do no re-execution, so there is no (epsilon, delta) reproducibility threshold.
        print("\nepsilon = n/a (inference-only detector; no re-execution)")
    else:
        print(f"\nepsilon = {eps:.3e} "
              f"(from {len(out['summary']['epsilon_calibration_errors'])} honest re-executions)")
    print(f"raw results: {d}")
    return 0


def cmd_verify(args) -> int:
    """Appendix A on one transcript: recompute, flag Q, retrain, accept/reject, and cost it."""
    from . import checks as checks_mod
    from . import trainer as trainer_mod
    from . import verify as verify_mod
    from .experiments import verify as verify_exp
    from .transcript import Transcript

    t = Transcript.load(args.transcript)
    spec = checks_mod.claimed_spec(t)  # the Verifier works only from the claimed M
    prepared = trainer_mod.prepare(spec)
    alpha, beta = spec.protocol.alpha, spec.protocol.beta
    p = spec.protocol.p_quantiles[0] if spec.protocol.p_quantiles else constants.SUBTRACTION_P

    thresholds: float | dict = constants.Z_THRESHOLD
    epsilon = spec.protocol.epsilon
    if args.holdout:
        b = Transcript.load(args.holdout)
        spec_b = checks_mod.claimed_spec(b)
        prepared_b = trainer_mod.prepare(spec_b)
        thresholds = verify_exp._calibrate_thresholds(
            spec_b, prepared_b, b, alpha=alpha, beta=beta, p=p,
            margin=constants.THRESHOLD_MARGIN, window=constants.OUTLIER_WINDOW,
        )
        cal: list[float] = []
        for seg in sorted({1, min(spec_b.protocol.num_segments, 2)}):
            cal.extend(checks_mod.reexecution_errors(b, seg, spec=spec_b, replicates=(0,)))
        epsilon = checks_mod.calibrate_epsilon(cal)

    rep = verify_mod.verify(t, thresholds=thresholds, epsilon=epsilon, prepared=prepared)

    name = Path(args.transcript).name
    outdir = report.result_dir(spec.tier, f"verify-{name}")
    report.write_rows(outdir / "verify_checks.csv",
                      [{"config": name, **r} for r in rep.check_rows()])
    report.write_rows(outdir / "verify_verdict.csv", [rep.verdict_row(name)])
    report.write_rows(outdir / "verify_cost.csv", rep.cost_rows(name))
    report.write_json(outdir / paths.SUMMARY_FILE, {
        "verdict": rep.verdict, "Q": rep.Q, "reason": rep.reason,
        "steps_run": rep.steps_run, "steps_skipped": rep.steps_skipped,
        "epsilon": epsilon, "thresholds_used": thresholds,
        "cost": rep.cost.summary(), "transcript": str(t.root),
    })

    print(f"\n{t}\n  verdict: {rep.verdict.upper()}   Q = {rep.Q or 'none'}")
    if rep.reason:
        print("  reason: " + ", ".join(
            f"seg {r['segment']}: {r['check']}" for r in rep.reason))
    print(f"  steps not built (skeleton): {rep.steps_skipped or 'none'}")
    print("\n== verifier compute (Appendix A.1) ==")
    print(report.markdown_table(
        rep.cost_rows(name),
        ["config", "step", "inference_passes", "training_passes", "flops", "pct_of_training"],
    ))
    print(f"\n  verifier / training = {rep.cost.verifier_pct:.3f}%  "
          f"(alpha={alpha}, |Q|={len(rep.Q)}, m={spec.protocol.num_segments}); "
          f"raw results: {outdir}")
    return 0


def cmd_figures(args) -> int:
    """Render the paper's plot types from a results directory. No training, no transcripts.

    Deliberately decoupled from the experiments: a figure is a view over `results/.../*.csv`, so
    restyling or fixing a plot costs seconds instead of a re-run, and results measured weeks ago
    still render.
    """
    from . import figures as figures_mod

    only = tuple(args.only.split(",")) if args.only else None
    if args.results_dir:
        written, skipped = figures_mod.render_directory(args.results_dir, only=only)
    else:
        tier_dir = report.RESULTS_ROOT / args.tier
        if not tier_dir.is_dir():
            print(f"no results for tier '{args.tier}' at {tier_dir}")
            return 1
        written, skipped = figures_mod.render_tier(tier_dir, only=only)

    for path in written:
        print(f"wrote {path}")
    for reason in skipped:
        print(f"[skipped] {reason}")
    print(f"\n{len(written)} figure(s) written, {len(skipped)} skipped")
    return 0 if written else 1


def cmd_check(args) -> int:
    from .transcript import Transcript

    t = Transcript.load(args.transcript)
    problems = t.verify_integrity()
    print(f"{t}\ncheckpoints: {t.num_checkpoints}  disk: {t.disk_usage_bytes() / constants.BYTES_PER_MB:.1f} MB")
    if problems:
        print("INTEGRITY FAILURES:")
        for p in problems:
            print(f"  {p}")
        return 1
    print("integrity: OK")
    return 0


def cmd_prune(args) -> int:
    from .transcript import Transcript

    t = Transcript.load(args.transcript)
    keep = set(int(x) for x in args.keep.split(",")) if args.keep else set()
    dropped = t.prune_optim(keep)
    print(f"dropped optimizer state for checkpoints: {dropped or 'none'}")
    print(f"disk now: {t.disk_usage_bytes() / constants.BYTES_PER_MB:.1f} MB")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="potd", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("config", help="print the resolved configuration")
    _add_config_args(p)
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("data", help="commit to D, derive s, and describe the partition")
    _add_config_args(p)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("train", help="produce an honest transcript")
    _add_config_args(p)
    p.add_argument("--name", default=None, help="transcript directory name (default: run_id)")
    p.add_argument("--out", default=None, help="explicit transcript path")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("measure", help="weight-space metrics for a transcript")
    p.add_argument("--transcript", required=True)
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("attack", help="build a dishonest transcript")
    asub = p.add_subparsers(dest="attack", required=True)
    g = asub.add_parser("glue", help="splice run B's later checkpoints onto run A")
    g.add_argument("--a", required=True, help="honest transcript A")
    g.add_argument("--b", required=True, help="independent honest transcript B")
    g.add_argument("--out", default=None)
    g.add_argument("--glue-after", type=int, required=True, dest="glue_after")
    g.add_argument("--b-start", type=int, default=None, dest="b_start")
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=cmd_attack_glue)

    p = sub.add_parser("checks", help="run the Section 4.1 checks on a transcript")
    p.add_argument("--transcript", required=True)
    p.add_argument("--z-threshold", type=float, default=constants.Z_THRESHOLD, dest="z_threshold")
    p.set_defaults(func=cmd_checks)

    p = sub.add_parser("experiment", help="run a phase experiment end to end")
    _add_config_args(p)
    p.add_argument("name", choices=sorted(constants.PHASE_OF))
    p.add_argument("--workdir", default=None)
    p.add_argument("--glue-after", type=int, default=None, dest="glue_after")
    p.add_argument("--b-start", type=int, default=None, dest="b_start")
    p.add_argument("--branch-after", type=int, default=None, dest="branch_after",
                   help="memorization only: last honestly-trained checkpoint before interpolation")
    p.add_argument("--replicates", type=int, default=4,
                   help="hardware-noise draws per re-execution (the paper uses 4 seeds)")
    p.add_argument("--modes", default=None,
                   help="addition: extra_steps,larger_batches; "
                        "subtraction: resample_retained,fewer_steps")
    p.add_argument("--kappas", default=None,
                   help="subtraction only: comma-separated subtraction rates, e.g. 0,0.05,0.5,0.95")
    p.add_argument("--deltas", default=None,
                   help="init_spoof only: comma-separated perturbation magnitudes bracketing "
                        "INIT_ATOL, e.g. 1e-8,1e-7,1e-6,1e-5")
    p.add_argument("--n-t", type=int, default=None, dest="n_t",
                   help="reorder only: Appendix-B n_t, the number of a claimed segment's points the "
                        "data-order test scores (default: every point the claimed order assigns)")
    p.add_argument("--seeds", type=int, default=None,
                   help="detection_power only: number of training seeds averaged over "
                        "(default DETECTION_SEEDS=8; App G.3 uses 20)")
    p.add_argument("--subsamples", type=int, default=None,
                   help="detection_power only: random alpha-subsamples per seed "
                        "(default DETECTION_SUBSAMPLES=16)")
    p.add_argument("--alphas", default=None,
                   help="detection_power only: comma-separated alpha grid (default the log grid "
                        "DETECTION_ALPHAS)")
    p.add_argument("--scenarios", default=None,
                   help="detection_power only: comma-separated subset of "
                        "subtraction,reorder,interpolation")
    p.add_argument("--keep-transcripts", action="store_true", dest="keep_transcripts",
                   help="detection_power only: keep the last seed's transcripts instead of cleaning "
                        "the workdir at the end")
    p.add_argument("--no-holdout-calibration", action="store_true",
                   dest="no_holdout_calibration",
                   help="use the fixed z_threshold=4.0 instead of calibrating the outlier "
                        "thresholds on a held-out honest run (for before/after comparisons)")
    p.add_argument("--retrain-forward", action="store_true", dest="retrain_forward",
                   help="addition only: retrain every later segment too (fully consistent "
                        "transcript, more compute)")
    p.add_argument("--reuse", action="store_true", help="reuse existing honest transcripts")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("verify", help="run the Appendix A combined protocol on one transcript")
    p.add_argument("--transcript", required=True, help="the transcript to accept or reject")
    p.add_argument("--holdout", default=None,
                   help="an independent honest transcript B, for out-of-sample threshold and "
                        "epsilon calibration (else uncalibrated defaults are used)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("figures", help="render the paper's plot types from a results directory")
    p.add_argument("--results-dir", default=None, dest="results_dir",
                   help="one phase directory, e.g. results/test/phase2-memorization")
    p.add_argument("--tier", default="test",
                   help="render every phase under results/<tier>/ (ignored with --results-dir)")
    # Spelled out rather than imported from potd.figures, so building the parser for any other
    # subcommand does not drag matplotlib in. figures.FIGURE_KINDS validates the value anyway.
    p.add_argument("--only", default=None,
                   help="comma-separated subset of: displacement, val_loss, "
                        "memorization_matrix, memorization_over_time, retraining, decay, "
                        "lambda_vs_kappa, frac_above_p50, frac_below_p10, "
                        "delta_m_histogram, data_order, init_deviation, "
                        "detection_vs_alpha, detection_joint, resource_breakdown")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("check", help="verify transcript integrity hashes")
    p.add_argument("--transcript", required=True)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("prune", help="drop optimizer states except --keep=0,9,10")
    p.add_argument("--transcript", required=True)
    p.add_argument("--keep", default="")
    p.set_defaults(func=cmd_prune)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
