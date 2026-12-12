
"""Entry point for training, test prediction and repeatable evaluation."""

import argparse
from pathlib import Path

from .evaluation import compare
from .pipeline import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_OUTPUT, DEFAULT_REPEAT_COUNT, METHOD_LABELS
from .pipeline import holdout, print_repeat_summary, print_summary, repeat_holdout, test, train_full


def main():
    cli = argparse.ArgumentParser(description="ALICE-M1 trajectory classification")
    parser = cli.add_subparsers(dest="mode", required=True)
    for mode in ("holdout", "repeat", "train", "test", "evaluate"):
        sub = parser.add_parser(mode)
        sub.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
        sub.add_argument("--seed", type=int, default=None if mode in {"holdout", "repeat"} else 42,
                         help="holdout: 생략하면 40~55 중 선택. repeat: 시드 목록 추출을 고정하는 값")
        if mode != "evaluate":
            sub.add_argument("--method", choices=METHOD_LABELS, default="coordination")
        if mode in {"train", "test"}:
            sub.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        if mode != "train":
            sub.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        if mode in {"holdout", "repeat", "evaluate"}:
            sub.add_argument("--test-fraction", type=float, default=.25)
        if mode in {"holdout", "repeat", "test"}:
            sub.add_argument("--threshold", type=float, default=.5)
        if mode == "test":
            sub.add_argument("input", type=Path, help="A CSV, folder, or ZIP")
            sub.add_argument("--labels", type=Path)
        if mode in {"repeat", "evaluate"}:
            sub.add_argument("--repeats", type=int, default=DEFAULT_REPEAT_COUNT)
        if mode == "evaluate":
            sub.add_argument("--no-ordered", action="store_true")
            sub.add_argument("--include-adaptive", action="store_true")
    args = cli.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32 - 20000:
        cli.error("--seed is outside the supported nonnegative range.")
    if args.mode == "train":
        packet = train_full(args.data_root, args.model, seed=args.seed, method=args.method)
        print(f"모델 저장 · {METHOD_LABELS[packet['method']]} · {packet['n_train']}개 · {args.model}")
    elif args.mode == "test":
        run = test(args.input, args.labels, data_root=args.data_root, model_path=args.model,
                   output_dir=args.output, seed=args.seed, method=args.method, threshold=args.threshold)
        print_summary(run)
    elif args.mode == "holdout":
        print_summary(holdout(args.data_root, args.output, seed=args.seed, test_fraction=args.test_fraction,
                              method=args.method, threshold=args.threshold))
    elif args.mode == "repeat":
        summary = repeat_holdout(args.data_root, args.output, repeats=args.repeats, seed=args.seed,
                                 test_fraction=args.test_fraction, method=args.method, threshold=args.threshold)
        print_repeat_summary(summary)
    else:
        if args.repeats < 1:
            cli.error("--repeats must be at least one.")
        methods = ("compact", "coordination", "adaptive") if args.include_adaptive else ("compact", "coordination")
        summary = compare(args.data_root, args.output, seed=args.seed, repeats=args.repeats,
                          test_fraction=args.test_fraction, include_ordered=not args.no_ordered, methods=methods)
        print(summary.loc[summary["scope"].eq("all"),
                          ["protocol", "model", "accuracy", "balanced_accuracy", "auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()