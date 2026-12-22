"""Command line: python -m asr_analytics.cli <command>"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import datasets, engine, pipeline
from .config import get_logger, load_config, path

log = get_logger("cli")


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="asr_analytics", description="ASR Error Analytics pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download-model", help="download Whisper models")
    p.add_argument("models", nargs="+", choices=list(cfg["models"]))
    p = sub.add_parser("fetch-fleurs", help="download FLEURS and register the configured sample")
    p.add_argument("--configs", nargs="+", default=list(cfg["fleurs"]["sample"]), choices=list(datasets.FLEURS_LANGUAGE))
    p.add_argument("--from-folder", type=Path, help="use an already extracted FLEURS folder")
    p = sub.add_parser("transcribe", help="transcribe recordings that a model has not seen")
    p.add_argument("--models", nargs="+", required=True, choices=list(cfg["models"]))
    p.add_argument("--dataset", default=datasets.FLEURS)
    p.add_argument("--language")
    p.add_argument("--condition", choices=["natural", "artificial"], default="natural")
    p.add_argument("--threads", type=int)
    p = sub.add_parser("evaluate", help="score transcriptions and classify errors")
    p.add_argument("--rebuild", action="store_true", help="recompute everything, for example after a rule change")
    sub.add_parser("build-noise", help="create the artificial noise recordings")
    sub.add_parser("remeasure", help="recompute audio quality measurements")
    p = sub.add_parser("benchmark", help="time models on an otherwise idle computer")
    p.add_argument("--models", nargs="+", required=True, choices=list(cfg["models"]))
    p.add_argument("--language", default="en")
    args = parser.parse_args(argv)

    try:
        if args.command == "download-model":
            for m in args.models:
                engine.download_model(m)
        elif args.command == "fetch-fleurs":
            for config in args.configs:
                folder = (args.from_folder / config if args.from_folder
                          else datasets.fetch_fleurs(config, path("data_dir") / "raw" / "fleurs"))
                datasets.register_fleurs(config, folder)
        elif args.command == "transcribe":
            for m in args.models:
                pipeline.transcribe_pending(m, args.dataset, args.language, args.condition, num_threads=args.threads)
        elif args.command == "evaluate":
            pipeline.evaluate_all(args.rebuild)
        elif args.command == "build-noise":
            pipeline.build_noise_experiment()
        elif args.command == "remeasure":
            pipeline.remeasure()
        elif args.command == "benchmark":
            pipeline.speed_benchmark(args.models, args.language)
    except (ValueError, OSError, engine.EngineError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
