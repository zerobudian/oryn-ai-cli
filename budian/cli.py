import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .config import Config, load
from .hardware import detect, recommend
from .model import audit_adapter, inspect_model
from .repository import fetch
from .runtime import preflight, start, status, stop
from .optimization import resolve, tuning_grid
from .decision_models import download as download_decision


def output(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(prog="budian", description="Budian AI — AI CLI by vLLM")
    parser.add_argument("--config", default="budian.json")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("init")
    sub.add_parser("gpu")
    sub.add_parser("download")
    sub.add_parser("safety-download")
    sub.add_parser("optimization-plan")
    sub.add_parser("tuning-grid")
    cfg = sub.add_parser("config", help="show or update validated configuration")
    cfg_sub = cfg.add_subparsers(dest="config_action", required=True)
    cfg_sub.add_parser("show")
    setter = cfg_sub.add_parser("set")
    setter.add_argument("key", help="configuration key, e.g. retention or repository.repo_id")
    setter.add_argument("value", help="JSON scalar or literal string")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--full-hash", action="store_true")
    inspect.add_argument("--output")
    adapter = sub.add_parser("inspect-adapter")
    adapter.add_argument("--path", required=True)
    adapter.add_argument("--output", required=True)
    sub.add_parser("recommend")
    sub.add_parser("preflight")
    sub.add_parser("start")
    sub.add_parser("stop")
    sub.add_parser("status")
    args = parser.parse_args()
    try:
        if args.action == "init":
            if Path(args.config).exists():
                raise ValueError("config already exists")
            Config().save(args.config)
            output({"config": args.config, "repository": "待配置"})
            return
        if args.action == "gpu":
            output(detect())
            return
        config = load(args.config)
        if args.action == "config":
            if args.config_action == "set":
                parts = args.key.split(".")
                obj = config.repository if len(parts) == 2 and parts[0] == "repository" else config
                if len(parts) > 2 or (len(parts) == 2 and parts[0] != "repository") or parts[-1] not in obj.__dataclass_fields__:
                    raise ValueError("unknown configuration key")
                if parts[-1] == "repository":
                    raise ValueError("set individual repository fields")
                try:
                    value = json.loads(args.value)
                except ValueError:
                    value = args.value
                setattr(obj, parts[-1], value)
                config.validate()
                config.save(args.config)
            output(asdict(config))
        elif args.action == "inspect":
            report = inspect_model(config.repository.path, args.full_hash)
            if args.output:
                Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
                output({"report": args.output, "tensors": len(report["tensors"])})
            else:
                output(report)
        elif args.action == "inspect-adapter":
            report = audit_adapter(config.repository.path, args.path)
            Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
            output({"report": args.output})
        elif args.action == "recommend":
            output(recommend(inspect_model(config.repository.path), detect(), config))
        elif args.action == "download":
            output(fetch(config))
        elif args.action == "safety-download":
            output(download_decision(config))
        elif args.action == "optimization-plan":
            output(resolve(config, detect()))
        elif args.action == "tuning-grid":
            output(tuning_grid(config, detect()))
        elif args.action == "preflight":
            result = preflight(config)
            output(result)
            if not result["ready"]:
                sys.exit(2)
        elif args.action == "start":
            output(start(config, args.config))
        elif args.action == "stop":
            output(stop(config))
        elif args.action == "status":
            output(status(config))
    except (OSError, ValueError, TypeError, KeyError, ImportError) as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
