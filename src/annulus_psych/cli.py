from __future__ import annotations

import argparse

from .psych import demo, list_contexts, list_domains, list_instruments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the AnnulusPSYCH package.")
    parser.add_argument("--list-instruments", action="store_true")
    parser.add_argument("--list-domains", action="store_true")
    parser.add_argument("--list-contexts", action="store_true")
    parser.add_argument("--demo", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_instruments:
        print("\n".join(list_instruments()))
        return 0
    if args.list_domains:
        print("\n".join(list_domains()))
        return 0
    if args.list_contexts:
        print("\n".join(list_contexts()))
        return 0
    if args.demo:
        demo()
        return 0
    parser.print_help()
    return 0
