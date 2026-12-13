import argparse
import json
import logging
import sys
import os
from simplipy import SimpliPyEngine
from simplipy.io import load_config
from simplipy.asset_manager import (
    install_asset, uninstall_asset, list_assets, get_path
)


def _mode_name(value: str) -> str:
    """A mode name as the CLIs read it: refused as ``simplify(mode=...)`` refuses it, the
    retired ``real`` included."""
    from simplipy.engine import _coerce_mode
    try:
        return _coerce_mode(value).name
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _mode_names(value: str) -> list[str]:
    """A comma-separated list of mode names (``--modes``), each read by :func:`_mode_name`."""
    return [_mode_name(name) for name in value.split(',')]


def _shard_spec(value: str) -> tuple[int, int]:
    """``I/N`` (``--shard``): shard I of N, 0 <= I < N."""
    try:
        index, count = (int(part) for part in value.split('/'))
    except ValueError:
        raise argparse.ArgumentTypeError(f'a shard is I/N, got {value!r}') from None
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f'a shard I/N has 0 <= I < N, got {value!r}')
    return index, count


def _seconds(value: str) -> float:
    """A positive, finite number of seconds (``--judge-fail-s``)."""
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'a number of seconds, got {value!r}') from None
    if not 0 < seconds < float('inf'):
        raise argparse.ArgumentTypeError(f'a positive, finite number of seconds, got {value!r}')
    return seconds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='SimpliPy CLI Tool')
    subparsers = parser.add_subparsers(dest='command_name', required=True)

    find_simplifications_parser = subparsers.add_parser(
        "find-rules",
        help="Mine an engine's rule files (strict, permissive), each in its own mode")
    find_simplifications_parser.add_argument(
        '-e', '--engine', type=str, required=True,
        help='Name of an official engine (e.g., acj-4-llm_0.16) or a local path to an engine configuration file'
    )
    find_simplifications_parser.add_argument('-c', '--config', type=str, required=True, help='Path to the rule-finding configuration file')
    find_simplifications_parser.add_argument(
        '-o', '--output-file', type=str, required=True,
        help='Path of the strict rules file (convention: rules_strict.json). The permissive '
             'sibling is derived from it with the _strict marker replaced: '
             'rules_strict.json writes rules_permissive.json beside it')
    find_simplifications_parser.add_argument('--reset-rules', action='store_true', help='Reset the rules before finding new ones')
    find_simplifications_parser.add_argument(
        '--modes', type=_mode_names, default='strict,permissive',
        help='The modes to mine, comma-separated (default: strict,permissive). The other '
             'file is left as it is, and permissive mines beside the strict file and is offered it')
    find_simplifications_parser.add_argument('-v', '--verbose', action='store_true', help='Print a progress bar')
    # A length split across runs: stop before it, scan its shards anywhere, merge them.
    find_simplifications_parser.add_argument(
        '--stop-after-length', type=int, default=None, metavar='K',
        help='End once a mode completes length K, leaving its checkpoint to split length K+1 from')
    find_simplifications_parser.add_argument(
        '--shard', type=_shard_spec, default=None, metavar='I/N',
        help='Scan shard I of N of the length after the checkpoint (or, of a judge loop '
             'stopped after a round, re-scan shard I of N of the round), write it beside the '
             'mode file and end')
    find_simplifications_parser.add_argument(
        '--from-checkpoint', type=str, default=None, metavar='FILE',
        help='The checkpoint a shard reads (default: <mode file>.checkpoint.json)')
    find_simplifications_parser.add_argument(
        '--merge', type=str, nargs='*', default=None, metavar='SHARD',
        help='Merge the shards of the split length or of its pending judge round (default: '
             'those beside the mode file) and mine on as one machine does after its scan')
    find_simplifications_parser.add_argument(
        '--split-loop', action='store_true',
        help="Split the split length's judge loop too: end after a judge round that leaves "
             'sources to re-scan, for shards of the round and a merge; a plain resume '
             're-scans them itself')
    find_simplifications_parser.add_argument(
        '--judge-processes', type=int, default=4, metavar='N',
        help='Worker processes of the contract judge (default 4); the files and sidecars do '
             'not depend on it')

    # Prune-rules command
    prune_covered_rules_parser = subparsers.add_parser(
        "prune-covered-rules",
        help="Remove the strict rules that the remaining strict rules cover behaviorally")
    prune_covered_rules_parser.add_argument(
        '-e', '--engine', type=str, required=True,
        help='Name of an official engine (e.g., acj-4-llm_0.16) or a local path to an engine configuration file'
    )
    prune_covered_rules_parser.add_argument('-o', '--output-file', type=str, required=True, help='Path to save the pruned strict rules json file')
    prune_covered_rules_parser.add_argument('-v', '--verbose', action='store_true', help='Print progress information')

    # Resolve-rules command
    resolve_rules_parser = subparsers.add_parser("resolve-rules", help="Replace <constant> with actual numeric values in all-numeric rules")
    resolve_rules_parser.add_argument(
        '-e', '--engine', type=str, required=True,
        help='Name of an official engine (e.g., acj-4-llm_0.16) or a local path to an engine configuration file'
    )
    resolve_rules_parser.add_argument('-o', '--output-file', type=str, required=True, help='Path to save the resolved rules json file')
    resolve_rules_parser.add_argument('-v', '--verbose', action='store_true', help='Print progress information')

    # Verify-mine command
    verify_mine_parser = subparsers.add_parser(
        "verify-mine", help="Check a mined rule file against the re-mine gates in its own mode")
    verify_mine_parser.add_argument('rules_file', type=str, help='The mined rule file (its provenance sidecar beside it)')
    verify_mine_parser.add_argument('--mode', required=True, type=_mode_name,
                                    help="The mode the file serves: strict or permissive")
    verify_mine_parser.add_argument(
        '-e', '--engine', type=str, required=True,
        help='Name of an official engine (e.g., acj-4-llm_0.16) or a local path to an engine configuration file (its operators)')
    verify_mine_parser.add_argument('--judge-processes', type=int, default=4, help='Worker processes of the contract judge')
    verify_mine_parser.add_argument(
        '--judge-fail-s', type=_seconds, default=None,
        help="Seconds one judgment may run before the check stops undecided (default 600, the mine's "
             "watchdog); every judge the gates call waits this long, and no verdict changes")
    verify_mine_parser.add_argument('--report', type=str, default=None, help='Write the full report as JSON here')

    # Install command
    install_parser = subparsers.add_parser("install", help="Install an official asset from Hugging Face")
    install_parser.add_argument('name', type=str, help='Name of the asset to install (e.g. acj-4-llm_0.16)')
    install_parser.add_argument('--force', action='store_true', help='Force reinstall even if already installed')

    # Remove command
    remove_parser = subparsers.add_parser("remove", help="Remove an installed asset")
    remove_parser.add_argument('name', type=str, help='Name of the asset to remove (e.g. acj-4-llm_0.16)')

    # List command
    list_parser = subparsers.add_parser("list", help="List available or installed assets")
    list_parser.add_argument('--type', choices=['engine', 'test-data', 'all'], default='all', help='Type of asset to list')
    list_parser.add_argument('--installed', action='store_true', help='List only installed assets')

    args = parser.parse_args(argv)
    # The CLI is the application, so it shows the library's log records (install progress
    # included) on stderr; a library caller configures logging itself.
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    # Execute the command
    match args.command_name:
        case 'find-rules':
            try:
                engine_config_path = get_path(args.engine)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)

            if args.verbose:
                print(f'Finding simplifications with engine {engine_config_path}')

            # SimpliPyEngine.from_config now receives a guaranteed valid path
            engine = SimpliPyEngine.from_config(engine_config_path)

            output_dir = os.path.dirname(args.output_file)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            rule_finding_config = load_config(args.config)

            # FAIL-CLOSED config validation: a key the CLI does not forward would
            # otherwise be ignored silently, and the mined artifact would not match
            # what its config claims (this shipped once: `prune: covered` never ran).
            known_keys = {
                'max_source_pattern_length', 'max_target_pattern_length',
                'dummy_variables', 'extra_internal_terms', 'n_samples',
                'constants_fit_challenges', 'constants_fit_retries', 'rtol', 'atol',
                'min_informative', 'seed', 'confirm',
                'relaxed_kruskal', 'prune', 'proposals',
                'promote_sorts', 'symbolic_gate', 'snapshot_at', 'interval_node_budget',
                'offer_final_rules', 'operator_max_length'}
            unknown_keys = sorted(set(rule_finding_config) - known_keys)
            if unknown_keys:
                print(f'Error: unknown key(s) in {args.config}: {", ".join(unknown_keys)}. '
                      f'Known keys: {", ".join(sorted(known_keys))}', file=sys.stderr)
                sys.exit(1)

            # KEY-AWARE path resolution: `proposals` is an INPUT that lives next to
            # the config, so a relative spelling resolves against the CONFIG's directory
            # (the former io.py value-sniffing pass only caught `./`-prefixed spellings;
            # `proposals.json` silently stayed CWD-relative). `snapshot_at` values are
            # OUTPUTS and resolve against the output file's directory below.
            proposals = rule_finding_config.get('proposals', None)
            if isinstance(proposals, str) and not os.path.isabs(proposals):
                proposals = os.path.join(
                    os.path.dirname(os.path.abspath(args.config)), proposals)

            engine.find_rules(
                max_source_pattern_length=rule_finding_config['max_source_pattern_length'],
                max_target_pattern_length=rule_finding_config['max_target_pattern_length'],
                dummy_variables=rule_finding_config.get('dummy_variables', None),
                extra_internal_terms=rule_finding_config.get('extra_internal_terms', None),
                X=rule_finding_config['n_samples'],
                constants_fit_challenges=rule_finding_config.get('constants_fit_challenges', 16),
                constants_fit_retries=rule_finding_config['constants_fit_retries'],
                rtol=rule_finding_config.get('rtol', 1e-9),
                atol=rule_finding_config.get('atol', 1e-12),
                min_informative=rule_finding_config.get('min_informative', None),
                seed=rule_finding_config.get('seed', 42),
                confirm=rule_finding_config.get('confirm', True),
                relaxed_kruskal=rule_finding_config.get('relaxed_kruskal', True),
                proposals=proposals,
                promote_sorts=rule_finding_config.get('promote_sorts', True),
                symbolic_gate=rule_finding_config.get('symbolic_gate', True),
                interval_node_budget=rule_finding_config.get('interval_node_budget', None),
                offer_final_rules=rule_finding_config.get('offer_final_rules', True),
                operator_max_length=rule_finding_config.get('operator_max_length', None),
                # Ladder re-use: {source_length: path} emits the shorter cells of the same
                # `j` as the climb passes through them. Paths are resolved relative to the
                # output file's directory so a config stays portable across boxes.
                snapshot_at={
                    int(k): v if os.path.isabs(v) else os.path.join(
                        os.path.dirname(os.path.abspath(args.output_file)), v)
                    for k, v in (rule_finding_config.get('snapshot_at') or {}).items()},
                output_file=args.output_file,
                modes=args.modes,
                reset_rules=args.reset_rules,
                prune=rule_finding_config.get('prune', False),
                stop_after_length=args.stop_after_length,
                shard=args.shard,
                merge=args.merge,
                checkpoint_file=args.from_checkpoint,
                split_loop=args.split_loop,
                judge_processes=args.judge_processes,
                verbose=args.verbose)

        case 'verify-mine':
            from simplipy.mining import verify_mine
            try:
                engine_config_path = get_path(args.engine)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)
            limit = {} if args.judge_fail_s is None else {'judge_fail_s': args.judge_fail_s}
            report = verify_mine(args.rules_file, args.mode, load_config(engine_config_path)['operators'],
                                 judge_processes=args.judge_processes, **limit)
            # the host's libm beside the mine's, before the gates: a gate can fail on a host
            # whose libm rounds a function differently
            from simplipy._evaluation import libm_summary
            print(libm_summary(report['libm']))
            for name, gate in report['gates'].items():
                print(f'{"ok  " if gate["ok"] else "FAIL"} {name}: {gate["count"]}'
                      + ('' if gate['ok'] else f'  e.g. {gate["examples"][:3]}'))
            by_name = report['overlaps_refused_by']
            print(f'     overlaps refused: {len(report["overlaps_refused"])} '
                  f'({", ".join(f"{k} {v}" for k, v in by_name.items()) or "none"}); '
                  f'left undecided by the mint: {len(report["overlaps_undecided"])}; '
                  f'beyond the cell: {report["overlaps_beyond_cell"]}; '
                  f'left unjoined by the prefilter: {len(report["overlaps_prefilter"])}')
            if report['basis']:
                print(f'     basis: {report["basis"]["proved"]} proved, '
                      f'{report["basis"]["evidence"]} on evidence alone')
            if args.report:
                with open(args.report, 'w') as f:
                    json.dump(report, f, indent=2)
            print(f'{args.rules_file} ({report["mode"]}): ' + ('all gates hold' if report['ok'] else 'GATES FAIL'))
            sys.exit(0 if report['ok'] else 1)

        case 'prune-covered-rules':
            try:
                engine_config_path = get_path(args.engine)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)

            engine = SimpliPyEngine.from_config(engine_config_path)
            n_before = len(engine.simplification_rules)
            n_pruned = engine.prune_covered_rules(verbose=args.verbose, rule_mode='strict')

            output_dir = os.path.dirname(args.output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)

            with open(args.output_file, 'w') as f:
                json.dump(engine.simplification_rules, f, indent=4)

            print(f'Pruned {n_pruned} covered rules ({n_before} -> {len(engine.simplification_rules)})')
            print(f'Saved to {args.output_file}')

        case 'resolve-rules':
            try:
                engine_config_path = get_path(args.engine)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)

            engine = SimpliPyEngine.from_config(engine_config_path)
            n_resolved = engine.resolve_constant_rules(verbose=args.verbose)

            output_dir = os.path.dirname(args.output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)

            with open(args.output_file, 'w') as f:
                json.dump(engine.simplification_rules, f, indent=4)

            print(f'Resolved {n_resolved} rules ({len(engine.simplification_rules)} total)')
            print(f'Saved to {args.output_file}')

        case 'install':
            try:
                installed = install_asset(args.name, force=args.force)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)
            if not installed:
                sys.exit(1)

        case 'remove':
            try:
                removed = uninstall_asset(args.name)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'Error: {e}', file=sys.stderr)
                sys.exit(1)
            if not removed:
                sys.exit(1)

        case 'list':
            if args.type in ['engine', 'all']:
                list_assets('engine', installed_only=args.installed)
            if args.type == 'all':
                print()  # Spacer
            if args.type in ['test-data', 'all']:
                list_assets('test-data', installed_only=args.installed)

        case _:
            parser.print_help()
            sys.exit(1)


if __name__ == '__main__':
    main()
