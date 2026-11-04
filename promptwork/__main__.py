"""One command interface for data preparation, scoring and diagnostics."""
import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, usage='python -m promptwork COMMAND [flags]')
    parser.add_argument('command', choices=('prepare','score','controls','analyze-controls','summarize','check-observer','compare'))
    if not argv or argv[0] in ('-h','--help'):
        parser.print_help()
        return 0
    command = parser.parse_args(argv[:1]).command
    rest = argv[1:]
    if command == 'prepare':
        sources = {'wildchat':'wildchat','wildfeedback':'wildfeedback','wildfeedback-curated':'wildfeedback_curated'}
        if not rest or rest[0] not in sources:
            parser.error('prepare needs wildchat, wildfeedback or wildfeedback-curated')
        from importlib import import_module
        return import_module('.loaders.'+sources[rest[0]],'promptwork').main(rest[1:])
    if command == 'score':
        axes_parser = argparse.ArgumentParser(add_help=False)
        axes_parser.add_argument('--axes',default='gaussian,observer')
        axes, remaining = axes_parser.parse_known_args(rest)
        chosen = axes.axes.split(',')
        if len(set(chosen)) != len(chosen) or not set(chosen) <= {'gaussian','observer','hindsight'}:
            parser.error('--axes is a comma-separated subset of gaussian,observer,hindsight')
        if set(chosen) == {'gaussian'}:
            from .gaussian_run import gaussian_main
            return gaussian_main(remaining)
        if set(chosen) == {'hindsight'}:
            from .hindsight.cli import main as score_hindsight
            return score_hindsight(remaining)
        from .pipeline import main as score
        return score(remaining, axes=chosen)
    if command == 'controls':
        from .hindsight.controls import main as controls
        return controls(rest)
    if command == 'analyze-controls':
        from .control_analysis import main as analyze
        return analyze(rest)
    if command == 'summarize':
        from .reporting import main as summarize
        return summarize(rest)
    if command == 'check-observer':
        from .observer import check_cache
        return check_cache(rest)
    if command == 'compare':
        from .reporting import compare_main
        return compare_main(rest)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Model and data errors can contain inputs: do not echo exception text.
        print(f'Failed: {type(exc).__name__}; inspect the run manifest if present.',file=sys.stderr)
        raise SystemExit(1)
