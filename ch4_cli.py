"""Chapter 4 MADDPG experiments. Use compare-sac for the historical SAC comparator."""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["compare-sac"]:
        from chapter4_interval_robust.cli import main as compare_sac
        return compare_sac(args[1:])
    if not args or args[0] in ("--help", "-h"):
        print(__doc__)
        print("  python ch4_cli.py compare-sac --help")
    from ch4_nominal_baseline_v2.retrain import main as maddpg
    return maddpg(args or ["--help"])


if __name__ == "__main__":
    main()
