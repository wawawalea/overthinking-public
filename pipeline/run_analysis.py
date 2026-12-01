"""Run the full (cheap) analysis pipeline once generation shards exist.
Aggregate -> Track A (predict + 2 controls) -> Track B -> Track C -> figures.
Each stage is wrapped so one failure does not abort the rest.
"""
import traceback


def _safe(name, fn):
    print(f"\n===== {name} =====", flush=True)
    try:
        fn()
    except Exception:
        print(f"[ERROR in {name}]\n{traceback.format_exc()}", flush=True)


def main():
    import a_aggregate
    _safe("aggregate", a_aggregate.main)

    import a_predict, a_control_difficulty, a_control_transfer
    _safe("a_predict", a_predict.run)
    _safe("a_control_difficulty", a_control_difficulty.run)
    _safe("a_control_transfer", a_control_transfer.run)

    import b_predict
    _safe("b_predict", b_predict.run)

    import c_error
    _safe("c_error", c_error.run)

    import make_figures
    _safe("figures", make_figures.main)
    print("\nanalysis pipeline complete")


if __name__ == "__main__":
    main()
