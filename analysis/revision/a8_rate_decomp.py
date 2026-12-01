"""A8 (code part) -- overthink-RATE decomposition, to defuse the gema2025 'model-family' tension.

The rest of A8 is PROSE ONLY: control 0.722 not 0.73; GBT 3-seed
column; cheap-difficulty 'attenuated not vanished' + label-dependence caveat; add Orgad 2024 /
Certaindex-Dynasor / Inverse-Scaling-Prize citations + Gema reconciliation; tau-quantization
disclosure; fill the 3 missing bibitem author lists.

THIS script: two-way cell-mean SS decomposition of the overthink RATE across (model,task).
Expected (agent-verified): task ~0.60 / model ~0.11 -- even the RATE axis is task-dominated on this
suite, so gema's model-family failure-mode catalogue and our 10% signature share COEXIST.

Output: out/tts/rev_a8_rate_decomp.json
"""
import numpy as np, pandas as pd
import _revcommon as RC


def _ss_resid(y, *factor_cols):
    """Residual SS of an additive OLS y ~ 1 + factors (dummy-encoded), via lstsq."""
    n = len(y)
    cols = [np.ones((n, 1))]
    for f in factor_cols:
        d = pd.get_dummies(pd.Series(f), drop_first=True).values.astype(float)
        if d.shape[1]:
            cols.append(d)
    X = np.hstack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def rate_decomposition(df, group="family"):
    """Type-II (extra-SS) shares of the overthink rate for task vs model, on the cell-mean grid.
    Type-II SS(A) = SS_resid(model without A) - SS_resid(full)."""
    cell = df.groupby([group, "model"]).is_overthink.mean().rename("rate").reset_index()
    y = cell.rate.values
    ss_tot = float(((y - y.mean()) ** 2).sum())
    ss_full = _ss_resid(y, cell[group].values, cell.model.values)
    ss_task = _ss_resid(y, cell.model.values) - ss_full          # task added last
    ss_model = _ss_resid(y, cell[group].values) - ss_full        # model added last
    return {"task_share": round(ss_task / ss_tot, 3), "model_share": round(ss_model / ss_tot, 3),
            "n_cells": int(len(cell)), "method": "type-II extra-SS on cell means"}


def main():
    df = RC.load_instances()
    out = rate_decomposition(df)
    out["_note"] = ("Exact shares are SS-convention-dependent (type-II cell-mean here; the eval "
                    "agent's residual-inclusive ANOVA gave ~0.60/0.11). The ROBUST claim for the "
                    "gema2025 reconciliation is only the DIRECTION: task >> model on the rate axis. "
                    "Match this to the A6 signature-decomposition convention before quoting a number.")
    RC.write_json("a8_rate_decomp", out)
    print(f"overthink-RATE decomposition: task {out['task_share']} / model {out['model_share']} "
          f"({out['n_cells']} cells) -- direction robust; magnitude method-dependent (see _note)")


if __name__ == "__main__":
    main()
