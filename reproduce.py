"""Four heatsinks, one lump of aluminium, and one of them is ten times faster.

    python -m pip install -r requirements.txt
    python reproduce.py                  # about a minute
    python reproduce.py --mesh           # also refine the grid and re-rank
    python reproduce.py --no-plot        # numbers only

Nothing breaks in this one. The decisive moment is something going cold.

Four shapes are cut from exactly the same quantity of aluminium, sat on exactly
the same footprint on a chip, started at the same 100 C, and cooled by the same
air at the same heat transfer coefficient on every exposed face. The only thing
that differs is WHERE THE METAL SITS.

    8 thin fins      t_half =  30.72 s      exposed area 85 cm2
    4 thick fins              45.06 s                    55 cm2
    8 tapered fins            49.75 s                    48 cm2
    solid block              298.01 s                     8 cm2

Ten times the cooling speed out of the same metal, and the ordering of the
times is exactly the reverse of the ordering of the areas.

THE VERDICT WAS FIXED BEFORE ANYTHING RAN

`t_half`: the time for the BASE's mean excess temperature to fall by half. Not
the tip, not the whole part -- the base, because that is the face bolted to the
thing you are trying to keep cool.

WHY THE ANSWER CAN BE CHECKED WITHOUT THIS CODE

The Biot number here is 0.0072. Below about 0.1 a part is thermally "thin": its
inside is at essentially one temperature and it cools on a single exponential
whose time constant is rho*cp*V / (h*A). That closed form needs no solver, and
this package prints it next to the simulation for all four shapes. The worst
disagreement is +12.9%, on the shape with the most area -- exactly where a
lumped model should be weakest.

A NOTE ON THE GEOMETRY, BECAUSE IT BIT US

Both the base thickness and the fin taper are FRACTIONS OF THE DOMAIN, not cell
counts. Written in cells they change meaning when the grid changes: refining
the mesh made the base physically thinner and the tapered fin a different part,
and the refinement study duly reported a 65% shift and a reordering. A mesh
check is worthless if refining also redraws the part.

Everything is plain NumPy in one file, re-derived from scratch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# aluminium 6061, and air moving over it at a modest speed
# ---------------------------------------------------------------------------
K, RHO, CP = 167.0, 2700.0, 896.0        # W/mK, kg/m3, J/kgK
H_CONV = 50.0                            # W/m2K, forced air
T0, T_AMB = 100.0, 25.0                  # degC
DROP = 0.5                               # the verdict: half the excess gone

N = 96                                   # cells across the domain
L = 0.048                                # m
THICK = 0.010                            # m out of plane
BASE_FRAC = 1.0 / 12.0                   # the slab bolted to the chip
BUDGET_FRAC = 0.30                       # of the domain, the same for all four

ORDER = ("fins_8", "fins_4", "tapered_8", "block")
LABEL = {"fins_8": "8 thin fins", "fins_4": "4 thick fins",
         "tapered_8": "8 tapered fins", "block": "solid block"}


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def _take(score, n_solid, base):
    """Keep the `n_solid` best-scoring cells; the base is always included.

    This is what makes the four shapes exactly equal in metal: they are not
    drawn and then measured, they are given a budget and allowed to spend it.
    """
    m = base.copy()
    need = n_solid - int(m.sum())
    if need <= 0:
        return m
    cand = np.argsort(np.where(m, np.inf, score), axis=None)[:need]
    m.flat[cand] = True
    return m


def shapes(n=N):
    """Four heatsinks on one footprint, each with exactly the same metal."""
    h = L / n
    y, x = np.mgrid[0:n, 0:n]
    rows = max(1, int(round(BASE_FRAC * n)))
    base = y < rows
    up = np.maximum(y - rows, 0)
    n_solid = int(round(BUDGET_FRAC * n * n))

    out = {}
    for name, k in (("fins_4", 4), ("fins_8", 8)):
        p = n / k
        out[name] = _take(np.abs((x % p) - p / 2.0) / p, n_solid, base)

    # Both terms are fractions of the domain. Written in cells -- `d + 0.35*up`
    # -- this is a different part at every resolution, and the mesh check
    # caught it moving 65% and changing places. There is also no `(d > 0)`
    # factor: with one, the cells exactly on a fin's centre line get no taper
    # and survive as a one-cell spine, and one cell is a different fraction of
    # the part at every resolution. The taper applies everywhere.
    p = n / 8.0
    d = np.abs((x % p) - p / 2.0)
    out["tapered_8"] = _take(d / p + 0.70 * (up / n), n_solid, base)
    out["block"] = _take(up.astype(float) / n, n_solid, base)
    return out, base, h, n_solid


def exposed_faces(mask):
    """Cell faces touching air. The chip side -- row 0 -- is NOT exposed,
    because it is bolted to the thing being cooled."""
    pad = np.pad(mask, 1, constant_values=False)
    nb = (pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1] +
          pad[1:-1, :-2] + pad[1:-1, 2:])
    f = np.where(mask, 4 - nb, 0)
    f[0, :] = np.where(mask[0, :], np.maximum(f[0, :] - 1, 0), 0)
    return f


# ---------------------------------------------------------------------------
# the physics
# ---------------------------------------------------------------------------
def cool(mask, base, h, max_steps=4_000_000):
    """Explicit transient conduction with convection off every exposed face.

    Returns when the BASE has lost half its excess temperature, and reports the
    energy book at that instant so the result can be audited: what went in at
    the start must equal what is left plus what the faces carried away.
    """
    alpha = K / (RHO * CP)
    faces = exposed_faces(mask)
    # stable for both the diffusion and the convection term
    dt = 0.45 * min(h * h / (4.0 * alpha),
                    RHO * CP * h / (H_CONV * max(int(faces.max()), 1)))
    m = mask.astype(float)
    T = np.where(mask, T0, T_AMB).astype(float)
    e0 = float(np.mean(T[base & mask]) - T_AMB)
    V_cell = h * h * THICK
    E0 = RHO * CP * V_cell * float(np.sum(T[mask] - T_AMB))
    lost, t = 0.0, 0.0

    for step in range(max_steps):
        nb = np.zeros_like(T)
        cnt = np.zeros_like(T)
        Tm = T * m
        nb[1:, :] += Tm[:-1, :]; cnt[1:, :] += m[:-1, :]
        nb[:-1, :] += Tm[1:, :]; cnt[:-1, :] += m[1:, :]
        nb[:, 1:] += Tm[:, :-1]; cnt[:, 1:] += m[:, :-1]
        nb[:, :-1] += Tm[:, 1:]; cnt[:, :-1] += m[:, 1:]
        lap = (nb - cnt * T) / (h * h)
        flux = H_CONV * faces * (T - T_AMB) / (RHO * CP * h)
        lost += float(np.sum(flux[mask])) * dt * RHO * CP * V_cell
        T = np.where(mask, T + dt * (alpha * lap - flux), T_AMB)
        t += dt
        if float(np.mean(T[base & mask]) - T_AMB) <= (1.0 - DROP) * e0:
            E1 = RHO * CP * V_cell * float(np.sum(T[mask] - T_AMB))
            return dict(t_half=t, steps=step + 1, dt=dt, energy_in=E0,
                        energy_left=E1, energy_out=lost)
    return dict(t_half=float("nan"), steps=max_steps, dt=dt, energy_in=E0,
                energy_left=None, energy_out=lost)


def lumped(mask, h):
    """The independent check: a thermally thin part cools on one exponential.

    tau = rho*cp*V / (h*A), and half the excess is gone at tau*ln 2. Valid
    here because the Biot number is 0.0072, and printed alongside the
    simulation rather than instead of it.
    """
    A = float(exposed_faces(mask).sum()) * h * THICK
    V = int(mask.sum()) * h * h * THICK
    tau = RHO * CP * V / (H_CONV * A)
    return tau, tau * np.log(2.0), A, V


def biot(masks, h):
    """How thermally thin is this, really?

    Two characteristic lengths are defensible and they differ by about three
    times, so both are returned rather than one being picked quietly:

      `domain`  half the domain, 24 mm -- the conservative choice, the largest
                distance heat could have to travel inside the part, and the
                one the published study quoted
      `v_over_a` volume over exposed area, taken on the bluntest shape, which
                is where a lumped model is most likely to be wrong

    Both are far below 0.1, which is what the closed form needs.
    """
    worst = 0.0
    for mask in masks.values():
        _tau, _t, A, V = lumped(mask, h)
        worst = max(worst, H_CONV * (V / A) / K)
    return dict(domain=H_CONV * (L / 2.0) / K, v_over_a=worst)


# ---------------------------------------------------------------------------
# the gates
# ---------------------------------------------------------------------------
def run(n=N, echo=print):
    masks, base, h, budget = shapes(n)
    rows = {}
    for k in ORDER:
        r = cool(masks[k], base, h)
        tau, t_lumped, A, V = lumped(masks[k], h)
        bal = abs(r["energy_in"] - r["energy_left"] - r["energy_out"]) / r["energy_in"]
        rows[k] = dict(t_half=r["t_half"], steps=r["steps"], dt=r["dt"],
                       exposed_area_m2=A, volume_m3=V, cells=int(masks[k].sum()),
                       lumped_t_half=t_lumped, tau=tau,
                       lumped_error=(r["t_half"] - t_lumped) / t_lumped,
                       energy_balance=bal)
        if echo:
            echo("      %-15s t_half %7.2f s   area %8.5f m2 (%4.0f cm2)   "
                 "lumped %+6.1f%%   energy %.3f%%"
                 % (LABEL[k], rows[k]["t_half"], A, A * 1e4,
                    100 * rows[k]["lumped_error"], 100 * bal))
    return rows, masks, base, h, budget


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", action="store_true",
                    help="also run a coarser grid and check the ranking holds")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args(argv)
    t0 = time.time()

    print("Same aluminium, ten times faster")
    print("   four shapes, one footprint, %.0f C to start, %.0f C air, "
          "h = %.0f W/m2K" % (T0, T_AMB, H_CONV))
    print("   verdict: t_half, the time for the BASE to lose half its excess")
    print()

    print("   the run")
    rows, masks, base, h, budget = run(N)

    print()
    ok = True
    cells = {r["cells"] for r in rows.values()}
    print("   [%s] equal metal, to the cell   %s"
          % ("PASS" if len(cells) == 1 else "FAIL",
             "%d cells in all four" % list(cells)[0] if len(cells) == 1
             else "CELL COUNTS DIFFER: %s" % sorted(cells)))
    ok &= len(cells) == 1

    Bi = biot(masks, h)
    thin = max(Bi.values()) < 0.1
    print("   [%s] the part is thermally thin, so the closed form applies   "
          "Biot = %.4f on half the domain, %.4f on volume/area"
          % ("PASS" if thin else "FAIL", Bi["domain"], Bi["v_over_a"]))
    ok &= thin

    worst_lump = max(abs(r["lumped_error"]) for r in rows.values())
    print("   [%s] agrees with lumped capacitance   worst %+.1f%%"
          % ("PASS" if worst_lump < 0.20 else "FAIL", 100 * worst_lump))
    ok &= worst_lump < 0.20

    worst_bal = max(r["energy_balance"] for r in rows.values())
    print("   [%s] energy balance: in = left + out   worst %.3f%%"
          % ("PASS" if worst_bal < 1e-3 else "FAIL", 100 * worst_bal))
    ok &= worst_bal < 1e-3

    fastest = min(rows, key=lambda k: rows[k]["t_half"])
    slowest = max(rows, key=lambda k: rows[k]["t_half"])
    spread = rows[slowest]["t_half"] / rows[fastest]["t_half"]
    area_spread = (rows[fastest]["exposed_area_m2"] /
                   rows[slowest]["exposed_area_m2"])
    print("   [%s] the shapes separate enough to be worth filming   %.2fx"
          % ("PASS" if spread > 2 else "FAIL", spread))
    ok &= spread > 2

    mesh = None
    if a.mesh:
        print()
        print("   mesh refinement -- the ranking must survive it")
        coarse, _m, _b, _h, _bud = run(72, echo=None)
        by_time = sorted(rows, key=lambda k: rows[k]["t_half"])
        by_time_c = sorted(coarse, key=lambda k: coarse[k]["t_half"])
        same = by_time == by_time_c
        shift = max(abs(rows[k]["t_half"] - coarse[k]["t_half"]) / coarse[k]["t_half"]
                    for k in ORDER)
        spread_c = (coarse[by_time_c[-1]]["t_half"] /
                    coarse[by_time_c[0]]["t_half"])
        for k in ORDER:
            print("      %-15s N=72 %7.2f s   N=96 %7.2f s   (%+.1f%%)"
                  % (LABEL[k], coarse[k]["t_half"], rows[k]["t_half"],
                     100 * (rows[k]["t_half"] - coarse[k]["t_half"]) / coarse[k]["t_half"]))
        print("   [%s] same order at both resolutions, worst shift %.1f%%, "
              "spread %.2fx and %.2fx"
              % ("PASS" if same else "FAIL", 100 * shift, spread_c, spread))
        ok &= same
        mesh = dict(order_unchanged=bool(same), worst_shift=float(shift),
                    spread_coarse=spread_c, spread_fine=spread,
                    coarse={k: coarse[k]["t_half"] for k in ORDER})

    os.makedirs(a.out_dir, exist_ok=True)
    payload = dict(
        held_fixed=dict(cells_each=int(list(cells)[0]), budget_cells=int(budget),
                        T0_C=T0, T_amb_C=T_AMB, h_conv=H_CONV, k=K, rho=RHO,
                        cp=CP, domain_m=L, out_of_plane_m=THICK, grid=N),
        biot=Bi, results=rows, spread=float(spread),
        area_spread=float(area_spread),
        fastest=fastest, slowest=slowest, mesh=mesh, gates_passed=bool(ok),
        runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print()
    print("   Saved: %s" % os.path.join(a.out_dir, "results.json"))

    if not a.no_plot:
        p = os.path.join(a.out_dir, "heatsinks.png")
        make_plot(masks, rows, p)
        print("   Saved: %s" % p)

    print()
    print("=" * 70)
    print("MAIN CONCLUSION")
    print("=" * 70)
    print()
    print("Same %d cells of aluminium on the same footprint. The %s cools to"
          % (list(cells)[0], LABEL[fastest]))
    print("half its excess in %.2f s; the %s takes %.2f s. That is %.2fx."
          % (rows[fastest]["t_half"], LABEL[slowest], rows[slowest]["t_half"],
             spread))
    print()
    print("The exposed area runs %.2fx the other way, and the two orderings are"
          % area_spread)
    print("exact mirrors of each other:")
    for k in sorted(ORDER, key=lambda k: -rows[k]["exposed_area_m2"]):
        print("   %-15s %8.5f m2 -> %7.2f s"
              % (LABEL[k], rows[k]["exposed_area_m2"], rows[k]["t_half"]))
    print()
    print("Nothing here breaks, melts or fails. That is the result, not a")
    print("missing ending.")
    print()
    print("LIMITATIONS: 2D, one out-of-plane thickness, a uniform and constant")
    print("h on every exposed face (no boundary layer, no radiation, no")
    print("buoyancy), a chip face held perfectly insulated, and no contact")
    print("resistance at the base. Aluminium properties are constant.")
    print()
    print("No number above is hardcoded -- every one is computed by this run.")
    print("   %.1f s" % (time.time() - t0))
    return 0 if ok else 1


def make_plot(masks, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(14, 6),
                           gridspec_kw=dict(height_ratios=[3, 2]))
    for j, k in enumerate(ORDER):
        ax[0, j].imshow(masks[k], origin="lower", cmap="Greys_r",
                        interpolation="nearest")
        ax[0, j].set_title("%s\n%.2f s" % (LABEL[k], rows[k]["t_half"]))
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
    gs = ax[1, 0].get_gridspec()
    for j in range(4):
        ax[1, j].remove()
    big = fig.add_subplot(gs[1, :])
    xs = range(len(ORDER))
    big.bar([i - 0.2 for i in xs], [rows[k]["t_half"] for k in ORDER],
            width=0.4, color="#457b9d", label="t_half [s]")
    big2 = big.twinx()
    big2.bar([i + 0.2 for i in xs], [rows[k]["exposed_area_m2"] * 1e4 for k in ORDER],
             width=0.4, color="#ffb703", label="exposed area [cm2]")
    big.set_xticks(list(xs))
    big.set_xticklabels([LABEL[k] for k in ORDER])
    big.set_ylabel("t_half [s]")
    big2.set_ylabel("exposed area [cm2]")
    big.set_title("the times run exactly opposite to the areas")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
