# Same Aluminium, Ten Times Faster

Four heatsinks cut from **exactly the same quantity of aluminium**, on the same
footprint, started at the same 100 °C, cooled by the same air. The only thing
that differs is **where the metal sits**.

```
python -m pip install -r requirements.txt
python reproduce.py                # about a minute
python reproduce.py --mesh         # also refine the grid and re-rank
python reproduce.py --no-plot      # numbers only
```

Nothing breaks in this one. The decisive moment is something going cold.

---

## The result

| | `t_half` | exposed area | |
|---|---|---|---|
| **8 thin fins** | **30.72 s** | 0.00852 m² (85 cm²) | |
| 4 thick fins | 45.06 s | 0.00551 m² (55 cm²) | |
| 8 tapered fins | 49.75 s | 0.00480 m² (48 cm²) | |
| solid block | 298.01 s | 0.00078 m² (8 cm²) | |

**298.01 / 30.72 = 9.70×** on cooling speed. Exposed area runs **10.9×** the
other way, and the two orderings are exact mirrors of each other. That is the
whole explanation: area is the answer, and the shape is only how you get it.

**The verdict was fixed before anything ran.** `t_half` is the time for the
**base's** mean excess temperature to fall by half — not the tip, not the whole
part. The base is the face bolted to the thing you are trying to keep cool.

---

## Why you can check this without the code

The Biot number here is **0.0072**. Below about 0.1 a part is thermally *thin*:
its interior sits at essentially one temperature and it cools on a single
exponential with time constant `ρ·cp·V / (h·A)`, so half the excess is gone at
`τ·ln 2`. No solver required.

`reproduce.py` prints that closed form next to the simulation for all four
shapes:

| | simulation | lumped | difference |
|---|---|---|---|
| 8 thin fins | 30.72 s | 27.21 s | **+12.9 %** |
| 4 thick fins | 45.06 s | 42.07 s | +7.1 % |
| 8 tapered fins | 49.75 s | 48.30 s | +3.0 % |
| solid block | 298.01 s | 297.21 s | +0.3 % |

The disagreement is largest on the shape with the **most** area — exactly where
a lumped model should be weakest, because that is where the internal
temperature gradients it ignores are biggest. A model that failed in some other
pattern would be a reason to distrust the whole thing.

---

## The gates

| gate | result |
|---|---|
| equal metal, to the cell | **2,765 cells** in all four |
| thermally thin, so the closed form applies | Biot 0.0072 (half-domain), 0.0027 (volume ÷ area) |
| agrees with lumped capacitance | worst **+12.9 %** |
| energy balance: in = left + out | worst **0.000 %** |
| the shapes separate enough to be worth filming | 9.70× |
| ranking survives a mesh change | same order at N = 72 and N = 96, worst shift 9.6 %, spread 9.70× both times |

Equal metal is not measured after the fact — the shapes are given a **budget**
and allowed to spend it. Each is built by keeping the 2,765 best-scoring cells
under its own rule, so the volumes are identical by construction and integer
equal.

---

## A note on the geometry, because it bit us

Both the base thickness and the fin taper are **fractions of the domain**, not
cell counts.

Written in cells they change meaning when the grid changes. In an early draft
the base was a cell count, so refining the mesh made the base physically
thinner and the fins' half-time halved between two resolutions while the solid
block barely moved. The tapered fin was worse: written as `d + 0.35·up` in
cells, N = 72 and N = 96 are two *different parts*, and the refinement study
duly reported a 65 % shift and a reordering.

**A mesh check is worthless if refining also redraws the part.** Both terms are
fractions now, and the same physical heatsink is built at any resolution.

There is also no `(d > 0)` factor in the taper. With one, the cells exactly on
each fin's centre line get no taper and survive to full height as a one-cell
spine — and one cell is a different fraction of the part at every resolution,
which was the other half of that 65 %.

---

## Limitations

* 2D, with one out-of-plane thickness
* a **uniform, constant** heat transfer coefficient on every exposed face — no
  boundary layer, no radiation, no buoyancy, and no allowance for the fact that
  air between closely spaced fins moves slower than air outside them
* the chip face is held perfectly insulated, and there is no contact resistance
  at the base
* aluminium properties are constant with temperature
* the comparison is between **these four shapes at this budget**; it is not a
  claim that thin fins always win, and at a different fin spacing the neglected
  boundary-layer effect above would start to matter

## Files

| | |
|---|---|
| `reproduce.py` | everything: the four shapes, the solver, the closed form, the gates |
| `requirements.txt` | NumPy, and Matplotlib for the figure |
| `results/results.json` | every number this run produced |
| `results/heatsinks.png` | the four shapes, and the times against the areas |

If something in here is wrong, please say so. That is the most useful thing you
can send back.
