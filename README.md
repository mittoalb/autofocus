# Autofocus (32-ID TXM)

Standalone PyQt5 GUI that auto-focuses the 32-ID TXM by coordinate-
descent optimization over three motors:

- **Focal distance** — translation along the optical axis
- **Focus pitch** — rotation, axis outside the FOV
- **Focus yaw** — rotation, axis outside the FOV

Because the pitch/yaw axes are off-FOV, moving them shifts the image
across the sensor. The optimizer neutralizes this by phase-correlating
each new frame against a per-sweep reference and computing the focus
metric on the co-registered overlap region only.

## Install

Editable install from the source tree:

```bash
cd /home/beams0/AMITTONE/Software/autofocus
pip install -e .
```

Runtime dependencies: `numpy`, `PyQt5`, `pyqtgraph`, `pyepics`, `pvapy`.
No SciPy — Laplacian and phase correlation are pure numpy.

## Run

Standalone:

```bash
autofocus-gui
# or, without installing the console script:
python -m autofocus.gui
```

From pystream: click the **Autofocus** button on the bl32ID toolbar. That
just does `subprocess.Popen` on `autofocus/gui.py` — the two processes
don't talk to each other, they both read the detector's PVA channel
independently. pystream does not need to be running for the GUI to work.

## Workflow

The GUI opens **inert** — no automatic PV reads, no image grabs, no
autofocus loop. This is deliberate: if a motor PV is unreachable, an
`epics.caget` blocks for its timeout, and auto-polling three unreachable
PVs freezes the UI. First-run flow:

1. **PVs tab**: set the real focal / pitch / yaw motor PVs (defaults are
   placeholders `32id:m5`, `m6`, `m7`), the detector PVA channel, and
   the camera acquire PVs. Save.
2. **Optimize tab → Refresh**: reads the motor RBVs once. Confirms the
   PVs are reachable. Motor readbacks are **not** auto-polled — hit
   Refresh whenever you want a fresh readback.
3. **Grab current**: pulls one frame from the detector and prints the
   current Laplacian variance. Use this to sanity-check the detector +
   metric on the current sample before committing to a full sweep.
4. **Start Autofocus**: runs the coarse+fine coordinate-descent loop
   over the three motors.
5. **Stop** aborts the current sweep. The last-issued motor move
   completes normally; the loop exits without further moves.

## Algorithm

Cycles the three motors in order `[focal, pitch, yaw]`. For each motor:

- Grab a **reference frame** at the current position.
- **Coarse pass**: step in `+dir` by `coarse_step`, grab a new frame,
  phase-correlate to the reference to get `(dy, dx)`, crop the common
  overlap, compute `np.var(laplacian(overlap[central roi_frac]))`. Keep
  stepping while the metric improves. On the first decrease, reverse
  direction, step through the origin, and keep going in the other
  direction. Stop after `coarse_max_steps` or a second decrease past
  the peak.
- **Fine pass**: shrink the step to `coarse_step × fine_multiplier` and
  probe ±`fine_max_steps` around the coarse best.
- Move the motor to the fine best.

Full cycles repeat until either the improvement over a cycle is below
`convergence_frac`, or `max_cycles` cycles have run.

If a coarse step pushes the image so far off-sensor that the
phase-correlation overlap falls below `min_overlap_frac`, the sweep for
that motor aborts with a warning — shrink the coarse step and rerun.

## Settings

Persisted to `~/.autofocus/settings.json`. Written whenever you click
**Save Settings**, **Save PVs**, or **Start Autofocus**. Tunables:

| Key                    | Meaning                                             |
|------------------------|-----------------------------------------------------|
| `*_pv`                 | Motor / detector PV names                           |
| `*_step_coarse`        | Coarse step per motor (motor's native units)        |
| `coarse_max_steps`     | Max steps per direction in the coarse pass          |
| `fine_multiplier`      | Fine step = coarse × this                           |
| `fine_max_steps`       | ± steps around the coarse best in the fine pass     |
| `settle_s`             | Motor + camera settle between moves and grabs       |
| `grab_timeout_s`       | Give-up threshold for a single frame grab           |
| `roi_frac`             | Central fraction of the overlap used for the metric |
| `min_overlap_frac`     | Sweep aborts if overlap falls below this            |
| `convergence_frac`     | Stop when cycle-over-cycle Δmetric < this           |
| `max_cycles`           | Upper bound on full-cycle iterations                |

## Layout

```
autofocus/
├── pyproject.toml
├── README.md
└── autofocus/
    ├── __init__.py
    └── gui.py       # Everything — GUI, worker, metric, PVA/EPICS I/O
```

## Notes

- **First-time PVs are placeholders** — you must set the real motor PVs
  before anything works.
- The GUI grabs frames directly from the detector's PVA channel; it
  doesn't read from pystream's stream or any HDF5 file.
- Phase correlation is full-frame integer-pixel; sub-pixel accuracy
  isn't needed here (the metric only needs the ROI to be co-registered
  to within a few pixels).
- Laplacian variance on 8/12/16-bit integer inputs is stable but scales
  with bit depth; treat the numeric value of the metric as relative,
  not absolute.
