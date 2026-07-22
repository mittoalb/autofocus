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

```bash
cd /home/beams0/AMITTONE/Software/autofocus
pip install -e .
```

## Run

```bash
autofocus-gui
# or:
python -m autofocus.gui
```

pystream users: the *Autofocus* button on the bl32ID toolbar launches
this GUI in a subprocess (same pattern as the XANES 2D launcher).

## First-run setup

Open the **PVs** tab and set the actual motor PVs for focal
distance, pitch, and yaw. Defaults are placeholders (`32id:m5..m7`).
Settings persist to `~/.autofocus/settings.json`.

## Focus metric

Laplacian variance of the co-registered overlap region:

- Grab a reference frame at the start of each single-motor sweep.
- After each motor step, grab a new frame and phase-correlate to the
  reference to get the (dx, dy) shift.
- Crop both frames to their common overlap; compute
  `np.var(laplacian(frame))` on the overlap.

Higher metric = sharper focus.
