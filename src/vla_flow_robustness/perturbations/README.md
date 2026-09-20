Image perturbations of the policy's camera inputs. pi0.5 fine-tuned on LIBERO sees two cameras (slot 0 agent view,
slot 1 wrist), and each perturbation acts on a chosen subset of them.

- `photometric.py`: brightness, Gaussian pixel noise, contrast, saturation, hue, sharpness, zoom, on the raw uint8
  images.
- `camera.py`: a physical camera rotation (yaw, pitch, roll) re-rendered by the simulator.
- `patch_direction.py`: the two patch-direction families, on the policy's preprocessed images in [-1, 1].

## Patch directions

A patch R is one SigLIP token, 14 x 14 pixels of the preprocessed 224 x 224 image, so each camera has 16 x 16 patches
(512 in all). `scripts/run_patch_jacobian` computes J^o = d(Pi z_N)/do, the executed chunk's first-order response to
the camera inputs along the clean flow, for m = 16 shared-noise draws z_0 (noise seed 3). For each patch, v1(R) is the
top right-singular vector of J^o restricted to R and stacked over the draws: the unit perturbation of R with the largest
first-order paired mean-square response E ||J^o Delta o||^2. Its root, s(R) = sigma_max / sqrt(m), scores the patch.
v1 is signed so that its largest-magnitude entry is positive.

- `patch_worst_<norm>`: the patch with the largest s(R) over both cameras, along its own v1.
- `patch_random_<norm>`: a patch drawn uniformly from all 512 (seed 0), along its own v1.

o' = clip(o + norm * v1, -1, 1), added in float space so sizes below one 8-bit level (2/255 ~ 0.0078 per pixel
value) survive. The response along the worst v1 leaves its linear range early: the central difference at
||Delta o|| = 0.1 is 18% away from J^o v1 (0.9% at 0.02), against 0.3% at 0.1 for the random patch
(`results/patches/validation.json`). The levels
(`frame_analysis.conditions.PATCH_NORMS`) are ||Delta o|| in the same preprocessed units as every other family's
`du_norm`. Until `unclipped_norm` the achieved ||Delta o|| equals the level. Past it the clip shortens the achieved change
and bends it away from v1, and runs record the achieved size. A single patch can change by at most sqrt(588 * 4) ~ 48.

`directions.npz` holds worst_/random_{camera, row, col, v, score}: the camera slot, the patch's top-left pixel in the
policy's image tensor, which is the upright render mirrored left-right, the pattern v [3, 14, 14] and s(R).
