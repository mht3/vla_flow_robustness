"""The velocity field on the clean executed chunk's PC1 x PC2 plane, clean and perturbed (GPU, float32).

    python -m vla_flow_robustness.scripts.run_fields --out results/fields

Needs the showcase clouds in --out (run_clouds --set showcase --draws 256): the plane is fitted to the clean cloud
and its box covers every showcase cloud. Writes fields/plane_basis.npz and fields/<context>.npz (v [N, points, 350]).
"""

import argparse
from pathlib import Path

import numpy as np

from ..frame_analysis.conditions import FIELD_ROWS, FIELD_SHOWCASE
from ..frame_analysis.fields import field_at
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..robustness_bound.geometry import exec_plane_box


def final_cloud(out, name):
    z = np.load(out / "clouds" / f"{name}.npz")["z"]
    return z.reshape(len(z), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    fields = args.out / "fields"
    fields.mkdir(parents=True, exist_ok=True)
    basis_path = fields / "plane_basis.npz"
    if not basis_path.exists():
        basis, _ = exec_plane_box(final_cloud(args.out, "clean_s0"),
                                  [final_cloud(args.out, c["id"]) for c in FIELD_SHOWCASE])
        np.savez(basis_path, **basis)
    basis = np.load(basis_path)
    points = basis["mu"] + basis["a"][:, None] * basis["u1"] + basis["b"][:, None] * basis["u2"]

    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    by_id = {c["id"]: c for c in FIELD_SHOWCASE}
    for ctx in ["clean", *FIELD_ROWS]:
        path = fields / f"{ctx}.npz"
        if path.exists():
            continue
        obs = clean if ctx == "clean" else scene.perturbed(clean, by_id[ctx])
        np.savez_compressed(path, v=field_at(policy, policy.observe(scene.batch(obs)), points, args.batch))
        print("field", ctx, flush=True)
    scene.close()


if __name__ == "__main__":
    main()
