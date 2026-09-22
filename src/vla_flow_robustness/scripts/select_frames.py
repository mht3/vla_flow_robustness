"""Roll the policy out once on a LIBERO task and save study frames from that episode (GPU).

    python -m vla_flow_robustness.scripts.select_frames --suite libero_object --task 5 --steps 40 --pregrasp 2

Initial state --init-state (0 for the study frames; others give unseen scenes of the same task, named with an
"_i<state>" suffix), reset seed 1000 (the frames' BASE_SEED, trial 0). Saves frame_analysis/frames/<name>.npz for every
--steps entry (the state after that many env steps) and, with --pregrasp b, the state b steps before the first
action that closes the gripper (LIBERO: action[6] > 0 closes). Prints the episode's outcome and the grasp step.
"""

import argparse
import json

import numpy as np

from ..frame_analysis.frame import BASE_SEED, FRAMES
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..sim.handles import find_sim
from ..sim.libero import rollout
from ..sim.session import LiberoSession

SHORT = {"libero_object": "object", "libero_spatial": "spatial", "libero_goal": "goal", "libero_10": "long"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task", type=int, default=5)
    ap.add_argument("--steps", default="40", help="comma list of env steps to save ('' for none)")
    ap.add_argument("--pregrasp", type=int, default=None, help="also save the state this many steps before the grasp")
    ap.add_argument("--init-state", type=int, default=0, help="LIBERO initial state of the episode")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()

    exact_numerics()
    policy = load_policy(args.checkpoint)
    session = LiberoSession(height=256, width=256)
    session.ensure(args.suite, args.task)
    session.env.init_state_id = args.init_state
    states = [find_sim(session.env)[0].get_state().flatten()]

    def on_step(step):
        states.append(find_sim(session.env)[0].get_state().flatten())

    with session.gl_owned():
        result = rollout(policy, session.env, session.env_pre, seed=BASE_SEED,
                         instruction=lambda: session.task_description, on_replan=lambda step, batch: True,
                         on_step=on_step)
    close = next((i for i, a in enumerate(result.actions) if a[6] > 0), None)
    summary = {"suite": args.suite, "task": args.task, "instruction": session.task_description,
               "success": result.success, "steps": result.steps, "first_close_step": close}
    print(json.dumps(summary))

    wanted = {f"step{s}": int(s) for s in args.steps.split(",") if s}
    if args.pregrasp is not None:
        if close is None:
            raise SystemExit("the gripper never closed; no pre-grasp frame")
        wanted["pregrasp"] = close - args.pregrasp
    for tag, step in wanted.items():
        name = f"{SHORT[args.suite]}_t{args.task}_{tag}" + (f"_i{args.init_state}" if args.init_state else "")
        np.savez(FRAMES / f"{name}.npz", suite=args.suite, task=args.task, trial=0, step=step,
                 instruction=session.task_description, sim_state=states[step])
        print(f"saved {name} (env step {step})")
    session.close()


if __name__ == "__main__":
    main()
