"""A LIBERO session shared by the GUI and the analysis: the env, its rendering, and reversible scene edits."""

import os

# MuJoCo and robosuite choose their GL backend on first import; every module in this package imports them after this.
os.environ.setdefault("MUJOCO_GL", "egl")
