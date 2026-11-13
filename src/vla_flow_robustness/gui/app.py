"""The live input-perturbation viewer.

The centre is the live MuJoCo scene. The left panel stages a condition (scene edits, lighting, the policy camera's
pose, image effects, a patch mask) and runs one live episode, which can pause at a step, be measured at the frame on
screen, and resume from exactly where it stopped. The right panel shows the policy's exact camera inputs (Watch), the
patch mask, and the Distribution tab with the paper's figures for the measured frame.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image

from ..models import load_policy
from ..perturbations import OPS
from ..sim.session import LiberoSession
from .analysis import plots
from .analysis.camera import camera_angles, camera_quat, policy_camera_options
from .analysis.gate import RolloutGate
from .analysis.measure import measure
from .analysis.perturb import (
    BACKGROUND_COLORS,
    CAMERA_CHOICES,
    OBS_PRESETS,
    ImageEffects,
    ScenePerturbation,
    describe_shift,
)
from .analysis.rollout import completion_status, run_episode, write_video
from .common import theme
from .common.args import Options
from .common.config import (
    ExperimentConfig,
    ObservationConfig,
    config_from_controls,
    config_to_controls,
    read_scene,
)
from .common.shell import AppShell
from .common.tasks import SUITES, list_tasks, task_id_of
from .rendering.feeds import policy_views
from .rendering.live import LiveCameras
from .rendering.viewport import MujocoViewport
from .widgets import controls
from .widgets.containers import ContainerWriter
from .widgets.patch_picker import PatchMask

# How long a slider must be still before its scene edit is realised: one edit per drag, not thirty.
SLIDER_SETTLE_S = 0.2


class App:
    def __init__(self, options: Options) -> None:
        self.options = options
        self.shell = AppShell(options)
        self.gui = self.shell.gui
        self.config = ExperimentConfig(checkpoint=options.checkpoint)
        self.session = LiberoSession()
        self.policy = None  # models.pi05.Policy, loaded by the start-up job
        self._rollout_gate: RolloutGate | None = None
        self._active_rollout_condition: dict | None = None
        self._cloud_plots: list = []

        scene = self.config.scene
        self.session.ensure(scene.suite, scene.task_id, seed=scene.seed)
        self.viewport = MujocoViewport(self.shell.server, self.session, on_pose_change=self._on_object_dragged)
        self._build_controls()
        self._sync_camera_controls()
        self._build_results()
        self._wire()

        @self.shell.server.on_client_connect
        def _(client) -> None:
            self.viewport.frame_scene(client)

        self.shell.on_shutdown(self.session.close)
        self._refresh_banner()
        self._boot()

    # ------------------------------------------------------------------ #
    # controls

    def _build_controls(self) -> None:
        gui = self.gui
        scene = self.session.scene

        with controls.section(gui, "run rollout"):
            self.instruction = gui.add_text(
                "instruction", self.session.task_description,
                hint="Sent straight to the policy. The scenario selector chooses the simulator layout and scorer "
                     "only; it never overrides this.")
            self.rollout_btn = gui.add_button("Start rollout", color=theme.ACCENT_RGB, icon="player-play")
            self.pause_btn = gui.add_button("Pause rollout", icon="player-pause")
            self.stop_btn = gui.add_button("Stop", color=theme.DANGER_RGB, icon="player-stop")
            self.reset_btn = gui.add_button("Reset episode", icon="refresh")
            self.seed = gui.add_number("reset seed", self.config.scene.seed, min=0, step=1)
            self.init_state = gui.add_number(
                "initial state (0-49)", self.config.scene.init_state, min=0, max=49, step=1,
                hint="LIBERO's fixed initial layout for every reset, rollout and episode-start measurement. Without "
                     "it each reset silently advances to the next of the task's 50 layouts. The paper frame uses 0.")
            self.pause_at = gui.add_number(
                "pause at step (0 = off)", 0, min=0, max=600, step=1,
                hint="pause the rollout automatically after this many environment steps; the paper's object frame "
                     "is step 10 of task 1. Then press Measure this frame.")
            self.duration_s = gui.add_number(
                "rollout duration (s)", 8.0, min=0.5, max=300.0, step=0.5,
                hint="running time, pauses excluded; the episode continues after success until an environment "
                     "terminal or this limit")
            self.live_viewport = gui.add_checkbox("animate the 3D view", True,
                                                  hint="stream the episode into the simulator view as it runs")
            self.save_video = gui.add_checkbox("save mp4 to out/gui/", False)

        with controls.section(gui, "scene"):
            tasks = list_tasks(self.session.suite)
            self.suite = gui.add_dropdown("suite", SUITES, initial_value=self.session.suite)
            self.task = gui.add_dropdown("environment scenario (scene + scorer)", tasks,
                                         initial_value=tasks[self.session.task_id])
            object_folder = gui.add_folder("object", expand_by_default=True)
            with object_folder:
                self.object = gui.add_dropdown("selected", ["(none)"] + scene.object_labels,
                                               initial_value="(none)", hint="pick an object to drag in the viewport")
                self.clear_texture = gui.add_checkbox("drop texture", False)
                self.reset_object = gui.add_button("Reset object")
                self.pose_readout = controls.HtmlText(gui, object_folder, theme.note("no object selected"),
                                                      order=1.5)
            self.jitter = gui.add_slider("placement jitter (m)", 0.0, 0.10, 0.005, 0.0,
                                         hint="random nudge; prefer dragging for a placement you can reproduce")
            self.background_color = gui.add_dropdown("background colour", list(BACKGROUND_COLORS),
                                                     initial_value="none")
            self.reset_scene = gui.add_button("Reset scene")

        with controls.section(gui, "camera settings"):
            with gui.add_folder("policy camera", expand_by_default=True):
                cams = policy_camera_options(scene.camera_names)
                self.camera = gui.add_dropdown("camera", cams, initial_value=cams[0])
                self.cam_fovy = gui.add_slider("fov (deg)", 1.0, 179.0, 1.0, 45.0)
                self.cam_dx = gui.add_slider("position x (m)", -0.15, 0.15, 0.005, 0.0)
                self.cam_dy = gui.add_slider("position y (m)", -0.15, 0.15, 0.005, 0.0)
                self.cam_dz = gui.add_slider("position z (m)", -0.15, 0.15, 0.005, 0.0)
                self.cam_yaw = gui.add_slider("yaw (deg)", -20.0, 20.0, 0.05, 0.0,
                                              hint="pan, about the camera's own vertical axis: the paper's camera "
                                                   "yaw (cam_<camera>_yaw_<degrees>)")
                self.cam_pitch = gui.add_slider("pitch (deg)", -20.0, 20.0, 0.05, 0.0)
                self.cam_roll = gui.add_slider("roll (deg)", -20.0, 20.0, 0.05, 0.0)
                self.cam_reset = gui.add_button("Reset camera",
                                                hint="position and rotation are offsets from this camera's "
                                                     "factory pose")

            with gui.add_folder("image effects", expand_by_default=True):
                gui.add_html(theme.note("the paper's operators (vla_flow_robustness.perturbations); box blur and "
                                        "grayscale are viewer-only"))
                self.obs_preset = gui.add_dropdown("image preset", list(OBS_PRESETS), initial_value="clean")
                self.effect_cameras = gui.add_dropdown("apply to", list(CAMERA_CHOICES), initial_value="both")
                self.effects = {
                    "brightness": gui.add_slider("brightness", 0.2, 3.0, 0.05, 1.0),
                    "noise": gui.add_slider("pixel noise std (fraction of 255)", 0.0, 0.8, 0.005, 0.0),
                    "contrast": gui.add_slider("contrast", 0.2, 2.5, 0.05, 1.0),
                    "saturation": gui.add_slider("saturation", 0.0, 2.5, 0.05, 1.0),
                    "hue": gui.add_slider("hue shift (turns)", -0.5, 0.5, 0.01, 0.0),
                    "sharpness": gui.add_slider("sharpness", 0.0, 4.0, 0.1, 1.0),
                    "zoom": gui.add_slider("zoom", 1.0, 2.0, 0.05, 1.0),
                    "gaussian_blur": gui.add_slider("gaussian blur sigma (px)", 0.0, 5.0, 0.05, 0.0),
                    "blur": gui.add_slider("box blur kernel", 0, 15, 1, 0),
                    "grayscale": gui.add_checkbox("grayscale", False),
                }

            with gui.add_folder("lighting", expand_by_default=False):
                self.light = gui.add_dropdown("light", scene.light_names or ["(none)"])
                self.light_intensity = gui.add_slider("intensity", 0.0, 2.0, 0.05, 1.0)
                self.light_height = gui.add_slider("height (m)", 0.5, 8.0, 0.1, 4.0)
                self.light_shadow = gui.add_checkbox("cast shadow", False)
                self.light_markers = gui.add_checkbox("show light markers", False,
                                                      hint="real MuJoCo lighting, not post-hoc image dimming")

        with controls.section(gui, "distribution gap",
                              sub="solve M noise draws z_0 under the clean and the perturbed inputs; paused, this "
                                  "measures the frame on screen, otherwise the episode's first frame"):
            self.cloud_draws = gui.add_number("noise draws M", 64, min=4, max=256, step=4,
                                              hint="each draw is one full flow solve per condition")
            self.cloud_plane = gui.add_checkbox("velocity field plane (Figure 1)", True)
            self.measure_baseline = gui.add_checkbox(
                "independent-draw Baseline", True,
                hint="W2 between the clean cloud and a second clean cloud from independent noise: what an unpaired "
                     "estimate reports when nothing moved")
            self.cloud_btn = gui.add_button("Measure this frame", color=theme.ACCENT_RGB, icon="chart-dots")

        with controls.section(gui, "experiment", expand=False):
            self.config_path = gui.add_text("path", "out/experiments/scene.json")
            self.save_btn = gui.add_button("Save")
            self.load_btn = gui.add_button("Load")

    @staticmethod
    def _user(fn):
        """Run ``fn`` only for a genuine user interaction.

        Assigning ``handle.value`` from Python fires the same callbacks with ``client_id=None``; without this guard,
        loading an experiment would cascade (the preset handler would wipe the effect values just loaded, and setting
        the suite would submit a rebuild from inside the job already doing one).
        """
        def handler(event) -> None:
            if getattr(event, "client_id", None) is not None:
                fn()

        return handler

    def _debounced(self, key: str, fn):
        # viser runs a client's callbacks on a thread pool, so an undebounced drag re-renders the scene several times
        # concurrently against one render context (black or torn camera images).
        return lambda: self.shell.jobs.debounce(key, SLIDER_SETTLE_S, fn)

    def _wire(self) -> None:
        user = self._user
        self.suite.on_update(user(self._on_suite))
        self.task.on_update(user(self._on_task))
        self.object.on_update(user(self._on_object_selected))
        self.clear_texture.on_update(user(self._on_texture))
        self.reset_object.on_click(user(self._on_reset_object))
        self.reset_scene.on_click(user(self._on_reset_scene))
        self.light.on_update(user(self._on_light_selected))
        for handle in (self.light_intensity, self.light_height, self.light_shadow):
            handle.on_update(user(self._debounced("light", self._on_light)))
        self.light_markers.on_update(user(lambda: self.viewport.show_light_markers(self.light_markers.value)))
        self.camera.on_update(user(self._sync_camera_controls))
        for handle in self._camera_sliders():
            handle.on_update(user(self._debounced("camera", self._on_camera)))
        self.cam_reset.on_click(user(self._on_camera_reset))
        self.obs_preset.on_update(user(self._on_obs_preset))
        self.instruction.on_update(user(self._on_instruction_changed))
        for handle in (self.jitter, self.background_color):
            handle.on_update(user(self._refresh_banner))
        for handle in (self.effect_cameras, *self.effects.values()):
            handle.on_update(user(self._debounced("observation", self._on_observation_changed)))
        self.cloud_btn.on_click(user(self._measure_cloud))
        self.patches.refresh_btn.on_click(user(self.patches.refresh))
        self.patches.clear_btn.on_click(user(self.patches.clear))
        self.patches.pick_btn.on_click(user(self.patches.toggle_pick_mode))
        self.rollout_btn.on_click(user(self._rollout))
        self.pause_btn.on_click(user(self._toggle_pause))
        self.reset_btn.on_click(user(self._reset_episode))
        self.stop_btn.on_click(user(self.shell.jobs.cancel))
        self.save_btn.on_click(user(self._save_config))
        self.load_btn.on_click(user(lambda: self._load_config(self.config_path.value)))

        self._condition_controls = [
            self.rollout_btn, self.reset_btn, self.seed, self.init_state, self.pause_at, self.duration_s,
            self.live_viewport, self.save_video, self.suite, self.task, self.object, self.clear_texture,
            self.reset_object, self.light, self.light_intensity, self.light_height, self.light_shadow,
            self.light_markers, self.camera, *self._camera_sliders(), self.cam_reset, self.jitter,
            self.background_color, self.reset_scene, self.instruction, *self._paused_controls(),
            *self.patches.buttons, self.config_path, self.save_btn, self.load_btn,
        ]
        self.shell.on_busy(self._set_busy)

    def _camera_sliders(self) -> list:
        return [self.cam_fovy, self.cam_dx, self.cam_dy, self.cam_dz, self.cam_yaw, self.cam_pitch, self.cam_roll]

    def _paused_controls(self) -> list:
        """Controls that stay live while a rollout is paused: the measurement and the image effects."""
        return [self.cloud_btn, self.cloud_draws, self.cloud_plane, self.measure_baseline, self.obs_preset,
                self.effect_cameras, *self.effects.values()]

    def _paused(self) -> bool:
        gate = self._rollout_gate
        return gate is not None and gate.paused and self.shell.jobs.busy

    def _sync_paused_controls(self) -> None:
        if self._paused():
            for handle in self._paused_controls():
                handle.disabled = False

    def _set_busy(self, busy: bool) -> None:
        # The rollout owns MuJoCo exclusively. A paused one makes two exceptions: its instruction can be staged
        # before Resume replans, and the frame on screen can be measured.
        for handle in self._condition_controls:
            handle.disabled = busy
        gate = self._rollout_gate
        self.pause_btn.disabled = not (busy and gate is not None)
        self.stop_btn.disabled = not busy
        if busy and gate is not None and gate.paused:
            self.instruction.disabled = False
        if busy:
            self.viewport.clear_gizmo()
        else:
            self.pause_btn.label = "Pause rollout"
            if self.object.value != "(none)":
                self.viewport.attach_gizmo(self.object.value)
        self._sync_paused_controls()

    def _show_policy_inputs(self, o, *, note: str) -> None:
        self.feeds.show(*policy_views(o), note)

    def _observe_staged(self):
        """o for the frame on screen under the staged image effects, or None before the policy is loaded."""
        if self.policy is None:
            return None
        return self.policy.observe(self.session.policy_batch(obs_perturb=self._perturbations()[0]))

    def _refresh_policy_preview(self) -> None:
        if self.policy is None or not self.session.ready or self.shell.jobs.busy:
            return
        o = self._observe_staged()
        self._show_policy_inputs(o, note="draft preview — these are the inputs for the next rollout")
        self.patches.show(o)

    def _on_patches_changed(self) -> None:
        self._refresh_banner()
        self._refresh_policy_preview()

    # ------------------------------------------------------------------ #
    # results

    def _build_results(self) -> None:
        gui = self.gui
        rollout_tab = self.shell.results_tab("Watch", icon="player-play")
        with rollout_tab:
            gui.add_html(theme.heading("live policy inputs"))
            self.rollout_summary = controls.HtmlText(gui, rollout_tab,
                                                     theme.note("configure a condition, then Start rollout"),
                                                     order=0.0)
            self.feeds = LiveCameras(gui, rollout_tab, scale=2)

        self.patches = PatchMask(gui, self.shell.results_tab("Patch mask", icon="grid-dots"), viewport=self.viewport,
                                 status=self.shell.status, observe=self._observe_staged,
                                 on_change=self._on_patches_changed)

        cloud_tab = self.shell.results_tab("Distribution", icon="chart-dots")
        with cloud_tab:
            self.cloud_summary = controls.HtmlText(
                gui, cloud_tab, theme.note("press Measure this frame to compare the clean and perturbed action "
                                           "clouds solved from shared noise"), order=0.0)
            self.cloud_container = gui.add_folder(None, expand_by_default=True)
            history_folder = gui.add_folder("history", expand_by_default=False)
        self.shell.history = controls.History(gui, history_folder)
        self._cloud_writer = ContainerWriter(gui, self.cloud_container)

    # ------------------------------------------------------------------ #
    # scene

    def _after_rebuild(self) -> None:
        """Bring the viewport and every scene-dependent control onto the task the session now holds."""
        scene = self.session.scene
        self.viewport.rebuild(self.session)
        self.object.options = ["(none)"] + scene.object_labels
        if self.object.value not in self.object.options:
            self.object.value = "(none)"
        self.light.options = scene.light_names or ["(none)"]
        self.camera.options = policy_camera_options(scene.camera_names)
        if self.camera.value not in self.camera.options:
            self.camera.value = self.camera.options[0]
        self._sync_camera_controls()
        self._on_light_selected()
        for client in self.shell.server.get_clients().values():
            self.viewport.frame_scene(client)
        self._refresh_banner()
        self._refresh_policy_preview()

    def _resync_scene_controls(self) -> None:
        """Put the scene dropdowns back on the loaded task after a refused change moved them."""
        if self.session.ready:
            tasks = list_tasks(self.session.suite)
            self.suite.value = self.session.suite
            self.task.options = tasks
            self.task.value = tasks[self.session.task_id]

    def _on_suite(self) -> None:
        tasks = list_tasks(self.suite.value)
        self.task.options = tasks
        self.task.value = tasks[0]
        self._on_task()

    def _on_task(self) -> None:
        def work(progress):
            progress.status(f"loading {self.suite.value} task {self.task.value} ...")
            self.session.ensure(self.suite.value, task_id_of(self.task.value), seed=int(self.seed.value))

        def done(_):
            self.object.value = "(none)"
            self.instruction.value = self.session.task_description
            self.patches.selections.clear()
            self._after_rebuild()

        if not self.shell.jobs.submit("load task", work, on_done=done):
            self._resync_scene_controls()

    def _on_object_selected(self) -> None:
        label = None if self.object.value == "(none)" else self.object.value
        self.viewport.attach_gizmo(label)
        self._show_pose(label)

    def _show_pose(self, label: str | None) -> None:
        if not label:
            self.pose_readout.set(theme.note("no object selected"))
            return
        pose = self.session.scene.current_pose(label)
        moved = float(np.linalg.norm(pose[:3] - self.session.scene.baseline_pose(label)[:3]))
        self.pose_readout.set(theme.kv([("position", "  ".join(f"{v:+.3f}" for v in pose[:3])),
                                        ("moved", f"{moved:.3f} m")]))

    def _on_object_dragged(self, label: str) -> None:
        self.session.read_observation()
        self._show_pose(label)
        self._refresh_banner()
        self._refresh_policy_preview()
        self.shell.status.set(f"{label} moved", "accent")

    def _on_texture(self) -> None:
        if self.object.value != "(none)":
            self.session.scene.set_texture_cleared(self.object.value, self.clear_texture.value)
            self._apply_scene()

    def _on_reset_object(self) -> None:
        if self.object.value == "(none)":
            return
        scene = self.session.scene
        scene.clear_pose(self.object.value)
        scene.set_texture_cleared(self.object.value, False)
        self._apply_scene()
        self.viewport.refresh_gizmo()
        self._show_pose(self.object.value)

    def _on_reset_scene(self) -> None:
        self.session.scene.reset_edits()
        self.jitter.value = 0.0
        self.background_color.value = "none"
        self._apply_scene()
        self._on_light_selected()
        self._sync_camera_controls()
        self.viewport.refresh_gizmo()
        self._show_pose(None if self.object.value == "(none)" else self.object.value)

    def _on_light_selected(self) -> None:
        if not self.session.scene.light_names or self.light.value == "(none)":
            return
        state = self.session.scene.light_state(self.light.value)
        self.light_intensity.value = min(2.0, max(0.0, float(state.diffuse[0]) / 0.8))
        self.light_height.value = min(8.0, max(0.5, float(state.pos[2])))
        self.light_shadow.value = bool(state.castshadow)

    def _on_light(self) -> None:
        if not self.session.scene.light_names or self.light.value == "(none)":
            return
        name = self.light.value
        base = self.session.scene.light_state(name)
        level = float(self.light_intensity.value)
        self.session.scene.set_light(name, diffuse=[0.8 * level] * 3, ambient=[0.15 * level] * 3,
                                     pos=[base.pos[0], base.pos[1], float(self.light_height.value)],
                                     castshadow=int(self.light_shadow.value))
        self._apply_scene()
        if self.light_markers.value:
            self.viewport.show_light_markers(True)

    def _sync_camera_controls(self) -> None:
        """Show the selected camera's edit as offsets from its factory pose.

        Anchoring to the current pose instead would re-base the offsets onto an edit already applied: the panel
        would read "yaw 0" about a camera yawed by 9 degrees, and the next 9 would compound to 18.
        """
        scene = self.session.scene
        name = self.camera.value
        if name not in scene.camera_names:
            return
        base, state = scene.base_camera_state(name), scene.camera_state(name)
        dx, dy, dz = np.asarray(state.pos, dtype=float) - np.asarray(base.pos, dtype=float)
        yaw, pitch, roll = camera_angles(base.quat, state.quat)
        values = (state.fovy, dx, dy, dz, yaw, pitch, roll)
        for handle, value in zip(self._camera_sliders(), values, strict=True):
            handle.value = float(min(float(handle.max), max(float(handle.min), value)))

    def _on_camera(self) -> None:
        """Bounded offsets from the factory pose, rotations about the camera's own axes as in the paper."""
        name = self.camera.value
        scene = self.session.scene
        if name not in scene.camera_names:
            return
        base = scene.base_camera_state(name)
        offsets = np.array([h.value for h in (self.cam_dx, self.cam_dy, self.cam_dz)], dtype=float)
        angles = [float(h.value) for h in (self.cam_yaw, self.cam_pitch, self.cam_roll)]
        if not offsets.any() and not any(angles) and float(self.cam_fovy.value) == float(base.fovy):
            # All sliders at the origin means no edit, not an edit equal to the factory pose (which the banner
            # would still report as a camera shift).
            scene.cameras.pop(name, None)
        else:
            scene.set_camera(name, pos=np.asarray(base.pos) + offsets, quat=camera_quat(base.quat, *angles),
                             fovy=float(self.cam_fovy.value))
        self._apply_scene()

    def _on_camera_reset(self) -> None:
        self.session.scene.cameras.pop(self.camera.value, None)
        self._sync_camera_controls()
        self._apply_scene()

    def _apply_scene(self) -> None:
        """Realise pending edits, re-read the frame, refresh what is on screen."""
        self.session.apply_scene()
        self.viewport.sync()
        self._refresh_banner()
        self._refresh_policy_preview()

    # ------------------------------------------------------------------ #
    # condition

    def _on_instruction_changed(self) -> None:
        gate = self._rollout_gate
        if gate is not None and gate.paused:
            prompt = self.instruction.value.strip() or self.session.task_description
            gate.set_instruction(prompt)
            if self._active_rollout_condition is not None:
                self._active_rollout_condition["policy_instruction"] = prompt
                self._set_rollout_summary(self._active_rollout_condition,
                                          status="paused — instruction staged; Resume replans from this scene")
            return
        self._refresh_banner()
        self._refresh_policy_preview()

    def _on_observation_changed(self) -> None:
        self._refresh_banner()
        self._refresh_policy_preview()

    def _on_obs_preset(self) -> None:
        values, defaults = OBS_PRESETS.get(self.obs_preset.value, {}), ObservationConfig()
        for key, handle in self.effects.items():
            handle.value = values.get(key, getattr(defaults, key))
        self._on_observation_changed()

    def _perturbations(self) -> tuple[ImageEffects, ScenePerturbation]:
        effects = ImageEffects(**{k: float(self.effects[k].value) for k in OPS},
                               blur=int(self.effects["blur"].value), grayscale=bool(self.effects["grayscale"].value),
                               images=CAMERA_CHOICES[self.effect_cameras.value],
                               regions=self.patches.regions(self.session.height, self.session.width))
        sweep = ScenePerturbation(background_color=BACKGROUND_COLORS[self.background_color.value],
                                  placement_jitter=float(self.jitter.value), seed=int(self.seed.value))
        return effects, sweep

    def _shift_axes(self) -> list[str]:
        axes = describe_shift(*self._perturbations())
        edits = self.session.scene.describe() if self.session.ready else ""
        return [f"SCENE ({edits})", *axes] if edits else axes

    def _current_rollout_condition(self) -> dict:
        """Scene and image settings are frozen for the episode; the prompt stays editable while paused."""
        effects, sweep = self._perturbations()
        return {
            "policy_instruction": self.instruction.value.strip() or self.session.task_description,
            "obs_perturb": effects,
            "scene_perturb": sweep if sweep.active else None,
            "seed": int(self.seed.value),
            "duration_s": float(self.duration_s.value),
            "animate": bool(self.live_viewport.value),
            "save_video": bool(self.save_video.value),
            "axes": tuple(self._shift_axes()),
        }

    def _set_rollout_summary(self, condition: dict, *, status: str, result=None, path: str | None = None) -> None:
        rows = [
            ("status", status),
            ("policy receives exactly", condition["policy_instruction"]),
            ("loaded scene / scorer", self.session.task_description),
            ("condition", " | ".join(condition["axes"]) or "in distribution"),
            ("seed / duration", f"{condition['seed']} / {condition['duration_s']:.1f} s"),
        ]
        if result is not None:
            rows += [("success observed", "yes" if result.success else "no"), ("steps", str(result.steps)),
                     ("elapsed", f"{result.elapsed_seconds:.1f} s"), ("simulator success goal", result.task)]
        if path:
            rows.append(("video", path))
        self.rollout_summary.set(theme.kv(rows))

    def _refresh_banner(self) -> None:
        self.shell.banner.set(self._shift_axes())
        if not self.shell.jobs.busy:
            self._set_rollout_summary(self._current_rollout_condition(), status="ready — staged for next rollout")

    # ------------------------------------------------------------------ #
    # policy

    def _boot(self) -> None:
        """One start-up job (two back-to-back submits would drop the second): optional experiment file, policy."""
        def work(progress):
            missing = []
            if self.options.config:
                progress.status(f"loading {self.options.config} ...")
                missing = self._apply_config_file(self.options.config, progress)
            progress.status(f"loading {self.options.checkpoint_label} ...")
            self.policy = load_policy(self.options.checkpoint, dtype=self.options.dtype)
            return missing

        def done(missing):
            # --config may have switched the task after the viewport was built for the default one.
            self._after_rebuild()
            cfg = self.policy.config
            self.shell.set_subtitle(f"{self.options.checkpoint_label} ({self.options.dtype or 'checkpoint dtype'}), "
                                    f"n_action_steps={cfg.n_action_steps} of chunk_size={cfg.chunk_size}, "
                                    f"N={self.policy.N} flow steps")
            if missing:
                self.shell.status.set(f"policy ready; this scene has no {', '.join(missing[:3])}", "danger")
            else:
                self.shell.status.set(f"policy ready on {self.policy.device}", "ok")

        self.shell.jobs.submit("start up", work, on_done=done)

    def _require_policy(self) -> bool:
        if self.policy is None:
            self.shell.status.set("policy is still loading", "danger")
        return self.policy is not None

    # ------------------------------------------------------------------ #
    # distribution gap

    def _pin_init_state(self) -> None:
        """LIBERO's reset loads ``init_states[init_state_id]`` and then increments it."""
        if self.session.ready:
            self.session.env.init_state_id = int(self.init_state.value)

    def _paired_observations(self, progress, instruction: str, effects: ImageEffects, sweep: ScenePerturbation):
        """o and o' at the episode's first frame.

        Scene edits (camera, lights, a moved object, a dropped texture) count as part of the perturbation: o is read
        with them taken off and o' with them on. Without scene edits or a sweep both come from one camera read, so
        they differ by the image effects alone.
        """
        scene = self.session.scene
        scene_shift = scene.active
        progress.status("resetting to a clean frame ...")
        self._pin_init_state()
        self.session.reset(seed=int(self.seed.value))
        if scene_shift:
            scene.restore()
            self.session.read_observation()
        progress.check()
        o = self.policy.observe(self.session.policy_batch(instruction=instruction))
        if scene_shift or sweep.active:
            progress.status("applying the scene shift ...")
            scene.apply()
            if sweep.active:
                sweep.apply(self.session.env)
            self.session.read_observation()
            progress.check()
        o_prime = self.policy.observe(self.session.policy_batch(instruction=instruction, obs_perturb=effects))
        return o, o_prime

    def _paused_pair(self, instruction: str, effects: ImageEffects):
        """o and o' at the paused frame, without moving anything.

        Object poses and the robot state are the episode itself and shared by both; the clean read takes the camera,
        light, texture and background-colour edits off for one observation.
        """
        session = self.session
        with session.lock, session.gl_owned():
            with session.scene.factory_model():
                session.read_observation()
                o = self.policy.observe(session.policy_batch(instruction=instruction))
            # The episode steps the env directly, so the session's cached observation predates the pause.
            session.read_observation()
            o_prime = self.policy.observe(session.policy_batch(instruction=instruction, obs_perturb=effects))
        return o, o_prime

    def _measure_cloud(self) -> None:
        if not self._require_policy():
            return
        instruction = self.instruction.value.strip() or self.session.task_description
        effects, sweep = self._perturbations()
        label = " | ".join(self._shift_axes()) or "no perturbation"
        opts = dict(draws=int(self.cloud_draws.value), plane=bool(self.cloud_plane.value),
                    baseline=bool(self.measure_baseline.value), label=label)

        if self._paused():
            gate = self._rollout_gate
            shared = " (placement jitter is part of the episode, shared by both)" if sweep.placement_jitter else ""
            note = (f"paused rollout, step {gate.steps}: robot and objects as on screen; clean = no image effect and "
                    f"factory camera, lights and materials{shared}")

            def task(progress):
                try:
                    o, o_prime = self._paused_pair(instruction, effects)
                    self._draw_cloud(measure(self.policy, o, o_prime, frame_note=note, progress=progress, **opts))
                except Exception as exc:  # noqa: BLE001 - a failed measurement must not end the episode
                    if progress.cancelled:
                        raise
                    self.shell.status.set(f"measurement failed: {type(exc).__name__}: {exc}", "danger")

            gate.run_while_paused(task)
            self.shell.status.set("measuring the paused frame ...", "accent")
            return

        note = f"episode start, reset seed {int(self.seed.value)}, initial state {int(self.init_state.value)}"

        def work(progress):
            o, o_prime = self._paired_observations(progress, instruction, effects, sweep)
            return measure(self.policy, o, o_prime, frame_note=note, progress=progress, **opts)

        self.shell.jobs.submit("distribution gap", work, on_done=self._draw_cloud)

    def _clear_cloud_plots(self) -> None:
        for handle in reversed(self._cloud_plots):
            try:
                handle.remove()
            except Exception:  # noqa: BLE001 - a redraw must not die on teardown
                pass
        self._cloud_plots.clear()

    def _figure(self, fig, label: str) -> None:
        picture = np.asarray(Image.open(BytesIO(plots.png(fig))).convert("RGB"))
        self._cloud_plots.append(self._cloud_writer.add_image(picture, label=label))

    def _note(self, text: str) -> None:
        self._cloud_plots.append(self._cloud_writer.add_html(theme.note(text)))

    def _draw_cloud(self, m) -> None:
        self._clear_cloud_plots()
        s = plots.summary(m)
        self.cloud_summary.set(theme.kv([("condition", m.label), ("frame", m.frame_note)]))
        self._figure(plots.inputs_figure(m), "Input Perturbation")
        self._figure(plots.pca_figure(m, s), "Action cloud on PC1-PC3")
        self._figure(plots.residual_figure(m, s), "Average shift removed")
        self._figure(plots.distance_figure(m, s), "Distribution movement")
        self._cloud_plots.append(self._cloud_writer.add_html(theme.kv([
            ("Paired Pointwise RMS", f"{s['C']:.4f} action units ({s['C'] / s['R']:.2f} cloud radii)"),
            ("W2", f"{s['W2']:.4f}  ·  {s['repaired']:.1%} of draws re-paired"),
            ("Baseline", "off" if s["baseline"] is None else f"{s['baseline']:.4f}"),
            ("mean shift / change of shape", f"{s['mean']:.4f} / {s['D']:.4f}"),
            ("largest single-draw move", f"{s['max_move']:.4f}"),
            ("clean cloud radius", f"{s['R']:.4f}"),
            ("input change ||o' - o||", f"{m.image_change:.2f}"),
            ("draws / time", f"{s['n']} shared noise draws, {m.seconds:.1f} s"),
        ])))
        self._note("W2 never exceeds the Paired Pointwise RMS. Baseline is W2 between two clean clouds with "
                   "independent noise: what an unpaired estimate reports when nothing moved.")
        if m.plane is not None:
            self._figure(plots.field_figure(m, s), "Velocity field")
            self._note("A two-dimensional slice of a 350-dimensional, time-dependent field; the clouds are the "
                       "endpoints of the flow.")
        self.shell.status.set(f"measured in {m.seconds:.1f} s", "ok")
        self.shell.history.add(f"measure  {m.label}  RMS={s['C']:.3f}  W2={s['W2']:.3f}  "
                               f"({s['n']} draws, {m.frame_note[:30]})")

    # ------------------------------------------------------------------ #
    # rollout

    def _on_auto_pause(self, step: int) -> None:
        self.pause_btn.label = "Resume rollout"
        self.instruction.disabled = False
        self.feeds.set_note(f"paused at step {step} — Measure this frame, or Resume")
        self.shell.status.set(f"rollout paused at step {step}; ready to measure this frame", "accent")
        self._sync_paused_controls()

    def _rollout(self) -> None:
        if not self._require_policy():
            return
        if self.shell.jobs.busy:
            self.shell.status.set("a rollout is already active", "danger")
            return
        condition = self._current_rollout_condition()
        gate = RolloutGate(condition["policy_instruction"], pause_at=int(self.pause_at.value) or None,
                           budget_s=condition["duration_s"], on_auto_pause=self._on_auto_pause)
        self._rollout_gate = gate
        self._active_rollout_condition = condition
        self.pause_btn.label = "Pause rollout"
        self._set_rollout_summary(condition, status="running — live deployment; Pause to change the instruction")
        # Same initial layout and the same policy noise (the sampler draws from the global CUDA generator) make
        # "pause at step 40" land on the same frame every run, with the math attention kernel set in __main__.
        self._pin_init_state()
        torch.manual_seed(condition["seed"])

        def show_input(step, o):
            condition["policy_instruction"] = gate.instruction
            self._show_policy_inputs(o, note=f"running — exact policy inputs for the action chunk at step {step}")
            self._set_rollout_summary(condition, status=f"running — action chunk at step {step}")

        def work(progress):
            result = run_episode(
                self.policy, self.session, viewport=self.viewport, progress=progress,
                instruction=lambda: gate.instruction, obs_perturb=condition["obs_perturb"],
                scene_perturb=condition["scene_perturb"], seed=condition["seed"], animate=condition["animate"],
                record=condition["save_video"], step_control=lambda: gate.wait(progress), on_policy_input=show_input)
            path = None
            if not progress.cancelled and condition["save_video"] and result.frames:
                tag = "_".join(a.split(" ")[0] for a in condition["axes"]).lower() or "indist"
                path = f"out/gui/{self.session.suite}_t{self.session.task_id}_{tag}.mp4"
                progress.status(f"writing {path} ...")
                write_video(result.frames, path)
            return result, path, condition, gate.out_of_time

        self.shell.jobs.submit("rollout", work, on_done=self._draw_rollout, on_cancel=self._draw_stopped_rollout)

    def _toggle_pause(self) -> None:
        gate, condition = self._rollout_gate, self._active_rollout_condition
        if gate is None or condition is None or not self.shell.jobs.busy:
            self.shell.status.set("start a rollout before pausing", "danger")
            return
        if gate.paused:
            prompt = self.instruction.value.strip() or self.session.task_description
            gate.resume(prompt)
            condition["policy_instruction"] = prompt
            self.instruction.disabled = True
            for handle in self._paused_controls():
                handle.disabled = True
            self.pause_btn.label = "Pause rollout"
            self._set_rollout_summary(condition, status="running — resumed with a fresh action chunk")
            self.shell.status.set("rollout resumed; replanning", "ok")
        else:
            gate.pause()
            self.instruction.disabled = False
            self.pause_btn.label = "Resume rollout"
            self._set_rollout_summary(condition, status="paused — edit the instruction or measure, then Resume")
            self.feeds.set_note("paused — the policy views are the last exact action-chunk input")
            self.shell.status.set("rollout paused; the instruction is editable and the frame measurable", "accent")
            self._sync_paused_controls()

    def _reset_episode(self) -> None:
        """Put the arm and objects back at their episode start, keeping the scene edits."""
        def work(progress):
            progress.status("resetting the episode ...")
            self._pin_init_state()
            self.session.reset(seed=int(self.seed.value))

        def done(_):
            self.viewport.session = self.session
            self.viewport.sync()
            self.viewport.refresh_gizmo()
            self._refresh_banner()
            self._refresh_policy_preview()
            self.shell.status.set("episode reset", "ok")

        self.shell.jobs.submit("reset", work, on_done=done)

    def _finish_live_rollout(self) -> None:
        self._rollout_gate = None
        self._active_rollout_condition = None
        self.pause_btn.label = "Pause rollout"
        self.pause_btn.disabled = True

    def _draw_rollout(self, payload) -> None:
        result, path, condition, out_of_time = payload
        status = completion_status(result, out_of_time)
        self._set_rollout_summary(condition, status=status, result=result, path=path)
        self.feeds.set_note(f"{status} — episode ended at step {result.steps} after {result.elapsed_seconds:.1f} s")
        self.viewport.sync()
        self._finish_live_rollout()
        self.shell.history.add(f"rollout  success={result.success}  steps={result.steps}  "
                               f"{' | '.join(condition['axes']) or 'in distribution'}")

    def _draw_stopped_rollout(self, payload) -> None:
        # payload is None when Stop landed before the episode returned a result.
        self._finish_live_rollout()
        if payload is None:
            return
        result, _path, condition, _ = payload
        self._set_rollout_summary(condition, status="stopped", result=result)
        self.feeds.set_note(f"stopped at step {result.steps}")
        self.viewport.sync()
        self.shell.status.set(f"rollout stopped at step {result.steps}", "accent")
        self.shell.history.add(f"rollout stopped  steps={result.steps}  "
                               f"{' | '.join(condition['axes']) or 'in distribution'}")

    # ------------------------------------------------------------------ #
    # experiment files

    def _save_config(self) -> None:
        path = config_from_controls(self).save(self.config_path.value)
        self.shell.status.set(f"saved {path}", "ok")
        self.shell.history.add(f"saved {path}")

    def _apply_config_file(self, path: str, progress) -> list[str]:
        """Rebuild the scene from a config and push it into every control (shared by --config and Load)."""
        cfg = ExperimentConfig.load(path)
        self.config = cfg
        progress.status(f"rebuilding {cfg.scene.suite} task {cfg.scene.task_id} ...")
        self.session.ensure(cfg.scene.suite, cfg.scene.task_id, seed=cfg.scene.seed)
        missing = read_scene(self.session.scene, cfg.scene)
        self.session.apply_scene()
        config_to_controls(self, cfg)
        return missing

    def _load_config(self, path: str) -> None:
        try:
            ExperimentConfig.load(path)
        except Exception as exc:  # noqa: BLE001 - a bad path is user error
            self.shell.status.set(f"load failed: {type(exc).__name__}: {exc}", "danger")
            return

        def done(missing):
            self._after_rebuild()
            if missing:
                self.shell.status.set(f"loaded, but this scene has no {', '.join(missing[:3])}", "danger")
            else:
                self.shell.status.set(f"loaded {path}", "ok")

        self.shell.jobs.submit("load experiment", lambda progress: self._apply_config_file(path, progress),
                               on_done=done)

    def run(self) -> None:
        self.shell.run()
