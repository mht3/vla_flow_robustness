"""W2 of all five families against the image change ||Delta o||_2 over both cameras, in the policy's preprocessed
units [-1, 1] (224 x 224 per camera). A one-camera change (wrist yaw, patches) counts only that camera's pixels."""

from .dose_response import plot_against


def plot(dose, out):
    plot_against(dose, out, "du_norm", r"image change $\|\Delta o\|_2$ (both cameras, preprocessed pixels)",
                 "dose_response_observation")
