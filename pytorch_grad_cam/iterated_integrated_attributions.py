from pytorch_grad_cam.base_cam import BaseCAM

import numpy as np
import torch


class IteratedIntegratedAttributions(BaseCAM):
    def __init__(self, model, target_layers,
                 reshape_transform=None):
        super(
            IteratedIntegratedAttributions,
            self).__init__(
            model,
            target_layers,
            reshape_transform)
        self.integration_steps = 5

    def get_cam_image(self,
                      input_tensor,
                      target_layer,
                      targets,
                      activations,
                      grads,
                      eigen_smooth):
        torch_activations = torch.from_numpy(activations) if isinstance(activations, np.ndarray) else activations
        torch_gradients = torch.from_numpy(grads) if isinstance(grads, np.ndarray) else grads

        min_val, _ = torch.min(torch_activations, dim=1)
        baseline = torch.ones_like(torch_activations) * min_val.unsqueeze(1)

        first_integrated = get_interpolated_values(
            baseline.detach(),
            torch_activations,
            self.integration_steps
        ).detach()

        min_val_2, _ = torch.min(torch_activations, dim=1)
        baseline_2 = torch.ones_like(first_integrated) * min_val_2.unsqueeze(1)

        double_integrated = get_interpolated_values(
            baseline_2.detach(),
            first_integrated,
            self.integration_steps
        ).detach()

        mul = (torch.nn.functional.relu(torch_gradients) *
               torch_activations * double_integrated).sum(dim=[0, 1])
        mean_interpolated_activations = np.array(mul.sum(axis=1))

        cam = mean_interpolated_activations
        return cam


def get_interpolated_values(baseline, target, num_steps):
    if num_steps <= 0: return np.array([])
    if num_steps == 1: return np.array([baseline, target])

    delta = target - baseline

    if baseline.ndim == 3:
        scales = np.linspace(0, 1, num_steps + 1, dtype=np.float32)[:, np.newaxis, np.newaxis,
                 np.newaxis]
    elif baseline.ndim == 4:
        scales = np.linspace(0, 1, num_steps + 1, dtype=np.float32)[:, np.newaxis, np.newaxis, np.newaxis, np.newaxis]
    elif baseline.ndim == 5:
        scales = np.linspace(0, 1, num_steps + 1, dtype=np.float32)[:, np.newaxis, np.newaxis, np.newaxis, np.newaxis,
                 np.newaxis]
    elif baseline.ndim == 6:
        scales = np.linspace(0, 1, num_steps + 1, dtype=np.float32)[:, np.newaxis, np.newaxis, np.newaxis, np.newaxis,
                 np.newaxis, np.newaxis]

    shape = (num_steps + 1,) + delta.shape
    deltas = scales * np.broadcast_to(delta.detach().numpy(), shape)
    interpolated_activations = baseline + deltas

    return interpolated_activations
