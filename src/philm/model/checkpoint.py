"""Load existing PHILM state dictionaries and recover their dimensions."""

import torch

from .model import MLP_NODE


def load_model(path, device, *, input_dim=None, output_dim=None, hidden_size=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {key.removeprefix("module."): value for key, value in state.items()}

    try:
        stored_hidden, stored_input = state["fc1.weight"].shape
        stored_output, _ = state["fc2.weight"].shape
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path} does not contain a PHILM model state dictionary.") from exc

    dimensions = (
        ("input features", input_dim, stored_input),
        ("output features", output_dim, stored_output),
        ("hidden size", hidden_size, stored_hidden),
    )
    for name, supplied, stored in dimensions:
        if supplied is not None and int(supplied) != stored:
            raise ValueError(f"{path} expects {stored} for {name}, but received {supplied}.")

    model = MLP_NODE(stored_input, stored_hidden, stored_output)
    model.load_state_dict(state)
    return model.to(device).eval()
