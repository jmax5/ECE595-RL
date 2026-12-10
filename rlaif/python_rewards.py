import json
import math
import sys
from runpy import run_path
from tempfile import NamedTemporaryFile

import numpy as np


KEYS = {
    "Hopper-v5": ("forward_speed", "height", "pitch", "vertical_speed", "pitch_rate", "joint_speed", "effort"),
    "HalfCheetah-v5": ("forward_speed", "height_offset", "pitch", "vertical_speed", "pitch_rate", "joint_speed", "effort"),
    "Walker2d-v5": ("forward_speed", "height", "pitch", "vertical_speed", "pitch_rate", "joint_speed", "effort"),
    "Swimmer-v5": ("forward_speed", "lateral_speed", "heading", "heading_rate", "joint_speed", "effort"),
}


def read_reward_function(path, env_id):
    record = json.loads(path.read_text())
    if "reward_function" in record:
        sample = int(path.parent.name.removeprefix("sample_"))
        return sample, record["input"], record["reward_function"]
    return record["sample"], record.get("input_keys", KEYS[env_id]), record["source"]


def load_reward(code, name="reward_function"):
    with NamedTemporaryFile(mode="w", suffix=".py") as file:
        file.write(code)
        file.flush()
        module = run_path(file.name, init_globals={"np": np, "math": math}, run_name=name)
    return module["reward"]


class PythonRewards:
    def __init__(self, sources, env_id="Hopper-v5", input_keys=None, function_inputs=None):
        self.env_id = env_id
        if function_inputs is None:
            if input_keys is None:
                input_keys = KEYS[env_id]
            function_inputs = [input_keys] * len(sources)
        self.functions = []
        for source, fields in zip(sources, function_inputs, strict=True):
            reward = load_reward(source, env_id.split("-")[0].lower() + "_reward")
            self.functions.append((reward, fields))

    def scores(self, actions, end):
        if self.env_id == "Swimmer-v5":
            velocity = end[:, 3:]
            state = (velocity[:, 0], velocity[:, 1], end[:, 0], velocity[:, 2])
        else:
            velocity = end[:, 2 + actions.shape[1]:]
            state = (velocity[:, 0], end[:, 0], end[:, 1], velocity[:, 1], velocity[:, 2])
        rows = np.column_stack((*state, np.sqrt(np.mean(velocity[:, 3:] ** 2, axis=1)),
                                np.mean(actions ** 2, axis=1)))
        scores = np.empty((len(rows), len(self.functions)))
        for i, row in enumerate(rows.tolist()):
            step = dict(zip(KEYS[self.env_id], row))
            if self.env_id == "Swimmer-v5":
                step["world_x_speed"] = step["forward_speed"]
            for j, (reward, fields) in enumerate(self.functions):
                inputs = {field: step[field] for field in fields}
                scores[i, j] = float(reward(inputs))
        if not np.isfinite(scores).all():
            sys.exit("A reward function returned a non-finite score.")
        return scores
