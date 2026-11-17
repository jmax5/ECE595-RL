"""Collect random-policy MuJoCo trajectories and trajectory preferences."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


ENV_NAMES = {
    "hopper": "Hopper-v5",
    "halfcheetah": "HalfCheetah-v5",
    "swimmer": "Swimmer-v5",
    "walker2d": "Walker2d-v5",
}


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def compute_preference(trajectory):
    """Return 0 for a preferred trajectory and 1 otherwise.
    """
    start_x = trajectory[0][0][0]
    end_x = trajectory[-1][1][0]
    return 0 if end_x > start_x else 1


def generate_ranking_data(env, sample_size, trajectory_length, seed):
    env.action_space.seed(seed)
    data = {"trajectory": [], "preference": []}

    for _ in range(sample_size):
        obs, _ = env.reset()
        trajectory = []

        for _ in range(trajectory_length):
            action = env.action_space.sample()
            next_obs, _, _, _, _ = env.step(action)

            pair = [
                torch.as_tensor(np.array(obs, copy=True), dtype=torch.float32),
                torch.as_tensor(np.array(next_obs, copy=True), dtype=torch.float32),
                torch.as_tensor(np.array(action, copy=True), dtype=torch.float32),
            ]
            trajectory.append(pair)
            obs = next_obs

        preference = compute_preference(trajectory)
        data["trajectory"].append(trajectory)
        data["preference"].append(preference)

    data["preference"] = torch.tensor(data["preference"], dtype=torch.long)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample_size", type=positive_int, default=200)
    parser.add_argument("--trajectory_length", type=positive_int, default=24)
    parser.add_argument("--filename", default="ranking_data_train.pt")
    parser.add_argument("--env", choices=ENV_NAMES, default="hopper")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env_name = ENV_NAMES[args.env]
    env_kwargs = {"exclude_current_positions_from_observation": False}
    if args.env in {"hopper", "walker2d"}:
        env_kwargs["terminate_when_unhealthy"] = False
    env = gym.make(env_name, **env_kwargs)
    try:
        data = generate_ranking_data(
            env, args.sample_size, args.trajectory_length, args.seed
        )
    finally:
        env.close()

    output = Path(args.filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(f"Saved {len(data['trajectory'])} trajectories of "
          f"{args.trajectory_length} steps "
          f"to {output}")


if __name__ == "__main__":
    main()
