import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import gymnasium as gym
import numpy as np

from python_rewards import KEYS, PythonRewards, read_reward_function


def load_reward_functions(directory, env_id):
    sample_ids, sources, inputs = [], [], []
    for path in sorted(directory.glob("*/reward.json")):
        sample, fields, code = read_reward_function(path, env_id)
        sample_ids.append(sample)
        sources.append(code)
        inputs.append(fields)
    return sample_ids, sources, inputs


def collect_traj(env, traj_length):
    # collect the trajectory with the given length
    for _ in range(256):
        obs, _ = env.reset()
        observations = [obs.tolist()]
        actions = []
        for _ in range(traj_length):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            observations.append(obs.tolist())
            actions.append(action.tolist())
            if terminated or truncated:
                break
        if len(actions) == traj_length:
            return {"observations": observations, "actions": actions}


def score_traj(traj, reward_functions):
    #get the total score of the trajectory for LLM reward function
    actions = np.asarray(traj["actions"])
    next_obs = np.asarray(traj["observations"][1:])
    step_scores = reward_functions.scores(actions, next_obs)
    return step_scores.sum(axis=0)


def rank_trajectories(traj1, traj2, reward_functions):
    # get the preference of the two trajectories for each reward function
    scores1 = score_traj(traj1, reward_functions)
    scores2 = score_traj(traj2, reward_functions)
    preferences = []
    for score1, score2 in zip(scores1, scores2):
        if score1 > score2:
            preferences.append(1)
        elif score1 < score2:
            preferences.append(0)
        else:
            preferences.append("equal")
    return preferences


def write_pairs(args, file, sample_ids, functions):
    with gym.make(args.env) as env:
        env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        for pair_id in range(1, args.num_pairs + 1):
            traj1 = collect_traj(env, args.traj_length)
            traj2 = collect_traj(env, args.traj_length)
            preferences = rank_trajectories(traj1, traj2, functions)
            for sample_id, preference in zip(sample_ids, preferences):
                row = {"pair_id": pair_id, "reward_function_id": sample_id, "env_id": args.env,
                       "traj1": traj1, "traj2": traj2, "preference": preference}
                file.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=KEYS, default="Hopper-v5")
    parser.add_argument("--reward_function_path", type=Path, required=True)
    parser.add_argument("--preference_path", type=Path, required=True)
    parser.add_argument("--num_pairs", type=int, default=1000)
    parser.add_argument("--traj_length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.num_pairs < 1 or not 1 <= args.traj_length <= gym.spec(args.env).max_episode_steps:
        parser.error("Use a positive --num_pairs and a --traj_length within the episode limit.")
    sample_ids, sources, inputs = load_reward_functions(args.reward_function_path, args.env)
    if not sample_ids:
        parser.error("No sample_*/reward.json found at --reward_function_path.")
    args.preference_path.parent.mkdir(parents=True, exist_ok=True)
    if args.preference_path.exists():
        parser.error(f"Preference file already exists: {args.preference_path}")

    functions = PythonRewards(sources, args.env, function_inputs=inputs)
    with NamedTemporaryFile(mode="w", dir=args.preference_path.parent) as output:
        write_pairs(args, output, sample_ids, functions)
        output.flush()
        os.link(output.name, args.preference_path)
    print(f"Saved {args.num_pairs} pairs and {args.num_pairs * len(sample_ids)} judgments to {args.preference_path}")


if __name__ == "__main__":
    main()
