import argparse
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization

from generate_reward_function import PROMPT_FILES
from reward_model import load_reward_model, step_inputs


class LearnedReward(gym.Wrapper):
    def __init__(self, env, reward_model):
        super().__init__(env)
        self.reward_model = reward_model

    def step(self, action):
        next_obs, _, terminated, truncated, info = self.env.step(action)
        reward_score = self.reward_model(step_inputs(next_obs, action)).item()
        return next_obs, reward_score, terminated, truncated, info


def save_checkpoint(model, env, method, path):
    policy = model.policy
    actor = policy.mlp_extractor.policy_net.state_dict(prefix="net.")
    actor.update(policy.action_net.state_dict(prefix="mean."))
    actor["log_std"] = policy.log_std.detach()
    critic = torch.nn.Sequential(*policy.mlp_extractor.value_net, policy.value_net)

    torch.save({
        "actor_state_dict": actor,
        "critic_state_dict": critic.state_dict(prefix="net."),
        "optimizer_state_dict": policy.optimizer.state_dict(),
        "config": {"algorithm": method, "env_name": env.get_attr("spec")[0].id, "seed": model.seed},
        "num_timesteps": model.num_timesteps,
        "obs_rms_mean": torch.as_tensor(env.obs_rms.mean),
        "obs_rms_var": torch.as_tensor(env.obs_rms.var),
        "obs_rms_count": float(env.obs_rms.count),
        "clip_obs": env.clip_obs,
        "epsilon": env.epsilon,
        "action_low": torch.as_tensor(model.action_space.low),
        "action_high": torch.as_tensor(model.action_space.high),
    }, path)


class TrainingCallback(BaseCallback):
    def __init__(self, env, eval_steps, run_dir, method):
        super().__init__()
        self.eval_env = env
        self.eval_steps = eval_steps
        self.next_eval_step = eval_steps
        self.run_dir = run_dir
        self.method = method

    def _on_step(self):
        if self.num_timesteps < self.next_eval_step:
            return True
        self.next_eval_step = (self.num_timesteps // self.eval_steps + 1) * self.eval_steps
        sync_envs_normalization(self.training_env, self.eval_env)
        rewards, lengths = evaluate_policy(self.model, self.eval_env, n_eval_episodes=5,
                                           deterministic=True, return_episode_rewards=True)
        mean_reward = sum(rewards) / len(rewards)
        mean_length = sum(lengths) / len(lengths)
        print(f"Eval num_timesteps={self.num_timesteps}, episode_reward={mean_reward:.2f}, "
              f"Episode length: {mean_length:.2f}", flush=True)
        return True

    def save_if_due(self):
        step = self.model.num_timesteps
        if step > 0 and step % 100_000 == 0:
            save_checkpoint(self.model, self.training_env, self.method, self.run_dir / f"policy_{step}.pt")

    def _on_rollout_start(self):
        self.save_if_due()

    def _on_training_end(self):
        self.save_if_due()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["rlaif", "ppo", "a2c"], required=True)
    parser.add_argument("--env", choices=PROMPT_FILES, default="Hopper-v5")
    parser.add_argument("--reward_model_path", type=Path)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval_steps", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if args.eval_steps < 1:
        parser.error("--eval_steps must be positive.")
    torch.set_num_threads(1)

    wrapper, wrapper_args = None, {}
    if args.method == "rlaif":
        if args.reward_model_path is None:
            parser.error("RLAIF needs --reward_model_path from train_rm.py.")
        rm, rm_env = load_reward_model(args.reward_model_path)
        if rm_env != args.env:
            parser.error(f"This reward model was trained for {rm_env}.")
        wrapper, wrapper_args = LearnedReward, {"reward_model": rm}

    run_dir = args.run_dir or Path("runs") / args.env / args.method / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    train_env = make_vec_env(args.env, n_envs=16, seed=args.seed,
                             wrapper_class=wrapper, wrapper_kwargs=wrapper_args)
    test_env = make_vec_env(args.env, seed=51000)
    with closing(VecNormalize(train_env, norm_reward=False)) as env, closing(VecNormalize(test_env, training=False, norm_reward=False)) as evaluation:
        if args.method == "a2c":
            policy = A2C("MlpPolicy", env, seed=args.seed, device=args.device)
        else:
            policy = PPO("MlpPolicy", env, seed=args.seed, device=args.device, n_steps=125, batch_size=100)
        callback = TrainingCallback(evaluation, args.eval_steps, run_dir, args.method)
        policy.learn(total_timesteps=args.steps, callback=callback)


if __name__ == "__main__":
    main()
