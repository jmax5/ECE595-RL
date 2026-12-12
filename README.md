# Proximal Policy Optimization (PPO) for MuJoCo
This repository contains an implementation of **Proximal Policy Optimization (PPO)** based on the original PPO paper for continuous control tasks in **MuJoCo** environments. The implementation has been tested on **HalfCheetah**, **Swimmer**, **Hopper**, and **Walker2d** and compared with **A2C** and **Vanilla Policy Gradient (VPG)**.


<p>
  <img src="assets/gifs/ppo_halfcheetah.gif" width="24%">
  <img src="assets/gifs/ppo_hopper.gif" width="24%">
  <img src="assets/gifs/ppo_swimmer.gif" width="24%">
  <img src="assets/gifs/ppo_walker2d.gif" width="24%">
</p>



## Prerequisites
1) create conda environment
```sh
conda create -n rlaif python=3.13
```

2) Install dependencies
```sh
pip install -r requirements.txt
```

### Quick Start
```sh
python3 rlaif/train.py --method rlaif --env Hopper-v5 --reward_model_path Data/Hopper-v5/rm.pt --steps 1000000 --seed 0 --run_dir Data/Hopper-v5/rlaif_seed0 --eval_steps 4000
```



## Training Pipeline
###
```sh
conda activate rlaif
export OPENAI_API_KEY=<your_api_key>
```

### generate your reward function
```sh
python3 rlaif/generate_reward_function.py --env Hopper-v5 --count 10 --reward_function_path Data/Hopper-v5/reward_functions
```

### collect the traj and preference
```sh
python3 rlaif/generate_data.py --env Hopper-v5 --reward_function_path Data/Hopper-v5/reward_functions --preference_path Data/Hopper-v5/pairs.jsonl --num_pairs 1000 --traj_length 32
```

### Train the Reward model
```sh
python3 rlaif/train_rm.py --preference_path Data/Hopper-v5/pairs.jsonl --reward_model_path Data/Hopper-v5/rm.pt --epochs 20 --batch_size 64 --seed 0
```
### Pre-trained Reward Model and Reward Function
We provide the reward function json file and trained reward model for hopper environment in Data/Hopper-v5.
### Train
```sh
python3 rlaif/train.py --method rlaif --env Hopper-v5 --reward_model_path Data/Hopper-v5/rm.pt --steps 1000000 --seed 0 --run_dir Data/Hopper-v5/rlaif_seed0 --eval_steps 4000
```

## Simulating
```sh
python3 simulate.py --config config/<MUJOCO_ENV_NAME>/<a2c|ppo|vpg>.yaml --video-dir videos --episodes <NUM_EPISODES>
```

## Supported Environments
* [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/)
* [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/)
* [Hopper-v5](https://gymnasium.farama.org/environments/mujoco/hopper/)
* [Walker2d-v5](https://gymnasium.farama.org/environments/mujoco/walker2d/)


## Resources
* [Proximal Policy Optimization Algorithms, Schulman et al., 2017](https://arxiv.org/abs/1707.06347)
* [Asynchronous Methods for Deep Reinforcement Learning, Mnih et al., 2016](https://arxiv.org/abs/1602.01783)
* [MuJoCo Gymnasium Documentation](https://gymnasium.farama.org/environments/mujoco/)
