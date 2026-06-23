#!/usr/bin/env python3
import argparse
import itertools
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import wandb

from common import (
    eval_mode,
    make_env,
    evaluate,
    ReplayBuffer,
)
from sac import SACAgent
from crossq import CrossQAgent

AGENTS = {
    "sac": SACAgent,
    "crossq": CrossQAgent,
}

ALGO_KWARGS = {
    "sac": dict(
        hidden_dim=256,
        actor_betas=(0.9, 0.999),
        critic_betas=(0.9, 0.999),
        alpha_betas=(0.9, 0.999),
        actor_update_frequency=1,
        critic_tau=0.005,
        critic_target_update_frequency=1,
    ),
    "crossq": dict(
        actor_hidden_dim=256,
        critic_hidden_dim=2048,
        actor_betas=(0.5, 0.999),
        critic_betas=(0.5, 0.999),
        alpha_betas=(0.5, 0.999),
        actor_update_frequency=3,
    ),
}

def train(algo_name, env_id, seed, device_name="auto", threads=1, steps_override=None):
    num_train_steps = steps_override if steps_override is not None else 1_000_000
    eval_frequency = 10_000
    num_seed_steps = 5_000

    if threads > 0:
        torch.set_num_threads(threads)

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_env(env_id, seed)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = [-1.0, 1.0]

    AgentClass = AGENTS[algo_name]
    agent_kwargs = dict(
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_range=action_range,
        device=device,
        hidden_depth=2,
        log_std_bounds=(-5, 2),
        discount=0.99,
        init_temperature=0.1,
        alpha_lr=1e-3,
        actor_lr=1e-3,
        critic_lr=1e-3,
        batch_size=256,
        learnable_temperature=True,
    )
    agent_kwargs.update(ALGO_KWARGS[algo_name])
    agent = AgentClass(**agent_kwargs)

    replay_buffer = ReplayBuffer(
        obs_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        capacity=num_train_steps if num_train_steps < 1_000_000 else 1_000_000,
        device=device,
    )

    run_name = f"{AgentClass.ALGO_NAME}_{env_id}_s{seed}"

    wandb.init(
        project="sac-crossq-baseline",
        name=run_name,
        config={
            "algo": AgentClass.ALGO_NAME,
            "env": env_id,
            "seed": seed,
            "device": device_name,
            "num_train_steps": num_train_steps,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            **{k: v for k, v in ALGO_KWARGS[algo_name].items()},
            "batch_size": 256,
            "lr": 1e-3,
            "discount": 0.99,
            "init_temperature": 0.1,
        },
    )

    obs, _ = env.reset()
    done = False
    episode_reward = 0.0
    episode_step = 0
    episode = 0

    t_start = time.perf_counter()

    for step in range(1, num_train_steps + 1):
        if done:
            wall = time.perf_counter() - t_start
            wandb.log({
                "train/episode_return": episode_reward,
                "train/episode": episode,
                "train/step": step,
                "train/wall_s": wall,
            }, step=step)

            obs, _ = env.reset()
            done = False
            episode_reward = 0.0
            episode_step = 0
            episode += 1

        if step < num_seed_steps:
            action = env.action_space.sample()
        else:
            with eval_mode(agent.actor):
                action = agent.act(obs, sample=True)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done_bool = terminated or truncated

        done_float = float(done_bool)
        if truncated and not terminated:
            done_no_max = 0.0
        else:
            done_no_max = done_float

        replay_buffer.add(obs, action, reward, next_obs, done_float, done_no_max)

        obs = next_obs
        episode_reward += reward
        episode_step += 1
        done = done_bool

        if step >= num_seed_steps:
            agent.update(replay_buffer, step)

        if step % eval_frequency == 0:
            mean_ret, std_ret = evaluate(agent, env_id, seed)
            wall = time.perf_counter() - t_start
            wandb.log({
                "eval/mean_return": mean_ret,
                "eval/std_return": std_ret,
                "eval/step": step,
                "eval/wall_s": wall,
                "eval/alpha": agent.alpha.item(),
            }, step=step)

    total_wall = time.perf_counter() - t_start
    wandb.summary["wall_clock_total_s"] = total_wall
    wandb.finish()

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SAC and/or CrossQ on Gymnasium continuous-control tasks"
    )
    parser.add_argument(
        "--algo", required=True,
        choices=list(AGENTS.keys()),
        help="Algorithm to run: sac or crossq",
    )
    parser.add_argument(
        "--env", nargs="+", required=True,
        help="Environment(s) to train on",
    )
    parser.add_argument(
        "--seeds", nargs="*", type=int, default=[0, 1, 2, 3],
        help="Random seed(s) (default: 0 1 2 3)",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"],
        help="Device to train on (default: auto)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Max concurrent runs in parallel (default: 4)",
    )
    parser.add_argument(
        "--threads", type=int, default=1,
        help="torch intra-op threads per run (default: 1)",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Override default number of training steps",
    )
    args = parser.parse_args()

    jobs = [
        (algo_name, env_id, seed, args.device, args.threads, args.steps)
        for algo_name, env_id, seed
        in itertools.product([args.algo], args.env, args.seeds)
    ]

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.workers, len(jobs))) as pool:
        pool.starmap(train, jobs)
