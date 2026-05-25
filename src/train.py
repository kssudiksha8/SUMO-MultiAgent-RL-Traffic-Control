import argparse
import os
import time
import numpy as np
from src.envs.sumo_env import SumoMultiAgentEnv
from src.agents.mappo import MAPPO
from src.utils.logger import save_metrics, append_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sumo_cfg', type=str, default=None)
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument('--n_agents', type=int, default=3)
    parser.add_argument('--obs_dim', type=int, default=8)
    parser.add_argument('--act_dim', type=int, default=2)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--save_dir', type=str, default='results')
    parser.add_argument('--skip_save_model', action='store_true', help='If set, do not attempt to save model checkpoint')
    args = parser.parse_args()

    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, n_agents=args.n_agents, obs_dim=args.obs_dim, action_dim=args.act_dim, mock=args.mock)

    model = MAPPO(obs_dim=args.obs_dim, act_dim=args.act_dim, n_agents=args.n_agents)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    rollouts = []
    episode_rewards = []
    obs = env.reset()
    total_steps = 0
    ep_rew = np.zeros(args.n_agents)

    while total_steps < args.steps:
        actions, logp = model.select_action(obs)
        next_obs, rewards, done, infos = env.step(actions)

        rollouts.append({'obs': obs, 'actions': actions, 'logp': logp, 'rewards': rewards, 'done': np.array([done]*args.n_agents)})

        ep_rew += rewards
        obs = next_obs
        total_steps += 1

        if done or total_steps >= args.steps:
            episode_rewards.append(ep_rew.sum())
            append_log(os.path.join(save_dir, 'episodes.json'), {'step': total_steps, 'episode_reward': float(ep_rew.sum())})
            ep_rew = np.zeros(args.n_agents)
            obs = env.reset()

            # update after each episode
            if len(rollouts) > 0:
                model.update(rollouts)
                rollouts = []

    # final save (best-effort)
    if not args.skip_save_model:
        try:
            model.save(os.path.join(save_dir, 'mappo_final.pt'))
        except Exception as e:
            print('Warning: failed to save model:', e)
    save_metrics(os.path.join(save_dir, 'metrics.npz'), {'episode_rewards': np.array(episode_rewards)})
    print('Training finished. Saved to', save_dir)


if __name__ == '__main__':
    main()
