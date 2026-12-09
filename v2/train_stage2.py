"""Fit the SO-101 actor and twin critic on the published, frozen Stage 2 replay."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
from lerobot.policies.pi05_rlt.modeling_pi05_rlt import RLTChunkActor, RLTTwinCritic
from scripts import train_rlt_stage2_pi05 as rl


FIELDS = ('z_rl', 'proprio', 'ref_chunk', 'action_chunk', 'rewards', 'done',
          'next_z_rl', 'next_proprio', 'next_ref_chunk', 'valid_mask')


def load_split(root, split, device):
    with np.load(root / split / 'transitions.npz', allow_pickle=False) as replay:
        batch = {key: torch.from_numpy(replay[key]).to(device, torch.float32) for key in FIELDS}
        episodes = set(replay['episode_id'].tolist())
    batch['done'] = batch['done'].unsqueeze(-1)
    return batch, episodes


@torch.no_grad()
def reference_rmse(actor, held):
    mean, _ = actor(held['z_rl'], held['proprio'], held['ref_chunk'])
    error = (mean - held['ref_chunk'])[held['valid_mask'].bool()]
    return error.square().mean().sqrt().item()


def train(args):
    train_rows, train_ids = load_split(args.replay, 'train', args.device)
    held, held_ids = load_split(args.replay, 'validation', args.device)
    if train_ids & held_ids:
        raise ValueError('The training and validation splits share a trial')
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    cfg = PI05RLTConfig(mode='online_rl', device=args.device, state_dim=6, action_dim=6,
                        n_action_steps_rl=10, action_stride=2)
    actor = RLTChunkActor(cfg).to(args.device)
    critic = RLTTwinCritic(cfg).to(args.device)
    target_actor = copy.deepcopy(actor).requires_grad_(False)
    target_critic = copy.deepcopy(critic).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    n = len(train_rows['done'])
    initial_rmse = reference_rmse(actor, held)
    for step in range(args.updates):
        indices = torch.as_tensor(rng.integers(0, n, size=64), device=args.device)
        batch = {key: value[indices] for key, value in train_rows.items()}
        z, state, ref = (batch[key] for key in ('z_rl', 'proprio', 'ref_chunk'))
        nz, ns, nr = (batch[key] for key in ('next_z_rl', 'next_proprio', 'next_ref_chunk'))
        mask = batch['valid_mask']
        with torch.no_grad():
            next_action = rl.sample_fixed_std_action(*target_actor(nz, ns, nr))
            returns, discount = rl.discounted_chunk_return(batch['rewards'], mask, .99)
            target = returns + discount * (1 - batch['done']) * target_critic.q_min(nz, ns, next_action)
            target = target.clamp(-2, 2)
        q1, q2 = critic(z, state, batch['action_chunk'])
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10., error_if_nonfinite=True)
        critic_opt.step()

        if step % 2 == 0:
            drop = torch.rand(len(ref), 1, 1, device=args.device) < .5
            action = rl.sample_fixed_std_action(*actor(z, state, ref.masked_fill(drop, 0), training=True))
            with rl.frozen_parameters(critic):
                value = critic.q_min(z, state, action).mean()
            bc = ((action - ref).square().mean(-1) * mask).sum() / mask.sum()
            actor_opt.zero_grad(set_to_none=True)
            (10 * bc - value).backward()
            actor_opt.step()
            rl.polyak_update(actor, target_actor, .005)
            rl.polyak_update(critic, target_critic, .005)

    scores = dict(critic_updates=args.updates, actor_updates=(args.updates + 1) // 2,
                  train_rows=n, validation_rows=len(held['done']),
                  initial_reference_rmse=initial_rmse, final_reference_rmse=reference_rmse(actor, held))
    print(json.dumps(scores, allow_nan=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        torch.save(dict(actor_state_dict=actor.state_dict(), critic_state_dict=critic.state_dict(),
                        metrics=scores), f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True, type=Path, help='warmup/ containing train/ and validation/')
    parser.add_argument('--output', required=True, type=Path, help='New file for inference weights and metrics')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--updates', type=int, default=1000)
    args = parser.parse_args()
    if args.updates < 1 or args.output.exists():
        parser.error('Use at least one update and a new output path')
    train(args)
