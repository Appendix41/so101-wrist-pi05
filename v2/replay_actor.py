"""Recompute a recorded actor plan from its wrist JPEG, joint state and π0.5 reference."""
import argparse
import json
from pathlib import Path

import cv2
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import pad

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
from lerobot.policies.pi05_rlt.modeling_pi05_rlt import RLTokenEncoder, RLTChunkActor
from lerobot.policies.pi05_rlt.vla_compat import extract_embeddings
from lerobot.policies.utils import prepare_observation_for_inference
from scripts.rlt_core import quantile_normalize
from scripts.train_rlt_stage2_pi05 import make_pi05_reference_chunk, quantile_unnormalize
from scripts.verify_rlt_checkpoints import _cfg_from_stage1


@torch.inference_mode()
def replay(args):
    record = json.loads((args.trial / 'record.json').read_text())
    chunk = next((c for c in record['chunks'] if c.get('source') == 'actor' and c['steps']
                  and (args.chunk is None or args.chunk == c['number'])), None)
    if chunk is None:
        raise ValueError('Select an executed actor chunk in an RL Token execution record')
    frame = cv2.imread(str(args.trial / chunk['input_jpeg']))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    state = torch.tensor(chunk['input_state'], dtype=torch.float32)
    obs = {'observation.state': state.numpy(), 'observation.images.wrist': rgb}
    policy = PI05Policy.from_pretrained(str(args.pi05)).cuda().eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(args.pi05))
    batch = pre(prepare_observation_for_inference(obs, torch.device('cuda'), task=record['task']))
    stage1 = torch.load(args.encoder, map_location='cpu', weights_only=False, mmap=True)
    encoder = RLTokenEncoder(_cfg_from_stage1(stage1, 'cuda')).cuda().eval()
    encoder.load_state_dict(stage1['encoder_state_dict'])
    del stage1
    cfg = PI05RLTConfig(mode='online_rl', device='cuda', state_dim=6, action_dim=6,
                        n_action_steps_rl=10, action_stride=2)
    actor = RLTChunkActor(cfg).cuda().eval()
    actor.load_state_dict(torch.load(args.actor, map_location='cpu', weights_only=True)['actor_state_dict'])
    reference = torch.tensor(chunk['reference_actions'], device='cuda').unsqueeze(0)
    offset = chunk['reference_offset']
    images, masks = policy._preprocess_images(batch)
    with sdpa_kernel(SDPBackend.MATH):
        torch.manual_seed(101)
        prefix, _, mask = extract_embeddings(
            policy, images, masks, batch['observation.language.tokens'],
            batch['observation.language.attention_mask'], pad(reference, (0, policy.config.max_action_dim - 6)),
            chunk_size=50, max_action_dim=policy.config.max_action_dim, image_only=True)
        z = encoder(prefix.float(), mask=mask)
    stats = json.loads(args.stats.read_text())
    def quantiles(key):
        return [torch.tensor(stats[key][q], device='cuda') for q in ('q01', 'q99')]

    proprio = quantile_normalize(state.cuda(), *quantiles('observation.state'))
    ref = make_pi05_reference_chunk(reference, action_dim=6, start_index=offset, num_steps=10)
    mean, _ = actor(z, proprio, ref)
    targets = quantile_unnormalize(mean[0], *quantiles('action'))[:50-offset].cpu()
    observed = torch.tensor(chunk['model_targets_normalized'])
    if targets.shape != observed.shape or not torch.isfinite(targets).all():
        raise ValueError('Invalid replayed action plan')
    print(json.dumps(dict(chunk=chunk['number'], steps=len(targets), first_target=targets[0].tolist(),
                          max_abs_difference=(observed - targets).abs().max().item()), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pi05', 'encoder', 'actor', 'stats', 'trial'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--chunk', type=int, help='Defaults to the first executed actor chunk')
    replay(parser.parse_args())
