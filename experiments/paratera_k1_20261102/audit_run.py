"""Inspect a K1 run without changing the trainer or loading AMP normalizer objects."""
from pathlib import Path
import json
import sys
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = Path(sys.argv[1])
report = {'run': str(run), 'checkpoints': [], 'scalars': {}}
for path in sorted(run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1])):
    # Checkpoints are generated locally by this experiment's trusted trainer.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    states = checkpoint['model_state_dict']
    disc = checkpoint['discriminator_state_dict']
    report['checkpoints'].append({
        'file': path.name, 'iteration': checkpoint['iter'],
        'actor_input': list(states['actor.0.weight'].shape),
        'actor_output': list(states['actor.6.weight'].shape),
        'finite_policy': all(torch.isfinite(t).all().item() for t in states.values()),
        'finite_discriminator': all(torch.isfinite(t).all().item() for t in disc.values()),
    })
if len(report['checkpoints']) > 1:
    paths = sorted(run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
    initial = torch.load(paths[0], map_location='cpu', weights_only=False)
    final = torch.load(paths[-1], map_location='cpu', weights_only=False)
    report['actor_max_weight_change'] = max((final['model_state_dict'][k] - t).abs().max().item()
                                           for k, t in initial['model_state_dict'].items() if k.startswith('actor.'))
    report['discriminator_max_weight_change'] = max((final['discriminator_state_dict'][k] - t).abs().max().item()
                                                    for k, t in initial['discriminator_state_dict'].items())
events = EventAccumulator(str(run), size_guidance={'scalars': 0})
events.Reload()
for tag in events.Tags()['scalars']:
    values = events.Scalars(tag)
    report['scalars'][tag] = {'points': len(values), 'last_step': values[-1].step,
                              'first': values[0].value, 'last': values[-1].value,
                              'finite': all(torch.isfinite(torch.tensor(v.value)).item() for v in values)}
print(json.dumps(report, indent=2))
