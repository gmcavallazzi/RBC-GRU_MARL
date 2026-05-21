"""Extract auxiliary loss and action diagnostic data from TensorBoard logs."""

import json
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    'single_gru':   'logs_rbc_single/td3_rbc_20260327_170146',
    'single_nogru': 'logs_rbc_single_nogru/td3_rbc_20260402_111411',
    'multi_gru':    'logs_rbc_multi/maddpg_rbc_20260327_170146',
    'multi_nogru':  'logs_rbc_multi_nogru/maddpg_rbc_20260402_111411',
}

TAGS = [
    'Loss/zero_mean',
    'Loss/smoothness',
    'Loss/actor_total',
    'Loss/critic',
    'Loss/q_value',
    'Action/mean',
    'Action/std',
    'Action/temporal_change',
    'Control/physical_energy',
    'Control/physical_rms',
]

data = {}
for name, path in RUNS.items():
    ea = EventAccumulator(path)
    ea.Reload()
    available = ea.Tags()['scalars']
    data[name] = {}
    for tag in TAGS:
        if tag not in available:
            continue
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        vals  = [e.value for e in events]
        data[name][tag] = {'step': steps, 'value': vals}
    print(f"{name}: {len(available)} tags, {len(data[name])} extracted")

np.savez('aux_losses_data.npz',
         **{f"{run}/{tag.replace('/', '_')}__step": np.array(d['step'])
            for run, tags in data.items() for tag, d in tags.items()},
         **{f"{run}/{tag.replace('/', '_')}__value": np.array(d['value'])
            for run, tags in data.items() for tag, d in tags.items()})

# Also save as JSON for easy inspection
json_data = {}
for run, tags in data.items():
    json_data[run] = {}
    for tag, d in tags.items():
        json_data[run][tag] = {
            'step': d['step'],
            'value': d['value'],
        }

with open('aux_losses_data.json', 'w') as f:
    json.dump(json_data, f, indent=2)

print(f"\nSaved aux_losses_data.npz and aux_losses_data.json")
print(f"\nSample (single_gru, Loss/zero_mean): "
      f"{len(data['single_gru'].get('Loss/zero_mean', {}).get('step', []))} points")
