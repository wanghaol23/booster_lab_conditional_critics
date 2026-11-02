"""Read recent TensorBoard scalars without writing to the active run."""
from pathlib import Path
import json
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = Path(sys.argv[1])
ea = EventAccumulator(str(run), size_guidance={'scalars': 0})
ea.Reload()
tags = ea.Tags()['scalars']
report = {'run': str(run), 'scalars': {}}
for tag in tags:
    if tag.startswith(('Train/', 'Loss/', 'Perf/')):
        points = ea.Scalars(tag)
        tail = points[-min(len(points), 10):]
        report['scalars'][tag] = {'count': len(points), 'last_step': points[-1].step,
                                  'last': points[-1].value, 'tail10_mean': sum(x.value for x in tail) / len(tail)}
print(json.dumps(report, indent=2, allow_nan=False))
