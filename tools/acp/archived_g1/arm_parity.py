"""Four fixed input frames only, raw ONNX outputs. No robot interfaces."""
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

inputs, bundle, output = map(Path, sys.argv[1:])
result = dict(ort_version=ort.__version__, offline_only=True, cases=[])
with np.load(inputs) as records:
    for label, level in [('default', ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                         ('disabled', ort.GraphOptimizationLevel.ORT_DISABLE_ALL)]:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.graph_optimization_level = level
        session = ort.InferenceSession(str(bundle/'policy.onnx'), options, providers=['CPUExecutionProvider'])
        for index, obs in enumerate(records['obs']):
            outputs = session.run(['actions','contacts','occupancy'], {'planner_obs':obs[None]})
            occ = outputs[2]
            row = dict(mode=label, index=index, occupancy_min=float(occ.min()), occupancy_max=float(occ.max()),
                       occupancy_values=occ.reshape(-1).tolist(), max_abs_error={})
            for name, value in zip(('actions','contacts','occupancy'), outputs):
                reference = records[name][index]
                row['max_abs_error'][name] = float(np.max(np.abs(value[0]-reference)))
            result['cases'].append(row)
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
