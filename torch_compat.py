# PyTorch >= 2.6 defaults torch.load(weights_only=True), which rejects our
# checkpoints containing project classes (e.g. agent_zoo policies). pufferlib
# 0.7.3 does not pass weights_only, so restore the pre-2.6 default for trusted
# local checkpoint loading.
import functools

import torch

torch.load = functools.partial(torch.load, weights_only=False)
