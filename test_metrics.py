import numpy as np
from common.metrics import evaluate_scores

print(evaluate_scores(np.array([0,1,1,0]), np.array([0.1,0.9,0.8,0.2]), threshold=0.5))
