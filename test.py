import argparse
import os
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def assign_indices(starts, targets):
    starts, targets = np.asarray(starts), np.asarray(targets)
    if starts.shape != targets.shape:
        raise ValueError(f"starts {starts.shape} and targets {targets.shape} must have the same shape")
    cost = cdist(starts, targets)                      
    rows, cols = linear_sum_assignment(cost) #rows=drone indices, cols=target indices
    return cols

def assign(starts, targets):
    return np.asarray(targets)[assign_indices(starts, targets)]

