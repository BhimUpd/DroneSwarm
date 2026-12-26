#here we will calculate the chamfer distance and formation fidelity

#chamfer distance is a metric used to measure the similarity between two point clouds. It calculates the average distance from each point in one point cloud to its nearest neighbor in the other point cloud, and vice versa.
#Here 2 directional distance is calculated and averaged to get the final chamfer distance

#Formation fidelity is a metric used to evaluate how well a predicted formation of points matches a ground truth formation.
#It is calculated by measing the distance between
# 1. Each point in the predicted formation and its nearest neighbor in the ground truth formation (recall)
# 2. Each point in the ground truth formation and its nearest neighbor in the predicted formation (precision)
#Note : here we use custom defination for formation fedility
import torch

def _pairwise_sq_dist(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")**2

def chamfer(pred, gt, reduce=True):
    if pred.dim() == 2:
        pred, gt = pred.unsqueeze(0), gt.unsqueeze(0) #Adding a dimension for batch_size
    d = _pairwise_sq_dist(pred, gt)
    per_sample = (d.min(2).values.mean(1) + d.min(1).values.mean(1))
    return per_sample.mean() if reduce else per_sample #if reduce=True, average of batch is returned otherwise not

@torch.no_grad()
def formation_fidelity(pred, gt, threshold=0.05):
    if pred.dim() == 2:
        pred, gt = pred.unsqueeze(0), gt.unsqueeze(0)
    d = torch.cdist(pred, gt)
    recall = (d.min(1).values < threshold).float().mean(1) # It is the fraction of points in the predicted formation that are within the threshold distance of any point in the ground truth formation.
    precision = (d.min(2).values < threshold).float().mean(1) # It is the fraction of points in the ground truth formation that are within the threshold distance of any point in the predicted formation.
    return 0.5*(recall + precision)