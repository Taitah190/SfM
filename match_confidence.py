
import torch
import cv2
import numpy as np
def sample_fmap_nn(fmap, x, y, downscale=4):
    """
    fmap: torch.Tensor, shape (C, Hf, Wf)
    (x, y): coordinates in original image space (float)
    downscale: factor between image and fmap resolution (4 for your encoder)

    returns: torch.Tensor, shape (C,) feature vector
    """
    # image coords -> feature map coords
    u = x / downscale
    v = y / downscale

    # nearest neighbor indices
    j = int(round(u))  # width index
    i = int(round(v))  # height index

    C, Hf, Wf = fmap.shape

    # clamp to valid range
    i = max(0, min(Hf - 1, i))
    j = max(0, min(Wf - 1, j))

    # fmap: (C, Hf, Wf)
    return fmap[:, i, j]  # (C,)


def cosine_sim(f1, f2, eps=1e-8):
    """
    f1, f2: torch.Tensor, shape (C,)
    returns scalar float (cosine similarity)
    """
    f1 = f1.float()
    f2 = f2.float()
    num = torch.dot(f1, f2)
    den = torch.norm(f1) * torch.norm(f2) + eps
    return (num / den).item()

def compute_match_confidences(matches_per_pair, feature_maps, downscale=4):
    """
    matches_per_pair: list of length (N-1)
        matches_per_pair[i] is a list of match dicts between image i and i+1
    feature_maps: list of length N
        feature_maps[k] is torch.Tensor (C, Hf, Wf) for image k

    This function adds 'cnn_conf' and 'cnn_conf_01' fields to each match dict:
        cnn_conf: cosine similarity in [-1, 1]
        cnn_conf_01: mapped to [0, 1]
    """
    for pair_idx, matches in enumerate(matches_per_pair):
        if not matches:
            continue

        img1_idx = matches[0]["img1_idx"]
        img2_idx = matches[0]["img2_idx"]

        fmap1 = feature_maps[img1_idx]  # (C, Hf, Wf)
        fmap2 = feature_maps[img2_idx]

        for m in matches:
            x1, y1 = m["pt1"]
            x2, y2 = m["pt2"]

            f1 = sample_fmap_nn(fmap1, x1, y1, downscale=downscale)  # (C,)
            f2 = sample_fmap_nn(fmap2, x2, y2, downscale=downscale)  # (C,)

            sim = cosine_sim(f1, f2)              # ~[-1, 1]
            conf_01 = 0.5 * (sim + 1.0)           # map to [0, 1]

            m["cnn_conf"] = sim
            m["cnn_conf_01"] = conf_01