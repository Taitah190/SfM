# at top of your file
import cv2
import numpy as np
import torch

from lightglue import SuperPoint, LightGlue  # pip install lightglue
from lightglue.utils import rbd
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _extract_superpoint_features(images, max_num_keypoints=2048):
    """
    images: list of BGR uint8 images (H, W, 3)
    returns: list of dicts with keys: 'keypoints', 'descriptors', 'image_shape'
    """

    sp = SuperPoint().eval().to(DEVICE)  # ← FIX: no args in constructor

    feats_list = []
    with torch.no_grad():
        for img in images:
            if img is None:
                feats_list.append(None)
                continue

            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            H, W = gray.shape

            t = torch.from_numpy(gray)[None, None].float().to(DEVICE) / 255.0

            # ← FIX: pass keypoint limit here, not in __init__
            feats = sp({
                "image": t,
                "max_num_keypoints": max_num_keypoints  
            })

            kpts = feats["keypoints"][0].cpu().numpy()       # (N, 2)
            desc = feats["descriptors"][0].cpu().numpy()     # (C, N)

            feats_list.append({
                'keypoints': kpts,
                'descriptors': desc,
                'image_shape': (H, W),
            })

    return feats_list


def Find_Match_SuperPoint_LightGlue(images,
                                    max_num_keypoints=2048,
                                    filter_threshold=0.1):
    """
    SuperPoint + LightGlue matching for consecutive image pairs.

    images: list of BGR uint8 images (H, W, 3)

    returns: matches_per_pair: list of lists
        matches_per_pair[i] = matches between image i and i+1
        each match is a dict:
            'img1_idx', 'img2_idx', 'kp1_idx', 'kp2_idx', 'pt1', 'pt2', 'distance'
        (same schema as your original BF matcher)
    """

    # 1) Build extractor & matcher following the official LightGlue README
    extractor = SuperPoint(max_num_keypoints=max_num_keypoints).eval().to(DEVICE)
    matcher = LightGlue(
        features='superpoint',          # <-- IMPORTANT: string, not dict
        filter_threshold=filter_threshold
    ).eval().to(DEVICE)

    # 2) Extract SuperPoint features once per image
    feats_list = []
    with torch.no_grad():
        for idx, img in enumerate(images):
            if img is None:
                print(f"[SP] Image {idx}: None, skipping features")
                feats_list.append(None)
                continue

            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            # BGR -> RGB, normalize to [0, 1], shape (3, H, W)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(DEVICE) / 255.0

            feats = extractor.extract(t)  # dict with 'keypoints', 'descriptors', ...
            feats_list.append(feats)

    matches_per_pair = []

    # 3) Match consecutive pairs with LightGlue
    with torch.no_grad():
        for i in range(len(feats_list) - 1):
            feats0 = feats_list[i]
            feats1 = feats_list[i + 1]

            if feats0 is None or feats1 is None:
                print(f"[LG] Pair {i}-{i+1}: missing SuperPoint features")
                matches_per_pair.append([])
                continue

            # LightGlue API: matcher({'image0': feats0, 'image1': feats1})
            matches01 = matcher({'image0': feats0, 'image1': feats1})

            # Remove batch dimension (as in README)
            feats0_cpu, feats1_cpu, matches01_cpu = [
                rbd(x) for x in [feats0, feats1, matches01]
            ]

            if 'matches' not in matches01_cpu:
                print(f"[LG] Pair {i}-{i+1}: no matches returned by LightGlue")
                matches_per_pair.append([])
                continue

            # matches: (K, 2) indices into keypoints0 / keypoints1
            matches = matches01_cpu['matches'].cpu().numpy()       # (K, 2)
            kpts0 = feats0_cpu['keypoints'].cpu().numpy()          # (N0, 2)
            kpts1 = feats1_cpu['keypoints'].cpu().numpy()          # (N1, 2)

            scores = None
            if 'matching_scores' in matches01_cpu:
                scores = matches01_cpu['matching_scores'].cpu().numpy()  # (K,)

            good_matches = []
            for m_idx, (idx0, idx1) in enumerate(matches):
                idx0 = int(idx0)
                idx1 = int(idx1)

                pt1 = kpts0[idx0]   # (x, y)
                pt2 = kpts1[idx1]   # (x, y)

                if scores is not None:
                    score = float(scores[m_idx])  # higher = better
                    distance = 1.0 - score        # mimic "distance" (lower = better)
                else:
                    distance = 0.0

                good_matches.append({
                    "img1_idx": i,
                    "img2_idx": i + 1,
                    "kp1_idx": idx0,
                    "kp2_idx": idx1,
                    "pt1": (float(pt1[0]), float(pt1[1])),
                    "pt2": (float(pt2[0]), float(pt2[1])),
                    "distance": float(distance),
                })

            print(f"[LG] Pair {i}-{i+1}: {len(good_matches)} matches from SuperPoint+LightGlue")
            matches_per_pair.append(good_matches)

    return matches_per_pair