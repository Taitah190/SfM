import numpy as np
import cv2

def make_intrinsics_from_image(image, fx_scale=0.9):
    """
    Build a simple pinhole intrinsics matrix K from an image size.
    Later, replace this with your real calibration K.
    """
    h, w = image.shape[:2]
    f = fx_scale * max(h, w)
    cx = w / 2.0
    cy = h / 2.0
    K = np.array([
        [f, 0, cx],
        [0, f, cy],
        [0, 0, 1]
    ], dtype=np.float64)
    return K


def choose_image_pair(matches_per_pair, min_matches=30, fallback_min=8):
    """
    Find an index i such that matches_per_pair[i] has at least min_matches.
    If none, fall back to fallback_min. Returns pair_idx or raises if nothing works.
    """
    pair_idx = None

    for i, matches in enumerate(matches_per_pair):
        if len(matches) >= min_matches:
            pair_idx = i
            break

    if pair_idx is None:
        for i, matches in enumerate(matches_per_pair):
            if len(matches) >= fallback_min:
                pair_idx = i
                break

    if pair_idx is None:
        raise RuntimeError("No image pair with enough matches found.")

    return pair_idx


def build_point_arrays_from_matches(matches):
    """
    From a list of match dicts (your structure), build pts1, pts2 and img indices.
    pts1, pts2 are Nx2 float64 arrays.
    """
    if len(matches) == 0:
        raise ValueError("Empty match list.")

    pts1 = []
    pts2 = []

    for m in matches:
        x1, y1 = m["pt1"]
        x2, y2 = m["pt2"]
        pts1.append([x1, y1])
        pts2.append([x2, y2])

    pts1 = np.array(pts1, dtype=np.float64)
    pts2 = np.array(pts2, dtype=np.float64)

    img1_idx = matches[0]["img1_idx"]
    img2_idx = matches[0]["img2_idx"]

    return pts1, pts2, img1_idx, img2_idx



def estimate_essential_and_pose(pts1, pts2, K, ransac_thresh=1.0, prob=0.999):
    """
    Estimate essential matrix with RANSAC, then recover R, t.
    Returns a dict with E, R, t, masks and basic inlier stats.
    """
    if pts1.shape[0] < 8:
        raise ValueError("Not enough points for essential matrix estimation.")

    E, mask_E = cv2.findEssentialMat(
        pts1,
        pts2,
        K,
        method=cv2.RANSAC,
        prob=prob,
        threshold=ransac_thresh
    )

    if E is None:
        raise RuntimeError("findEssentialMat failed.")

    # Recover pose using the inlier mask from E-RANSAC
    num_inliers, R, t, mask_pose = cv2.recoverPose(
        E,
        pts1,
        pts2,
        K,
        mask=mask_E
    )

    result = {
        "E": E,
        "R": R,
        "t": t,
        "mask_E": mask_E,           # RANSAC inliers from E
        "mask_pose": mask_pose,     # cheirality-consistent inliers
        "num_inliers": int(num_inliers),
        "total_points": int(pts1.shape[0]),
        "inlier_ratio": float(mask_pose.sum()) / float(pts1.shape[0])
    }
    return result



