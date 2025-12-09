import torch
import cv2
import numpy as np


def _reproject_points(P, pts_3d):
    """
    Reproject 3D points into a camera with projection matrix P.
    pts_3d: (3, N)
    Returns: (N, 2) array of [x, y].
    """
    N = pts_3d.shape[1]
    homog_3d = np.vstack([pts_3d, np.ones((1, N))])  # (4, N)
    proj = P @ homog_3d                               # (3, N)
    proj_xy = proj[:2] / proj[2]                     # (2, N)
    return proj_xy.T                                  # (N, 2)


def triangulate_and_pose_confidence(pts1, pts2, K, R, t, inlier_mask):
    """
    Triangulate points using inlier correspondences and compute pose-level metrics:
    - mean reprojection error
    - cheirality ratio
    - a simple reprojection-based confidence score

    pts1, pts2: Nx2 arrays for the full match set
    inlier_mask: boolean or 0/1 array (N,) selecting correspondences to use
    """
    inlier_mask = np.asarray(inlier_mask).astype(bool)
    if inlier_mask.sum() < 5:
        raise ValueError("Not enough inliers for stable triangulation.")

    pts1_in = pts1[inlier_mask]
    pts2_in = pts2[inlier_mask]

    # Projection matrices
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])  # [I | 0]
    P1 = K @ np.hstack([R, t])                         # [R | t]

    # Triangulate
    pts1_in_T = pts1_in.T  # (2, N)
    pts2_in_T = pts2_in.T  # (2, N)
    points_4d = cv2.triangulatePoints(P0, P1, pts1_in_T, pts2_in_T)  # (4, N)
    points_3d = points_4d[:3] / points_4d[3]                         # (3, N)

    # Reprojection
    reproj1 = _reproject_points(P0, points_3d)
    reproj2 = _reproject_points(P1, points_3d)

    err1 = np.linalg.norm(reproj1 - pts1_in, axis=1)
    err2 = np.linalg.norm(reproj2 - pts2_in, axis=1)
    mean_err1 = float(err1.mean())
    mean_err2 = float(err2.mean())
    mean_reproj_err = 0.5 * (mean_err1 + mean_err2)

    # Cheirality: points must be in front of both cameras
    z_cam1 = points_3d[2]  # camera 1 is identity
    points_cam2 = R @ points_3d + t  # transform into cam2 frame
    z_cam2 = points_cam2[2]
    valid_depth = (z_cam1 > 0) & (z_cam2 > 0)
    cheirality_ratio = float(valid_depth.sum()) / float(valid_depth.size)

    # Turn reprojection error into a [0,1)-ish confidence
    pose_conf_reproj = 1.0 / (1.0 + mean_reproj_err)

    pose_conf = {
        "mean_reproj_error": mean_reproj_err,
        "mean_reproj_error_cam1": mean_err1,
        "mean_reproj_error_cam2": mean_err2,
        "cheirality_ratio": cheirality_ratio,
        "pose_conf_reproj": pose_conf_reproj
    }

    return pose_conf