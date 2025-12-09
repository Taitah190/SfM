# pose_graph.py

import numpy as np

from relative_pose import build_point_arrays_from_matches, estimate_essential_and_pose
from pose_coinfiidence import triangulate_and_pose_confidence

'''
def compute_pose_graph_edges(matches_per_pair,
                             images,
                             K,
                             ransac_thresh=1.0,
                             prob=0.999,
                             min_inliers=5):
    """
    Build a pose graph from all image pairs in matches_per_pair.

    For each pair:
      - Estimate E, R, t with RANSAC + recoverPose (Step 4)
      - Triangulate + compute pose-level confidence (Step 4)
      - Store edge: (img1_idx, img2_idx, R, t, inlier stats, pose_conf)

    Returns:
      pose_graph: {
        "nodes": [img indices],
        "edges": [
          {
            "pair_idx": int,
            "img1_idx": int,
            "img2_idx": int,
            "R": (3x3),
            "t": (3x1),
            "num_matches": int,
            "num_inliers": int,
            "inlier_ratio": float,
            "pose_conf": { mean_reproj_error, cheirality_ratio, ... }
          },
          ...
        ]
      }
    """
    edges = []

    for pair_idx, matches in enumerate(matches_per_pair):
        if len(matches) < min_inliers:
            continue

        # Build point arrays for this pair
        pts1, pts2, img1_idx, img2_idx = build_point_arrays_from_matches(matches)

        # Estimate essential matrix and relative pose
        try:
            pose_est = estimate_essential_and_pose(
                pts1, pts2, K,
                ransac_thresh=ransac_thresh,
                prob=prob
            )
        except Exception as e:
            print(f"[WARN] Skipping pair {pair_idx} ({img1_idx}->{img2_idx}) due to pose failure:", e)
            continue

        # Inlier mask from recoverPose
        mask_pose = pose_est["mask_pose"].ravel().astype(bool)
        if mask_pose.sum() < min_inliers:
            print(f"[INFO] Pair {pair_idx} ({img1_idx}->{img2_idx}) has too few inliers after pose:", mask_pose.sum())
            continue

        # Pose-level confidence (triangulation + reprojection + cheirality)
        try:
            pose_conf = triangulate_and_pose_confidence(
                pts1, pts2, K,
                pose_est["R"],
                pose_est["t"],
                mask_pose
            )
        except Exception as e:
            print(f"[WARN] Skipping pair {pair_idx} ({img1_idx}->{img2_idx}) due to triangulation failure:", e)
            continue

        edge = {
            "pair_idx": pair_idx,
            "img1_idx": img1_idx,
            "img2_idx": img2_idx,
            "R": pose_est["R"],
            "t": pose_est["t"],
            "num_matches": len(matches),
            "num_inliers": pose_est["num_inliers"],
            "inlier_ratio": pose_est["inlier_ratio"],
            "pose_conf": pose_conf,

            # NEW: store 2D points + inlier mask for triangulation later
            "pts1": pts1,                # (N, 2) float
            "pts2": pts2,                # (N, 2) float
            "mask_pose": mask_pose,      # (N,) bool, from recoverPose
        }
        edges.append(edge)

    # Nodes are all image indices that appear in at least one edge
    node_ids = set()
    for e in edges:
        node_ids.add(e["img1_idx"])
        node_ids.add(e["img2_idx"])

    pose_graph = {
        "nodes": sorted(node_ids),
        "edges": edges
    }

    return pose_graph
'''

def compute_pose_graph_edges(matches_per_pair,
                             images,
                             K,
                             ransac_thresh=1.0,
                             prob=0.999,
                             min_inliers=5,
                             use_weak_edges=True,
                             weak_inlier_min=3):
    """
    Build a pose graph from all image pairs in matches_per_pair.

    For each pair:
      - Estimate E, R, t with RANSAC + recoverPose (Step 4)
      - Triangulate + compute pose-level confidence (Step 4)
      - Store edge: (img1_idx, img2_idx, R, t, inlier stats, pose_conf)

    Robustness tweak:
      - Instead of *dropping* all pairs below min_inliers, we keep
        "weak" edges if they have at least weak_inlier_min inliers.
      - These edges are flagged with edge["is_weak"] = True so you
        can treat them differently later (e.g. down-weight in BA).

    Returns:
      pose_graph: {
        "nodes": [img indices],
        "edges": [
          {
            "pair_idx": int,
            "img1_idx": int,
            "img2_idx": int,
            "R": (3x3),
            "t": (3x1),
            "num_matches": int,
            "num_inliers": int,
            "inlier_ratio": float,
            "pose_conf": { ... },
            "pts1": (N, 2),
            "pts2": (N, 2),
            "mask_pose": (N,) bool,
            "is_weak": bool
          },
          ...
        ]
      }
    """
    edges = []

    # Make sure weak_inlier_min is not larger than min_inliers
    if weak_inlier_min > min_inliers:
        weak_inlier_min = min_inliers

    for pair_idx, matches in enumerate(matches_per_pair):
        # Basic sanity check on raw match count
        if len(matches) < weak_inlier_min:
            # Truly hopeless: not even enough matches to define a pose
            # You can print if you want more logging:
            # print(f"[INFO] Pair {pair_idx}: too few raw matches ({len(matches)}), skipping.")
            continue

        # Build point arrays for this pair
        pts1, pts2, img1_idx, img2_idx = build_point_arrays_from_matches(matches)

        # Estimate essential matrix and relative pose
        try:
            pose_est = estimate_essential_and_pose(
                pts1, pts2, K,
                ransac_thresh=ransac_thresh,
                prob=prob
            )
        except Exception as e:
            print(f"[WARN] Skipping pair {pair_idx} ({img1_idx}->{img2_idx}) due to pose failure:", e)
            continue

        # Inlier mask from recoverPose
        mask_pose = pose_est["mask_pose"].ravel().astype(bool)
        num_inliers = int(mask_pose.sum())

        if num_inliers < weak_inlier_min:
            # Still hopeless even after pose estimation
            print(f"[INFO] Pair {pair_idx} ({img1_idx}->{img2_idx}) has too few inliers after pose: {num_inliers} (dropping edge)")
            continue

        # Decide whether this is a strong or weak edge
        is_weak = False
        if num_inliers < min_inliers:
            if use_weak_edges:
                is_weak = True
                print(f"[INFO] Pair {pair_idx} ({img1_idx}->{img2_idx}) has low inliers ({num_inliers}) "
                      f"but will be kept as WEAK edge to preserve connectivity.")
            else:
                print(f"[INFO] Pair {pair_idx} ({img1_idx}->{img2_idx}) has too few inliers after pose: {num_inliers} (dropping edge)")
                continue

        # Pose-level confidence (triangulation + reprojection + cheirality)
        try:
            pose_conf = triangulate_and_pose_confidence(
                pts1, pts2, K,
                pose_est["R"],
                pose_est["t"],
                mask_pose
            )
        except Exception as e:
            print(f"[WARN] Skipping pair {pair_idx} ({img1_idx}->{img2_idx}) due to triangulation failure:", e)
            continue

        edge = {
            "pair_idx": pair_idx,
            "img1_idx": img1_idx,
            "img2_idx": img2_idx,
            "R": pose_est["R"],
            "t": pose_est["t"],
            "num_matches": len(matches),
            "num_inliers": pose_est["num_inliers"],
            "inlier_ratio": pose_est["inlier_ratio"],
            "pose_conf": pose_conf,

            # Add 2D points + inlier mask for later use
            "pts1": pts1,                # (N, 2) float
            "pts2": pts2,                # (N, 2) float
            "mask_pose": mask_pose,      # (N,) bool, from recoverPose

            # New: mark whether this edge is weak (low-inlier, kept for connectivity)
            "is_weak": is_weak,
        }
        edges.append(edge)

    # Nodes are all image indices that appear in at least one edge
    node_ids = set()
    for e in edges:
        node_ids.add(e["img1_idx"])
        node_ids.add(e["img2_idx"])

    pose_graph = {
        "nodes": sorted(node_ids),
        "edges": edges
    }

    return pose_graph


# ---------- Graph-level consistency (cycle consistency) ----------

def _edge_lookup(pose_graph):
    """
    Build a dict mapping (i, j) -> edge_index in pose_graph["edges"].
    """
    lookup = {}
    for idx, e in enumerate(pose_graph["edges"]):
        key = (e["img1_idx"], e["img2_idx"])
        lookup[key] = idx
    return lookup


def _compose_relative_poses(R_ij, t_ij, R_jk, t_jk):
    """
    Compose two relative poses: i->j and j->k to get i->k.

    Pose convention:
      X_j = R_ij * X_i + t_ij
      X_k = R_jk * X_j + t_jk

    Then:
      X_k = (R_jk R_ij) X_i + (R_jk t_ij + t_jk)
    """
    R_ik = R_jk @ R_ij
    t_ik = R_jk @ t_ij + t_jk
    return R_ik, t_ik


def _rotation_angle_from_matrix(R):
    """
    Return the rotation angle (in radians) represented by a 3x3 rotation matrix R.
    """
    trace = np.trace(R)
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.arccos(cos_theta))


def compute_cycle_consistency(pose_graph):
    """
    Compute simple 3-node cycle consistency metrics over the pose graph.

    For any triple (i, j, k) where edges (i->j), (j->k), (i->k) all exist:
      - Compose R_ik_pred, t_ik_pred = (i->j) ∘ (j->k)
      - Compare R_ik_pred vs direct R_ik (rotation error)
      - Compare t_ik_pred vs direct t_ik (angle between translation directions)

    Returns:
      cycles: list of dicts, each with i,j,k and errors
      per_edge_cycle_stats: list of dicts, one per edge, with:
        {
          "edge_index": idx,
          "img1_idx": i,
          "img2_idx": j,
          "cycle_rot_err_mean": float or None,
          "cycle_trans_err_mean": float or None
        }
    """
    edges = pose_graph["edges"]
    nodes = pose_graph["nodes"]
    lookup = _edge_lookup(pose_graph)

    num_edges = len(edges)
    per_edge_rot_residuals = [[] for _ in range(num_edges)]
    per_edge_trans_residuals = [[] for _ in range(num_edges)]

    cycles = []

    # Find all 3-node cycles: i->j, j->k, i->k
    for i in nodes:
        for j in nodes:
            if j == i:
                continue
            if (i, j) not in lookup:
                continue

            for k in nodes:
                if k == i or k == j:
                    continue
                if (j, k) in lookup and (i, k) in lookup:
                    idx_ij = lookup[(i, j)]
                    idx_jk = lookup[(j, k)]
                    idx_ik = lookup[(i, k)]

                    e_ij = edges[idx_ij]
                    e_jk = edges[idx_jk]
                    e_ik = edges[idx_ik]

                    # Compose poses i->j and j->k
                    R_ik_pred, t_ik_pred = _compose_relative_poses(
                        e_ij["R"], e_ij["t"],
                        e_jk["R"], e_jk["t"]
                    )

                    # Rotation error between predicted and direct i->k
                    R_err = e_ik["R"] @ R_ik_pred.T
                    rot_err = _rotation_angle_from_matrix(R_err)  # radians

                    # Translation direction disagreement (angle between unit vectors)
                    t_dir_pred = e_ik["t"].reshape(3)
                    t_dir_comp = t_ik_pred.reshape(3)
                    if np.linalg.norm(t_dir_pred) > 1e-8 and np.linalg.norm(t_dir_comp) > 1e-8:
                        td1 = t_dir_pred / np.linalg.norm(t_dir_pred)
                        td2 = t_dir_comp / np.linalg.norm(t_dir_comp)
                        cosang = np.clip(np.dot(td1, td2), -1.0, 1.0)
                        trans_ang = float(np.arccos(cosang))  # radians
                    else:
                        trans_ang = 0.0

                    cycles.append({
                        "i": i,
                        "j": j,
                        "k": k,
                        "edge_ij": idx_ij,
                        "edge_jk": idx_jk,
                        "edge_ik": idx_ik,
                        "rot_err": rot_err,
                        "trans_ang": trans_ang
                    })

                    for idx in (idx_ij, idx_jk, idx_ik):
                        per_edge_rot_residuals[idx].append(rot_err)
                        per_edge_trans_residuals[idx].append(trans_ang)

    # Aggregate per-edge metrics across all cycles that include the edge
    per_edge_cycle_stats = []
    for edge_idx, e in enumerate(edges):
        if per_edge_rot_residuals[edge_idx]:
            mean_rot = float(np.mean(per_edge_rot_residuals[edge_idx]))
            mean_trans = float(np.mean(per_edge_trans_residuals[edge_idx]))
        else:
            # Edge does not participate in any 3-node cycle
            mean_rot = None
            mean_trans = None

        per_edge_cycle_stats.append({
            "edge_index": edge_idx,
            "img1_idx": e["img1_idx"],
            "img2_idx": e["img2_idx"],
            "cycle_rot_err_mean": mean_rot,
            "cycle_trans_err_mean": mean_trans
        })

    return cycles, per_edge_cycle_stats




def build_camera_trajectory(pose_graph, start_img_idx=None):
    """
    Build a very rough global camera trajectory from pairwise relative poses.

    Assumptions:
      - Each edge e has:
          e["img1_idx"], e["img2_idx"], e["R"], e["t"]
        where R, t map points from camera img1 to camera img2:
          X_2 = R * X_1 + t
      - We propagate poses along the directed edges.

    We keep:
      - R_w2c[i]: world-to-camera rotation for camera i
      - C_w[i]:   camera center i in world coordinates

    Returns:
      cam_indices: sorted list of camera indices with known poses
      C_w: array of shape (N, 3) of camera centers
    """

    edges = pose_graph["edges"]

    # Build adjacency list: out_edges[i] = list of edges going from i -> j
    out_edges = {}
    for e in edges:
        i = e["img1_idx"]
        out_edges.setdefault(i, []).append(e)

    # Choose a starting camera
    if start_img_idx is None:
        # smallest index that appears as a source
        if len(out_edges) == 0:
            raise RuntimeError("Pose graph has no edges.")
        start_img_idx = min(out_edges.keys())

    # Dictionaries for poses
    R_w2c = {}  # rotation from world to camera
    C_w   = {}  # camera center in world coords

    # Initialize start camera as world origin
    R_w2c[start_img_idx] = np.eye(3)
    C_w[start_img_idx]   = np.zeros(3)

    # Simple BFS/queue to propagate poses along edges
    from collections import deque
    q = deque()
    q.append(start_img_idx)

    visited = set()
    visited.add(start_img_idx)

    while q:
        i = q.popleft()
        R_i = R_w2c[i]
        C_i = C_w[i]

        if i not in out_edges:
            continue

        for e in out_edges[i]:
            j = e["img2_idx"]
            if j in R_w2c:
                continue  # already assigned

            R_ij = e["R"]  # cam i -> cam j
            t_ij = e["t"].reshape(3)

            # World-to-camera for j:
            # x_j = R_ij x_i + t_ij
            # x_i = R_i x_w + t_i
            # => x_j = R_ij (R_i x_w + t_i) + t_ij
            #        = (R_ij R_i) x_w + (R_ij t_i + t_ij)
            R_j = R_ij @ R_i

            # Camera center update:
            # For camera i: projection is K [R_i | -R_i C_i]
            # RecoverPose's t_ij is expressed in camera i coords.
            # Approx: C_j = C_i + R_i^T * t_ij  (scale is arbitrary)
            C_j = C_i + R_i.T @ t_ij

            R_w2c[j] = R_j
            C_w[j]   = C_j

            if j not in visited:
                visited.add(j)
                q.append(j)

    # Collect poses in a sorted order of camera indices
    cam_indices = sorted(C_w.keys())
    centers = np.array([C_w[i] for i in cam_indices], dtype=np.float64)

    return cam_indices, centers