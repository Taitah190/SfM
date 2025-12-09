# sfm_v1.py
import numpy as np
import cv2
import json
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ---------- 1. Poses & trajectory ----------

def build_sequential_relative_poses(matches_per_pair, K,
                                    min_inliers=8, ransac_thresh=1.0):
    """
    For each consecutive pair (i, i+1), estimate R_ij, t_ij.
    Uses your existing estimate_essential_and_pose via a callback you pass in.
    We'll just store a simple dict per edge.
    """
    from relative_pose import build_point_arrays_from_matches, estimate_essential_and_pose

    seq_edges = []
    for pair_idx, matches in enumerate(matches_per_pair):
        if not matches or len(matches) < min_inliers:
            # no reliable edge, skip; we will just not move the camera here
            seq_edges.append(None)
            continue

        pts1, pts2, img1_idx, img2_idx = build_point_arrays_from_matches(matches)
        pose_est = estimate_essential_and_pose(pts1, pts2, K)

        R = pose_est["R"]
        t = pose_est["t"].reshape(3)

        seq_edges.append({
            "i": img1_idx,
            "j": img2_idx,
            "R": R,
            "t": t,
            "inlier_ratio": float(pose_est["inlier_ratio"])
        })
    return seq_edges


def build_global_poses(num_views, seq_edges):
    """
    Build global camera poses T_cw for all views, using
    consecutive edges (i -> i+1) when available.
    World frame = camera 0.
    If an edge is missing (None), we simply reuse previous pose.
    Returns:
      poses_R_cw: list of (3,3)
      poses_t_cw: list of (3,)
    """
    poses_R = [None] * num_views
    poses_t = [None] * num_views

    R_cw = np.eye(3, dtype=np.float64)
    t_cw = np.zeros(3, dtype=np.float64)
    poses_R[0] = R_cw
    poses_t[0] = t_cw

    for k in range(num_views - 1):
        edge = seq_edges[k]

        if edge is not None and edge["i"] == k and edge["j"] == k + 1:
            R_ij = edge["R"]
            t_ij = edge["t"]

            R_cj_w = R_ij @ R_cw
            t_cj_w = R_ij @ t_cw + t_ij
            R_cw, t_cw = R_cj_w, t_cj_w
        else:
            # fallback: no edge, keep same pose as previous
            R_cj_w = R_cw
            t_cj_w = t_cw

        poses_R[k+1] = R_cj_w
        poses_t[k+1] = t_cj_w

    return poses_R, poses_t


def build_projection_matrix_from_center(K, R_w2c, C_w):
    """
    World -> camera:
      X_c = R_w2c X_w + t_w2c
      t_w2c = -R_w2c C_w
    P = K [R_w2c | t_w2c]
    """
    t_w2c = -R_w2c @ C_w
    Rt = np.hstack([R_w2c, t_w2c.reshape(3, 1)])
    return K @ Rt


def camera_centers_from_poses(poses_R, poses_t):
    """
    Camera center C_w = -R^T t for each pose.
    """
    centers = []
    for R_cw, t_cw in zip(poses_R, poses_t):
        C_w = -R_cw.T @ t_cw
        centers.append(C_w)
    return np.stack(centers, axis=0)


# ---------- 2. Triangulation ----------

def build_projection_matrix(K, R_cw, t_cw):
    Rt = np.hstack([R_cw, t_cw.reshape(3, 1)])  # (3,4)
    return K @ Rt


def triangulate_edge_points(edge, poses_R_wc, centers, K,
                            max_reproj_err=3.0):
    """
    edge: pose_graph edge with img1_idx, img2_idx, pts1, pts2, mask_pose, ...
    poses_R_wc: list of R_w2c (world->camera) indexed by cam id
    centers:    (N,3) array of C_w camera centers (world coords)
    """
    i = edge["img1_idx"]
    j = edge["img2_idx"]

    R_i = poses_R_wc[i]
    R_j = poses_R_wc[j]
    C_i = centers[i]
    C_j = centers[j]

    P_i = build_projection_matrix_from_center(K, R_i, C_i)
    P_j = build_projection_matrix_from_center(K, R_j, C_j)

    pts1 = edge["pts1"].astype(np.float64)
    pts2 = edge["pts2"].astype(np.float64)

    if "mask_pose" in edge:
        mask = edge["mask_pose"].ravel().astype(bool)
        pts1 = pts1[mask]
        pts2 = pts2[mask]

    if pts1.shape[0] < 2:
        return np.empty((0, 3)), np.empty((0,), dtype=bool)

    pts1_h = pts1.T
    pts2_h = pts2.T

    X_h = cv2.triangulatePoints(P_i, P_j, pts1_h, pts2_h)
    X = (X_h[:3] / X_h[3]).T  # (N,3)

    # cheirality using world->camera
    def depth(R, C, Xw):
        t = -R @ C
        Xc = (R @ Xw.T) + t.reshape(3, 1)
        return Xc[2]

    z_i = depth(R_i, C_i, X)
    z_j = depth(R_j, C_j, X)
    cheirality_mask = (z_i > 0) & (z_j > 0)

    # reprojection error
    def reproj_err(P, pts, Xw):
        Xh = np.hstack([Xw, np.ones((Xw.shape[0], 1))])
        x_proj = P @ Xh.T
        x_proj = (x_proj[:2] / x_proj[2]).T
        return np.linalg.norm(x_proj - pts, axis=1)

    err_i = reproj_err(P_i, pts1, X)
    err_j = reproj_err(P_j, pts2, X)
    err = 0.5 * (err_i + err_j)
    reproj_mask = err < max_reproj_err

    valid = cheirality_mask & reproj_mask
    return X, valid


def build_global_point_cloud(pose_graph, poses_R_wc, centers, K,
                             edge_keep_threshold=None):
    all_pts = []

    for edge in pose_graph["edges"]:
        if edge_keep_threshold is not None:
            conf = edge["pose_conf"]["pose_conf_reproj"]
            if conf < edge_keep_threshold:
                continue

        X, valid = triangulate_edge_points(edge, poses_R_wc, centers, K)
        if X.shape[0] == 0:
            continue

        X_valid = X[valid]
        if X_valid.shape[0] == 0:
            continue

        all_pts.append(X_valid)

    if not all_pts:
        return np.empty((0, 3))

    return np.vstack(all_pts)



# ---------- 3. Visualization ----------

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_mid = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_mid = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_mid = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_mid - plot_radius, x_mid + plot_radius])
    ax.set_ylim3d([y_mid - plot_radius, y_mid + plot_radius])
    ax.set_zlim3d([z_mid - plot_radius, z_mid + plot_radius])


def plot_trajectory_and_cloud(centers, points_w, pose_graph, out_path):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # camera trajectory
    xs, ys, zs = centers[:, 0], centers[:, 1], centers[:, 2]
    ax.plot(xs, ys, zs, marker='o', label='camera centers')

    # 3D points
    if points_w.size > 0:
        ax.scatter(points_w[:, 0], points_w[:, 1], points_w[:, 2],
                   s=1, alpha=0.5, label='points')

    # optional: draw edges between camera centers (no filtering yet)
    for e in pose_graph["edges"]:
        i = e["img1_idx"]
        j = e["img2_idx"]
        c_i = centers[i]
        c_j = centers[j]
        ax.plot([c_i[0], c_j[0]],
                [c_i[1], c_j[1]],
                [c_i[2], c_j[2]],
                alpha=0.3)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Camera trajectory + sparse point cloud")
    set_axes_equal(ax)
    ax.legend()

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------- 4. Stats + saving ----------

def compute_summary_stats(matches_per_pair, pose_graph, points_w):
    total_matches = sum(len(m) for m in matches_per_pair)
    total_edges = len(pose_graph["edges"])

    # Example: if you later mark edges as kept/filtered
    kept_edges = pose_graph.get("kept_edges_mask", None)
    if kept_edges is not None:
        kept_edges = np.asarray(kept_edges).astype(bool)
        num_kept = int(kept_edges.sum())
        num_filtered = int(total_edges - num_kept)
    else:
        num_kept = total_edges
        num_filtered = 0

    stats = {
        "total_matches": int(total_matches),
        "total_edges": int(total_edges),
        "kept_edges": num_kept,
        "filtered_edges": num_filtered,
        "triangulated_points": int(points_w.shape[0]),
    }
    return stats


def save_summary_json(stats, out_path):
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)


def save_pose_graph(pose_graph, out_path):
    # keep it JSON friendly
    serializable_edges = []
    for e in pose_graph["edges"]:
        serializable_edges.append({
            "img1_idx": e["img1_idx"],
            "img2_idx": e["img2_idx"],
            "R": e["R"].tolist(),
            "t": e["t"].reshape(3).tolist(),
            "num_matches": e["num_matches"],
            "num_inliers": e["num_inliers"],
            "inlier_ratio": float(e["inlier_ratio"]),
            "pose_conf": e["pose_conf"],  # should already be JSONable
        })

    data = {"edges": serializable_edges}
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)


def save_point_cloud(points_w, out_path):
    np.save(out_path, points_w)


def save_full_pickle(poses_R, poses_t, pose_graph, points_w, stats, out_path):
    bundle = {
        "poses_R_cw": poses_R,
        "poses_t_cw": poses_t,
        "pose_graph": pose_graph,
        "points_w": points_w,
        "stats": stats,
    }
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_mid = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_mid = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_mid = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_mid - plot_radius, x_mid + plot_radius])
    ax.set_ylim3d([y_mid - plot_radius, y_mid + plot_radius])
    ax.set_zlim3d([z_mid - plot_radius, z_mid + plot_radius])

def show_3d_trajectory_and_cloud(centers, points_w, pose_graph):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Cameras
    ax.plot(centers[:, 0], centers[:, 1], centers[:, 2],
            "-o", label="cameras")

    # Points
    if points_w.size > 0:
        ax.scatter(points_w[:, 0], points_w[:, 1], points_w[:, 2],
                   s=1, alpha=0.4, label="points")

    # Edges (optional)
    for e in pose_graph["edges"]:
        i = e["img1_idx"]
        j = e["img2_idx"]
        ci = centers[i]
        cj = centers[j]
        ax.plot([ci[0], cj[0]],
                [ci[1], cj[1]],
                [ci[2], cj[2]],
                alpha=0.2)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("V1 cameras + sparse point cloud")
    ax.legend()
    set_axes_equal(ax)

    plt.show()


import numpy as np
from collections import deque

def global_poses_from_pose_graph(pose_graph, start_img_idx=None):
    """
    Build global camera poses (world->camera) and camera centers (world coords)
    using the SAME logic as your original build_camera_trajectory.

    Returns:
      poses_R_wc: list of R_w2c[i] (3x3) indexed by camera id
      centers:    (N,3) array of C_w[i] (camera centers), same indexing
    """
    edges = pose_graph["edges"]

    # adjacency list: out_edges[i] = list of edges i -> j
    out_edges = {}
    for e in edges:
        i = e["img1_idx"]
        out_edges.setdefault(i, []).append(e)

    if start_img_idx is None:
        if len(out_edges) == 0:
            raise RuntimeError("Pose graph has no edges.")
        start_img_idx = min(out_edges.keys())

    R_w2c = {}
    C_w   = {}

    # start cam = world origin
    R_w2c[start_img_idx] = np.eye(3)
    C_w[start_img_idx]   = np.zeros(3)

    q = deque([start_img_idx])
    visited = {start_img_idx}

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

            R_ij = e["R"]              # cam i -> cam j
            t_ij = e["t"].reshape(3)   # in cam i coords

            # Same logic you had before:
            R_j = R_ij @ R_i
            C_j = C_i + R_i.T @ t_ij   # arbitrary scale

            R_w2c[j] = R_j
            C_w[j]   = C_j

            if j not in visited:
                visited.add(j)
                q.append(j)

    # Pack into lists indexed by camera id
    max_id = max(R_w2c.keys())
    poses_R_wc = []
    centers    = []
    for cam_id in range(max_id + 1):
        if cam_id in R_w2c:
            poses_R_wc.append(R_w2c[cam_id])
            centers.append(C_w[cam_id])
        else:
            # if some id is missing, fill with identity + origin
            poses_R_wc.append(np.eye(3))
            centers.append(np.zeros(3))

    centers = np.stack(centers, axis=0)
    return poses_R_wc, centers
