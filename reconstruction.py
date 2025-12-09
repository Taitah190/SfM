
import numpy as np
from collections import deque
import cv2
import matplotlib.pyplot as plt

def filter_pose_graph_edges(pose_graph, thresholds):
    """
    Filter pose-graph edges based on simple geometric confidence metrics.

    Parameters
    ----------
    pose_graph : dict
        {
          "nodes": [...],
          "edges": [
            {
              "img1_idx": int,
              "img2_idx": int,
              "pair_idx": int,
              "num_matches": int,
              "num_inliers": int,
              "inlier_ratio": float,
              "pose_conf": {
                  "mean_reproj_error": float,
                  "cheirality_ratio": float,
                  # optionally:
                  # "pose_conf_reproj": float,
              },
              ...
            },
            ...
          ]
        }

    thresholds : dict
        Thresholds for deciding whether an edge is "good enough" to keep.
        Expected keys (all optional, with reasonable defaults):

        {
            "min_inliers":        int,   # default: 20
            "min_inlier_ratio":   float, # default: 0.25
            "max_mean_reproj":    float, # default: 4.0  (pixels)
            "min_cheirality_ratio": float # default: 0.5
        }

    Returns
    -------
    good_edges : list of dict
        Subset of pose_graph["edges"] that pass all filters.
    """

    # Set defaults if some thresholds are not provided
    min_inliers        = thresholds.get("min_inliers", 20)
    min_inlier_ratio   = thresholds.get("min_inlier_ratio", 0.25)
    max_mean_reproj    = thresholds.get("max_mean_reproj", 4.0)
    min_cheirality     = thresholds.get("min_cheirality_ratio", 0.5)

    good_edges = []

    for edge in pose_graph.get("edges", []):
        num_inliers  = edge.get("num_inliers", 0)
        inlier_ratio = edge.get("inlier_ratio", 0.0)

        pose_conf = edge.get("pose_conf", {})
        mean_reproj      = pose_conf.get("mean_reproj_error", float("inf"))
        cheirality_ratio = pose_conf.get("cheirality_ratio", 0.0)

        # Apply filters
        if num_inliers < min_inliers:
            continue
        if inlier_ratio < min_inlier_ratio:
            continue
        if mean_reproj > max_mean_reproj:
            continue
        if cheirality_ratio < min_cheirality:
            continue

        good_edges.append(edge)

    return good_edges


def get_global_camera_poses(pose_graph, root_idx=0):
    """
    Compute global camera poses (R, t, C) for each node in the pose graph.

    We assume each edge stores a relative pose from img1 -> img2:
        X_2 = R_ij * X_1 + t_ij

    We then build an undirected adjacency structure and run a BFS starting
    from `root_idx`, chaining relative transforms to get each camera's
    global pose.

    Parameters
    ----------
    pose_graph : dict
        {
          "nodes": [int, ...],
          "edges": [
            {
              "img1_idx": int,
              "img2_idx": int,
              "R": (3x3 array-like),
              "t": (3x1 or length-3 array-like),
              ...
            },
            ...
          ]
        }

    root_idx : int
        Index of the image used as the world reference.
        Its pose will be:
            R = I, t = 0, C = 0

    Returns
    -------
    global_poses : dict
        Mapping from image index -> dict with keys:
            "R": (3x3 ndarray) global rotation
            "t": (3x1 ndarray) global translation
            "C": (3x1 ndarray) camera center in world coords
        Some entries may be None if their node is disconnected
        from the root in the pose graph.
    """

    nodes = pose_graph.get("nodes", [])
    edges = pose_graph.get("edges", [])

    # Build adjacency: for each node, list of (neighbor, R_rel, t_rel)
    # where R_rel, t_rel map from neighbor's frame to current frame
    # as we traverse. We'll store the transforms consistently.
    adjacency = {i: [] for i in nodes}

    for edge in edges:
        i = edge["img1_idx"]
        j = edge["img2_idx"]

        R_ij = np.asarray(edge["R"], dtype=float)
        t_ij = np.asarray(edge["t"], dtype=float).reshape(3, 1)

        # forward: from i to j
        adjacency[i].append((j, R_ij, t_ij))

        # backward: from j to i
        R_ji = R_ij.T
        t_ji = -R_ji @ t_ij
        adjacency[j].append((i, R_ji, t_ji))

    # Initialize global poses as None
    global_poses = {i: None for i in nodes}

    # Set root camera pose as world origin
    I = np.eye(3, dtype=float)
    zero = np.zeros((3, 1), dtype=float)
    global_poses[root_idx] = {"R": I, "t": zero, "C": zero}

    # BFS over the graph
    queue = deque([root_idx])
    visited = {root_idx}

    while queue:
        i = queue.popleft()
        pose_i = global_poses[i]
        R_i = pose_i["R"]
        t_i = pose_i["t"]

        for (j, R_ji, t_ji) in adjacency.get(i, []):
            if j in visited:
                continue

            # Compose transforms:
            # X_j = R_ji * X_i + t_ji
            # so global R_j, t_j:
            R_j = R_ji @ R_i
            t_j = R_ji @ t_i + t_ji

            # Camera center: C_j = -R_j^T * t_j
            C_j = -R_j.T @ t_j

            global_poses[j] = {"R": R_j, "t": t_j, "C": C_j}
            visited.add(j)
            queue.append(j)

    # (Optional) you could warn if some nodes remain None:
    # for k, v in global_poses.items():
    #     if v is None:
    #         print(f"Warning: node {k} not connected to root {root_idx}")

    return global_poses

def triangulate_points_two_views(
    K,
    R1, t1,
    R2, t2,
    pts1,
    pts2,
    min_depth=1e-6,
    max_reproj_error=None,
):
    """
    Triangulate 3D points from two views using global camera poses.

    Parameters
    ----------
    K : (3,3) ndarray
        Camera intrinsic matrix.

    R1, R2 : (3,3) array-like
        Global rotation matrices for camera 1 and camera 2.

    t1, t2 : (3,) or (3,1) array-like
        Global translation vectors for camera 1 and camera 2.

    pts1, pts2 : (N,2) array-like
        Corresponding pixel coordinates in image 1 and image 2.
        Each row is (u, v).

    min_depth : float, optional
        Minimum positive depth (in each camera's frame) required
        for a point to be considered valid.

    max_reproj_error : float or None, optional
        If not None, points whose reprojection error in either
        view exceeds this threshold (in pixels) are discarded.

    Returns
    -------
    points_3d : (M,3) ndarray
        Triangulated 3D points in world coordinates (only valid ones).

    valid_mask : (N,) ndarray of bool
        Boolean mask over the input correspondences, indicating which
        ones produced valid 3D points (depth + reprojection checks).
    """
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    t1 = np.asarray(t1, dtype=float).reshape(3, 1)
    t2 = np.asarray(t2, dtype=float).reshape(3, 1)
    K = np.asarray(K, dtype=float)

    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)

    if pts1.shape[0] == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=bool)

    # Build projection matrices: P = K [R | t]
    P1 = K @ np.hstack([R1, t1])  # 3x4
    P2 = K @ np.hstack([R2, t2])  # 3x4

    # OpenCV expects shape (2, N)
    pts1_h = pts1.T  # (2, N)
    pts2_h = pts2.T  # (2, N)

    # Triangulate in homogeneous coordinates
    X_h = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)  # (4, N)
    X = X_h[:3, :] / X_h[3:4, :]  # (3, N)

    # Cheirality check: depth in each camera frame must be positive
    # X_cam = R * X + t
    X_cam1 = R1 @ X + t1
    X_cam2 = R2 @ X + t2

    z1 = X_cam1[2, :]
    z2 = X_cam2[2, :]

    valid = (z1 > min_depth) & (z2 > min_depth)

    # Optional reprojection error filtering
    if max_reproj_error is not None:
        # Reproject into each image
        X_h_cart = np.vstack([X, np.ones((1, X.shape[1]))])  # (4, N)

        x1_proj_h = P1 @ X_h_cart  # (3, N)
        x2_proj_h = P2 @ X_h_cart  # (3, N)

        x1_proj = (x1_proj_h[:2, :] / x1_proj_h[2:3, :]).T  # (N,2)
        x2_proj = (x2_proj_h[:2, :] / x2_proj_h[2:3, :]).T  # (N,2)

        err1 = np.linalg.norm(x1_proj - pts1, axis=1)
        err2 = np.linalg.norm(x2_proj - pts2, axis=1)

        reproj_ok = (err1 <= max_reproj_error) & (err2 <= max_reproj_error)
        valid = valid & reproj_ok

    # Collect valid points
    points_3d = X.T[valid]  # (M,3)
    valid_mask = valid

    return points_3d, valid_mask

def triangulate_edge_points_global(
    edge,
    matches_per_pair,
    global_poses,
    K,
    min_depth=1e-6,
    max_reproj_error=None,
):
    """
    Triangulate 3D points for a single pose-graph edge using global camera poses.

    This function:
      - Takes one edge from the pose graph (img1_idx, img2_idx, pair_idx, etc.)
      - Collects the 2D correspondences for that pair from matches_per_pair
      - Optionally applies an inlier mask stored in the edge (if present)
      - Uses global poses for the two images and K to triangulate 3D points
      - Filters points using cheirality (and optionally reprojection error)

    Parameters
    ----------
    edge : dict
        One entry from pose_graph["edges"], expected keys:
          - "img1_idx": int
          - "img2_idx": int
          - "pair_idx": int
          - optionally: "pose_inlier_mask": array-like of bool

    matches_per_pair : list
        List of match lists, where matches_per_pair[pair_idx] is the list of
        matches for this edge's image pair. Each match is expected to be a dict
        with at least:
            m["pt1"] = (u1, v1) in image img1_idx (pixel coords)
            m["pt2"] = (u2, v2) in image img2_idx (pixel coords)

    global_poses : dict
        Mapping from image index -> {"R": (3,3), "t": (3,1), "C": (3,1)},
        as returned by get_global_camera_poses().

    K : (3,3) ndarray
        Camera intrinsic matrix.

    min_depth : float, optional
        Minimum acceptable depth in each camera frame (passed to
        triangulate_points_two_views).

    max_reproj_error : float or None, optional
        If not None, maximum reprojection error in pixels allowed in each view
        (passed to triangulate_points_two_views).

    Returns
    -------
    points_3d : (M,3) ndarray
        Triangulated 3D points (only valid ones).

    valid_mask : (N,) ndarray of bool
        Boolean mask over the original (inlier-filtered) 2D matches used
        for triangulation, indicating which ones produced valid 3D points.

        Note: this mask is with respect to the subset of matches AFTER
        applying any pose_inlier_mask. If you need it aligned with the
        original matches_per_pair[pair_idx], you will need to map it back.
    """

    pair_idx = edge["pair_idx"]
    img1_idx = edge["img1_idx"]
    img2_idx = edge["img2_idx"]

    # Get all matches for this pair
    matches = matches_per_pair[pair_idx]

    if len(matches) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=bool)

    # If the edge stores a pose inlier mask, use it; otherwise, use all matches
    pose_inlier_mask = edge.get("pose_inlier_mask", None)

    pts1 = []
    pts2 = []

    if pose_inlier_mask is not None:
        # Use only inlier matches
        for m, is_inlier in zip(matches, pose_inlier_mask):
            if not is_inlier:
                continue
            u1, v1 = m["pt1"]
            u2, v2 = m["pt2"]
            pts1.append((u1, v1))
            pts2.append((u2, v2))
    else:
        # Fallback: use all matches; triangulate_points_two_views will
        # still apply depth and reprojection checks.
        for m in matches:
            u1, v1 = m["pt1"]
            u2, v2 = m["pt2"]
            pts1.append((u1, v1))
            pts2.append((u2, v2))

    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)

    if pts1.shape[0] == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=bool)

    # Get global poses for the two cameras
    pose1 = global_poses[img1_idx]
    pose2 = global_poses[img2_idx]

    R1 = pose1["R"]
    t1 = pose1["t"]
    R2 = pose2["R"]
    t2 = pose2["t"]

    # Triangulate in global coordinates
    points_3d, valid_mask = triangulate_points_two_views(
        K,
        R1, t1,
        R2, t2,
        pts1,
        pts2,
        min_depth=min_depth,
        max_reproj_error=max_reproj_error,
    )

    return points_3d, valid_mask


def build_sparse_point_cloud(
    pose_graph,
    matches_per_pair,
    global_poses,
    K,
    thresholds=None,
    point_filter_params=None,
):
    """
    Build a sparse 3D point cloud from the pose graph and 2D matches.

    High-level:
      1. Filter pose-graph edges using pose-level confidence (RANSAC stats).
      2. For each good edge, triangulate its inlier correspondences using
         global camera poses and intrinsics.
      3. Optionally filter 3D points by depth range.
      4. Concatenate all valid 3D points into a single sparse point cloud.

    Parameters
    ----------
    pose_graph : dict
        Pose graph with "nodes" and "edges", where each edge stores
        relative pose and pose-level confidence metrics.

    matches_per_pair : list
        List of match lists (same indexing as used to build the pose graph).

    global_poses : dict
        Mapping from img_idx -> {"R": (3,3), "t": (3,1), "C": (3,1)},
        as returned by get_global_camera_poses().

    K : (3,3) ndarray
        Camera intrinsic matrix.

    thresholds : dict or None
        Thresholds for filtering edges. Passed to filter_pose_graph_edges().
        Example:
            {
                "min_inliers": 30,
                "min_inlier_ratio": 0.3,
                "max_mean_reproj": 3.0,
                "min_cheirality_ratio": 0.6,
            }
        If None, reasonable defaults are used inside filter_pose_graph_edges().

    point_filter_params : dict or None
        Parameters for filtering 3D points by depth, etc.
        Example:
            {
                "min_depth": 1e-6,
                "max_depth": 100.0,
                "max_reproj_error": 3.0,
            }
        All keys are optional; defaults will be used if missing or if this is None.

    Returns
    -------
    all_points_3d : (M,3) ndarray
        Concatenated sparse 3D points from all good edges.
    """

    if thresholds is None:
        thresholds = {}
    if point_filter_params is None:
        point_filter_params = {}

    # Depth / reprojection parameters for triangulation
    min_depth = point_filter_params.get("min_depth", 1e-6)
    max_depth = point_filter_params.get("max_depth", np.inf)
    max_reproj_error = point_filter_params.get("max_reproj_error", None)

    # 1. Filter edges based on pose-level confidence
    good_edges = filter_pose_graph_edges(pose_graph, thresholds)

    all_points = []

    # 2. For each good edge, triangulate points
    for edge in good_edges:
        edge_points, valid_mask = triangulate_edge_points_global(
            edge,
            matches_per_pair,
            global_poses,
            K,
            min_depth=min_depth,
            max_reproj_error=max_reproj_error,
        )

        if edge_points.shape[0] == 0:
            continue

        # 3. Optional depth-based filtering in world coordinates
        #    (assuming Z is "forward" in your world or at least we want
        #     to avoid extreme outliers in magnitude)
        filtered_edge_points = []
        for X in edge_points:
            z = X[2]
            if np.abs(z) > max_depth:
                continue
            filtered_edge_points.append(X)

        if len(filtered_edge_points) > 0:
            all_points.extend(filtered_edge_points)

    if len(all_points) == 0:
        return np.zeros((0, 3), dtype=float)

    all_points_3d = np.asarray(all_points, dtype=float)
    return all_points_3d

def _set_axes_equal_3d(ax):
    """
    Make 3D plot axes have equal scale so that spheres appear as spheres,
    cubes as cubes, etc.

    This is a copy of the standard "set_axes_equal" trick, kept local
    to reconstruction.py so you don't depend on main.py helpers.
    """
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


def visualize_scene(camera_centers, points_3d, title="Sparse 3D Scene Reconstruction"):
    """
    Visualize the 3D scene: camera trajectory + sparse 3D point cloud.

    Parameters
    ----------
    camera_centers : (Nc, 3) array-like
        World coordinates of camera centers. You can pass the 'centers'
        array returned by your build_camera_trajectory(pose_graph) function.

    points_3d : (Np, 3) array-like
        Sparse 3D points in world coordinates, e.g. output of
        build_sparse_point_cloud(...).

    title : str, optional
        Plot title.
    """
    camera_centers = np.asarray(camera_centers, dtype=float)
    points_3d = np.asarray(points_3d, dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot camera centers as a connected trajectory
    if camera_centers.size > 0:
        xs_cam = camera_centers[:, 0]
        ys_cam = camera_centers[:, 1]
        zs_cam = camera_centers[:, 2]
        ax.plot(xs_cam, ys_cam, zs_cam, marker='o', linestyle='-', label='Cameras')

    # Plot sparse 3D points
    if points_3d.size > 0:
        xs_pts = points_3d[:, 0]
        ys_pts = points_3d[:, 1]
        zs_pts = points_3d[:, 2]
        ax.scatter(xs_pts, ys_pts, zs_pts, s=1, alpha=0.8, label='Points')

    ax.set_xlabel("X (world)")
    ax.set_ylabel("Y (world)")
    ax.set_zlabel("Z (world)")
    ax.set_title(title)

    # Equal aspect ratio
    _set_axes_equal_3d(ax)

    # Only show legend if both are present
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 0:
        ax.legend()

    plt.tight_layout()
    plt.show()