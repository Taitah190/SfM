import torch
import cv2
import numpy as np
from feature_extractor import SimpleEncoder    # or from utils import SimpleEncoder
from utils import Find_Images, Find_Feature, Find_Match
from match_confidence import sample_fmap_nn, cosine_sim, compute_match_confidences
from relative_pose import make_intrinsics_from_image, choose_image_pair, build_point_arrays_from_matches, estimate_essential_and_pose
from pose_coinfiidence import _reproject_points, triangulate_and_pose_confidence
from pose_graph import compute_pose_graph_edges, compute_cycle_consistency, build_camera_trajectory
import matplotlib.pyplot as plt
from Matching import Find_Match_SuperPoint_LightGlue
#from mpl_toolkits.mplot3d import Axes3D  # just to activate 3D projection

# ============= 1. Load images =============
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
living_dir = os.path.join(script_dir, "Tst")

names, images = Find_Images(living_dir)
print("Loaded images:", len(images))

if len(images) < 2:
    print("Need at least 2 images for matching.")
    raise SystemExit

# ============= 2. ORB feature extraction =============
print("ORB feature extraction start")
#features = Find_Feature(images)   # features[i] = [keypoints, descriptors]

'''if features[0][1] is not None:
    print("First descriptor shape:", features[0][1].shape)
else:
    print("Warning: first image has no descriptors")'''

# ============= 3. ORB matching between consecutive pairs =============
print("Matching start")
#matches_per_pair = Find_Match(features)
matches_per_pair = Find_Match_SuperPoint_LightGlue(images)
print("Number of image pairs:", len(matches_per_pair))
print("Matches in first pair:", len(matches_per_pair[0]) if matches_per_pair[0] else 0)

# ============= 4. Build CNN encoder =============
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

encoder = SimpleEncoder(out_channels=64).to(device)
encoder.eval()

# helper: BGR -> tensor for CNN
def preprocess_for_cnn(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = img_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    return tensor

# ============= 5. Extract feature maps for all images =============
print("Extracting CNN feature maps...")
feature_maps = []

with torch.no_grad():
    for idx, img_bgr in enumerate(images):
        tensor = preprocess_for_cnn(img_bgr).to(device)
        fmap = encoder(tensor)          # (1,64,H/4,W/4)
        fmap = fmap.squeeze(0).cpu()    # (64,H/4,W/4)
        feature_maps.append(fmap)

        if idx == 0:
            print("First feature map shape:", fmap.shape)

print("Total feature maps:", len(feature_maps))



# ========== 6. Match-level confidence using CNN feature maps ==========
print("Computing match-level CNN confidences...")

compute_match_confidences(matches_per_pair, feature_maps, downscale=4)

# Inspect a few stats for the first pair
if matches_per_pair and matches_per_pair[0]:
    confs = [m["cnn_conf_01"] for m in matches_per_pair[0]]
    print("First pair - #matches:", len(confs))
    print("First pair - cnn_conf_01 min / max / mean:",
          min(confs), max(confs), sum(confs) / len(confs))


# ========== 7. Test relative pose + pose-level confidence (Step 4) ==========

# 7.1 build intrinsics from the first image
K = make_intrinsics_from_image(images[0], fx_scale=0.9)
print("K =\n", K)

# 7.2 choose a pair with enough matches
pair_idx = choose_image_pair(matches_per_pair, min_matches=30, fallback_min=8)
print("Using pair index:", pair_idx)

# 7.3 build pts1 / pts2
matches = matches_per_pair[pair_idx]
pts1, pts2, img1_idx, img2_idx = build_point_arrays_from_matches(matches)

# 7.4 estimate E, R, t
pose_est = estimate_essential_and_pose(pts1, pts2, K)
print("Inlier ratio (pose):", pose_est["inlier_ratio"])
print("R =\n", pose_est["R"])
print("t =", pose_est["t"].ravel())

# 7.5 triangulate and compute pose-level confidence
mask_pose = pose_est["mask_pose"].ravel().astype(bool)
pose_conf = triangulate_and_pose_confidence(pts1, pts2, K, pose_est["R"], pose_est["t"], mask_pose)

print("Pose-level confidence metrics:")
for k, v in pose_conf.items():
    print(f"  {k}: {v}")



    # ========== 7. Step 5: Pose graph construction + graph-level consistency ==========

# 7.1 Build intrinsics once (you already used this earlier for a single pair; reuse it here)
K = make_intrinsics_from_image(images[0], fx_scale=0.9)
print("Using intrinsics K:\n", K)

# 7.2 Build pose graph over ALL pairs
print("Building pose graph over all image pairs...")
pose_graph = compute_pose_graph_edges(
    matches_per_pair,
    images,
    K,
    ransac_thresh=1.0,
    prob=0.999,
    min_inliers=5
)

print("Pose graph:")
print("  #nodes:", len(pose_graph["nodes"]))
print("  #edges:", len(pose_graph["edges"]))

# Inspect a few edges and their pose-level confidence
for edge in pose_graph["edges"]:
    conf = edge["pose_conf"]
    print(f"Edge {edge['img1_idx']} -> {edge['img2_idx']}: "
          f"matches={edge['num_matches']}, "
          f"inliers={edge['num_inliers']}, "
          f"inlier_ratio={edge['inlier_ratio']:.3f}, "
          f"mean_reproj={conf['mean_reproj_error']:.3f}, "
          f"cheirality={conf['cheirality_ratio']:.3f}, "
          f"pose_conf_reproj={conf['pose_conf_reproj']:.3f}")

# 7.3 Compute graph-level (cycle) consistency metrics
print("Computing cycle consistency metrics...")
cycles, per_edge_cycle_stats = compute_cycle_consistency(pose_graph)

print("Number of 3-node cycles found:", len(cycles))
if cycles:
    first = cycles[0]
    print("Example cycle (i->j->k):",
          first["i"], "->", first["j"], "->", first["k"])
    print("  Rotation error (rad):", first["rot_err"])
    print("  Translation disagreement (rad):", first["trans_ang"])

print("Per-edge cycle-based consistency:")
for stats in per_edge_cycle_stats:
    print(f"Edge {stats['img1_idx']} -> {stats['img2_idx']}: "
          f"cycle_rot_err_mean={stats['cycle_rot_err_mean']}, "
          f"cycle_trans_err_mean={stats['cycle_trans_err_mean']}")


# ========== 8. Build and plot a rough 3D camera trajectory ==========

cam_indices, centers = build_camera_trajectory(pose_graph)

print("Trajectory cameras:", cam_indices)
print("Centers shape:", centers.shape)

xs = centers[:, 0]
ys = centers[:, 1]
zs = centers[:, 2]

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot as a connected line with markers
ax.plot(xs, ys, zs, marker='o')

ax.set_xlabel("X (world)")
ax.set_ylabel("Y (world)")
ax.set_zlabel("Z (world)")
ax.set_title("Rough camera trajectory")

# Optional: make axes roughly equal for nicer proportions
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

set_axes_equal(ax)

#plt.show()


from reconstruction import filter_pose_graph_edges, visualize_scene

thresholds = {
    "min_inliers": 10,            # was 20
    "min_inlier_ratio": 0.08,     # was 0.25
    "max_mean_reproj": 1.0,       # your values are ~0.1–0.5 anyway
    "min_cheirality_ratio": 0.9,  # your values are 1.0, so this is fine
}

good_edges = filter_pose_graph_edges(pose_graph, thresholds)
print("Total edges:", len(pose_graph["edges"]))
print("Good edges after filtering:", len(good_edges))


from reconstruction import get_global_camera_poses, build_sparse_point_cloud

global_poses = get_global_camera_poses(pose_graph, root_idx=1)
print("Have global poses for", sum(p is not None for p in global_poses.values()), "cameras")


edge_thresholds = {
    "min_inliers": 10,            # was 20
    "min_inlier_ratio": 0.08,     # was 0.25
    "max_mean_reproj": 1.0,       # your values are ~0.1–0.5 anyway
    "min_cheirality_ratio": 0.9,  # your values are 1.0, so this is fine
}

point_filter_params = {
    "min_depth": 1e-6,
    "max_depth": 100.0,
    "max_reproj_error": 3.0,
}

points_3d = build_sparse_point_cloud(
    pose_graph,
    matches_per_pair,
    global_poses,
    K,
    thresholds=edge_thresholds,
    point_filter_params=point_filter_params,
)

print("Sparse point cloud size:", points_3d.shape)

visualize_scene(centers, points_3d)