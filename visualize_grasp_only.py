#!/usr/bin/env python3
"""
Visualize a LeRobot-format dataset sample by composing camera images and overlaying action trajectory.
Writes an MP4 file (no GUI required).
"""
import argparse
import json
import os
import glob
import sys


def _require(pkg):
    try:
        return __import__(pkg)
    except Exception as exc:
        print(f"Missing dependency '{pkg}'. Install with: python3 -m pip install {pkg}")
        raise


np = _require("numpy")
cv2 = _require("cv2")
mpl = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    mpl = matplotlib
except Exception:
    mpl = None

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:
    print("Missing dependency 'pyarrow'. Install with: python3 -m pip install pyarrow")
    raise


CAM_KEYS = [
    "observation.images.endoscope.left",
]


def load_info(dataset_dir):
    info_path = os.path.join(dataset_dir, "meta", "info.json")
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_table(dataset_dir, columns):
    data_glob = os.path.join(dataset_dir, "data", "chunk-*", "file-*.parquet")
    files = sorted(glob.glob(data_glob))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {data_glob}")
    tables = [pq.read_table(f, columns=columns) for f in files]
    table = pa.concat_tables(tables)
    # Preserve deterministic order using index if available.
    if "index" in table.column_names:
        table = table.sort_by([("index", "ascending")])
    return table


def to_numpy_action(col):
    # col is a pyarrow array of fixed-size lists; convert to (T, 16)
    return np.asarray(col.to_pylist(), dtype=np.float32)


def quat_to_rotmat(q):
    # q = [x, y, z, w]
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def draw_pose_frame(ax, pos, quat, axis_len, colors=((1, 0, 0, 0.9), (0, 1, 0, 0.9), (0, 0, 1, 0.9))):
    R = quat_to_rotmat(quat)
    origin = pos
    axes = np.eye(3, dtype=np.float32) * axis_len
    for i in range(3):
        end = origin + R @ axes[:, i]
        ax.plot([origin[0], end[0]], [origin[1], end[1]], [origin[2], end[2]], color=colors[i], linewidth=2)

def get_video_paths(dataset_dir):
    paths = {}
    for key in CAM_KEYS:
        # videos/{video_key}/chunk-000/file-000.mp4
        glob_path = os.path.join(dataset_dir, "videos", key, "chunk-*", "file-*.mp4")
        matches = sorted(glob.glob(glob_path))
        if not matches:
            raise FileNotFoundError(f"No video files found for {key} under {glob_path}")
        if len(matches) > 1:
            # For now, assume single file per key; extend if needed.
            pass
        paths[key] = matches[0]
    return paths


def open_caps(video_paths):
    caps = {}
    for key, path in video_paths.items():
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        caps[key] = cap
    return caps


def read_frame_all(caps):
    frames = {}
    for key, cap in caps.items():
        ok, frame = cap.read()
        if not ok:
            return None
        frames[key] = frame
    return frames


def resize_tile(frame, target_h, target_w):
    if frame.shape[0] == target_h and frame.shape[1] == target_w:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def make_single(frames, tile_h, tile_w):
    return resize_tile(frames[CAM_KEYS[0]], tile_h, tile_w)


def draw_trajectory_panel_3d(
    panel_h,
    panel_w,
    p1_xyz,
    p2_xyz,
    t_idx,
    view_elev=-90,
    view_azim=90,
    title="Action trajectory (x,y,z)",
    axis_labels=("x", "y", "z"),
    coord_map=None,
    pose_p1=None,
    pose_p2=None,
):
    if mpl is None:
        raise RuntimeError("matplotlib is required for true 3D rendering. Install with: python3 -m pip install matplotlib")
    # Orient to endoscope view: +X right, +Y up, +Z into scene.
    p1_plot = p1_xyz
    p2_plot = p2_xyz
    if coord_map == "z_right":
        # Map so +Z becomes +X (to the right), +Y stays up, +X goes into depth.
        p1_plot = np.stack([p1_xyz[:, 2], p1_xyz[:, 1], p1_xyz[:, 0]], axis=1)
        p2_plot = np.stack([p2_xyz[:, 2], p2_xyz[:, 1], p2_xyz[:, 0]], axis=1)
    fig_w = panel_w / 100.0
    fig_h = panel_h / 100.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=view_elev, azim=view_azim)
    ax.set_facecolor((0, 0, 0))
    fig.patch.set_facecolor((0, 0, 0))

    # Plot full trajectory faintly, highlight up-to-current more strongly
    ax.plot(p1_plot[:, 0], p1_plot[:, 1], p1_plot[:, 2], color=(0, 1, 1, 0.2), linewidth=1)
    ax.plot(p2_plot[:, 0], p2_plot[:, 1], p2_plot[:, 2], color=(0, 1, 0, 0.2), linewidth=1)
    ax.plot(p1_plot[: t_idx + 1, 0], p1_plot[: t_idx + 1, 1], p1_plot[: t_idx + 1, 2], color=(0, 1, 1, 1.0), linewidth=2)
    ax.plot(p2_plot[: t_idx + 1, 0], p2_plot[: t_idx + 1, 1], p2_plot[: t_idx + 1, 2], color=(0, 1, 0, 1.0), linewidth=2)
    ax.scatter(p1_plot[t_idx, 0], p1_plot[t_idx, 1], p1_plot[t_idx, 2], color=(0, 1, 1, 1), s=20)
    ax.scatter(p2_plot[t_idx, 0], p2_plot[t_idx, 1], p2_plot[t_idx, 2], color=(0, 1, 0, 1), s=20)

    ax.set_title(title, color=(0.9, 0.9, 0.9), fontsize=10)
    ax.set_xlabel(axis_labels[0], color=(0.8, 0.8, 0.8))
    ax.set_ylabel(axis_labels[1], color=(0.8, 0.8, 0.8))
    ax.set_zlabel(axis_labels[2], color=(0.8, 0.8, 0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.tick_params(colors=(0.8, 0.8, 0.8))

    # Equal-ish aspect ratio
    all_xyz = np.vstack([p1_plot, p2_plot])
    mins = all_xyz.min(axis=0)
    maxs = all_xyz.max(axis=0)
    ranges = np.maximum(maxs - mins, 1e-6)
    centers = (maxs + mins) / 2.0
    max_range = np.max(ranges)
    ax.set_xlim(centers[0] - max_range / 2, centers[0] + max_range / 2)
    ax.set_ylim(centers[1] - max_range / 2, centers[1] + max_range / 2)
    ax.set_zlim(centers[2] - max_range / 2, centers[2] + max_range / 2)

    # Draw pose frames if provided
    axis_len = 0.1 * max_range
    if pose_p1 is not None:
        draw_pose_frame(ax, pose_p1[0], pose_p1[1], axis_len)
    if pose_p2 is not None:
        draw_pose_frame(ax, pose_p2[0], pose_p2[1], axis_len)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    try:
        buf = fig.canvas.buffer_rgba()
        img_rgba = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        img = img_rgba[:, :, :3].copy()
    except Exception:
        # Fallback for older matplotlib backends
        buf = fig.canvas.tostring_argb()
        img_argb = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        img = img_argb[:, :, 1:4].copy()
    plt.close(fig)
    if img.shape[0] != panel_h or img.shape[1] != panel_w:
        img = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/workspace/grasp_only", help="Dataset root directory")
    ap.add_argument("--episode-index", type=int, default=0, help="Episode index to visualize")
    ap.add_argument("--output", default="/workspace/video.mp4", help="Output mp4 path")
    ap.add_argument("--max-frames", type=int, default=None, help="Optional cap on frames")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride for visualization")
    ap.add_argument(
        "--pose-source",
        choices=["action", "state"],
        default="action",
        help="Source for pose frame (action setpoints or observation.state)",
    )
    args = ap.parse_args()

    info = load_info(args.dataset)
    fps = info.get("fps", 30)

    cols = ["episode_index", "action"]
    if args.pose_source == "state":
        cols.append("observation.state")
    if "frame_index" in info.get("features", {}):
        cols.append("frame_index")
    if "index" in info.get("features", {}):
        cols.append("index")

    table = load_table(args.dataset, columns=cols)

    ep = table["episode_index"].to_numpy()
    action = to_numpy_action(table["action"])
    if args.pose_source == "state":
        pose_src = to_numpy_action(table["observation.state"])
    else:
        pose_src = action

    if "index" in table.column_names:
        idx = table["index"].to_numpy()
    else:
        idx = np.arange(len(ep), dtype=np.int64)

    # Episode selection
    mask = ep == args.episode_index
    if not np.any(mask):
        raise ValueError(f"Episode {args.episode_index} not found in dataset")

    ep_idx = idx[mask]
    ep_action = action[mask]
    ep_pose = pose_src[mask]

    # Apply stride
    if args.stride > 1:
        ep_idx = ep_idx[::args.stride]
        ep_action = ep_action[::args.stride]
        ep_pose = ep_pose[::args.stride]

    if args.max_frames is not None:
        ep_idx = ep_idx[: args.max_frames]
        ep_action = ep_action[: args.max_frames]
        ep_pose = ep_pose[: args.max_frames]

    # Prepare trajectory (use x,y,z from both arms)
    p1_xyz = ep_action[:, 0:3]
    p2_xyz = ep_action[:, 8:11]
    p1_pose_pos = ep_pose[:, 0:3]
    p1_pose_quat = ep_pose[:, 3:7]
    p2_pose_pos = ep_pose[:, 8:11]
    p2_pose_quat = ep_pose[:, 11:15]

    video_paths = get_video_paths(args.dataset)
    caps = open_caps(video_paths)

    # Seek to first frame index (assumes video frames are ordered by global index)
    start_idx = int(ep_idx[0])
    for cap in caps.values():
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    # Determine tile size (use endoscope left shape from a sample frame)
    sample_frames = read_frame_all(caps)
    if sample_frames is None:
        raise RuntimeError("Failed to read initial frames")

    # Rewind back one frame because we consumed it
    for cap in caps.values():
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    tile_h, tile_w = sample_frames[CAM_KEYS[0]].shape[:2]
    grid_h, grid_w = tile_h, tile_w
    panel_w = 500
    out_h = grid_h
    out_w = grid_w + panel_w * 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps / args.stride, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at {args.output}")

    desired = set(int(i) for i in ep_idx)
    end_idx = int(ep_idx[-1])

    t_ptr = 0
    current_idx = start_idx
    while current_idx <= end_idx:
        frames = read_frame_all(caps)
        if frames is None:
            break

        if current_idx in desired:
            frame = make_single(frames, tile_h, tile_w)
            pose_p1 = (p1_pose_pos[t_ptr], p1_pose_quat[t_ptr])
            pose_p2 = (p2_pose_pos[t_ptr], p2_pose_quat[t_ptr])
            panel_a = draw_trajectory_panel_3d(
                out_h,
                panel_w,
                p1_xyz,
                p2_xyz,
                t_ptr,
                view_elev=-90,
                view_azim=90,
                title="Trajectory (x,y,z)",
                axis_labels=("x", "y", "z"),
                coord_map=None,
                pose_p1=pose_p1,
                pose_p2=pose_p2,
            )
            panel_b = draw_trajectory_panel_3d(
                out_h,
                panel_w,
                p1_xyz,
                p2_xyz,
                t_ptr,
                view_elev=-90,
                view_azim=90,
                title="Trajectory (z right)",
                axis_labels=("z", "y", "x"),
                coord_map="z_right",
                pose_p1=pose_p1,
                pose_p2=pose_p2,
            )
            panel = np.concatenate([panel_a, panel_b], axis=1)
            composed = np.concatenate([frame, panel], axis=1)
            # Overlay info text
            cv2.putText(composed, f"Episode {args.episode_index}  Frame {t_ptr+1}/{len(ep_idx)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(composed)
            t_ptr += 1
            if t_ptr >= len(ep_idx):
                break
        current_idx += 1

    writer.release()
    for cap in caps.values():
        cap.release()

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
