#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ICP point cloud alignment + incremental merge, with convergence plots saved to a folder.

Usage:
  python icp_merge.py --input_dir ./3D_DATA --output ./merge.asc --plot_dir ./icp_plots --plot

Assumptions:
- Each file in input_dir is a whitespace-delimited text point cloud (at least 3 columns: x y z).
- The script aligns each subsequent cloud to the current merged cloud using ICP, then concatenates.

Author: Mingxin Yang, 2501112190
"""

from __future__ import annotations

import os
import argparse
import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from sklearn.neighbors import KDTree

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# ----------------------------
# Logging / Reproducibility
# ----------------------------

def setup_logger(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)


# ----------------------------
# IO
# ----------------------------

def list_pointcloud_files(input_dir: str) -> List[str]:
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    files = []
    for name in sorted(os.listdir(input_dir)):
        path = os.path.join(input_dir, name)
        if os.path.isfile(path):
            files.append(path)

    if not files:
        raise FileNotFoundError(f"No files found in: {input_dir}")
    return files


def load_point_cloud(path: str) -> np.ndarray:
    """
    Load a whitespace-delimited point cloud file.
    If there are extra columns, only the first 3 columns are used (XYZ).
    """
    pts = np.loadtxt(path, delimiter=" ")
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[1] < 3:
        raise ValueError(f"Point cloud must have at least 3 columns (XYZ). Got {pts.shape} in {path}")
    return pts[:, :3].astype(np.float64, copy=False)


# ----------------------------
# Rigid transform (SVD)
# ----------------------------

def best_fit_transform(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute least-squares rigid transform that maps A -> B.

    Returns:
      R (3x3), t (3,)
    such that:
      B ~= (R @ A.T).T + t
    """
    if A.shape != B.shape:
        raise ValueError(f"A and B must have the same shape. Got {A.shape} vs {B.shape}")

    m = A.shape[1]
    if m != 3:
        raise ValueError(f"Only 3D supported. Got m={m}")

    mean_A = np.mean(A, axis=0)
    mean_B = np.mean(B, axis=0)
    AA = A - mean_A
    BB = B - mean_B

    # Standard formulation for mapping A -> B
    H = AA.T @ BB
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Reflection fix
    if np.linalg.det(R) < 0:
        Vt[m - 1, :] *= -1
        R = Vt.T @ U.T

    t = mean_B - R @ mean_A
    return R, t


# ----------------------------
# ICP
# ----------------------------

@dataclass
class ICPResult:
    aligned_src: np.ndarray
    R_total: np.ndarray
    t_total: np.ndarray
    errors: List[float]


def save_error_plot(errors: List[float], plot_path: str, title: str = "ICP Convergence") -> None:
    if plt is None:
        logging.warning("matplotlib not available; skip saving plot: %s", plot_path)
        return
    if not errors:
        logging.warning("No errors to plot; skip saving plot: %s", plot_path)
        return

    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)

    plt.figure()
    plt.plot(range(len(errors)), errors)
    plt.xlabel("Iteration")
    plt.ylabel("Mean Error")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()


def icp(
    src: np.ndarray,
    dst: np.ndarray,
    max_iterations: int = 100,
    tolerance: float = 1e-4,
    control_point_cnt: int = 5000,
    sample_multiplier: int = 5,
    distance_threshold: float = 1.0,
    plot_path: Optional[str] = None,
    plot_title: Optional[str] = None,
) -> ICPResult:
    """
    Align src -> dst using ICP with random sampling + nearest neighbors.

    Args:
      src, dst: Nx3 arrays
      control_point_cnt: number of control correspondences per iter
      sample_multiplier: sample this many times control_point_cnt from src per iter
      distance_threshold: keep correspondences with nn distance <= threshold
      plot_path: if not None, save convergence curve to this path

    Returns:
      ICPResult including aligned_src and accumulated (R_total, t_total).
    """
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 3 or dst.shape[1] != 3:
        raise ValueError("src and dst must be Nx3 arrays.")

    n_src = src.shape[0]
    control_point_cnt = min(control_point_cnt, n_src)
    sample_size = min(sample_multiplier * control_point_cnt, n_src)

    kdtree = KDTree(dst)

    cur_src = src.copy()

    # accumulate transforms: x' = R_total x + t_total
    R_total = np.eye(3)
    t_total = np.zeros(3)

    prev_error = np.inf
    errors: List[float] = []

    for it in range(max_iterations):
        # Sample points from current src
        indices = np.random.choice(n_src, sample_size, replace=False)
        sample_points = cur_src[indices]

        # Nearest neighbors in dst
        dis, idx = kdtree.query(sample_points, k=1)
        dis = dis.reshape(-1)
        idx = idx.reshape(-1)

        # Filter by distance threshold
        mask = dis <= distance_threshold
        if not np.any(mask):
            logging.warning("ICP iter=%d: no correspondences under threshold=%.3f; stop.", it, distance_threshold)
            break

        valid_dis = dis[mask]
        valid_src = sample_points[mask]
        valid_dst = dst[idx[mask]]

        # Take closest control_point_cnt pairs (more stable)
        order = np.argsort(valid_dis)
        take = order[: min(control_point_cnt, order.size)]
        control_src = valid_src[take]
        control_dst = valid_dst[take]
        distances = valid_dis[take]

        # Estimate transform and apply
        R, t = best_fit_transform(control_src, control_dst)
        cur_src = (R @ cur_src.T).T + t

        # Accumulate
        R_total = R @ R_total
        t_total = R @ t_total + t

        mean_error = float(np.mean(distances))
        errors.append(mean_error)

        logging.info("ICP iter=%d | mean_error=%.6f | pairs=%d", it, mean_error, len(distances))

        if abs(prev_error - mean_error) < tolerance:
            logging.info("Converged at iter=%d: |Δerr| < %.2e", it, tolerance)
            break
        prev_error = mean_error

    # Save plot if requested
    if plot_path is not None:
        title = plot_title or f"ICP Convergence (final_err={errors[-1]:.6f}, iters={len(errors)})" if errors else "ICP"
        save_error_plot(errors, plot_path, title=title)

    return ICPResult(aligned_src=cur_src, R_total=R_total, t_total=t_total, errors=errors)


# ----------------------------
# Merge pipeline
# ----------------------------

def merge_point_clouds(
    clouds: List[np.ndarray],
    max_iterations: int,
    tolerance: float,
    control_points: int,
    distance_threshold: float,
    plot: bool,
    plot_dir: str,
) -> np.ndarray:
    if not clouds:
        raise ValueError("Empty point cloud list.")

    merged = clouds[0]
    logging.info("Start merged cloud: %d points", merged.shape[0])

    if plot:
        os.makedirs(plot_dir, exist_ok=True)

    for i in range(1, len(clouds)):
        logging.info("Align cloud %d/%d: src=%d points -> dst(merged)=%d points",
                     i + 1, len(clouds), clouds[i].shape[0], merged.shape[0])

        plot_path = None
        plot_title = None
        if plot:
            plot_path = os.path.join(plot_dir, f"icp_cloud_{i}_to_merged.png")
            plot_title = f"Cloud {i} -> merged"

        res = icp(
            src=clouds[i],
            dst=merged,
            max_iterations=max_iterations,
            tolerance=tolerance,
            control_point_cnt=control_points,
            distance_threshold=distance_threshold,
            plot_path=plot_path,
            plot_title=plot_title,
        )

        merged = np.concatenate([merged, res.aligned_src], axis=0)
        logging.info("Merged cloud size: %d points", merged.shape[0])

    return merged


# ----------------------------
# CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICP merge point clouds from a folder (save convergence plots).")
    p.add_argument("--input_dir", type=str, default="./3D_DATA", help="Folder containing point cloud files.")
    p.add_argument("--output", type=str, default="./merge.asc", help="Output merged point cloud path.")
    p.add_argument("--plot_dir", type=str, default="./icp_plots", help="Directory to save ICP plots.")
    p.add_argument("--plot", action="store_true", help="Save ICP convergence plots for each alignment.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    p.add_argument("--max_iterations", type=int, default=100, help="ICP max iterations.")
    p.add_argument("--tolerance", type=float, default=1e-4, help="ICP convergence tolerance.")
    p.add_argument("--control_points", type=int, default=5000, help="Number of control points per iteration.")
    p.add_argument("--dist_thresh", type=float, default=1.0, help="Distance threshold for correspondences.")
    p.add_argument("--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.verbose)
    set_seed(args.seed)

    files = list_pointcloud_files(args.input_dir)
    logging.info("Found %d point cloud files in %s", len(files), args.input_dir)
    for f in files:
        logging.debug(" - %s", f)

    clouds = [load_point_cloud(f) for f in files]
    for i, c in enumerate(clouds):
        logging.info("Loaded cloud %d: shape=%s", i + 1, c.shape)

    merged = merge_point_clouds(
        clouds=clouds,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        control_points=args.control_points,
        distance_threshold=args.dist_thresh,
        plot=args.plot,
        plot_dir=args.plot_dir,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savetxt(args.output, merged, fmt="%.6f", delimiter=" ")
    logging.info("Saved merged point cloud to: %s (points=%d)", args.output, merged.shape[0])

    if args.plot:
        logging.info("Saved ICP plots to folder: %s", args.plot_dir)


if __name__ == "__main__":
    main()
