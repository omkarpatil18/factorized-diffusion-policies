import argparse
import time 
import h5py
import numpy as np
import cv2
import os
from pathlib import Path

DATA_DIR = Path.home() / "datasets" / "compositional_robotics" / "m3l"

def show_tactile(tactile: np.ndarray, size=(480, 480), max_shear=0.05, max_pressure=0.1, name='tactile'):
    """
    Visualize a single 3-channel tactile map (3, H, W) where channels are [sx, sy, p].
    Returns the generated image.
    """
    assert tactile.ndim == 3 and tactile.shape[0] == 3, f"Expected (3,H,W), got {tactile.shape}"
    ny, nx = tactile.shape[1], tactile.shape[2]

    loc_x = np.linspace(0, size[1], nx)
    loc_y = np.linspace(size[0], 0, ny)

    img = np.zeros((size[0], size[1], 3), dtype=np.float32)

    for i in range(nx):
        for j in range(ny):
            dir_x = np.clip(tactile[0, j, i] / max_shear, -1, 1) * 20
            dir_y = np.clip(tactile[1, j, i] / max_shear, -1, 1) * 20

            color = float(np.clip(tactile[2, j, i] / max_pressure, 0, 1))
            r = color
            g = 1.0 - color

            cv2.arrowedLine(
                img,
                (int(loc_x[i]), int(loc_y[j])),
                (int(loc_x[i] + dir_x), int(loc_y[j] - dir_y)),
                (0.0, g, r),
                2,
                tipLength=0.5,
            )

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def list_stats(h5: h5py.File):
    traj_keys = sorted([k for k in h5.keys() if k.startswith('traj_')])
    print(f"Found {len(traj_keys)} trajectories")
    for k in traj_keys:
        g = h5[k]
        imgs = g.get('images')
        tact_l = g.get('tactile_left')
        tact_r = g.get('tactile_right')
        acts = g.get('actions')
        qpos = g.get('qpos')
        steps = int(g.attrs.get('steps', -1))
        seed = int(g.attrs.get('seed', -1))
        print(
            f"- {k}: seed={seed} steps={steps}"
            f" images={None if imgs is None else imgs.shape}"
            f" tactile_left={None if tact_l is None else tact_l.shape}"
            f" tactile_right={None if tact_r is None else tact_r.shape}"
            f" actions={None if acts is None else acts.shape}"
            f" qpos={None if qpos is None else qpos.shape}"
        )


def play_traj(h5: h5py.File, traj_key: str, fps: int = 15, highres: bool = False, scale: int = 4):
    assert traj_key in h5, f"Trajectory {traj_key} not found"
    g = h5[traj_key]
    # Use standard images stream; fallback to any available if missing
    imgs = g.get('images')
    if imgs is None:
        for k in ('images_highres', 'highres_images', 'rgb_highres'):
            if k in g:
                imgs = g[k]
                break
    tact_l = g.get('tactile_left')
    tact_r = g.get('tactile_right')
    acts = g.get('actions')
    qpos = g.get('qpos')

    n = 0
    if imgs is not None:
        n = max(n, imgs.shape[0])
    if tact_l is not None:
        n = max(n, tact_l.shape[0])
    if tact_r is not None:
        n = max(n, tact_r.shape[0])
    if acts is not None:
        n = max(n, acts.shape[0])
    if qpos is not None:
        n = max(n, qpos.shape[0])

    delay = max(1, int(1000 / max(1, fps)))

    for t in range(n):
        time.sleep(0.1)
        if imgs is not None and t < imgs.shape[0]:
            frame = imgs[t]
            if frame.dtype != np.uint8:
                # Scale floats in [0,1] to [0,255]
                if np.issubdtype(frame.dtype, np.floating) and frame.max() <= 1.5:
                    frame = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
                else:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
            if highres and isinstance(scale, int) and scale > 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            cv2.imshow('image', frame[:, :, ::-1])

        if tact_l is not None and t < tact_l.shape[0]:
            tl = tact_l[t]
            cv2.imshow('tactile_left', show_tactile(tl))
        if tact_r is not None and t < tact_r.shape[0]:
            tr = tact_r[t]
            cv2.imshow('tactile_right', show_tactile(tr))

        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            # pause toggle
            while True:
                k2 = cv2.waitKey(50) & 0xFF
                if k2 in (ord('q'), ord(' ')):
                    if k2 == ord('q'):
                        return
                    break

    cv2.destroyAllWindows()


def export_first_frames(h5: h5py.File, out_dir: str, num_frames: int = 10):
    os.makedirs(out_dir, exist_ok=True)
    traj_keys = sorted([k for k in h5.keys() if k.startswith('traj_')])
    for k in traj_keys:
        g = h5[k]
        imgs = g.get('images')
        if imgs is None:
            continue
        n = min(num_frames, imgs.shape[0])
        for t in range(n):
            img = imgs[t]
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, f"{k}_frame_{t:04d}.png"), img[:, :, ::-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser("Show / inspect collected HDF5 rollouts")
    parser.add_argument('--h5', type=str, default=str(DATA_DIR / "block_rotate.h5"), help='Path to the HDF5 file')
    parser.add_argument('--list', action='store_true', help='List trajectories and shapes')
    parser.add_argument('--traj', type=str, default=None, help="Trajectory key to play, e.g. 'traj_00000' (omit to play first)")
    parser.add_argument('--play', action='store_true', help='Play trajectory with OpenCV imshow')
    parser.add_argument('--fps', type=int, default=15, help='Playback FPS')
    parser.add_argument('--export_dir', type=str, default=None, help='Export first frames as PNGs to this directory')
    parser.add_argument('--export_frames', type=int, default=10, help='Number of frames to export when exporting')
    parser.add_argument('--num', type=int, default=10, help='Number of trajectories to play (from the start)')
    parser.add_argument('--highres', action='store_true', help='Upscale display for larger on-screen view')
    parser.add_argument('--scale', type=int, default=4, help='Upscale factor when --highres is set')

    args = parser.parse_args()

    with h5py.File(args.h5, 'r') as h5:
        if args.list or (not args.play and args.export_dir is None):
            list_stats(h5)

        if args.export_dir:
            export_first_frames(h5, args.export_dir, args.export_frames)
            print(f"Exported frames to {args.export_dir}")

        if args.play:
            traj_keys = sorted([k for k in h5.keys() if k.startswith('traj_')])
            if not traj_keys:
                print('No trajectories found to play')
            else:
                # Decide which keys to play
                keys_to_play = [args.traj] if args.traj is not None else traj_keys[: max(1, args.num)]
                for i, key in enumerate(keys_to_play):
                    print(f"Playing {key} at {args.fps} FPS. Press space to pause, q to quit. ({i+1}/{len(keys_to_play)})")
                    play_traj(h5, key, args.fps, highres=args.highres, scale=args.scale)
