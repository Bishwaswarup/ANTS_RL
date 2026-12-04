#!/usr/bin/env python
"""Figure 1 of the paper: one held-out maze with nest, food, ant and its
field of view, plus the three observation channels the ant receives.

    python scripts/figure_env.py            # -> paper/figures/env.pdf / env.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from ants_rl.env import AntMazeEnv  # noqa: E402
from ants_rl.evaluation import heldout_episodes  # noqa: E402
from ants_rl.maze import ACTION_DELTAS, FREE  # noqa: E402
from ants_rl.viz import Rollout, draw_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offset", type=int, default=3, help="which held-out maze")
    ap.add_argument("--steps", type=int, default=6, help="steps along the shortest path before the snapshot")
    ap.add_argument("--out", default="paper/figures/env")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})

    env = AntMazeEnv()
    spec = heldout_episodes(args.offset + 1)[args.offset]
    env.reset(options={"maze_seed": spec[0], "placement_seed": spec[1]})
    path = [env.agent_pos]
    for _ in range(args.steps):  # walk a few steps along the shortest path
        x, y = env.agent_pos
        for a, (dx, dy) in enumerate(ACTION_DELTAS):
            nx, ny = x + dx, y + dy
            if env.grid[nx, ny] == FREE and env.dist_to_food[nx, ny] == env.dist_to_food[x, y] - 1:
                obs, *_ = env.step(a)
                path.append(env.agent_pos)
                break
    obs = env._get_obs()
    ro = Rollout(env.grid, env.nest_pos, env.food_pos, env.obs_window, env.optimal_steps,
                 paths=[path], success=[False])
    maze_img = draw_frame(ro, len(path) - 1, cell=24)

    fig = plt.figure(figsize=(7.0, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.2, 1, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    ax.imshow(maze_img)
    ax.set_title("maze (ant's view tinted blue)", fontsize=8)
    ax.axis("off")
    for k, name in enumerate(["wall", "food", "nest"]):
        a = fig.add_subplot(gs[k + 1])
        a.imshow(obs[k].T, cmap="Greys", vmin=0, vmax=1)  # obs is [x, y]; imshow wants [row=y, col=x]
        c = obs.shape[1] // 2
        a.add_patch(plt.Rectangle((c - 0.5, c - 0.5), 1, 1, fill=False, ec="#d21e3c", lw=1.5))
        a.set_title(f"channel {k}: {name}", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{args.out}.pdf", bbox_inches="tight")
    fig.savefig(f"{args.out}.png", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.pdf/.png (maze {spec[0]}, food in view: {bool(obs[1].any())})")


if __name__ == "__main__":
    main()
