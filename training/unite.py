"""Makes one network out of several commanders, who go on sharing its weights.

    python -m training.unite --run plans1 --out training/runs/plans1_one
    python -m training.league --run one1 --kind plans --upgrade training/runs/plans1_one --shared

Separate networks each learn from their own matches only. Those that share
weights learn from everyone's, and differ in their biases (see training.net.share).
Before that the shared weights have to play like all of them: they start from
the average, and learn to give every order with the chances its commander gives it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from game.commander.features import Layout
from game.commander.orders import Job
from game.commander.plans import LAND_COLUMN, PLAN_COLUMN
from game.commander.policy import load, save

from . import journal
from .crew import Crew
from .league import League, Plan
from .learn import Recipe
from .net import Batch, MapNet, Maps, all_parameters, landing_chances, network, share, spot_chances
from .rollout import pack

OWN = 0.7  # share of the time that it learns from what its commander met itself, and not the others
HELD_BACK = 0.1  # share of the matches to see how well it does with something new


def unlike(net: MapNet, teacher: MapNet, b: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return how differently two networks choose, for each bot's order, and how far apart they think a team stands.

    What matters only for some orders counts as often as the ``teacher`` gives those.
    """
    seen, maps = Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]), Maps(*(b[name] for name in Maps._fields))
    actions, layout, plan = b["actions"], net.layout, b["actions"][:, 0, PLAN_COLUMN]
    with torch.no_grad():
        theirs = teacher.read(seen, maps, plan)
        their_spots = spot_chances(teacher, theirs, maps, actions)
    ours = net.read(seen, maps, plan)
    our_spots = spot_chances(net, ours, maps, actions)

    def apart(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return (p.exp() * (p - q)).sum(-1)

    logs = {name: theirs.outputs[..., part].log_softmax(-1) for name, part in layout.slices.items()}
    away = {name: apart(logs[name], ours.outputs[..., part].log_softmax(-1)) for name, part in layout.slices.items()}
    job, new = logs["job"].exp(), torch.where(b["may_keep"], logs["keep"][..., 0].exp(), torch.ones_like(away["keep"]))
    order = sum((job[..., [int(j) for j in layout.matters[name]]].sum(-1) if name in layout.matters else 1.0) * away[name] for name in away if name != "keep")
    watching = logs["eyes"][..., 1].exp() * their_spots[2].float()
    order = order + job[..., int(Job.GO)] * (apart(their_spots[0], our_spots[0]) + watching * apart(their_spots[1], our_spots[1]))
    (land, some), (ours_land, _) = (landing_chances(n, r, maps, actions, b["mates"]) for n, r in ((teacher, theirs), (net, ours)))
    order = order + (actions[..., LAND_COLUMN] >= 0) * some * apart(land, ours_land)
    bots = b["is_bot"].float()
    total = ((b["may_keep"].float() * away["keep"] + new * order) * bots).sum() / bots.sum()
    return total + apart(theirs.plans, ours.plans).mean() / bots.sum(1).mean(), (ours.values - theirs.values).pow(2).mean()


def _some(data: Dict[str, np.ndarray], device: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    data = {k: v for k, v in data.items() if k not in ("gain", "returns", "likely")}
    maps = {k: torch.from_numpy(v).to(device) for k, v in data.pop("maps").items()}
    return {k: torch.from_numpy(v).to(device) for k, v in data.items()}, maps


def unite(commanders: Sequence[Mapping[str, np.ndarray]], matches: Sequence[list], layout: Layout, steps: int = 3000, size: int = 512,
          rate: float = 1e-3, device: str = "cpu") -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, float]]]:
    """Return a network for each commander that shares its weights with the others, and how much each plays like it did.

    ``matches`` are traces of each, to learn from.
    """
    teachers, nets = [], []
    for w in commanders:
        teacher, net = network(layout), network(layout)
        teacher.set_weights(w)
        net.set_weights({k: np.mean([c[k] for c in commanders], axis=0) if k.endswith(".weight") else v for k, v in w.items()})
        teachers.append(teacher.to(device))
        nets.append(net.to(device))
    share(nets)
    cut = [max(1, round(HELD_BACK * len(t))) for t in matches]
    fresh = [_some(pack(list(t[:n])), device) for t, n in zip(matches, cut)]
    known = [_some(pack(list(t[n:])), device) for t, n in zip(matches, cut)]
    optimiser = torch.optim.Adam(all_parameters(nets), rate, eps=1e-5)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, rate / 30)

    def test() -> List[Tuple[float, float]]:
        out = []
        for net, teacher, (rows, maps) in zip(nets, teachers, fresh):
            with torch.no_grad():
                parts = [unlike(net, teacher, {**{k: v[i:i + size] for k, v in rows.items()}, **maps}) for i in range(0, len(rows["whole"]), size)]
            out.append(tuple(float(torch.stack(x).mean()) for x in zip(*parts)))
        return out

    before = test()
    for step in range(steps):
        optimiser.zero_grad()
        for i, (net, teacher) in enumerate(zip(nets, teachers)):
            of = i if np.random.random() < OWN else np.random.randint(len(nets))
            rows, maps = known[of]
            pick = torch.randint(len(rows["whole"]), (size,), device=device)
            order, value = unlike(net, teacher, {**{k: v[pick] for k, v in rows.items()}, **maps})
            ((order + value) / len(nets)).backward()
        torch.nn.utils.clip_grad_norm_(all_parameters(nets), 1.0)
        optimiser.step()
        slower.step()
        if step % 500 == 499:
            print(f"step {step + 1}: orders differ by {', '.join(f'{x:.3f}' for x, _ in test())}", flush=True)
    return [n.weights() for n in nets], [{"before": round(b[0], 4), "after": round(a[0], 4), "value_before": round(b[1], 4), "value_after": round(a[1], 4)} for b, a in zip(before, test())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="a league for rounds with plans, that is not running now")
    parser.add_argument("--out", type=Path, required=True, help="a new folder, to go on from with training.league --upgrade")
    parser.add_argument("--matches", type=int, default=1200, help="of theirs to learn from")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--helpers", action="store_true", help="let other computers help, see training.crew")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} is there already")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    folder = journal.RUNS / args.run
    league = League(folder, Plan(matches=args.matches), Recipe(), args.seed)
    learners, layout = league.state.learners, league.kind.layout
    if "plan" not in layout.more:
        parser.error(f"{args.run} has no commanders who make plans")
    traces: Dict[str, list] = {x.name: [] for x in learners}
    with Crew(args.workers, kind=league.state.kind, door=folder / "helpers.sock" if args.helpers else None) as crew:
        for played in crew.play(league.draw()):
            for team, player in enumerate((played.game.red, played.game.blue)):
                if team in played.traces:
                    traces[player.name].append(played.traces[team])
    united, logs = unite([load(x.file)[0] for x in learners], [traces[x.name] for x in learners], layout, args.steps, device=args.device)

    # A league like the one they are from, to take over
    state = json.loads((folder / "league.json").read_text())
    for part in ("weights", "olds"):
        (args.out / part).mkdir(parents=True)
    for old in {x["file"] for x in state["past"]}:
        shutil.copy(next(f for f in (folder / part / Path(old).name for part in ("weights", "olds")) if f.exists()), args.out / "olds")
    for learner, x, weights, log in zip(learners, state["learners"], united, logs):
        print(f"{learner.name}: orders differ by {log['after']} from its own (the average of all by {log['before']}), values by {log['value_after']} ({log['value_before']})", flush=True)
        shutil.copy(learner.file, args.out / "olds")
        mine = [i for i, p in enumerate(state["past"]) if p["of"] == learner.name]
        state["past"].insert(mine[-1] if mine else 0, {"name": f"{learner.name}-own", "file": Path(learner.file).name, "of": learner.name})
        x["file"] = f"{learner.name}-shared.npz"
        save(args.out / "weights" / x["file"], weights, {"name": learner.name, "about": load(learner.file)[1].get("about", ""), "updates": learner.updates}, layout)
    (args.out / "league.json").write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
