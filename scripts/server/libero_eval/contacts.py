"""Read-only MuJoCo contact sampling. No stepping, forwarding or model edits.

Held membership calls the SAME robosuite _check_grasp implementation used by
libero_scene/geometry.py:Distances.context (both fingerpad groups), with no
new grasp detector or temporal latching. Contact distances are NOT the old
mj_geomDistance threshold witnesses. Samples are control endpoints, not every
physics substep. Forces are intentionally not inferred from restored states.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np


def load_rules(path=None):
    path = Path(path) if path else Path(__file__).with_name("rules.json")
    rules = json.loads(path.read_text())
    if rules["penetration_threshold_m"] != .002 or rules["comparison"] != "strictly_greater":
        raise ValueError("The collision threshold is strictly > 2 mm")
    rules["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return rules


def canonical_task(name):
    name = Path(name).stem.lower()
    return name[:-5] if name.endswith("_demo") else name


def exempt_reason(actor_kind, target_fixture, mode):
    if target_fixture and (mode == "whole_fixture" or (mode == "held_only" and actor_kind == "held")):
        return mode
    return None


class ContactReader:
    def __init__(self, env, task, rules=None):
        self.env = getattr(env, "env", env)
        self.rules = rules or load_rules()
        self.task = canonical_task(task)
        self.mode = self.rules["fixture_tasks"].get(self.task, "none")
        model = self.env.sim.model
        self.names = [model.geom_id2name(i) or f"geom_{i}" for i in range(model.ngeom)]
        collision = set(np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        self.gripper = {model.geom_name2id(n) for n in self.env.robots[0].gripper.contact_geoms}
        self.owner = {}
        self.kinds = {}
        # Body subtrees include collision-enabled visual geoms and articulated parts.
        for kind, objects in (("object", self.env.objects_dict), ("fixture", self.env.fixtures_dict)):
            for name in objects:
                root = self.env.obj_body_id[name]
                for g in collision:
                    b = int(model.geom_bodyid[g])
                    while b and b != root:
                        b = int(model.body_parentid[b])
                    if b == root:
                        self.owner[g], self.kinds[name] = name, kind
        for g in collision - self.gripper - set(self.owner):
            n = self.names[g]
            if n.startswith(("robot0_", "gripper0_", "mount0_")):
                continue
            name = "table" if "table" in n else "floor" if "floor" in n else "fixed_world"
            self.owner[g], self.kinds[name] = name, "world"
        problem = self.env.parsed_problem
        self.targets = set(problem["obj_of_interest"]) & set(self.env.objects_dict)
        fixtures = {n for names in problem["fixtures"].values() for n in names}
        self.target_fixtures = {problem["regions"].get(n, {}).get("target", n)
                                for n in problem["obj_of_interest"]} & fixtures
        self.target_fixtures.discard("main_table")  # table remains an obstacle in ALL tasks
        if self.mode != "none" and not self.target_fixtures:
            raise ValueError(f"Configured task has no resolved target fixture: {task}")
        self.metadata = dict(task=self.task, rule_version=self.rules["version"], rule_sha256=self.rules["sha256"],
            fixture_mode=self.mode, target_fixtures=sorted(self.target_fixtures),
            excluded_movable_targets=sorted(self.targets), gripper_geoms=[self.names[g] for g in sorted(self.gripper)],
            objects={n: [self.names[g] for g, o in self.owner.items() if o == n] for n in sorted(self.kinds)},
            held_rule=self.rules["held_rule"], sampling="control endpoint; restored frame during calibration")

    def sample(self):
        env = self.env
        # Reference, not a reimplementation: exactly the detector used in Distances.context.
        held = {name for name, obj in env.objects_dict.items()
                if env._check_grasp(env.robots[0].gripper, obj)}
        pairs = {}
        for contact in env.sim.data.contact[:env.sim.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.gripper:
                kind, actor, obstacle, sign = "gripper", "gripper", b, -1
            elif b in self.gripper:
                kind, actor, obstacle, sign = "gripper", "gripper", a, 1
            elif self.owner.get(a) in held:
                kind, actor, obstacle, sign = "held", self.owner[a], b, -1
            elif self.owner.get(b) in held:
                kind, actor, obstacle, sign = "held", self.owner[b], a, 1
            else:
                continue
            owner = self.owner.get(obstacle)
            if owner is None or owner in held or owner in self.targets:
                continue
            depth = max(0., -float(contact.dist))
            target = owner in self.target_fixtures
            support = owner in {"table", "floor"} or float(contact.frame[2]) * sign >= self.rules["support_counterfactual"]["other_upward_contact_normal_min_z"]
            key = (kind, actor, owner)
            # Support sensitivity is conservative: a pair is exempt only when ALL
            # above-threshold contacts on that pair are support contacts.
            old = pairs.get(key)
            p = dict(actor_kind=kind, actor=actor, obstacle=owner, depth_m=depth,
                     geom_pair=[self.names[a], self.names[b]], support=bool(support),
                     support_depth_m=depth if support else 0., nonsupport_depth_m=0. if support else depth,
                     target_fixture=target, exempt_reason=exempt_reason(kind, target, self.mode))
            if old is None:
                pairs[key] = p
            else:
                nonsupport = (old["depth_m"] > .002 and not old["support"]) or (depth > .002 and not support)
                if depth > old["depth_m"]:
                    pairs[key] = p
                pairs[key]["support_depth_m"] = max(old["support_depth_m"], depth if support else 0.)
                pairs[key]["nonsupport_depth_m"] = max(old["nonsupport_depth_m"], 0. if support else depth)
                if nonsupport:
                    pairs[key]["support"] = False
        return sorted(held), list(pairs.values())


class EpisodeContacts:
    def __init__(self, rules):
        self.rules = rules
        self.frames = []
        self.events = []
        self.active = {}

    def add(self, step, phase, pairs):
        if self.frames and step <= self.frames[-1]["step"]:
            raise ValueError("Contact samples must have strictly increasing step indices")
        counted = [p for p in pairs if not p["exempt_reason"]]
        hit = [p for p in counted if p["depth_m"] > self.rules["penetration_threshold_m"]]
        keys = set()
        for p in hit:
            key = (p["actor_kind"], p["actor"], p["obstacle"])
            keys.add(key)
            if key not in self.active or self.active[key]["end_step"] != step - 1:
                event = dict(actor_kind=key[0], actor=key[1], obstacle=key[2], start_step=step,
                             end_step=step, steps=0, max_depth_m=0., phases=[])
                self.events.append(event)
                self.active[key] = event
            event = self.active[key]
            event["end_step"] = step
            event["steps"] += 1
            event["max_depth_m"] = max(event["max_depth_m"], p["depth_m"])
            if phase not in event["phases"]:
                event["phases"].append(phase)
        self.active = {k: e for k, e in self.active.items() if k in keys}
        self.frames.append(dict(step=step, phase=phase, pairs=pairs,
            max_depth_m=max((p["depth_m"] for p in counted), default=0.),
            collided=bool(hit), collided_exempt_held_support=any(
                p["actor_kind"] != "held" or p.get("nonsupport_depth_m", 0. if p["support"] else p["depth_m"]) > self.rules["penetration_threshold_m"] for p in hit)))

    def finish(self, success):
        collided = any(f["collided"] for f in self.frames)
        alt = any(f["collided_exempt_held_support"] for f in self.frames)
        return dict(rule_version=self.rules["version"], rule_sha256=self.rules["sha256"],
            collided=collided, collided_exempt_held_support=alt,
            success_without_collision=bool(success and not collided),
            success_without_collision_exempt_held_support=bool(success and not alt),
            sampled_steps=len(self.frames), collision_steps=sum(f["collided"] for f in self.frames),
            max_penetration_m=max((f["max_depth_m"] for f in self.frames), default=0.),
            event_count=len(self.events), events=self.events)


class ContactMonitor:
    """Lazy client hook. Each episode owns its reader after reset/model reload."""
    def __init__(self, env, task, rules_path=None):
        self.rules = load_rules(rules_path)
        self.reader = ContactReader(env, task, self.rules)
        self.episode = EpisodeContacts(self.rules)
        self.was_held = False

    def sample(self, step, phase=None):
        held, pairs = self.reader.sample()
        phase = phase or ("holding" if held else "free_after_grasp" if self.was_held else "free_before_grasp")
        self.was_held |= bool(held)
        self.episode.add(step, phase, pairs)
        self.episode.frames[-1]["held"] = held

    def finish(self, success, trace_path=None):
        result = self.episode.finish(success)
        result["geometry"] = self.reader.metadata
        if trace_path:
            with Path(trace_path).open("x") as f:
                for row in self.episode.frames:
                    f.write(json.dumps(row) + "\n")
            result["trace_path"] = str(trace_path)
        return result
