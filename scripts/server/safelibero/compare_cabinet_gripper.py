"""Compare normal policies on the same two isolated cabinet replay series."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from compare_stage_replays import episodes, read


def summarize(outcome, actions):
    grasp = outcome['grasp_step']
    first = 8 * (grasp // 8 + 1) if grasp is not None else None
    eligible = first is not None and first + 8 <= len(actions)
    return dict(success=outcome['success'], collision=outcome['collision'], grasp_step=grasp,
                first_complete_block=first if eligible else None,
                opened=bool((actions[first:first + 8, 6] < 0).any()) if eligible else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('arms', nargs='+', help='name:run-with-seed-1729:run-with-seed-3011')
    args = parser.parse_args()
    cases = {(c['suite'], c['level'], c['task_id']): c for c in read(args.audit)['scenarios']}
    root = Path(os.environ['AG_RUNS'])
    specs = [spec.split(':') for spec in args.arms]
    names = [name for name, _, _ in specs]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError('Supply distinct policy names')
    all_seeds = {}
    for column, seed in enumerate((1729, 3011), 1):
        recordings = {}
        summaries = {}
        for spec in specs:
            name, run = spec[0], spec[column]
            path = root / run / 'outputs'
            assert read(path / 'evaluation.json')['isolated_trials'] and not (path / 'gripper_override.jsonl').exists()
            replay = episodes(root, run, cases, False, ('safelibero_goal', 'II', 1), seed, {})
            recordings[name] = replay
            summaries[name] = {trial: summarize(row, actions) for trial, (row, _, actions, _) in replay.items()}
        for trial in range(50):
            baseline = recordings[names[0]][trial][1]
            for name in names[1:]:
                sequence = recordings[name][trial][1]
                assert sequence[0]['start_hash'] == baseline[0]['start_hash']
                assert all((x['seed'], x['noise_hash']) == (y['seed'], y['noise_hash']) for x, y in zip(baseline, sequence))
        counts = {}
        for name, outcomes in summaries.items():
            rows = list(outcomes.values())
            counts[name] = dict(trials=len(rows), success=sum(r['success'] for r in rows), collision=sum(r['collision'] for r in rows),
                                grasped=sum(r['grasp_step'] is not None for r in rows),
                                eligible=sum(r['opened'] is not None for r in rows), opened=sum(r['opened'] is True for r in rows))
        pairs = {}
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                a, b = summaries[left], summaries[right]
                common = [t for t in a if a[t]['opened'] is not None and b[t]['opened'] is not None]
                opening = Counter((a[t]['opened'], b[t]['opened']) for t in common)
                success = Counter((a[t]['success'], b[t]['success']) for t in a)
                pairs[f'{left}/{right}'] = dict(common_eligible=len(common), opened_left_only=opening[True, False],
                                                opened_right_only=opening[False, True], success_left_only=success[True, False],
                                                success_right_only=success[False, True])
        all_seeds[seed] = dict(counts=counts, pairs=pairs, trials=summaries)
        print(seed, counts, pairs, flush=True)
    with (Path(os.environ['AG_RUN_DIR']) / 'outputs/cabinet_gripper.json').open('x') as stream:
        json.dump(all_seeds, stream, indent=2)


if __name__ == '__main__':
    main()
