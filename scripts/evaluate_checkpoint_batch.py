"""Run an explicit checkpoint-pair plan with one shared inference process and CPU simulation workers."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--plan', type=Path, required=True)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--gpu', default='1')
  parser.add_argument('--bank', type=Path, required=True)
  parser.add_argument('--check-frames', type=int)
  parser.add_argument('--simulation-batch-size', type=int, default=128)
  args = parser.parse_args()
  if args.simulation_batch_size <= 0:
    parser.error('--simulation-batch-size must be positive')
  if args.check_frames is not None and args.check_frames <= 0:
    parser.error('--check-frames must be positive')
  plan = json.loads(args.plan.read_text())
  if ',' in args.gpu and not plan.get('device_groups'):
    parser.error('A multi-GPU batch requires explicit device_groups in the plan')
  os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
  os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
  import tensorflow as tf
  tf.config.set_visible_devices([], 'GPU')
  from slippi_ai import batched_evaluation, checkpoint_league as league, eval_lib
  from scripts import checkpoint_league as runner

  inference_seed = plan.get('inference_seed', 53000)
  bank = args.bank.resolve()
  native = Path(os.environ['MSL_CORE_LIBRARY'])
  native_hash = league.file_hash(native)
  args.output.mkdir(parents=True, exist_ok=True)
  configs, ids, summaries = [], [], []
  checkpoint_refs = {}
  with league.connect(bank/'league.sqlite3') as db:
    for pair in plan['pairs']:
      protocol = pair.get('protocol', plan.get('protocol'))
      schedule_gpus = pair.get('schedule_gpus', plan.get('schedule_gpus', '0,1')).split(',')
      schedule_seed = pair.get('seed', plan.get('seed'))
      if protocol is None or schedule_seed is None:
        raise ValueError('Every pair needs a protocol and seed')
      if len(set(schedule_gpus)) != len(schedule_gpus) or any(not gpu.isdigit() for gpu in schedule_gpus):
        raise ValueError('schedule_gpus must contain distinct GPU indices')
      if pair['games'] <= 0 or pair['games'] % (2 * len(schedule_gpus)):
        raise ValueError('Pair games must be positive and divisible by twice the schedule GPU count')
      games_per_shard = pair['games'] // len(schedule_gpus)
      inner_batch_size = min(games_per_shard, args.simulation_batch_size)
      if games_per_shard % inner_batch_size:
        raise ValueError('Games per shard must be divisible by the simulation batch size')
      if native_hash != protocol['native_sha256']:
        raise ValueError('Native library differs from the saved evaluation protocol')
      config = dict(protocol, path_a=pair['a'], path_b=pair['b'],
                    label_a=pair['label_a'], label_b=pair['label_b'],
                    shards=[dict(gpu=gpu, seed=schedule_seed + i * 10000, games=games_per_shard)
                            for i, gpu in enumerate(schedule_gpus)])
      if args.check_frames is None:
        ns = argparse.Namespace(model_a=pair['a'], model_b=pair['b'], label_a=pair['label_a'],
            label_b=pair['label_b'],step_a=pair['step_a'],step_b=pair['step_b'],gpus=','.join(schedule_gpus),
            games=pair['games'], num_envs=games_per_shard, inner_batch_size=inner_batch_size,
            inactivity_frames=protocol.get('inactivity_frames', 0),
            tail_fraction=protocol.get('tail_fraction', 0),
            library=str(native), seed=schedule_seed, rating_pool=protocol.get('rating_pool', ''),
            team_pool=None, expected_profile=pair.get('profile', plan.get('profile')),
            **{k:protocol[k] for k in ('characters','stages','max_game_frames','agent_name',
                                      'name_pool','trained_names','name_allowlist')})
        run_id = runner.prepare(db, bank, ns, team_pool=protocol['team_pool'])
        if run_id in ids:
          raise ValueError('The plan schedules the same run twice')
        row = db.execute('SELECT * FROM runs WHERE id=?',(run_id,)).fetchone()
        if row['status']=='complete':
          summaries.append(json.loads(row['summary']))
          continue
        config=json.loads(row['config'])
        config['execution']=dict(mode='shared_inference_checkpoint_vmap',gpu=args.gpu,
                                 device_groups=plan.get('device_groups'),
                                 inference_seed=inference_seed,simulation_batch_size=args.simulation_batch_size,
                                 inference_processes=1, compact=False)
        with db:
          db.execute('UPDATE runs SET config=?,status=? WHERE id=?',
                     (json.dumps(config),'running',run_id))
        ids.append(run_id)
      configs.append(config)
      for side in ('a', 'b'):
        checkpoint_refs[pair[side]] = config[f'path_{side}']
    if not configs:
      (args.output/'results.json').write_text(json.dumps(summaries,indent=2)+'\n')
      print('All comparisons already complete',flush=True)
      return
    paths = dict.fromkeys(path for c in configs for path in (c['path_a'],c['path_b']))
    states = {path:eval_lib.load_state(path=path) for path in paths}
    # Bind the model and native hashes before sampling; never import a moving checkpoint.
    hashes={path:league.file_hash(path) for path in states}
    print(json.dumps(dict(event='batch_start',pid=os.getpid(),pairings=len(configs),
        games=sum(s['games'] for c in configs for s in c['shards']),models=hashes)),flush=True)
    groups = plan.get('device_groups')
    if groups is not None:
      if isinstance(groups, dict):
        groups = [dict(device=device, paths=paths) for device, paths in groups.items()]
      # League registration can resolve a relative path or reuse the path for
      # a checkpoint whose content is already registered.
      groups = [dict(group, paths=[checkpoint_refs[path] for path in group['paths']
                                  if path in checkpoint_refs]) for group in groups]
      groups = [group for group in groups if group['paths']]
    with tempfile.NamedTemporaryFile(mode='w', dir=args.output, prefix='games-',
                                     suffix='.jsonl', delete=False) as games:
      Path(games.name).with_suffix('.plan.json').write_text(json.dumps(
          dict(configs=configs, run_ids=ids, models=hashes, device_groups=groups), indent=2)+'\n')
      def retain_game(record):
        games.write(json.dumps(record)+'\n')
        games.flush()
      results, health = batched_evaluation.evaluate(configs,states,max_steps=args.check_frames,
          simulation_batch_size=args.simulation_batch_size, seed=inference_seed,
          device_groups=groups, compact=False, on_game=retain_game,
          progress=lambda x:print(json.dumps(x),flush=True))
    (args.output/'health.json').write_text(json.dumps(health,indent=2)+'\n')
    if args.check_frames is not None:
      print(json.dumps(health),flush=True)
      return
    if not health['complete']:
      raise RuntimeError('Batch ended before every scheduled game was recorded')
    if any(league.file_hash(path) != digest for path, digest in hashes.items()):
      raise ValueError('Checkpoint content changed during evaluation')
    for run_id,config,shards in zip(ids,configs,results):
      if runner.source_hash(Path(config['sim_root'])) != config['source_sha256']:
        raise ValueError('Evaluation source changed during execution')
      folder=bank/'runs'/run_id;folder.mkdir(parents=True,exist_ok=True)
      (folder/'config.json').write_text(json.dumps(config,indent=2)+'\n')
      for i,result in enumerate(shards):
        (folder/f'shard_{i}.json').write_text(json.dumps(result)+'\n')
      summary=league.finish_run(db,run_id,shards)
      (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
      summaries.append(summary)
    (args.output/'results.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
  main()
