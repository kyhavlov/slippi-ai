"""Run or query persistent checkpoint head-to-head evaluations on local GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
import sys
import uuid

from slippi_ai import checkpoint_league as league

ROOT = Path(__file__).resolve().parents[1]
CHARACTERS = 'fox,falco,sheik,marth,cptfalcon,peach,jigglypuff,yoshi'
STAGES = 'final_destination,battlefield,pokemon_stadium,yoshis_story,dreamland'


def tree_hash(paths):
  digest = hashlib.sha256()
  for root in paths:
    root = Path(root)
    files = (sorted(p for p in root.rglob('*') if p.suffix in ('.py', '.c', '.so', '.pyd'))
             if root.is_dir() else [root])
    for path in files:
      digest.update(str(path.relative_to(root) if root.is_dir() else path.name).encode())
      digest.update(bytes.fromhex(league.file_hash(path)))
  return digest.hexdigest()


def source_hash(sim_root):
  return tree_hash([ROOT / 'slippi_ai', ROOT / 'slippi_db', ROOT / 'scripts/run_evaluator.py',
                    Path(__file__), sim_root / 'melee_sim'])


def model(db, value, label=None, step=None):
  row = db.execute('SELECT * FROM models WHERE label = ? OR id = ?', (value, value)).fetchone()
  if row is None:
    model_id = league.register_model(db, value, label, step)
    row = db.execute('SELECT * FROM models WHERE id = ?', (model_id,)).fetchone()
  return dict(row)


def prepare(db, bank, args, *, team_pool=None):
  from melee_sim import _native

  a = model(db, args.model_a, args.label_a, args.step_a)
  b = model(db, args.model_b, args.label_b, args.step_b)
  gpus = args.gpus.split(',')
  if len(set(gpus)) != len(gpus) or any(not gpu.isdigit() for gpu in gpus):
    raise ValueError('--gpus must contain distinct GPU indices')
  if args.games <= 0 or args.games % (2 * len(gpus)):
    raise ValueError('--games must be positive and divisible by twice the GPU count')
  if args.num_envs <= 0 or args.inner_batch_size <= 0 or args.max_game_frames <= 0:
    raise ValueError('Environment counts and game duration must be positive')
  sim_root = Path(_native.__file__).resolve().parents[1]
  library = Path(args.library).resolve() if args.library else _native._library_path()
  library_hash = league.file_hash(library)
  artifacts = bank / 'artifacts'
  artifacts.mkdir(exist_ok=True)
  pinned_library = artifacts / f'{library_hash}.so'
  if not pinned_library.exists():
    shutil.copy2(library, pinned_library)
  data = Path(os.environ.get('MSL_DATA_DIR', sim_root / 'data')).resolve()
  data_digest = hashlib.sha256()
  for path in sorted((data / 'raw').rglob('*')):
    if path.is_file():
      data_digest.update(str(path.relative_to(data)).encode())
      data_digest.update(bytes.fromhex(league.file_hash(path)))
  protocol = dict(
      version=1, native_sha256=library_hash, source_sha256=source_hash(sim_root),
      raw_data_sha256=data_digest.hexdigest(), characters=args.characters,
      stages=args.stages, max_game_frames=args.max_game_frames,
      agent_name=args.agent_name, name_pool=args.name_pool, trained_names=args.trained_names,
      name_allowlist=args.name_allowlist,
      dtype='float16', batch_steps=8,
      packages={name: version(name) for name in ('jax', 'jaxlib', 'numpy', 'trueskill')},
      num_players=4, parallel_sides=True, trueskill_tau=0, trueskill_draw_probability=.01)
  if args.team_pool:
    team_pool = json.loads(Path(args.team_pool).read_text())
  if args.team_pool or team_pool is not None:
    if not isinstance(team_pool, list) or not team_pool:
      raise ValueError('Team pool must contain a nonempty JSON list of teams')
    protocol['team_pool'] = team_pool
    # Retain the protocol fields used by existing explicit-team plans.
    protocol['rating_pool'] = args.rating_pool
  elif args.rating_pool:
    protocol['rating_pool'] = args.rating_pool
  if getattr(args, 'inactivity_frames', 0):
    protocol['inactivity_frames'] = args.inactivity_frames
  if getattr(args, 'tail_fraction', 0):
    if not 0 < args.tail_fraction < 1:
      raise ValueError('tail_fraction must be in (0, 1)')
    protocol['tail_fraction'] = args.tail_fraction
  profile = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
  if args.expected_profile and profile != args.expected_profile:
    raise ValueError('Evaluation profile changed; initialize a new track')
  seed = args.seed if args.seed is not None else secrets.randbelow(2**30)
  games = args.games // len(gpus)
  num_envs = min(args.num_envs, games)
  if num_envs % 2:
    raise ValueError('Parallel side assignments require an even environment count')
  if num_envs % args.inner_batch_size:
    raise ValueError('Per-worker environment count must be divisible by --inner-batch-size')
  config = dict(
      **protocol, path_a=a['path'], path_b=b['path'], label_a=a['label'], label_b=b['label'],
      hash_a=a['id'], hash_b=b['id'], sim_root=str(sim_root), data=str(data),
      library=str(pinned_library), num_envs=num_envs, inner_batch_size=args.inner_batch_size,
      shards=[dict(gpu=gpu, seed=seed + i * 10000, games=games) for i, gpu in enumerate(gpus)])
  existing = db.execute('''SELECT id FROM runs
      WHERE profile = ? AND model_a = ? AND model_b = ? AND seed = ?''',
      (profile, a['id'], b['id'], seed)).fetchone()
  if existing:
    return existing['id']
  run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
  with db:
    db.execute('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)', (
        run_id, datetime.now(timezone.utc).isoformat(), profile, a['id'], b['id'], seed,
        'pending', json.dumps(config)))
  return run_id


def run_shard(config, shard, output):
  if output.exists():
    return json.loads(output.read_text())
  env = dict(os.environ, CUDA_VISIBLE_DEVICES=shard['gpu'], JAX_PLATFORMS='cuda',
             PYTHONUNBUFFERED='1',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',
             MSL_CORE_LIBRARY=config['library'], MSL_DATA_DIR=config['data'],
             PYTHONPATH=os.pathsep.join((str(ROOT), config['sim_root'])),
             TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', OMP_NUM_THREADS='1')
  env.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/slippi-ai-jax'))
  team_args = []
  if config.get('team_pool') is not None:
    team_file = output.with_suffix('.teams.json')
    team_file.write_text(json.dumps(config['team_pool']))
    team_args = [f'--team_pool={team_file}']
  command = [sys.executable, str(ROOT / 'scripts/run_evaluator.py'),
      '--sim_envs=True', '--num_players=4', '--async_envs=True', '--use_gpu=True',
      '--combat_stats=True', '--swap_sides=True', '--parallel_sides=True', '--rollout_length=80', '--num_agent_steps=8',
      f"--num_envs={config['num_envs']}", f"--inner_batch_size={config['inner_batch_size']}",
      f"--num_games={shard['games']}", f"--seed={shard['seed']}",
      f"--max_game_frames={config['max_game_frames']}",
      f"--character_pool={config['characters']}", f"--stage_pool={config['stages']}",
      f"--name_pool={config.get('name_pool', '')}",
      f"--trained_names={config.get('trained_names', False)}",
      f"--name_allowlist={config.get('name_allowlist', '')}",
      f"--agent.path={config['path_a']}", '--agent.platform=jax',
      '--agent.jax_param_dtype=float16', f"--agent.name={config['agent_name']}",
      '--opponent.type=ai', f"--opponent.ai.path={config['path_b']}",
      '--opponent.ai.platform=jax', '--opponent.ai.jax_param_dtype=float16',
      f"--opponent.ai.name={config['agent_name']}", f'--output_json={output}'] + team_args
  print(f"GPU {shard['gpu']}: {shard['games']} games; log={output.with_suffix('.log')}", flush=True)
  with output.with_suffix('.log').open('w') as log:
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
      for line in process.stdout:
        log.write(line)
        print(f"GPU {shard['gpu']}: {line}", end='', flush=True)
      if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)
  return json.loads(output.read_text())


def execute(db, bank, run_id):
  run = db.execute('SELECT * FROM runs WHERE id = ?', (run_id,)).fetchone()
  if run is None:
    raise ValueError(f'Unknown run: {run_id}')
  if run['status'] == 'complete':
    return json.loads(run['summary'])
  config = json.loads(run['config'])
  for side in ('a', 'b'):
    if league.file_hash(config[f'path_{side}']) != config[f'hash_{side}']:
      raise ValueError('Checkpoint content changed since scheduling')
  if (source_hash(Path(config['sim_root'])) != config['source_sha256'] or
      league.file_hash(config['library']) != config['native_sha256']):
    raise ValueError('Evaluation code changed; create a new run with the new protocol')
  folder = bank / 'runs' / run_id
  folder.mkdir(parents=True, exist_ok=True)
  (folder / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
  with db:
    db.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run_id,))
  print(f'run_id={run_id}; database={bank / "league.sqlite3"}', flush=True)
  try:
    with ThreadPoolExecutor(max_workers=len(config['shards'])) as pool:
      jobs = [pool.submit(run_shard, config, shard, folder / f'shard_{i}.json')
              for i, shard in enumerate(config['shards'])]
      results = [job.result() for job in jobs]
    if source_hash(Path(config['sim_root'])) != config['source_sha256']:
      raise ValueError('Evaluation source changed while the run was executing')
    summary = league.finish_run(db, run_id, results)
  except BaseException:
    with db:
      db.execute("UPDATE runs SET status = 'failed' WHERE id = ?", (run_id,))
    raise
  (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--bank', type=Path, default=ROOT / 'reports/checkpoint_league')
  commands = parser.add_subparsers(dest='command', required=True)
  add = commands.add_parser('add', help='Register an immutable checkpoint in the pool')
  add.add_argument('path')
  add.add_argument('--label')
  add.add_argument('--step', type=int)
  run = commands.add_parser('run', help='Run a head-to-head job using paths or registered labels')
  run.add_argument('model_a')
  run.add_argument('model_b')
  for side in ('a', 'b'):
    run.add_argument(f'--label-{side}')
    run.add_argument(f'--step-{side}', type=int)
  run.add_argument('--games', type=int, default=128)
  run.add_argument('--gpus', default='0,1')
  run.add_argument('--num-envs', type=int, default=32)
  run.add_argument('--inner-batch-size', type=int, default=8)
  run.add_argument('--max-game-frames', type=int, default=28800)
  run.add_argument('--characters', default=CHARACTERS)
  run.add_argument('--stages', default=STAGES)
  run.add_argument('--agent-name', default='Master Player')
  names = run.add_mutually_exclusive_group()
  names.add_argument('--name-pool', default='', help='Comma-separated names, balanced and shuffled per port')
  names.add_argument('--trained-names', action='store_true', help='Use each checkpoint\'s own character/name rules')
  names.add_argument('--name-allowlist', default='', help='Restrict both checkpoints to these legal character/name pairs')
  names.add_argument('--team-pool', help='JSON file containing explicit two-player teams')
  run.add_argument('--library')
  run.add_argument('--seed', type=int)
  run.add_argument('--rating-pool', default='', help='Keep a run-specific league on its own rating scale')
  run.add_argument('--expected-profile', help='Reject changes to a tracked evaluation protocol')
  resume = commands.add_parser('resume', help='Resume a job, reusing completed shards')
  resume.add_argument('run_id')
  for name in ('models', 'runs', 'rankings'):
    commands.add_parser(name)
  query = commands.add_parser('query', help='Read-only SQL against the results bank')
  query.add_argument('sql')
  args = parser.parse_args()
  bank = args.bank.resolve()
  if args.command == 'query':
    db = sqlite3.connect((bank / 'league.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    result = [dict(row) for row in db.execute(args.sql)]
  else:
    db = league.connect(bank / 'league.sqlite3')
    if args.command == 'add':
      result = model(db, args.path, args.label, args.step)
    elif args.command in ('run', 'resume'):
      run_id = prepare(db, bank, args) if args.command == 'run' else args.run_id
      result = execute(db, bank, run_id)
    elif args.command == 'rankings':
      result = league.rankings(db)
    elif args.command == 'models':
      result = [dict(row) for row in db.execute('SELECT * FROM models ORDER BY label')]
    else:
      result = [dict(row) for row in db.execute(
          'SELECT id, created, profile, status, summary FROM runs ORDER BY created')]
  db.close()
  print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
