"""Parse Raw/ replays into Parquet or Arrow and an indexed SQLite catalog.

Use python -m slippi_db.metadata_db --root=Root to import legacy metadata first.
Completed archive members are committed in batches and resumed after interruption.
"""

import concurrent.futures
import functools
from itertools import islice
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
import typing as tp
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Optional

from absl import app, flags
import numpy as np
import tqdm

from slippi_db import arrow_frames, corpus, metadata_db
from slippi_db import file_layout
from slippi_db import parse_peppi
from slippi_db import preprocessing
from slippi_db import utils
from slippi_db import parsing_utils
from slippi_db.parsing_utils import CompressionType


class RawArchive(tp.NamedTuple):
  name: str
  location: str  # 'local' or 'remote'
  source_root: str


@contextmanager
def stage_archive(
    archive: RawArchive,
    local_root: str,
    staging_dir: Optional[str],
) -> tp.Iterator[str]:
  """Yield a local path to the archive, copying remote sources on-demand."""
  if archive.location == 'local':
    yield os.path.join(local_root, archive.name)
    return

  if staging_dir is None:
    staging_dir = os.path.join(local_root, '_remote_cache')

  os.makedirs(staging_dir, exist_ok=True)

  remote_path = os.path.join(archive.source_root, archive.name)
  with tempfile.TemporaryDirectory(dir=staging_dir) as tmpdir:
    local_path = os.path.join(tmpdir, os.path.basename(archive.name))
    shutil.copy2(remote_path, local_path)
    yield local_path

def parse_slp(
    file: utils.LocalFile,
    output_dir: str,
    tmpdir: Optional[str],
    compression: CompressionType = CompressionType.NONE,
    compression_level: Optional[int] = None,
    catalog_path: Optional[str] = None,
    shard: Optional[arrow_frames.ShardWriter] = None,
) -> dict:
  slp_bytes = file.read()
  slp_size = len(slp_bytes)
  md5 = utils.md5(slp_bytes)

  if catalog_path is not None:
    with closing(sqlite3.connect(
        Path(catalog_path).resolve().as_uri() + '?mode=ro', uri=True)) as connection:
      existing = connection.execute(
          'SELECT metadata FROM replays WHERE slp_md5=? AND valid=1', (md5,)).fetchone()
    if existing is not None:
      metadata = json.loads(existing[0])
      if not metadata['is_training']:
        return dict(metadata, name=file.name)
      stored_file = (os.path.join(output_dir, metadata['arrow_shard']) if shard is not None
                     else file_layout.resolve_parquet_path(output_dir, md5))
      if os.path.isfile(stored_file):
        return dict(metadata, name=file.name)

  result = dict(
      name=file.name,
      slp_md5=md5,
      slp_size=slp_size,
  )

  with tempfile.TemporaryDirectory(dir=tmpdir) as tmp_parent:
    path = os.path.join(tmp_parent, 'game.slp')
    with open(path, 'wb') as f:
      f.write(slp_bytes)
    del slp_bytes

    game = parse_peppi.read_slippi(path, finalized=shard is not None)
    metadata = preprocessing.get_metadata(game)
    is_training, reason = preprocessing.is_training_replay(metadata)

    result.update(metadata)  # nest?
    result.update(
        valid=True,
        is_training=is_training,
        not_training_reason=reason,
    )

    if is_training and shard is not None:
      frame_ids = game.frames.id.to_numpy()
      if frame_ids[0] != -123 or not np.all(np.diff(frame_ids) == 1):
        raise ValueError('Replay frames are not contiguous from Game Start')
      result['game_identity'] = preprocessing.replay_identity(game.start)
      physical_ports = sorted(player.port.value for player in game.start.players)
      action_ports = np.zeros(len(frame_ids), dtype=np.uint8)
      for port, frames in zip(physical_ports, game.frames.ports, strict=True):
        # Controller columns become neutral after a fighter leaves the frame stream.
        action_ports |= frames.leader.pre.buttons_physical.is_valid().to_numpy(
            zero_copy_only=False).astype(np.uint8) << port
      record = arrow_frames.frame_batch(
          parse_peppi.from_peppi(game, physical_ports=True), frame_ids, action_ports)
      location = shard.add(record)
      result.update(arrow_shard=location.shard, arrow_batch=location.batch,
                    ports=physical_ports, frames=len(frame_ids), compression=shard.codec)
    elif is_training:
      game = parse_peppi.from_peppi(game)
      game_bytes = parsing_utils.convert_game(
        game, compression=compression, compression_level=compression_level)
      result.update(
          pq_size=len(game_bytes),
          compression=compression.value,
      )

      output_path = file_layout.ensure_parquet_directory(output_dir, md5)
      with tempfile.NamedTemporaryFile(dir=os.path.dirname(output_path), delete=False) as f:
        f.write(game_bytes)
        temporary_path = f.name
      os.replace(temporary_path, output_path)

  return result

def parse_slp_safe(file: utils.LocalFile, *args, debug: bool = False, **kwargs):
  if debug:
    return parse_slp(file, *args, **kwargs)

  try:
    return parse_slp(file, *args, **kwargs)
  except KeyboardInterrupt:
    raise
  except arrow_frames.ShardWriteError:
    raise
  except BaseException as e:
    return dict(name=file.name, valid=False, reason=repr(e))
  # except:  # should be a catch-all, but sadly prevents KeyboardInterrupt?
  #   result.update(valid=False, reason='uncaught exception')


def parse_slp_with_index(index: int, *args, **kwargs):
  return index, parse_slp_safe(*args, **kwargs)

def _monitor_results(
    results_iter: tp.Iterable[dict],
    total_files: int,
    log_interval: int = 30,
    on_results=None,
) -> list[dict]:
  """Monitor parsing results and log progress periodically."""
  pbar = tqdm.tqdm(total=total_files, desc="Parsing", unit="slp", smoothing=0)

  last_log_time = 0
  successful_parses = 0
  last_error: Optional[tuple[str, str]] = None

  results: list[dict] = []

  for result in results_iter:
    if result['valid']:
      successful_parses += 1
    else:
      last_error = (result['name'], result['reason'])

    results.append(result)
    if on_results is not None and len(results) >= 128:
      on_results(results)
      results.clear()
    pbar.update(1)

    if time.time() - last_log_time > log_interval:
      last_log_time = time.time()
      success_rate = successful_parses / pbar.n
      logging.info(f'Success rate: {success_rate:.2%}')
      if last_error is not None:
        logging.error(f'Last error: {last_error}')
        last_error = None

  pbar.close()
  if on_results is not None and results:
    on_results(results)
    results.clear()
  return results

def parse_shard(files, output_dir, tmpdir, arrow_codec, **options):
  with arrow_frames.write_shard(output_dir, arrow_codec) as shard:
    return [parse_slp_safe(file, output_dir, tmpdir, shard=shard, **options) for file in files]


def _shard_groups(files, size=48):
  remaining = iter(files)
  while group := list(islice(remaining, size)):
    yield group


def parse_files(
    files: list[utils.LocalFile],
    output_dir: str,
    tmpdir: Optional[str],
    num_threads: int = 1,
    compression_options: dict = {},
    log_interval: int = 30,
    on_results=None,
) -> list[dict]:
  parse_slp_kwargs = dict(
      output_dir=output_dir,
      tmpdir=tmpdir,
      **compression_options,
  )

  if 'arrow_codec' in compression_options:
    worker = functools.partial(parse_shard, **parse_slp_kwargs)
    groups = list(_shard_groups(files))
    if num_threads == 1:
      parsed = (row for group in groups for row in worker(group))
      return _monitor_results(parsed, len(files), log_interval, on_results)
    with concurrent.futures.ProcessPoolExecutor(num_threads) as pool:
      def arrow_results():
        for start in range(0, len(groups), num_threads * 2):
          for group_rows in pool.map(worker, groups[start:start + num_threads * 2]):
            yield from group_rows
      return _monitor_results(arrow_results(), len(files), log_interval, on_results)

  if num_threads == 1:
    def results_iter():
      for f in files:
        yield parse_slp_safe(f, **parse_slp_kwargs)

    return _monitor_results(results_iter(), total_files=len(files), log_interval=log_interval, on_results=on_results)

  worker = functools.partial(parse_slp_safe, **parse_slp_kwargs)

  with concurrent.futures.ProcessPoolExecutor(num_threads) as pool:
    def results_iter():
      # Bound queued futures and decoded metadata even for million-member ZIPs.
      batch_size = max(128, num_threads * 8)
      for start in range(0, len(files), batch_size):
        yield from pool.map(worker, files[start:start + batch_size], chunksize=1)
    return _monitor_results(results_iter(), total_files=len(files),
                            log_interval=log_interval, on_results=on_results)

def parse_chunk(
    chunk: list[utils.LocalFile],
    output_dir: str,
    tmpdir: str,
    compression_options: dict = {},
    pool: Optional[concurrent.futures.ProcessPoolExecutor] = None,
) -> list[dict]:
  parse_slp_kwargs = dict(
      output_dir=output_dir,
      tmpdir=tmpdir,
      **compression_options,
  )

  if 'arrow_codec' in compression_options:
    worker = functools.partial(parse_shard, **parse_slp_kwargs)
    groups = _shard_groups(chunk)
    rows = map(worker, groups) if pool is None else pool.map(worker, groups)
    return [row for group in rows for row in group]

  if pool is None:
    results = []
    for file in chunk:
      results.append(parse_slp_safe(file, **parse_slp_kwargs))
    return results
  else:
    futures = [
        pool.submit(parse_slp_safe, f, **parse_slp_kwargs)
        for f in chunk]
    return [f.result() for f in futures]

def parse_7z_archive(
    archive: RawArchive,
    local_root: str,
    output_dir: str,
    tmpdir: str,
    num_threads: int = 1,
    compression_options: dict = {},
    chunk_size_gb: float = 0.5,
    in_memory: bool = True,
    staging_dir: Optional[str] = None,
    on_results=None,
    completed_members=frozenset(),
) -> list[dict]:
  print(f"Processing 7z file: {archive.name}")
  results: list[dict] = []

  pool: Optional[concurrent.futures.ProcessPoolExecutor]
  if num_threads == 1:
    pool = None
  else:
    pool = concurrent.futures.ProcessPoolExecutor(num_threads)

  try:
    with stage_archive(archive, local_root, staging_dir) as local_path:
      file_size_gb = os.path.getsize(local_path) / 1024**3
      chunks = utils.traverse_7z_fast(local_path, chunk_size_gb=chunk_size_gb)
      if chunks:
        chunk_sizes = [len(c.files) for c in chunks]
        mean_chunk_size = sum(chunk_sizes) / len(chunks)
      else:
        mean_chunk_size = 0
      print(
          f"{archive.name}: size={file_size_gb:.2f} GB, "
          f"chunks={len(chunks)}, mean chunk files={mean_chunk_size:.1f}")

      for chunk in tqdm.tqdm(chunks, unit='chunk', desc=archive.name):
        chunk.files = [name for name in chunk.files
                       if name.removesuffix('.gz') not in completed_members]
        if not chunk.files:
          continue
        with chunk.extract(in_memory) as files:
          chunk_results = parse_chunk(
              files,
              output_dir,
              tmpdir=tmpdir,
              compression_options=compression_options,
              pool=pool,
          )

        for result in chunk_results:
          result['raw'] = archive.name
        if on_results is None:
          results.extend(chunk_results)
        else:
          on_results(chunk_results)
  finally:
    if pool is not None:
      pool.shutdown(cancel_futures=True)

  return results


def parse_zip_archive(
    archive: RawArchive,
    local_root: str,
    output_dir: str,
    tmpdir: str,
    num_threads: int = 1,
    compression_options: dict = {},
    log_interval: int = 30,
    staging_dir: Optional[str] = None,
    on_results=None,
    completed_members=frozenset(),
) -> list[dict]:
  print(f"Processing zip file: {archive.name}")
  with stage_archive(archive, local_root, staging_dir) as local_path:
    files = [file for file in utils.traverse_slp_files_zip(local_path)
             if file.name not in completed_members]
    print(f"Found {len(files)} slp files in {archive.name}")
    results = parse_files(
        files,
        output_dir,
        tmpdir,
        num_threads,
        compression_options,
        log_interval,
        on_results,
    )

  for result in results:
    result['raw'] = archive.name

  return results

def parse_replay_file(
    archive: RawArchive,
    local_root: str,
    output_dir: str,
    tmpdir: str,
    compression_options: dict = {},
    staging_dir: Optional[str] = None,
) -> list[dict]:
  """Parse a standalone .slp/.slpz file under Raw/."""
  print(f"Processing replay file: {archive.name}")
  with stage_archive(archive, local_root, staging_dir) as local_path:
    file = utils.local_file(
        os.path.dirname(local_path),
        os.path.basename(local_path),
    )
    if 'arrow_codec' in compression_options:
      result, = parse_shard([file], output_dir, tmpdir, **compression_options)
    else:
      result = parse_slp_safe(file, output_dir, tmpdir, **compression_options)
    # Preserve the original Raw/ relative path for metadata/debugging.
    result['name'] = archive.name
    result['raw'] = archive.name
    return [result]

def run_parsing(
    root: str,
    num_threads: int = 1,
    compression_options: dict = {},
    chunk_size_gb: float = 0.5,
    in_memory: bool = True,
    reprocess: bool = False,
    dry_run: bool = False,
    log_interval: int = 30,
    remote_raw_root: Optional[str] = None,
):
  raw_dir = os.path.join(root, 'Raw')
  arrow = 'arrow_codec' in compression_options
  if arrow and not parse_peppi.has_stored_fighter_state():
    raise RuntimeError('Arrow preprocessing requires the Peppi Slippi 3.20 bindings')
  output_dir = os.path.join(root, 'ParsedArrow' if arrow else 'Parsed')
  catalog_path = os.path.join(root, 'metadata.arrow.sqlite' if arrow else metadata_db.FILENAME)
  if not arrow and not os.path.exists(catalog_path) and any(
      os.path.exists(os.path.join(root, name)) for name in ('raw.json', 'parsed.pkl')):
    raise ValueError('Import legacy metadata first: python -m slippi_db.metadata_db --root=' + root)
  sources = [('local', raw_dir)]
  if remote_raw_root:
    sources.append(('remote', remote_raw_root))
  archives = []
  for location, source_root in sources:
    if not os.path.isdir(source_root):
      raise FileNotFoundError(source_root)
    for dirpath, dirnames, filenames in os.walk(source_root):
      dirnames[:] = sorted(d for d in dirnames if d != '_remote_cache')
      for name in sorted(filenames):
        if name.endswith(('.zip', '.7z', '.slp', '.slp.gz', '.slpz', '.slpz.gz')):
          archives.append(RawArchive(
              os.path.relpath(os.path.join(dirpath, name), source_root),
              location, source_root))
  if dry_run:
    print('Raw sources:', [f'{a.location}:{a.name}' for a in archives])
    return
  os.makedirs(output_dir, exist_ok=True)
  tmpdir = utils.get_tmp_dir(in_memory=in_memory)
  if tmpdir:
    os.makedirs(tmpdir, exist_ok=True)
  staging_dir = os.path.join(raw_dir, '_remote_cache') if remote_raw_root else None
  with metadata_db.MetadataDB(catalog_path) as db:
    if arrow:
      version, = db.connection.execute('PRAGMA user_version').fetchone()
      if version == 0 and db.connection.execute('SELECT 1 FROM replays LIMIT 1').fetchone() is None:
        db.connection.execute(f'PRAGMA user_version = {arrow_frames.SCHEMA_VERSION}')
      elif version not in (2, arrow_frames.SCHEMA_VERSION):
        raise ValueError('Existing Arrow catalog has an older frame schema. Use a fresh output root.')
    pending = []
    for archive in archives:
      processed = db.register_archive(archive.location, archive.name)
      if reprocess or not processed:
        pending.append(archive)
    total = valid = 0
    for archive in pending:
      completed = (set() if reprocess else
                   db.completed_members(archive.location, archive.name))

      def commit(rows):
        nonlocal total, valid
        db.write_results(archive.location, archive.name, rows)
        total += len(rows)
        valid += sum(row.get('valid', False) for row in rows)

      kwargs = dict(archive=archive, local_root=raw_dir, output_dir=output_dir,
                    tmpdir=tmpdir, compression_options=dict(
                        compression_options, catalog_path=None if reprocess else catalog_path),
                    staging_dir=staging_dir)
      if archive.name.endswith(('.zip', '.7z')):
        kwargs.update(num_threads=num_threads, on_results=commit,
                      completed_members=completed)
        if archive.name.endswith('.7z'):
          parse_7z_archive(**kwargs, chunk_size_gb=chunk_size_gb, in_memory=in_memory)
        else:
          parse_zip_archive(**kwargs, log_interval=log_interval)
      else:
        commit(parse_replay_file(**kwargs))
      db.write_results(archive.location, archive.name, [], complete=True)
      print(f'Finished {archive.name}; cumulative valid={valid}/{total}', flush=True)

  if arrow:
    counts = corpus.add_to_corpus(
        Path(root) / 'corpus.sqlite', dict(human=dict(catalog=catalog_path, arrow=output_dir, refresh=True)))
    print(f'Added {counts["full_game"]} replay recordings to the corpus, '
          f'refreshed {counts["refreshed_recordings"]}', flush=True)

if __name__ == '__main__':
  ROOT = flags.DEFINE_string('root', None, 'root directory', required=True)
  # MAX_FILES = flags.DEFINE_integer('max_files', None, 'max files to process')
  THREADS = flags.DEFINE_integer('threads', 1, 'number of threads')
  CHUNK_SIZE = flags.DEFINE_float('chunk_size', 0.5, 'max chunk size in GB')
  IN_MEMORY = flags.DEFINE_bool('in_memory', True, 'extract in memory')
  LOG_INTERVAL = flags.DEFINE_integer('log_interval', 30, 'seconds between progress logs')
  COMPRESSION = flags.DEFINE_enum_class(
      name='compression',
      default=parsing_utils.CompressionType.ZLIB,  # best one
      enum_class=parsing_utils.CompressionType,
      help='Type of compression to use.')
  COMPRESSION_LEVEL = flags.DEFINE_integer('compression_level', None, 'Compression level.')
  ARROW_CODEC = flags.DEFINE_enum(
      'arrow_codec', None, list(arrow_frames.CODECS), 'Write Arrow IPC shards with this codec.')
  REPROCESS = flags.DEFINE_bool('reprocess', False, 'Reprocess raw archives.')
  DRY_RUN = flags.DEFINE_bool('dry_run', False, 'dry run')
  REMOTE_RAW_ROOT = flags.DEFINE_string(
      'remote_raw_root',
      None,
      'Optional remote Raw/ directory to stage archives from.')

  def main(_):
    options = dict(compression=COMPRESSION.value, compression_level=COMPRESSION_LEVEL.value)
    if ARROW_CODEC.value is not None:
      options['arrow_codec'] = ARROW_CODEC.value
    run_parsing(
        ROOT.value,
        num_threads=THREADS.value,
        chunk_size_gb=CHUNK_SIZE.value,
        in_memory=IN_MEMORY.value,
        compression_options=options,
        reprocess=REPROCESS.value,
        dry_run=DRY_RUN.value,
        log_interval=LOG_INTERVAL.value,
        remote_raw_root=REMOTE_RAW_ROOT.value,
    )

  app.run(main)
