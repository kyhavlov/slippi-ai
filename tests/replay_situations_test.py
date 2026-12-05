"""Boundaries where counting a second hit, late escape, or self-hit changes the label."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pyarrow as pa

from slippi_db import mine_replay_situations as miner
from slippi_db import replay_situations as situations


def fighter(port, team, character, death=80, frames=100):
  n = frames
  return SimpleNamespace(
      port=port, team=team, character=np.full(n, character),
      state=np.full(n, 29), state_age=np.ones(n),
      percent=np.full(n, 30.), damage=np.zeros(n), hitlag=np.ones(n),
      airborne=np.ones(n, dtype=bool), offstage=np.ones(n, dtype=bool),
      deep=np.ones(n, dtype=bool), held=np.zeros(n, dtype=bool),
      ledge=np.zeros(n, dtype=bool), alive=np.arange(n)<death,
      recovered=np.zeros(n, dtype=bool),
      hitstun=np.zeros(n, dtype=bool), y=np.full(n,-30.), x=np.full(n,100.),
      vy=np.full(n,-1.), jumps=np.zeros(n), stocks=np.ones(n), hits=[],
      first_death_after=lambda t: death if t<death else n)


class ReplaySituationsTest(unittest.TestCase):
  def test_armada_shine_works_in_doubles_and_requires_last_hit(self):
    victim = fighter(0, 0, situations.FALCO)
    fox = fighter(2, 1, situations.FOX, death=100)
    teammate = fighter(1, 0, situations.PEACH, death=100)
    replay = SimpleNamespace(ids=np.arange(100)-123, teams=True,
                             players={0:victim,1:teammate,2:fox})
    victim.state[20:41] = situations.UP_B_CHARGE
    fox.state[41] = 365
    victim.hits = [situations.Hit(41,2,5.,situations.SHINE_ATTACK)]
    hits = list(situations.detect(replay, ('armada_shine',)))
    self.assertEqual(len(hits),1)
    self.assertEqual(hits[0][1].anchor,41)
    self.assertEqual(hits[0][1].attacker_ports,(2,))
    for change in ('later_hit', 'ledge', 'travel', 'friendly'):
      with self.subTest(change=change):
        victim.damage[61] = .75 if change=='later_hit' else 0
        victim.ledge[62] = change=='ledge'
        victim.state[40] = 355 if change=='travel' else situations.UP_B_CHARGE
        fox.team = 0 if change=='friendly' else 1
        self.assertEqual(list(situations.detect(replay, ('armada_shine',))),[])

  def test_shine_after_ledgehog_requires_defender_already_falling_helpless(self):
    victim = fighter(0, 0, situations.MARTH)
    fox = fighter(1, 1, situations.FOX, death=100)
    replay = SimpleNamespace(stage=32, floor=0, ids=np.arange(100),
                             players={0:victim, 1:fox}, teams=False)
    shine = situations.Hit(45, 1, 5., situations.SHINE_ATTACK)
    victim.hits = [shine]
    victim.state[20:45] = situations.HELPLESS_FALL[0]
    fox.state[45] = 365
    fox.ledge[15:38] = True
    self.assertEqual(list(situations.fox_shine_gimps(replay)), [])

    for column, section, value in (
        (victim.state, slice(37, 45), 368),
        (victim.vy, 37, 1.),
        (victim.y, 37, -5.),
        (victim.jumps, 44, 1),
        (fox.x, 37, -100.),
        (fox.ledge, slice(15, 38), False),
    ):
      with self.subTest(value=value):
        old = np.copy(column[section])
        column[section] = value
        self.assertEqual(len(list(situations.fox_shine_gimps(replay))), 1)
        column[section] = old

    replay.stage = 8
    self.assertEqual(len(list(situations.fox_shine_gimps(replay))), 1)
    victim.y[44] = -40.
    self.assertEqual(list(situations.fox_shine_gimps(replay)), [])

    victim.hitlag[:20] = 0
    episode = situations.Edgeguard(victim, 0, 10, 80, None, (shine,), [shine])
    self.assertEqual(list(situations.successful_edgeguards(replay, [episode])), [])
    intercept = situations.Hit(14, 1, 8., 16)
    rows = list(situations.successful_edgeguards(
        replay, [episode._replace(followups=(intercept, shine), route=[intercept, shine])]))
    self.assertEqual(len(rows), 1)
    self.assertEqual(rows[0].evidence['hits'], 1)
    self.assertEqual(rows[0].evidence['first_edgeguard_hit'], 14)

  def test_grounded_vanish_finish_and_held_followups(self):
    victim = fighter(0, 0, situations.SHEIK)
    attacker = fighter(1, 1, situations.MARTH, death=100)
    replay = SimpleNamespace(ids=np.arange(100), players={0:victim, 1:attacker}, teams=False)
    victim.deaths = np.array([80])
    victim.deep[:30] = False
    victim.recovered[:30] = True
    victim.held[45:55] = True
    victim.airborne[67:80] = False
    victim.offstage[67:80] = False
    victim.state[67:74] = situations.SHEIK_GROUND_VANISH_REAPPEAR
    victim.hitlag[67:74] = 0
    victim.hitstun[30:67] = True
    launch = situations.Hit(29, 1, 10., 56)
    held_hit = situations.Hit(50, 1, 3., 52)
    finish = situations.Hit(71, 1, 12., 14)
    victim.hits = [launch, held_hit, finish]
    rows = list(situations.successful_edgeguards(replay, situations.edgeguards(replay)))
    self.assertEqual(len(rows), 1)
    self.assertEqual(rows[0].evidence['hits'], 1)
    self.assertEqual(rows[0].evidence['damage'], 12.)
    self.assertTrue(rows[0].evidence['grounded_vanish_finish'])

    victim.recovered[67] = True
    self.assertEqual(list(situations.successful_edgeguards(replay, situations.edgeguards(replay))), [])
    victim.recovered[67] = False
    victim.hits.pop()
    self.assertEqual(list(situations.successful_edgeguards(replay, situations.edgeguards(replay))), [])

  def test_bank_stores_same_ko_once_and_resumes_zero_event_scans(self):
    replay = SimpleNamespace(ids=np.arange(100) - 123, players={
        0: fighter(0, 0, situations.FOX), 1: fighter(1, 1, situations.MARTH)})
    windows = [('edgeguard', situations.Window(5, 45, 80, (0,), 1, {})),
               ('fox_shine_gimp', situations.Window(10, 70, 80, (0,), 1, {}))]
    events = miner.collect_events(replay, windows)
    self.assertEqual(len(events), 1)
    kind, port, frame, labels = events[0]
    self.assertEqual((kind, port, frame), ('ko', 1, -43))
    self.assertEqual([row['first_frame'] for row in json.loads(labels).values()], [-118, -113])
    meta = dict(raw='x.zip', stage=32, is_teams=False, frames=100, arrow_shard='x.arrow',
                arrow_batch=1)
    with TemporaryDirectory() as root:
      path = Path(root) / 'bank.sqlite'
      enabled = ('edgeguard', 'fox_shine_gimp')
      with miner.closing(miner.open_bank(path, enabled)) as bank:
        with self.assertRaises(miner.sqlite3.IntegrityError):
          miner.store_job(bank, [('with-event', meta, events + events)])
        self.assertEqual(bank.execute('SELECT count(*) FROM scans').fetchone()[0], 0)
        self.assertEqual(miner.store_job(bank, [('with-event', meta, events),
                                               ('empty', meta, [])])['singles'], 2)
      with miner.closing(miner.open_bank(path, enabled)) as bank:
        self.assertEqual(miner.store_job(bank, [('empty', meta, [])])['singles'], 0)
        self.assertEqual(bank.execute('SELECT count(*) FROM events').fetchone()[0], 1)
      with self.assertRaisesRegex(ValueError, 'enabled situations differ'):
        miner.open_bank(path, ('edgeguard',))

  def test_marth_gimp_requires_an_uninterrupted_offstage_finish(self):
    victim = fighter(0, 0, situations.FALCO)
    marth = fighter(1, 1, situations.MARTH, death=100)
    victim.x[:] = 95
    victim.y[:] = -18
    victim.offstage[19] = False
    victim.hitlag[:] = 0
    replay = SimpleNamespace(floor=0, edge=68, ids=np.arange(100), players={0:victim,1:marth})
    launch = situations.Hit(20,1,4,56)
    finish = situations.Hit(55,1,9,14)
    episode = situations.Edgeguard(victim, 0, 32, 80, launch, (finish,), [launch, finish])
    victim.damage[55] = 9
    rows = list(situations.marth_gimps(replay, [episode]))
    self.assertEqual(len(rows),1)
    self.assertEqual(rows[0].evidence['finish_frame'],55)

    ledge_only = situations.Edgeguard(victim, 0, 32, 80, launch, (), [launch])
    self.assertEqual(list(situations.marth_gimps(replay, [ledge_only])),[])
    for offset, field, value in ((19, victim.percent, 90), (32, victim.x, 150),
                                 (54, victim.y, -60), (42, victim.damage, 12)):
      with self.subTest(frame=offset):
        original = field[offset]
        field[offset] = value
        self.assertEqual(list(situations.marth_gimps(replay, [episode])),[])
        field[offset] = original

  def test_edgeguard_lead_in_includes_launch_in_singles(self):
    victim = fighter(0, 0, situations.FOX, death=100)
    attacker = fighter(1, 1, situations.MARTH, death=100)
    replay = SimpleNamespace(ids=np.arange(100), players={0:victim,1:attacker}, teams=False)
    launch = situations.Hit(25,1,8,55)
    finish = situations.Hit(85,1,10,16)
    victim.hitlag[:] = 0
    episode = situations.Edgeguard(victim, 0, 65, 95, launch, (finish,), [launch, finish])
    rows = list(situations.successful_edgeguards(replay, [episode]))
    self.assertEqual(len(rows),1)
    self.assertEqual((rows[0].start,rows[0].anchor,rows[0].end),(5,65,95))
    self.assertEqual(rows[0].evidence['launch_frame'],25)
    replay.teams = True
    self.assertEqual(list(situations.successful_edgeguards(replay, [episode])),[])

  def test_edgeguard_requires_recovery_before_a_hit_for_more_than_one_percent(self):
    victim = fighter(0, 0, situations.FOX)
    attacker = fighter(1, 1, situations.MARTH, death=100)
    replay = SimpleNamespace(ids=np.arange(100), players={0: victim, 1: attacker}, teams=False)
    victim.hitlag[:] = 0
    victim.hitstun[20:45] = True
    victim.state[20:58] = 38  # DamageFall alone is insufficient.
    victim.offstage[:30] = False
    victim.deep[:35] = False
    victim.deaths = np.array([80])
    launch = situations.Hit(20, 1, 8., 55)
    combo = situations.Hit(49, 1, 10., 16)
    intercept = situations.Hit(61, 1, 8., 16)
    tick = situations.Hit(75, 1, 1.00003, 16)

    for hits in ([launch, tick], [launch, combo], [launch, combo, tick]):
      with self.subTest(hits=hits):
        victim.hits = hits
        self.assertEqual(list(situations.detect(replay, ('edgeguard',))), [])

    victim.hits = [launch, combo, intercept, tick]
    for action in (29, situations.UP_B_CHARGE):
      with self.subTest(action=action):
        victim.state[58:61] = action
        (_, window), = situations.detect(replay, ('edgeguard',))
        self.assertEqual(window.evidence['first_edgeguard_hit'], 61)
        self.assertEqual(window.evidence['hits'], 1)
        self.assertEqual(window.evidence['damage'], 8.)

  def test_teammate_contact_and_recovery_are_required(self):
    victim = fighter(0, 0, situations.FALCO)
    teammate = fighter(1, 0, situations.FOX, death=100)
    replay = SimpleNamespace(ids=np.arange(100), teams=True, floor=0, edge=68,
                             players={0:victim,1:teammate})
    victim.state[39] = 35
    victim.hits = [situations.Hit(40,1,5.,situations.SHINE_ATTACK)]
    victim.recovered[79] = True
    rows=list(situations.teammate_save_candidates(replay))
    self.assertEqual(len(rows),1)
    self.assertFalse(rows[0].evidence['counterfactual_verified'])
    victim.state[39] = 88
    victim.hitstun[39] = True
    self.assertEqual(list(situations.teammate_save_candidates(replay)),[])
    victim.state[39] = situations.HELPLESS_FALL[0]
    victim.recovered[79] = False
    self.assertEqual(list(situations.teammate_save_candidates(replay)),[])


  def test_peach_low_float_uses_second_jump_off_same_surface(self):
    peach = fighter(0, 0, situations.PEACH, death=100)
    foe = fighter(1, 1, situations.FOX, death=100)
    replay = SimpleNamespace(ids=np.arange(100), edge=68, floor=0,
                             players={0: peach, 1: foe})
    peach.state[35:38] = [179, 181, 181]
    peach.shield = np.full(100, 60.)
    peach.shield[36:] = 51.
    peach.state[38:41] = [24, 27, 341]
    peach.jumps[38:41] = [2, 0, 0]
    peach.self_x = np.zeros(100)
    clip, = situations.peach_low_floats(replay)
    self.assertEqual(clip.evidence['technique'], 'subfloat')
    self.assertEqual(clip.evidence['context'], 'out_of_shield')
    peach.shield[:] = 60.
    self.assertEqual(list(situations.peach_low_floats(replay)), [])
    peach.shield[36:] = 51.
    peach.self_x[39] = -.85
    clip, = situations.peach_low_floats(replay)
    self.assertEqual(clip.evidence['technique'], 'hyperfloat')
    peach.state[39] = 43  # A landing between jump squat and float.
    self.assertEqual(list(situations.peach_low_floats(replay)), [])
    peach.state[39] = 25
    peach.jumps[40] = 1
    self.assertEqual(list(situations.peach_low_floats(replay)), [])

  def test_grab_break_ko_allows_release_damage_but_rejects_direct_teammate_hit(self):
    holder = fighter(0, 0, situations.PEACH, death=342, frames=342)
    partner = fighter(1, 0, situations.FOX, death=342, frames=342)
    victim = fighter(2, 1, situations.FALCO, frames=342)
    replay = SimpleNamespace(ids=np.arange(342), teams=True, edge=100, floor=0,
                             players={0: holder, 1: partner, 2: victim})
    holder.y[:] = victim.y[:] = 0.
    holder.state[39] = 216
    holder.hitstun[40] = True
    holder.hits = [situations.Hit(40, 1, 9., 14)]
    victim.state[39] = 227
    victim.hitstun[40] = True
    victim.hits = [situations.Hit(40, 0, 4., 1)]
    clip, = situations.grab_break_kos(replay)
    self.assertEqual((clip.anchor, clip.end), (40, 80))
    victim.character[39] = situations.PUFF
    self.assertEqual(list(situations.grab_break_kos(replay)), [])
    victim.character[39] = situations.FALCO
    victim.x[39] = 81.9
    self.assertEqual(list(situations.grab_break_kos(replay)), [])
    victim.x[39] = 82.
    victim.first_death_after = lambda _: 340
    clip, = situations.grab_break_kos(replay)
    self.assertEqual(clip.evidence['frames_to_ko'], 300)
    victim.recovered[250] = True
    self.assertEqual(list(situations.grab_break_kos(replay)), [])
    victim.recovered[250] = False
    victim.first_death_after = lambda _: 341
    self.assertEqual(list(situations.grab_break_kos(replay)), [])
    victim.first_death_after = lambda _: 80
    victim.x[39] = 100.
    for hits in (
        [situations.Hit(40, 1, 4., 14)],
        [situations.Hit(40, 0, 4., 1), situations.Hit(60, 0, 4., 14)],
    ):
      victim.hitstun[60] = True
      victim.hits = hits
      self.assertEqual(list(situations.grab_break_kos(replay)), [])

  def test_throw_body_distinguishes_throwers_hit_from_body_contact(self):
    thrower = fighter(0, 0, situations.PEACH, death=100)
    body = fighter(2, 1, situations.FOX, death=100)
    foe = fighter(3, 1, situations.FALCO, death=100)
    replay = SimpleNamespace(ids=np.arange(100), teams=True,
                             players={0: thrower, 2: body, 3: foe})
    thrower.state[33:47] = 220
    body.state[33:42] = 240
    body.hitstun[42:49] = True
    body.combo_count = np.zeros(100)
    body.last_attack_landed = np.zeros(100)
    foe.hitstun[45] = True
    foe.hits = [situations.Hit(45, 0, 5., 1)]
    self.assertEqual(list(situations.throw_body_candidates(replay)), [])
    body.hitlag[45] = 5
    body.combo_count[45] = 1
    clip, = situations.throw_body_candidates(replay)
    self.assertEqual(clip.evidence['thrown_port'], 2)

  def test_marth_finisher_starts_near_final_link(self):
    marth = fighter(0, 0, situations.MARTH, death=100)
    victim = fighter(1, 1, situations.FALCO, death=90)
    replay = SimpleNamespace(ids=np.arange(100), teams=False,
                             players={0: marth, 1: victim})
    marth.state[75] = 69
    victim.hitstun[10:80] = True
    victim.hits = [situations.Hit(10, 0, 8., 14), situations.Hit(60, 0, 8., 14),
                   situations.Hit(75, 0, 10., 17)]
    clip, = situations.marth_finisher_kos(replay)
    self.assertEqual((clip.start, clip.anchor, clip.end), (30, 75, 90))
    victim.hits[-1] = situations.Hit(75, 0, 8., 20)
    marth.state[75] = 368
    for age, expected in ((5., 1), (6., 0)):
      marth.state_age[75] = age
      self.assertEqual(len(list(situations.marth_finisher_kos(replay))), expected)
    victim.hits = victim.hits[-1:]
    self.assertEqual(list(situations.marth_finisher_kos(replay)), [])


  def test_luigi_platform_warp_requires_an_aerial_directly_out_of_drop(self):
    luigi = fighter(0, 0, situations.LUIGI, death=100)
    replay = SimpleNamespace(stage=31, floor=0, ids=np.arange(100), players={0: luigi})
    luigi.state[28:31] = situations.PLATFORM_DROP
    luigi.state[27] = 179
    luigi.airborne[27] = False
    ground = np.full(100, 4)
    luigi.post = SimpleNamespace(ground=pa.array(ground))
    luigi.state[31:35] = [65, 65, 65, 70]
    luigi.y[27:35] = [27.2, 26.5, 25.8, 25.1, 24.4, 23.7, 23.7, 27.2]
    luigi.airborne[34] = False
    clip, = situations.luigi_platform_warp_nairs(replay)
    self.assertEqual(clip.anchor, 34)
    self.assertEqual(clip.evidence['drop_frame'], 28)
    self.assertEqual(clip.evidence['nair_frame'], 31)
    self.assertTrue(clip.evidence['shield_drop'])
    luigi.state[27] = 39
    clip, = situations.luigi_platform_warp_nairs(replay)
    self.assertFalse(clip.evidence['shield_drop'])
    for array, index, value in (
        (luigi.state, 30, 27),  # Double-jump nair is a different sequence.
        (luigi.state, 30, 29),
        (luigi.airborne, 27, True),
        (luigi.vy, 33, 1.),
        (luigi.y, 33, 27.2),
    ):
      prior = array[index]
      array[index] = value
      self.assertEqual(list(situations.luigi_platform_warp_nairs(replay)), [])
      array[index] = prior
    ground[34] = 2
    luigi.post.ground = pa.array(ground)
    self.assertEqual(list(situations.luigi_platform_warp_nairs(replay)), [])

  def test_sheik_diagonal_needle_must_hit_offstage_and_finish_the_stock(self):
    sheik = fighter(0, 0, situations.SHEIK, death=100)
    victim = fighter(1, 1, situations.FOX)
    offsets = pa.array(np.repeat([0, 1, 2], [39, 1, 61]), type=pa.int32())

    def items(values):
      return pa.ListArray.from_arrays(offsets, pa.array(values))

    projectiles = SimpleNamespace(
        id=items([7, 7]), type=items([situations.THROWN_NEEDLE] * 2), owner=items([0, 0]),
        velocity=SimpleNamespace(x=items([8., 8.]), y=items([-8., -8.])),
        position=SimpleNamespace(x=items([84., 92.]), y=items([-9., -17.])))
    replay = SimpleNamespace(ids=np.arange(100), items=projectiles, players={0: sheik, 1: victim})
    sheik.state[38] = situations.SHEIK_AIR_NEEDLE_RELEASE
    victim.hitstun[40] = True
    needle = situations.Hit(40, 0, 3., situations.SHEIK_NEEDLE_ATTACK)
    victim.hits = [needle]
    clip, = situations.sheik_diagonal_needle_kos(replay)
    self.assertEqual((clip.anchor, clip.end), (40, 80))
    sheik.state[38] = situations.SHEIK_GROUND_NEEDLE_RELEASE
    self.assertEqual(list(situations.sheik_diagonal_needle_kos(replay)), [])
    sheik.state[38] = situations.SHEIK_AIR_NEEDLE_RELEASE
    victim.hits.append(situations.Hit(65, 0, 10., 14))
    self.assertEqual(list(situations.sheik_diagonal_needle_kos(replay)), [])


if __name__ == '__main__':
  unittest.main()
