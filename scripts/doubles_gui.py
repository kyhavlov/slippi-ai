"""Shared desktop UI for the portable local doubles player."""
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from types import SimpleNamespace

from slippi_ai import local_setup
from slippi_ai.local_session import LocalSession
from slippi_ai.local_models import cached_catalog, fetch, refresh_catalog, verified

BG, FIELD, LINE = '#10141c', '#1c2330', '#303b4e'
TEXT, DIM, GREEN = '#f1f5fa', '#a2aec1', '#66ecc2'
RED, BLUE = '#ff878b', '#82b8ff'
FONT = 'Segoe UI' if os.name == 'nt' else 'DejaVu Sans'
TITLE = 'Play vs Doubles Bots'
TEAMS = (('Red', RED, '#85404d'), ('Blue', BLUE, '#395987'), ('Green', '#77e796', '#32694c'))
LEGACY_HUMAN = 'Human (adapter)'
PORTS = ('p1', 'p2', 'p3', 'p4')
# 24px tiles, in the order of the HUD stock sheet.
STOCKS = (
    'cptfalcon', 'dk', 'fox', 'gameandwatch', 'kirby', 'bowser', 'link', 'luigi',
    'mario', 'marth', 'mewtwo', 'ness', 'peach', 'pikachu', 'popo', 'jigglypuff',
    'samus', 'yoshi', 'zelda', 'falco', 'ylink', 'doc', 'roy', 'pichu', 'ganondorf', 'sheik',
)
NAMES = dict(cptfalcon='Captain Falcon', dk='Donkey Kong', gameandwatch='Mr. Game & Watch',
             popo='Ice Climbers', ylink='Young Link', doc='Dr. Mario')
DEVICES = {'GPU': 'directml' if os.name == 'nt' else 'cuda', 'CPU': 'cpu'}
LOCAL = 'Open local file…'
LOADING = 'Loading models…'
OFFLINE = 'Model list unavailable'


def fingerprint(path):
  try:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino
  except (OSError, ValueError):
    return None


def label(parent, text, size=10, color=TEXT, bold=False, **kwargs):
  return tk.Label(parent, text=text, bg=BG, fg=color, anchor='w', borderwidth=0,
                  font=(FONT, size, 'bold' if bold else 'normal'), **kwargs)


def switch_image(root, enabled):
  # Keep the native checkbutton bindings and draw just its two states.
  image = tk.PhotoImage(master=root, width=28, height=16)
  for y in range(16):
    dy = y - 7.5
    dx = int((8**2 - dy**2)**0.5 + 0.5)
    image.put(GREEN if enabled else '#47556a', to=(8-dx, y, 20+dx, y+1))
    if abs(dy) < 6:
      center = 20 if enabled else 8
      dx = int((6**2 - dy**2)**0.5 + 0.5)
      image.put(BG if enabled else TEXT, to=(center-dx, y, center+dx, y+1))
  return image


class Launcher:
  def __init__(self, root, base, play):
    self.root, self.base, self.play = root, base, play
    self.events = queue.Queue()
    self.session = LocalSession()
    self.active = False
    self.closing = False
    self.settings = base / 'settings.json'
    self.gpu = None
    self.runtime_error = ''
    self.missing = []
    self.dolphin_stamp = None
    self.dolphin_error = ''
    self.selected_dolphin = ''
    saved = local_setup.read_json(self.settings)
    self.preferred = saved.get('device')
    if self.preferred in ('CUDA', 'DirectML'):
      self.preferred = 'GPU'
    if not isinstance(self.preferred, str) or self.preferred not in DEVICES:
      self.preferred = None
    self.directory = base / 'models'
    self.catalog = cached_catalog(self.directory)
    self.catalog_pending = True
    self.deferred_catalog = None
    self.custom = saved.get('custom') if isinstance(saved.get('custom'), str) else ''
    self.saved_model = saved.get('model')
    self.choices = self.model_choices()
    self.stocks = {}
    sheet = tk.PhotoImage(file=str(Path(__file__).with_name('stock_icons.png')))
    for i, key in enumerate(STOCKS):
      icon = tk.PhotoImage(width=24, height=24)
      root.tk.call(icon, 'copy', sheet, '-from', 24*i, 0, 24*(i+1), 24)
      self.stocks[key] = icon
    # Before role switches, the character field held either a fighter or the adapter label.
    saved.setdefault('p1', LEGACY_HUMAN)
    humans = saved.get('human_ports')
    if not isinstance(humans, list):
      humans = [k for k in PORTS if saved.get(k) == LEGACY_HUMAN]
    self.is_human = {k: tk.BooleanVar(root, k in humans) for k in PORTS}
    defaults = dict(dolphin='', iso='', p1='Fox', p2='Fox', p3='Sheik',
                    p4=saved.get('teammate', 'Sheik'),
                    model=next(iter(self.choices)), device=self.preferred or 'CPU')
    self.values = {k: tk.StringVar(root, value) for k, value in defaults.items()}
    for key in (*PORTS, 'model'):
      if saved.get(key) and saved[key] != LEGACY_HUMAN:
        self.values[key].set(saved[key])
    self.controls = []
    root.title(TITLE)
    root.configure(bg=BG)
    root.resizable(False, False)
    root.protocol('WM_DELETE_WINDOW', self.close)
    style = ttk.Style(root)
    style.theme_use('clam')
    for name in ('TEntry', 'TCombobox'):
      style.configure(name, fieldbackground=FIELD, foreground=TEXT, background=FIELD,
                      bordercolor=LINE, lightcolor=FIELD, darkcolor=FIELD,
                      arrowcolor=TEXT, arrowsize=14, insertcolor=TEXT, padding=(9, 7))
      style.map(name, fieldbackground=[('readonly', FIELD)],
                foreground=[('disabled', DIM), ('readonly', TEXT)],
                background=[('active', LINE)], bordercolor=[('focus', GREEN)],
                selectbackground=[('readonly', FIELD)], selectforeground=[('readonly', TEXT)])
    for state, shade, border, accent in (
        ('Ready', '#124237', '#34a481', GREEN),
        ('Missing', '#522632', '#df6476', RED)):
      for kind in ('TEntry', 'TCombobox'):
        name = state + '.' + kind
        style.configure(name, fieldbackground=shade, lightcolor=shade, darkcolor=shade,
                        bordercolor=border, background=shade, arrowcolor=accent)
        style.map(name, fieldbackground=[('readonly', shade)],
                  selectbackground=[('readonly', shade)],
                  bordercolor=[('focus', accent), ('active', accent)])
    root.option_add('*TCombobox*Listbox.background', FIELD)
    root.option_add('*TCombobox*Listbox.foreground', TEXT)
    root.option_add('*TCombobox*Listbox.selectBackground', '#37546c')
    root.option_add('*TCombobox*Listbox.selectForeground', '#ffffff')
    root.option_add('*TCombobox*Listbox.font', (FONT, 10))
    style.configure('TButton', font=(FONT, 10, 'bold'), padding=(12, 7), foreground=TEXT,
                    background='#293446', borderwidth=0, focuscolor=GREEN)
    style.map('TButton', background=[('active', '#36465c')], foreground=[('disabled', DIM)])
    self.switch_images = (switch_image(root, False), 'selected', switch_image(root, True))
    style.layout('Port.TCheckbutton', [('Checkbutton.focus', {
        'children': [('Checkbutton.padding', {'children': [('Checkbutton.label', {})]})]})])
    style.configure('Port.TCheckbutton', background=BG, focuscolor=BLUE, padding=(2, 6))
    # Clam otherwise paints a pale rectangle under transparent switch images.
    style.map('Port.TCheckbutton', background=[('disabled', BG), ('active', BG), ('pressed', BG)])
    # Highlight the next available action. A disabled Play stays gray even on hover.
    style.configure('Action.TButton', foreground=BG, background='#56f0b5', focuscolor=BG)
    style.map('Action.TButton',
              background=[('disabled', '#252a32'), ('pressed', '#36d29a'), ('active', '#94ffd3')],
              foreground=[('disabled', '#89919c')])
    style.configure('Play.Action.TButton', font=(FONT, 11, 'bold'), padding=(20, 12))
    body = tk.Frame(root, bg=BG)
    body.pack(padx=28, pady=24, fill='both')
    top = self.row(body)
    logo = tk.Canvas(top, width=46, height=42, bg=BG, highlightthickness=0)
    logo.pack(side='left', padx=(0, 10))
    for dx, color in ((0, GREEN), (16, BLUE)):
      logo.create_polygon(dx, 6, dx+13, 6, dx+28, 21, dx+13, 36, dx, 36, dx+15, 21, fill=color)
    label(top, TITLE, 19, bold=True).pack(side='left')
    self.rule(body)
    self.fields, self.checks = {}, {}
    for key, text in [('dolphin', 'Slippi Dolphin'), ('iso', 'Melee ISO'), ('model', 'Bot model')]:
      row = self.row(body, 5)
      mark = tk.Canvas(row, width=20, height=20, highlightthickness=0, bg=BG)
      mark.pack(side='left', padx=(0, 7))
      self.checks[key] = mark
      label(row, text, width=14).pack(side='left')
      if key == 'model':
        field = self.combo(row, key, [*self.choices, LOCAL], 35)
        field.bind('<<ComboboxSelected>>', self.select_model)
        self.download = ttk.Button(row, width=11, command=self.download_model)
        self.download.pack(side='right')
      else:
        field = ttk.Entry(row, font=(FONT, 10), width=35)
        self.path_field(key, field)
        field.pack(side='left', fill='x', expand=True)
        self.controls.append(field)
        button = ttk.Button(row, width=11, text='Browse', command=lambda k=key: self.browse(k))
        button.pack(side='right')
        self.controls.append(button)
      field.pack_configure(padx=(0, 10))
      self.fields[key] = field

    strip = self.row(body, 2)
    label(strip, 'Supported characters:', 9, DIM).pack(side='left', padx=(27, 0))
    self.roster = tk.Frame(strip, bg=BG)
    self.roster.pack(side='left', padx=10)
    self.hover = label(strip, '', 9, DIM, width=17)
    self.hover.configure(anchor='e')
    self.hover.pack(side='right')
    track = tk.Frame(body, bg=LINE, height=3)
    track.pack(fill='x', pady=(9, 13))
    self.bar = tk.Frame(track, bg=GREEN)
    teams = self.row(body)
    self.seats = {}
    self.badges = {}
    self.adapters = {}
    colors = saved.get('team_colors')
    self.team_colors = (colors if isinstance(colors, list) and len(colors) == 2
                        and all(type(c) is int and c in range(3) for c in colors)
                        and colors[0] != colors[1] else [0, 1])
    self.headings = []
    self.swatches = []
    for i, ports in enumerate((('p1', 'p4'), ('p2', 'p3'))):
      side = tk.Frame(teams, bg=BG)
      side.pack(side='left', fill='x', expand=True, padx=(16*i, 16*(1-i)))
      self.team_selector(side, i)
      for key in ports:
        self.port_row(side, key)
    self.draw_colors()
    self.rule(body)
    actions = self.row(body)
    label(actions, 'Inference', color=DIM).pack(side='left', padx=(0, 10))
    self.combo_device = self.combo(actions, 'device', DEVICES, 9, expand=False)
    self.button = ttk.Button(actions, command=self.click, width=18, style='Play.Action.TButton')
    self.button.pack(side='right')
    self.status = label(body, '', 9, DIM, wraplength=520, justify='left')
    self.tip = None
    self.button.bind('<Enter>', self.show_tip)
    self.button.bind('<Leave>', self.hide_tip)
    for key in ('dolphin', 'iso', 'device'):
      self.values[key].trace_add('write', lambda *_: self.refresh())
    self.combo_device.bind('<<ComboboxSelected>>', self.select_device)
    if self.values['model'].get() == LOCAL:
      self.values['model'].set(next(iter(self.choices)))
    self.select_model()
    self.worker(self.discover, saved)
    self.worker(self.probe)
    self.worker(self.load_catalog)
    root.after(10000, self.probe_timeout)
    root.after(50, self.poll)

  def worker(self, work, *args):
    threading.Thread(target=work, args=args, daemon=True).start()

  def model_choices(self):
    choices = {model.name: key for key, model in self.catalog.items()}
    if self.custom:
      choices[Path(self.custom).name] = self.custom
    if not choices:
      choices[LOADING if self.catalog_pending else OFFLINE] = None
    return choices

  def load_catalog(self):
    try:
      catalog = refresh_catalog(self.directory)
    except Exception as exc:
      logging.warning('Cannot refresh model list: %s', exc)
      catalog = None
    self.events.put(('catalog', catalog))

  def apply_catalog(self, catalog):
    self.catalog_pending = False
    if catalog == self.catalog or (catalog is None and self.catalog):
      return
    self.catalog = catalog or {}
    self.choices = self.model_choices()
    self.fields['model'].configure(values=[*self.choices, LOCAL])
    if self.choice in self.catalog:
      selection = self.catalog[self.choice].name
    elif self.selected in self.choices:
      selection = self.selected
    elif self.saved_model in self.choices:
      selection = self.saved_model
    else:
      selection = next(iter(self.choices))
    self.values['model'].set(selection)
    self.select_model()

  def discover(self, saved):
    paths = local_setup.detect_paths(saved)
    self.events.put(('paths', paths))

  def probe(self):
    try:
      from slippi_ai.onnx_policy import gpu_available
      available = gpu_available(DEVICES['GPU'])
    except Exception:
      # A broken runtime also prevents CPU inference. Surface it in the GUI.
      logging.exception('Could not initialize the inference runtime')
      self.events.put(('runtime_error', 'Could not load the bot runtime. Extract the full ZIP '
                       'into a fresh folder. See launcher.log for details.'))
      return
    self.events.put(('gpu', available))

  def probe_timeout(self):
    if self.gpu is None:
      logging.warning('GPU check timed out after 10 seconds')
      self.finish_probe(False)

  def finish_probe(self, available):
    if self.gpu is not None:
      return
    self.gpu = available
    if not self.preferred:
      self.values['device'].set('GPU' if available else 'CPU')
    self.refresh()

  def select_device(self, event):
    self.preferred = self.values['device'].get()
    self.save()

  def show_tip(self, event):
    if self.active == 'game' or self.tip:
      return
    if not self.active:
      self.refresh()
    if not self.missing:
      return
    text = 'Wait for the model download to finish.' if self.active else '\n'.join(self.missing)
    self.tooltip(self.button, text, right=True)

  def tooltip(self, widget, text, right=False):
    self.hide_tip()
    self.tip = tk.Toplevel(self.root)
    self.tip.overrideredirect(True)
    tk.Label(self.tip, text=text, justify='left', padx=12, pady=9, highlightthickness=1,
             highlightbackground='#4b596e', background=FIELD, foreground=TEXT, font=(FONT, 10)).pack()
    self.tip.update_idletasks()
    x = widget.winfo_rootx()
    if right:
      x += widget.winfo_width() - self.tip.winfo_width()
    y = widget.winfo_rooty() - self.tip.winfo_height() - 6
    self.tip.geometry(f'+{max(0, x)}+{max(0, y)}')

  def hide_tip(self, event=None):
    if self.tip:
      self.tip.destroy()
      self.tip = None

  def row(self, parent, pady=0):
    row = tk.Frame(parent, bg=BG)
    row.pack(fill='x', pady=pady)
    return row

  def rule(self, parent):
    tk.Frame(parent, height=1, bg=LINE).pack(fill='x', pady=17)

  def combo(self, parent, key, choices, width, expand=True):
    if self.values[key].get() not in choices:
      self.values[key].set(next(iter(choices)))
    widget = ttk.Combobox(parent, state='readonly', width=width, font=(FONT, 10),
                          values=list(choices), textvariable=self.values[key])
    widget.pack(side='left', fill='x', expand=expand)
    self.controls.append(widget)
    return widget

  def team_selector(self, side, index):
    top = self.row(side)
    top.pack_configure(pady=(0, 5))
    heading = label(top, '', 11, bold=True)
    self.headings.append(heading)
    swatches = tk.Canvas(top, width=64, height=20, bg=BG, highlightthickness=1,
                         highlightbackground=BG, highlightcolor=BLUE, takefocus=True, cursor='hand2')
    swatches.pack(side='left')
    heading.pack(side='left', padx=(9, 0))
    swatches.bind('<Button-1>', lambda e: self.choose_color(index, min(2, e.x // 22)))
    for key, step in (('<Left>', -1), ('<Right>', 1), ('<space>', 1)):
      swatches.bind(key, lambda _, d=step: self.choose_color(index, (self.team_colors[index]+d) % 3))
    self.swatches.append(swatches)

  def choose_color(self, side, color):
    if self.active or self.team_colors[side] == color:
      return
    if self.team_colors[1-side] == color:
      self.team_colors[1-side] = self.team_colors[side]
    self.team_colors[side] = color
    self.draw_colors()

  def draw_colors(self):
    for heading, swatches, selected in zip(self.headings, self.swatches, self.team_colors):
      name, color, _ = TEAMS[selected]
      heading.configure(text=f'{name} team', fg=color)
      swatches.delete('all')
      for i, (_, bright, dim) in enumerate(TEAMS):
        x = 1 + i * 22
        active = i == selected
        swatches.create_polygon(x+5, 4, x+18, 4, x+13, 16, x, 16, fill=bright if active else dim,
                                activefill=bright, outline=TEXT if active else '')

  def port_row(self, side, key):
    row = self.row(side, 4)
    label(row, key.upper(), 10, DIM, True, width=3).pack(side='left')
    switch = ttk.Checkbutton(row, image=self.switch_images, variable=self.is_human[key],
                             command=self.update_seats, style='Port.TCheckbutton', cursor='hand2')
    switch.pack(side='left')
    self.controls.append(switch)

    def explain(event):
      if not self.active:
        role = 'bot' if self.is_human[key].get() else 'human'
        self.tooltip(switch, f'Switch {key.upper()} to {role}')

    switch.bind('<Enter>', explain)
    switch.bind('<Leave>', self.hide_tip)
    badge = tk.Canvas(row, width=24, height=24, highlightthickness=0, bg=BG)
    badge.pack(side='left', padx=(8, 8))
    self.badges[key] = badge
    # Reserve the same space for both roles, even when all four are human.
    slot = tk.Frame(row, bg=BG)
    slot.pack(side='left', fill='x', expand=True)
    seat = self.combo(slot, key, [self.values[key].get()], 16)
    seat.bind('<<ComboboxSelected>>', lambda _: self.pick(key))
    self.seats[key] = seat
    adapter = label(slot, 'GameCube adapter', 10, DIM)
    self.adapters[key] = adapter
    slot.configure(width=max(seat.winfo_reqwidth(), adapter.winfo_reqwidth()),
                   height=seat.winfo_reqheight())
    slot.pack_propagate(False)

  def pick(self, key):
    self.update_seats()
    if self.active == 'game' and not self.is_human[key].get():
      character = self.names[self.values[key].get()]
      self.session.changes.put((PORTS.index(key) + 1, character))
      self.save()

  def path_field(self, key, field):
    # Show the filename at rest and allow editing the full path on focus.
    value = self.values[key]
    short = tk.StringVar(self.root, Path(value.get()).name)
    value.trace_add('write', lambda *_: short.set(Path(value.get()).name))
    field.configure(textvariable=short)
    field.bind('<FocusIn>', lambda _: field.configure(textvariable=value))
    field.bind('<FocusOut>', lambda _: field.configure(textvariable=short))

  def browse(self, key):
    types = {'iso': ('Melee disc', '*.iso *.gcm *.rvz *.ciso'),
             'model': ('ONNX model', '*.onnx'), 'dolphin': (
                 'Slippi Dolphin', '*.exe' if os.name == 'nt' else '*.AppImage')}
    path = filedialog.askopenfilename(parent=self.root, filetypes=[types[key], ('All files', '*')])
    if path and key == 'dolphin':
      self.selected_dolphin = path
      self.dolphin_stamp = None
    if path and key != 'model':
      self.values[key].set(path)
    return path

  def set_roster(self, characters):
    self.names = {NAMES.get(c, c.title()): c for c in characters}
    for tile in self.roster.winfo_children():
      tile.destroy()
    self.hover.configure(text='')
    if not self.names:
      label(self.roster, '—', 9, DIM, pady=4).pack()
    for i, (name, code) in enumerate(self.names.items()):
      icon = self.stocks.get(code)
      tile = label(self.roster, '' if icon else name, 9, image=icon or '')
      tile.grid(row=i//13, column=i%13, padx=3)
      tile.bind('<Enter>', lambda _, n=name: self.hover.configure(text=n))
      tile.bind('<Leave>', lambda _: self.hover.configure(text=''))
    for key, seat in self.seats.items():
      choice = self.values[key]
      if self.names and choice.get() not in self.names:
        choice.set(next(iter(self.names)))
      seat.configure(height=14, values=sorted(self.names))
    self.update_seats()

  def update_seats(self, event=None):
    self.hide_tip()
    for key, badge in self.badges.items():
      badge.delete('all')
      seat, adapter = self.seats[key], self.adapters[key]
      if self.is_human[key].get():
        seat.pack_forget()
        adapter.pack(fill='both', expand=True)
        # Controller silhouette, D-pad and buttons.
        badge.create_polygon(2, 20, 1, 17, 4, 6, 7, 5, 17, 5, 20, 6, 23, 17, 22, 20,
                             19, 20, 15, 16, 9, 16, 5, 20, fill=DIM, smooth=True)
        badge.create_line(5, 11, 10, 11, fill=BG, width=2)
        badge.create_line(8, 8, 8, 13, fill=BG, width=2)
        for x, y in ((14, 11), (17, 8)):
          badge.create_oval(x, y, x+2, y+2, fill=BG, outline=BG)
      else:
        adapter.pack_forget()
        seat.pack(fill='x', expand=True)
        if icon := self.stocks.get(self.names.get(self.values[key].get())):
          badge.create_image(12, 12, image=icon)
    self.refresh()

  def select_model(self, event=None):
    selection = self.values['model']
    if selection.get() == LOCAL:
      path = self.browse('model')
      if not path:
        selection.set(self.selected)
        return
      self.custom = path
      self.choices = self.model_choices()
      self.fields['model'].configure(values=[*self.choices, LOCAL])
      selection.set(Path(path).name)
    self.selected = selection.get()
    self.choice = self.choices[self.selected]
    self.model = self.catalog.get(self.choice)
    self.model_path = (self.directory / (self.choice + '.onnx') if self.model
                       else Path(self.choice) if self.choice else None)
    self.stamp = None
    self.model_error = ''
    self.checking = self.model_path is not None and self.model_path.is_file()
    self.set_roster(self.model.characters if self.model else ())
    if self.checking:
      self.worker(self.check_model, self.model, self.model_path)

  def check_model(self, model, path):
    try:
      stamp = fingerprint(path)
      if model:
        if not verified(model, path):
          raise ValueError('Model verification failed. Download it again.')
        roster = model.characters
      else:
        from slippi_ai.onnx_policy import Agent
        roster = Agent(path, device='cpu').config['characters']
      self.events.put(('verified', (model, path, stamp, roster, '')))
    except Exception as exc:
      logging.warning('Model validation failed: %s', exc)
      message = ('Model verification failed. Download it again.' if model else
                 'Choose a valid local model.')
      self.events.put(('verified', (model, path, None, None, message)))

  def check_dolphin(self, stamp):
    try:
      version = local_setup.dolphin_version(stamp[0])
      logging.info('Found Slippi Dolphin %s', version)
      error = ''
    except ValueError as exc:
      error = str(exc)
    except Exception:
      logging.exception('Could not check Dolphin')
      error = 'Could not check Slippi Dolphin. Browse to the installed version and retry.'
    self.events.put(('version', (stamp, error)))

  def mark(self, key, ready):
    color = GREEN if ready else RED
    icon = self.checks[key]
    icon.delete('all')
    icon.create_oval(1, 1, 18, 18, fill=color, outline='')
    if ready:
      icon.create_line(5, 10, 8, 13, 14, 6, fill=BG, width=2)
    else:
      icon.create_line(10, 5, 10, 11, fill=BG, width=2)
      icon.create_oval(9, 13, 11, 15, fill=BG, outline='')
    widget = self.fields[key]
    kind = 'Ready' if ready else 'Missing'
    widget.configure(style=kind + '.' + widget.winfo_class())

  def refresh(self):
    if self.active:
      return
    previous = self.missing
    self.missing = []
    for key, valid, hint in (
        ('dolphin', local_setup.is_dolphin, 'Choose the Slippi Dolphin executable.'),
        ('iso', local_setup.is_melee, 'Choose a Melee NTSC 1.02 disc image.')):
      path = Path(self.values[key].get().strip())
      ready = valid(path)
      if key == 'dolphin' and ready:
        stamp = (path, fingerprint(path))
        # Don't execute an AppImage as a side effect of typing into the field.
        if path.suffix.lower() == '.appimage' and str(path) != self.selected_dolphin:
          ready, hint = False, 'Choose your Slippi AppImage with Browse to check its version.'
        else:
          if self.dolphin_stamp != stamp:
            self.dolphin_stamp = stamp
            self.dolphin_error = 'Checking Slippi Dolphin version…'
            self.worker(self.check_dolphin, stamp)
          if self.dolphin_error:
            ready, hint = False, self.dolphin_error
      self.mark(key, ready)
      if not ready:
        self.missing.append(hint)

    ready = self.stamp is not None and self.stamp == fingerprint(self.model_path)
    bots = any(not seat.get() for seat in self.is_human.values())
    builtin = self.model is not None
    if bots:
      self.mark('model', ready)
      if not self.choice:
        self.missing.append(LOADING if self.catalog_pending else
                            'Could not load the model list. Retry or open a local model.')
      elif self.checking:
        self.missing.append('Wait for model verification.')
      elif not ready:
        self.missing.append(self.model_error or (
            'Download the selected bot model.' if builtin else 'Choose a valid local model.'))
      if self.runtime_error:
        self.missing.append(self.runtime_error)
      elif self.gpu is None and self.preferred != 'CPU':
        self.missing.append('Checking GPU support…')
      elif self.gpu is False and self.values['device'].get() == 'GPU':
        self.missing.append('GPU unavailable. Select CPU to play.')
    else:
      self.checks['model'].delete('all')
      self.fields['model'].configure(style='TCombobox')
    self.combo_device.state(['!disabled' if bots else 'disabled'])
    caption = ('Optional' if not bots else 'Checking…' if self.checking else 'Ready' if ready else
               'Download' if builtin else 'Browse')
    if bots and not self.choice:
      caption = 'Loading…' if self.catalog_pending else 'Retry'
    enabled = bots and not ready and not self.checking and (bool(self.choice) or not self.catalog_pending)
    self.download.configure(text=caption, state='normal' if enabled else 'disabled',
                            style='Action.TButton' if enabled and builtin else 'TButton')
    if previous != self.missing:
      self.hide_tip()
    self.button.configure(text='Play doubles', state='disabled' if self.missing else 'normal')
    self.set_status(self.missing[0] if self.missing else '', DIM)

  def set_status(self, text, color=TEXT):
    self.status.configure(text=text, fg=color)
    if text:
      self.status.pack(fill='x', pady=(14, 0))
    else:
      self.status.pack_forget()

  def save(self):
    values = {k: v.get().strip() for k, v in self.values.items()}
    values.update(custom=self.custom, device=self.preferred, team_colors=self.team_colors,
                  human_ports=[k for k in PORTS if self.is_human[k].get()])
    try:
      self.settings.write_text(json.dumps(values, indent=2), encoding='utf-8')
      return True
    except OSError:
      self.set_status('Extract the ZIP to a writable folder and try again.', RED)
      return False

  def close(self):
    if not self.active:
      self.save()
      self.root.destroy()
    else:
      self.closing = True
      self.root.withdraw()
      self.session.stop()

  def begin(self, activity):
    self.active = activity
    self.hide_tip()
    self.session = LocalSession()
    self.bar.place_forget()
    self.button.state(['disabled'])
    for swatches in self.swatches:
      swatches.configure(state='disabled', cursor='arrow')
    for field in self.controls:
      if activity != 'game' or field not in self.seats.values():
        field.state(['disabled'])

  def download_model(self):
    if self.active:
      self.session.stop()
      self.download.state(['disabled'])
      return
    if not self.choice:
      self.catalog_pending = True
      self.worker(self.load_catalog)
      self.refresh()
      return
    if not self.model:
      self.values['model'].set(LOCAL)
      self.select_model()
      return
    if not self.save():
      return
    self.begin('download')
    self.set_status('Connecting to Dropbox…')
    self.download.configure(text='Cancel', style='TButton')
    self.worker(self.transfer, self.model)

  def transfer(self, model):
    def progress(done, size):
      if self.session.stopped.is_set():
        raise InterruptedError()
      self.events.put(('progress', 100 * done / size))

    try:
      path = fetch(model, self.directory, progress)
      self.events.put(('downloaded', fingerprint(path)))
    except InterruptedError:
      self.events.put(('done', None))
    except Exception:
      logging.exception('Unable to download model')
      self.events.put(('error', 'Download failed. Check your connection and retry.'))

  def click(self):
    if self.active:
      self.session.stop()
      self.button.state(['disabled'])
      self.set_status('Stopping…')
      return
    self.refresh()
    if self.missing or not self.save():
      return
    values = {k: v.get().strip() for k, v in self.values.items()}
    self.begin('game')
    self.download.state(['disabled'])
    self.button.configure(text='Starting…')
    self.set_status('Starting…')
    args = SimpleNamespace(model=self.model_path, device=DEVICES[values['device']], threads=2,
                           seed=None, check=False, dolphin=Path(values['dolphin']),
                           iso=Path(values['iso']), team_colors=tuple(self.team_colors),
                           ports=['human' if self.is_human[k].get() else self.names[values[k]]
                                  for k in PORTS])
    self.worker(self.run, args)

  def run(self, args):
    try:
      result = self.play(args, lambda text: self.events.put(('status', text)),
                         lambda device: self.events.put(('game', device)), self.session)
      self.events.put(('done', result))
    except InterruptedError:
      self.events.put(('done', None))
    except Exception as exc:
      if self.session.stopped.is_set():
        self.events.put(('done', None))
        return
      logging.exception('Unable to play')
      self.events.put(('error', str(exc) or type(exc).__name__))

  def poll(self):
    while not self.events.empty():
      event, value = self.events.get_nowait()
      if event == 'paths':
        for key, path in zip(('dolphin', 'iso'), value):
          if not self.values[key].get():
            if key == 'dolphin':
              self.selected_dolphin = path
            self.values[key].set(path)
      elif event == 'version':
        stamp, error = value
        if self.dolphin_stamp == stamp:
          self.dolphin_error = error
          self.refresh()
      elif event == 'gpu':
        self.finish_probe(value)
      elif event == 'runtime_error':
        self.runtime_error = value
        self.gpu = False
        self.refresh()
      elif event == 'catalog':
        if self.active:
          self.deferred_catalog = value or {}
        else:
          self.apply_catalog(value)
      elif event == 'verified':
        model, path, stamp, roster, error = value
        if model == self.model and path == self.model_path:
          self.stamp, self.model_error = stamp, error
          self.checking = False
          if roster and tuple(self.names.values()) != tuple(roster):
            self.set_roster(roster)
          else:
            self.refresh()
      elif event == 'progress':
        self.bar.place(relwidth=value / 100, relheight=1)
        self.set_status('Verifying download…' if value == 100 else
                        f'Downloading model…  {value:.0f}%')
      elif event == 'status':
        self.set_status(value)
      elif event == 'game':
        if self.session.stopped.is_set():
          continue
        self.button.configure(text='End session', state='normal')
        self.set_status('')
      else:
        self.active = False
        self.hide_tip()
        if self.closing:
          self.root.destroy()
          return
        for swatches in self.swatches:
          swatches.configure(state='normal', cursor='hand2')
        for field in self.controls:
          field.state(['!disabled'])
        if event == 'downloaded':
          self.stamp, self.model_error = value, ''
        if self.deferred_catalog is not None:
          self.apply_catalog(self.deferred_catalog or None)
          self.deferred_catalog = None
        self.refresh()
        self.bar.place_forget()
        if event != 'downloaded' and value:
          self.set_status(value, RED if event == 'error' else DIM)
    self.root.after(50, self.poll)


def launch(base, play):
  root = tk.Tk()
  try:
    logging.basicConfig(level=logging.INFO, filename=base / 'launcher.log', filemode='w')
  except OSError:
    from tkinter import messagebox
    messagebox.showerror(TITLE, 'Extract the ZIP to a folder you can write to, then try again.')
    root.destroy()
    return
  # Native libraries and Dolphin write directly to stderr, outside Python
  # logging. Keep those diagnostics available without flooding the terminal.
  if sys.platform == 'linux' and getattr(sys, 'frozen', False):
    try:
      with (base / 'native.log').open('w') as native:
        os.dup2(native.fileno(), 2)
    except OSError:
      logging.exception('Could not redirect native diagnostics')
  Launcher(root, base, play)
  root.mainloop()
