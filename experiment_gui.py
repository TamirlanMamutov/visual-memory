"""Local desktop launcher for the CS230 experiments: the JPoSE EPIC baseline,
TempRet (EK-100 retrieval), EAGLE (Ego4D VQ2D) and the Ego-Exo4D review tools."""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser
from experiment_paths import HERE, ROOT, project_dir

LOCAL_PYTHON = Path('.venv') / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
PYTHON = './' + LOCAL_PYTHON.as_posix() if (HERE / LOCAL_PYTHON).is_file() else 'python'
# GPU training environment (CUDA PyTorch, open_clip, transformers, PyAV):
# <project>/cs230-venv/env, or set CS230_PYTHON.
GPU_ENV = project_dir('cs230-venv') / 'env' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
TRAIN_PYTHON = os.environ.get('CS230_PYTHON') or (str(GPU_ENV) if GPU_ENV.is_file() else PYTHON)
CACHE = Path(os.environ.get('CS230_CACHE', project_dir('cs230-cache')))
PROGRESS = re.compile(r'(?:step|iter|\[)\s*(\d+)/(\d+)')

def format_command(argv):
    """Resolve portable arguments into an absolute, copyable shell command."""
    argv = [str(arg) for arg in argv]
    if argv[0] == 'python':
        interpreter = Path(sys.executable)
        if os.name == 'nt' and interpreter.name.lower() == 'pythonw.exe':
            interpreter = interpreter.with_name('python.exe')
        argv[0] = os.path.abspath(interpreter)
    else:
        argv[0] = os.path.abspath(HERE / argv[0])
    for i in range(1, len(argv)):
        if argv[i].startswith(('./', '../', '.\\', '..\\')):
            argv[i] = os.path.abspath(HERE / argv[i])
    if os.name == 'nt':
        # PowerShell needs the call operator for a quoted executable. Single
        # quotes also keep dollar signs and backticks literal in every argument.
        return '& ' + ' '.join("'" + str(arg).replace("'", "''") + "'" for arg in argv)
    return shlex.join([str(arg) for arg in argv])


def _int(value, name, lo, hi):
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f'{name} must be a whole number.')
    if not lo <= n <= hi:
        raise ValueError(f'{name} must be between {lo:,} and {hi:,}.')
    return str(n)


def _float(value, name):
    try:
        x = float(value)
    except ValueError:
        raise ValueError(f'{name} must be a number.')
    if x <= 0:
        raise ValueError(f'{name} must be positive.')
    return str(x)


def tempret_args(o):
    a = ['--mode', o['mode'], '--backbone', o['backbone'],
         '--frames', _int(o['frames'], 'Frames per clip', 1, 16),
         '--batch-size', _int(o['batch'], 'Batch size', 2, 4096), '--lr', _float(o['lr'], 'Learning rate'),
         '--max-train-clips', _int(o['max_train'], 'Max train clips', 0, 10**7),
         '--max-test-clips', _int(o['max_test'], 'Max test clips', 0, 10**7)]
    if o['no_temporal']: a.append('--no-temporal')
    if o['no_rerank']: a.append('--no-rerank')
    if o['mode'] == 'full':   # full fine-tuning on 12 GB: gradient caching (exact batch) + 8-bit AdamW
        a += ['--chunk-size', '8', '--optimizer', 'adamw8bit']
    return a


def eagle_args(o):
    a = ['--iters', _int(o['iters'], 'Iterations', 1, 10**7), '--batch-size', _int(o['batch'], 'Batch size', 1, 256),
         '--lr', _float(o['lr'], 'Learning rate'), '--seq-len', _int(o['seq'], 'Sequence length', 2, 32),
         '--rho', _float(o['rho'], 'rho'),
         '--max-train-queries', _int(o['max_train'], 'Max train queries', 0, 10**7),
         '--max-eval-queries', _int(o['max_eval'], 'Max eval queries', 0, 10**7)]
    for flag in ('no_amm', 'no_glm', 'no_visor', 'no_egotracks'):
        if o[flag]: a.append('--' + flag.replace('_', '-'))
    return a


def commands(epochs='1', tempret=None, eagle=None, checkpoint=None, run_dir=None):
    n = int(epochs)
    if not 1 <= n <= 10000:
        raise ValueError('Choose between 1 and 10,000 epochs.')
    cmds = {
        'EPIC pretrained evaluation': [PYTHON, '-u', './run_epic_baseline.py', '--epochs', '0'],
        'EPIC training and validation': [PYTHON, '-u', './run_epic_baseline.py', '--epochs', str(n)],
        'EPIC retrieval error analysis': [PYTHON, '-u', './inspect_epic_retrieval.py'],
        'Ego-Exo4D dataset check': [PYTHON, '-u', './check_egoexo_dataset.py', '--sample-json', '10'],
        'Ego-Exo4D prepare query review': [PYTHON, '-u', './prepare_egoexo_review.py'],
    }
    if tempret is not None:
        base = [TRAIN_PYTHON, '-u', './run_tempret.py'] + tempret_args(tempret)
        ep = _int(tempret['epochs'], 'Epochs', 1, 10000)
        cmds['TempRet decode frames + cache features'] = base + ['--epochs', ep, '--extract-only']
        cmds['TempRet train + evaluate'] = base + ['--epochs', ep]
        cmds['TempRet zero-shot CLIP evaluation'] = base + ['--epochs', '0']
        if checkpoint:
            cmds['TempRet evaluate checkpoint'] = base + ['--epochs', '0', '--checkpoint', checkpoint]
            cmds['TempRet continue training'] = base + ['--epochs', ep, '--checkpoint', checkpoint]
            cmds['TempRet train reranker only'] = base + ['--epochs', '0', '--rerank-only', '--checkpoint', checkpoint]
    if eagle is not None:
        base = [TRAIN_PYTHON, '-u', './run_eagle.py'] + eagle_args(eagle)
        cmds['EAGLE prepare SAM pseudo-masks'] = base + ['--stage', 'prepare']
        cmds['EAGLE train'] = base + ['--stage', 'train']
        cmds['EAGLE prepare + train + evaluate'] = base + ['--stage', 'all']
        if checkpoint:
            cmds['EAGLE evaluate checkpoint'] = base + ['--stage', 'evaluate', '--checkpoint', checkpoint]
            cmds['EAGLE continue training'] = base + ['--stage', 'train', '--checkpoint', checkpoint]
        if run_dir:   # settings come from the interrupted run, so the form values are not passed
            cmds['EAGLE resume interrupted run'] = [TRAIN_PYTHON, '-u', './run_eagle.py', '--stage', 'all', '--resume', run_dir]
    return cmds


def _load(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _mir(m):
    return f"mAP {m['mAP']['AVG']:.2f} · nDCG {m['nDCG']['AVG']:.2f}  (V2T {m['mAP']['V2T']:.1f}/{m['nDCG']['V2T']:.1f}, T2V {m['mAP']['T2V']:.1f}/{m['nDCG']['T2V']:.1f})"


def saved_metrics():
    """(run, experiment, metrics text, sort key) rows for every saved result."""
    rows = []
    for run in (HERE / 'output').glob('epic-baseline-*'):
        for stage, label in [('pretrained', 'JPoSE pretrained'), ('trained-validation', 'JPoSE trained')]:
            result = _load(run / (stage + '.json'))
            try:
                m = result['metrics']
                epochs = (_load(run / 'run.json') or {}).get('epochs', '?')
                rows.append((run.name, label if stage == 'pretrained' else f'{label} ({epochs} ep)',
                             f"nDCG {m['nDCG']['AVG']:.3f} · mAP {m['mAP']['AVG']:.3f}"))
            except (TypeError, KeyError):
                continue
    for run in (HERE / 'output').glob('tempret-*'):
        cfg = _load(run / 'config.json') or {}
        desc = f"{cfg.get('backbone', '?')} {cfg.get('mode', '')}"
        scope = 'full' if cfg.get('full_benchmark') else f"subset {cfg.get('test_clips', '?')} clips"
        if cfg and cfg.get('map_definition') != 'official':
            scope += '; mAP under-reported (pre-fix metric)'
        res = _load(run / 'metrics.json')
        if res and 'final' in res:
            ep = cfg.get('epochs', 0)
            name = (f"TempRet {desc}, {ep} ep" if ep else 'TempRet reranker stage' if cfg.get('rerank_only')
                    else 'TempRet checkpoint eval' if cfg.get('checkpoint') else 'Zero-shot CLIP')
            for kind in ('rerank', 'dual'):
                if kind in res['final']:
                    alpha = f" a={res['final']['rerank_alpha']}" if kind == 'rerank' and 'rerank_alpha' in res['final'] else ''
                    rows.append((run.name, f"{name} [{'reranked' + alpha if kind == 'rerank' else 'dual'}; {scope}]", _mir(res['final'][kind])))
        else:
            hist = [json.loads(l) for l in (run / 'history.jsonl').read_text().splitlines()] if (run / 'history.jsonl').exists() else []
            if hist:
                h = hist[-1]
                state = 'stopped/partial' if not (run / 'COMPLETE').exists() else 'done'
                rows.append((run.name, f"TempRet {desc} [epoch {h['epoch']} of {cfg.get('epochs', '?')}, {state}]",
                             f"mAP {h['mAP_AVG']:.2f} · nDCG {h['nDCG_AVG']:.2f} (dual, {scope})"))
    for run in (HERE / 'output').glob('eagle-*'):
        # metrics.json written before the official all-queries scorer has no 'pairing' and was scored
        # large-only; eagle_rescore.py writes the official score to metrics_official.json.
        res = _load(run / 'metrics_official.json') or _load(run / 'metrics.json')
        if res and res.get('final'):
            m = res['final']
            scope = f"{m.get('queries', '?')} queries" if res.get('pairing') == 'all' else 'old large-only scorer; run eagle_rescore.py'
            rows.append((run.name, f"EAGLE [{res.get('split', 'val')}, {scope}]",
                         f"tAP25 {m.get('tAP25', 0):.3f} · stAP25 {m.get('stAP25', 0):.3f} · Rec {m.get('Rec', 0):.2f} · Succ {m.get('Succ', 0):.2f}"))
        elif (run / 'history.jsonl').exists():
            lines = (run / 'history.jsonl').read_text().splitlines()
            if lines:
                h = json.loads(lines[-1])
                rows.append((run.name, f"EAGLE training [iter {h['iter']}]",
                             f"L_seg {h['seg']:.4f} · L_tck {h['tck']:.5f} · "
                             + (f"object IoU>0.5 {h['pos_iou50']:.3f} · mIoU {h['pos_miou']:.3f} · empty ok {h['neg_empty']:.3f}"
                                if 'pos_iou50' in h else f"frames IoU>0.5 {h['frame_iou50']:.3f} (old metric)")))
    rows.sort(key=lambda r: (re.search(r'\d{8}-\d{6}', r[0]) or re.search('', '')).group(0), reverse=True)  # newest first
    reference = HERE / 'results' / 'baseline.json'
    if reference.exists():
        for item in json.loads(reference.read_text(encoding='utf-8'))['models']:
            rows.append(('reference-20261107', item['model'] + ' [reference]',
                         f"nDCG {item['nDCG']:.3f} · mAP {item['mAP']:.3f}"))
    rows.append(('paper', 'TempRet paper, EK-100 MIR test [reference]', 'mAP 67.97 · nDCG 82.92  (V2T 70.91/84.42, T2V 65.03/81.41)'))
    rows.append(('paper', 'EAGLE paper, VQ2D val [reference]', 'tAP25 0.470 · stAP25 0.420 · Rec 52.09 · Succ 61.29'))
    return rows


def data_summary():
    """Short description of locally available data for each new experiment."""
    epic = sorted(p.stem for p in (ROOT / 'EPIC-KITCHENS').glob('P*/videos/*.MP4'))
    clips = ROOT / 'Ego4D' / 'v2' / 'clips'
    n_clips = len(list(clips.glob('*.mp4'))) if clips.is_dir() else 0
    partial = len(list(clips.glob('*.part'))) if clips.is_dir() else 0
    visor = (ROOT / 'EPIC-KITCHENS-VISOR' / 'GroundTruth-SparseAnnotations').is_dir()
    parts = sorted({v.split('_')[0] for v in epic})
    return (f"EPIC videos: {len(epic)} ({', '.join(parts) or 'none'}) of 700 · "
            f"Ego4D VQ2D clips: {n_clips:,} of 5,823{f' (+{partial} downloading)' if partial else ''} · "
            f"VISOR: {'found' if visor else 'not downloaded'}")


class Launcher:
    def __init__(self, root):
        self.root = root
        self.root.title('CS230 · EPIC, Ego4D & Ego-Exo4D experiments')
        self.root.geometry('1280x940')
        self.root.minsize(1060, 760)
        self.messages = queue.Queue()
        self.process = None
        self.busy = False
        self.stopping = False
        self.run_dir = None
        self.stage = ''
        self.offsets = {}
        self.action_buttons = []
        self.epochs = tk.StringVar(value='1')
        self.status = tk.StringVar(value='Ready · select an experiment')
        self.command = tk.StringVar(value='Copied commands use absolute paths detected on this machine.')
        self.dataset_status = tk.StringVar(value='Run the dataset check to inspect local Ego-Exo4D coverage.')
        self.data_status = tk.StringVar(value=data_summary())
        self.progress_text = tk.StringVar(value='')
        self.tr = {k: tk.StringVar(value=v) for k, v in dict(
            mode='frozen', backbone='ViT-L-14', epochs='10', batch='64', lr='1.8e-5', frames='8',
            max_train='0', max_test='0').items()}
        self.tr.update(no_temporal=tk.BooleanVar(value=False), no_rerank=tk.BooleanVar(value=False))
        self.eg = {k: tk.StringVar(value=v) for k, v in dict(
            iters='25000', batch='4', lr='0.0025', seq='4', rho='1.0', max_train='0', max_eval='0').items()}
        self.eg.update(no_amm=tk.BooleanVar(value=False), no_glm=tk.BooleanVar(value=False),
                       no_visor=tk.BooleanVar(value=False), no_egotracks=tk.BooleanVar(value=False))
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10))
        style.configure('Title.TLabel', font=('Segoe UI', 21, 'bold'))
        style.configure('Sub.TLabel', foreground='#536578')
        style.configure('TButton', padding=(10, 6))
        style.configure('Treeview', rowheight=25)
        outer = ttk.Frame(root, padding=18)
        outer.pack(fill='both', expand=True)
        ttk.Label(outer, text='CS230 experiment launcher', style='Title.TLabel').pack(anchor='w')
        self.note(outer, f'Python (baseline tools): {PYTHON}    ·    Python (GPU training): {TRAIN_PYTHON}', pady=(2, 0))
        self.note(outer, textvariable=self.data_status, pady=(0, 8))
        tabs = ttk.Notebook(outer)
        tabs.pack(fill='x')
        self.build_tempret(tabs)
        self.build_eagle(tabs)
        self.build_jpose(tabs)
        self.build_egoexo(tabs)
        bar = ttk.Frame(outer); bar.pack(fill='x', pady=(10, 4))
        ttk.Label(bar, textvariable=self.status).pack(side='left')
        self.stop_button = ttk.Button(bar, text='Stop current run', command=self.stop, state='disabled')
        self.stop_button.pack(side='right')
        ttk.Button(bar, text='Open results folder', command=lambda: self.open_path(HERE / 'output')).pack(side='right', padx=6)
        ttk.Button(bar, text='Open checkpoints folder', command=lambda: self.open_path(CACHE)).pack(side='right')
        prog = ttk.Frame(outer); prog.pack(fill='x', pady=(0, 6))
        self.progress = ttk.Progressbar(prog, mode='determinate', maximum=1.0)
        self.progress.pack(side='left', fill='x', expand=True)
        ttk.Label(prog, textvariable=self.progress_text, width=48).pack(side='left', padx=(8, 0))
        command_box = ttk.LabelFrame(outer, text='Command (PowerShell)' if os.name == 'nt' else 'Command (shell)', padding=6)
        command_box.pack(fill='x', pady=(0, 6))
        line = ttk.Frame(command_box); line.pack(fill='x')
        ttk.Entry(line, textvariable=self.command, state='readonly').pack(side='left', fill='x', expand=True)
        ttk.Button(line, text='Copy command', command=self.copy_command).pack(side='left', padx=(6, 0))
        results = ttk.LabelFrame(outer, text='Saved results · double-click a row to open its folder', padding=6)
        results.pack(fill='x')
        self.table = ttk.Treeview(results, columns=('run', 'model', 'metrics'), show='headings', height=7)
        for key, label, width in [('run', 'Run', 230), ('model', 'Experiment', 420), ('metrics', 'Metrics', 560)]:
            self.table.heading(key, text=label); self.table.column(key, width=width, stretch=key != 'run')
        self.table.pack(fill='x')
        self.table.bind('<Double-1>', self.open_selected_run)
        foot = ttk.Frame(results); foot.pack(fill='x')
        ttk.Button(foot, text='Refresh', command=self.refresh).pack(side='right', pady=(4, 0))
        self.note(foot, textvariable=self.dataset_status, side='left', fill='x', expand=True, pady=(4, 0))
        logbox = ttk.LabelFrame(outer, text='Live output', padding=6)
        logbox.pack(fill='both', expand=True, pady=(8, 0))
        self.log = tk.Text(logbox, height=8, bg='#132133', fg='#d6e6f5', insertbackground='white', font=('Consolas', 10), wrap='word', state='disabled')
        scroll = ttk.Scrollbar(logbox, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y'); self.log.pack(fill='both', expand=True)
        self.refresh()
        self.fit_to_screen()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(400, self.poll)

    def fit_to_screen(self):
        """Size the window to its content, capped by the screen, so the live
        output panel is visible at any display scaling."""
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        avail_w, avail_h = sw - 40, sh - 90  # leave room for the taskbar and title bar
        if self.root.winfo_reqheight() > avail_h:  # short screen: shrink the two lists
            self.table.configure(height=4); self.log.configure(height=5)
            self.root.update_idletasks()
        scale = float(self.root.tk.call('tk', 'scaling')) / (96 / 72)
        w = min(max(int(1280 * scale), self.root.winfo_reqwidth()), avail_w)
        h = min(self.root.winfo_reqheight() + 20, avail_h)
        self.root.geometry(f'{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (avail_h - h) // 2)}')
        self.root.minsize(min(int(900 * scale), avail_w), min(int(640 * scale), avail_h))

    # ------------------------------------------------------------ tabs ----
    def note(self, parent, text='', textvariable=None, side=None, fill='x', expand=False, **pack):
        """Grey hint text that wraps to the width it is given."""
        label = ttk.Label(parent, text=text, textvariable=textvariable, style='Sub.TLabel', justify='left')
        label.pack(side=side, fill=fill, expand=expand, anchor='w', **pack)
        label.bind('<Configure>', lambda e: label.configure(wraplength=max(200, e.width - 4)))
        return label

    def form(self, parent, fields, vars_):
        grid = ttk.Frame(parent); grid.pack(fill='x', pady=(0, 6))
        for i, (key, label, widget, extra) in enumerate(fields):
            r, c = divmod(i, 4)
            ttk.Label(grid, text=label).grid(row=r, column=2 * c, sticky='w', padx=(0 if c == 0 else 14, 4), pady=2)
            if widget == 'combo':
                w = ttk.Combobox(grid, textvariable=vars_[key], values=extra, width=12, state='readonly')
            else:
                w = ttk.Entry(grid, textvariable=vars_[key], width=10)
            w.grid(row=r, column=2 * c + 1, sticky='w', pady=2)
        return grid

    def checks(self, parent, items, vars_):
        line = ttk.Frame(parent); line.pack(fill='x', pady=(0, 6))
        for key, label in items:
            ttk.Checkbutton(line, text=label, variable=vars_[key]).pack(side='left', padx=(0, 16))

    def buttons(self, parent, items):
        """A row of action buttons that wraps onto further lines when narrow."""
        line = ttk.Frame(parent); line.pack(fill='x')
        row = []
        for text, action in items:
            b = ttk.Button(line, text=text, command=action if callable(action) else (lambda a=action: self.start(a)))
            row.append(b); self.action_buttons.append(b)
        state = {'width': None, 'rows': []}

        def reflow(width):
            if width == state['width']:
                return
            state['width'] = width
            for b in row:
                b.pack_forget()
            for f in state['rows']:
                f.destroy()
            state['rows'] = []
            used = width + 1  # forces a new line for the first button
            for b in row:
                need = b.winfo_reqwidth() + 6
                if used + need > width:
                    f = ttk.Frame(line); f.pack(fill='x', pady=(0, 4)); state['rows'].append(f); used = 0
                b.pack(in_=state['rows'][-1], side='left', padx=(0, 6)); b.lift(state['rows'][-1])
                used += need

        line.bind('<Configure>', lambda e: reflow(e.width))
        reflow(10 ** 6)

    def build_tempret(self, tabs):
        tab = ttk.Frame(tabs, padding=12); tabs.add(tab, text='TempRet · EK-100 retrieval')
        self.note(tab, 'CLIP dual encoder + temporal transformer, SMS loss, ITM cross-encoder reranking (arXiv 2605.24470).', pady=(0, 6))
        self.form(tab, [
            ('mode', 'Mode', 'combo', ['frozen', 'full']), ('backbone', 'CLIP backbone', 'combo', ['ViT-L-14', 'ViT-B-16', 'ViT-B-32']),
            ('epochs', 'Epochs', 'entry', None), ('batch', 'Batch size', 'entry', None),
            ('lr', 'Learning rate', 'entry', None), ('frames', 'Frames / clip', 'entry', None),
            ('max_train', 'Max train clips (0 = all)', 'entry', None), ('max_test', 'Max test clips (0 = all)', 'entry', None)], self.tr)
        self.checks(tab, [('no_temporal', 'Ablation: no temporal transformer'), ('no_rerank', 'Ablation: no reranking')], self.tr)
        self.buttons(tab, [('Decode frames + cache features', 'TempRet decode frames + cache features'),
                           ('Train + evaluate', 'TempRet train + evaluate'),
                           ('Zero-shot CLIP eval', 'TempRet zero-shot CLIP evaluation'),
                           ('Evaluate checkpoint…', lambda: self.with_checkpoint('TempRet evaluate checkpoint', 'tempret')),
                           ('Continue from checkpoint…', lambda: self.with_checkpoint('TempRet continue training', 'tempret')),
                           ('Train reranker on checkpoint…', lambda: self.with_checkpoint('TempRet train reranker only', 'tempret'))])
        self.note(tab, 'frozen = cached CLIP image features (fits a 12 GB GPU); full = end-to-end like the paper (needs much more memory; use ViT-B-16 and a small batch).\n'
                  'Evaluation uses only locally available videos and is labelled “subset” unless all 9,668 test clips are present.', pady=(8, 0))

    def build_eagle(self, tabs):
        tab = ttk.Frame(tabs, padding=12); tabs.add(tab, text='EAGLE · Ego4D VQ2D')
        self.note(tab, 'DINOv2 backbone, appearance memory (AMM) + geometry memory (GLM), SAM pseudo-masks (arXiv 2511.08007, 2D branch).', pady=(0, 6))
        self.form(tab, [
            ('iters', 'Iterations', 'entry', None), ('batch', 'Batch (sequences)', 'entry', None),
            ('lr', 'Peak learning rate', 'entry', None), ('seq', 'Frames / sequence', 'entry', None),
            ('rho', 'ρ (L_tck weight)', 'entry', None), ('max_train', 'Max train queries (0 = all)', 'entry', None),
            ('max_eval', 'Max eval queries (0 = all)', 'entry', None)], self.eg)
        self.checks(tab, [('no_amm', 'Ablation: no AMM'), ('no_glm', 'Ablation: no GLM'), ('no_visor', 'Skip VISOR'), ('no_egotracks', 'Skip EgoTracks')], self.eg)
        self.buttons(tab, [('Prepare SAM pseudo-masks', 'EAGLE prepare SAM pseudo-masks'), ('Train', 'EAGLE train'),
                           ('Prepare + train + evaluate', 'EAGLE prepare + train + evaluate'),
                           ('Evaluate checkpoint…', lambda: self.with_checkpoint('EAGLE evaluate checkpoint', 'eagle')),
                           ('Continue from checkpoint…', lambda: self.with_checkpoint('EAGLE continue training', 'eagle')),
                           ('Resume interrupted run…', lambda: self.with_run_dir('EAGLE resume interrupted run', 'eagle-')),
                           ('Evaluation demo…', self.open_demo), ('Manual test (web page)…', self.open_manual)])
        del self.action_buttons[-2:]   # the demo and manual test run apart from the launched command, so they stay usable
        self.note(tab, 'Uses VQ2D clips in ../Ego4D/v2/clips and VISOR in ../EPIC-KITCHENS-VISOR when present. Prepare is resumable: rerun it after more clips download.\n'
                  'Evaluation searches every frame before the query frame (5 fps) and scores with the official VQ2D metrics from ../VQLoC.', pady=(8, 0))

    def build_jpose(self, tabs):
        tab = ttk.Frame(tabs, padding=12); tabs.add(tab, text='EPIC · JPoSE baseline')
        line = ttk.Frame(tab); line.pack(fill='x', pady=(0, 6))
        ttk.Label(line, text='Training epochs').pack(side='left')
        ttk.Spinbox(line, from_=1, to=10000, textvariable=self.epochs, width=6).pack(side='left', padx=8)
        self.buttons(tab, [('Evaluate pretrained model', 'EPIC pretrained evaluation'),
                           ('Train from scratch + validate', 'EPIC training and validation'),
                           ('Export retrieval errors', 'EPIC retrieval error analysis')])
        self.note(tab, 'Joint-Part-of-Speech-Embeddings on the supplied features. Matches the repository README evaluation (nDCG 0.690, mAP 0.734).', pady=(8, 0))

    def build_egoexo(self, tabs):
        tab = ttk.Frame(tabs, padding=12); tabs.add(tab, text='Ego-Exo4D · data review')
        self.buttons(tab, [('Check videos & pose annotations', 'Ego-Exo4D dataset check'),
                           ('Prepare 10-video query review', 'Ego-Exo4D prepare query review'),
                           ('Open query review / label objects', self.open_review)])
        self.note(tab, 'No object-localization scores here; query boxes, response tracks and model inference are still required.', pady=(8, 0))

    # --------------------------------------------------------- actions ----
    def options(self, vars_):
        return {k: v.get() for k, v in vars_.items()}

    def all_commands(self, checkpoint=None, run_dir=None):
        return commands(self.epochs.get(), self.options(self.tr), self.options(self.eg), checkpoint, run_dir)

    def with_run_dir(self, action, prefix):
        path = filedialog.askdirectory(title='Choose the interrupted run folder', initialdir=str(HERE / 'output'))
        if path:
            if not Path(path).name.startswith(prefix):
                messagebox.showerror('Not a run folder', f'Choose an output/{prefix}… folder.'); return
            self.start(action, run_dir=path)

    def with_checkpoint(self, action, kind):
        initial = CACHE / kind / 'checkpoints'
        path = filedialog.askopenfilename(title='Choose a checkpoint', initialdir=str(initial if initial.is_dir() else CACHE),
                                          filetypes=[('PyTorch checkpoint', '*.pt *.pth'), ('All files', '*.*')])
        if path:
            self.start(action, checkpoint=path)

    def append(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', text.replace('\r', '\n'))
        if int(self.log.index('end-1c').split('.')[0]) > 1500:
            self.log.delete('1.0', '500.0')
        self.log.see('end'); self.log.configure(state='disabled')

    def refresh(self):
        self.table.delete(*self.table.get_children())
        for row in saved_metrics()[:60]:
            self.table.insert('', 'end', values=row)
        self.data_status.set(data_summary())
        for p in sorted((HERE / 'output').glob('egoexo-check-*/dataset-check.json'), reverse=True):
            try:
                d = json.loads(p.read_text())
                self.dataset_status.set(f"Ego-Exo4D check: {d['status']} · {d['takes']} takes · {d['mp4_streams']:,} streams · {d['video_bytes']/1e9:.2f} GB · {len(d['takes_missing_pose_annotations'])} takes missing pose annotations")
                break
            except (OSError, ValueError, KeyError):
                continue

    def start(self, action, checkpoint=None, run_dir=None):
        if self.busy:
            return
        try:
            cmd = self.all_commands(checkpoint, run_dir)[action]
        except ValueError as e:
            messagebox.showerror('Invalid setting', str(e)); return
        self.command.set(format_command(cmd))
        self.busy, self.stopping = True, False
        self.run_dir, self.stage, self.offsets = None, '', {}
        self.progress['value'] = 0; self.progress_text.set('')
        for button in self.action_buttons: button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.status.set(f'Running · {action}')
        self.append(f'\n── {action} ──\n{self.command.get()}\n')
        threading.Thread(target=self.worker, args=(cmd,), daemon=True).start()

    def worker(self, cmd):
        try:
            logs = HERE / 'output' / 'launcher-logs'; logs.mkdir(parents=True, exist_ok=True)
            logfile = logs / (time.strftime('%Y%m%d-%H%M%S') + '.log')
            env = os.environ.copy(); env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', ''); env['PYTHONDONTWRITEBYTECODE'] = '1'; env['PYTHONIOENCODING'] = 'utf-8'
            if cmd[0] != TRAIN_PYTHON or TRAIN_PYTHON == PYTHON:
                env['OMP_NUM_THREADS'] = '4'; env['MKL_NUM_THREADS'] = '4'
            with logfile.open('w', encoding='utf-8') as f:
                self.process = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                text=True, encoding='utf-8', errors='replace',
                                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                if self.stopping: self.process.terminate()
                for line in self.process.stdout:
                    f.write(line); f.flush(); self.messages.put(('line', line))
                code = self.process.wait()
            self.messages.put(('done', code))
        except Exception as e:
            self.messages.put(('line', f'ERROR: {e}\n')); self.messages.put(('done', -1))

    def poll(self):
        refresh_due = False
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == 'line':
                    self.append(value)
                    if value.startswith('Results: '):
                        p = Path(value.strip()[9:]).resolve()
                        if p.is_relative_to((HERE / 'output').resolve()): self.run_dir = p
                    if value.startswith('Starting '):
                        self.stage = value.strip()[9:]; self.progress['value'] = 0
                        self.progress_text.set(self.stage)
                        refresh_due = True
                    m = PROGRESS.search(value)
                    if m and int(m.group(2)) > 0:
                        done, total = int(m.group(1)), int(m.group(2))
                        self.progress['value'] = done / total
                        self.progress_text.set(f'{self.stage} · {done:,}/{total:,}')
                else:
                    self.read_stage_log()
                    self.busy = False
                    self.status.set('Stopped · partial results retained' if self.stopping else ('Completed successfully' if value == 0 else f'Failed · exit code {value}; see output below'))
                    self.stop_button.configure(state='disabled')
                    for button in self.action_buttons: button.configure(state='normal')
                    refresh_due = True
        except queue.Empty:
            pass
        if refresh_due: self.refresh()
        if self.busy: self.read_stage_log()
        self.root.after(500, self.poll)

    def read_stage_log(self):
        if not self.run_dir or not self.stage: return
        p = self.run_dir / (self.stage + '.log')
        try:
            with p.open('rb') as f:
                f.seek(self.offsets.get(str(p), 0)); data = f.read(); self.offsets[str(p)] = f.tell()
            if data: self.append(data.decode('utf-8', errors='replace'))
        except OSError:
            pass

    def stop(self):
        if self.busy:
            self.stopping = True
            if self.process and self.process.poll() is None: self.process.terminate()
            self.status.set('Stopping current run…')

    def open_path(self, path):
        if not path.exists():
            messagebox.showinfo('Not available', f'Not found yet:\n{path}'); return
        if os.name == 'nt': os.startfile(str(path))
        else: webbrowser.open(path.as_uri())

    def open_review(self):
        self.open_path(HERE / 'output' / 'egoexo-query-review' / 'review.html')

    def open_selected_run(self, event=None):
        selected = self.table.selection()
        if selected:
            name = self.table.item(selected[0], 'values')[0]
            if name == 'paper':
                return
            self.open_path(HERE / 'results' if name.startswith('reference-') else HERE / 'output' / name)

    def copy_command(self):
        self.root.clipboard_clear(); self.root.clipboard_append(self.command.get()); self.root.update()

    def open_demo(self):
        if getattr(self, 'demo', None) and self.demo.win.winfo_exists():
            self.demo.win.deiconify(); self.demo.win.lift(); return
        if not demo_runs():
            messagebox.showinfo('Evaluation demo', 'No EAGLE run with saved evaluation predictions in output/ yet.'); return
        self.demo = EvalDemo(self.root)

    def open_manual(self):
        """Start eagle_manual.py (a local web server in the GPU environment) once, then open its page."""
        proc = getattr(self, 'manual', None)
        if proc and proc.poll() is None:
            if self.manual_url:
                webbrowser.open(self.manual_url)
            return
        logs = HERE / 'output' / 'launcher-logs'; logs.mkdir(parents=True, exist_ok=True)
        log = logs / (time.strftime('%Y%m%d-%H%M%S') + '-manual-test.log')
        self.manual_log = log.open('w', encoding='utf-8')
        env = os.environ.copy(); env['PYTHONDONTWRITEBYTECODE'] = '1'; env['PYTHONIOENCODING'] = 'utf-8'
        self.manual_url = None
        self.manual = subprocess.Popen([TRAIN_PYTHON, '-u', './eagle_manual.py', '--lan'], cwd=HERE, env=env,
                                       stdout=subprocess.PIPE, stderr=self.manual_log, text=True, encoding='utf-8',
                                       errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.status.set('Starting the manual test server…')

        def read(proc=self.manual):
            for line in proc.stdout:
                if line.startswith('MANUAL '):
                    self.manual_url = line.split()[1]
                    self.root.after(0, lambda: (webbrowser.open(self.manual_url),
                                                self.status.set(f'Manual test page: {self.manual_url} (the model loads in the background)')))
                elif line.startswith('PHONE http'):
                    phone = line.split()[1]
                    self.root.after(0, lambda: self.status.set(f'Manual test page: {self.manual_url} · on a phone on the same Wi-Fi: {phone}'))
            if not self.manual_url:
                self.root.after(0, lambda: messagebox.showerror('Manual test', f'The manual test server stopped; see {log.name} in output/launcher-logs.'))
        threading.Thread(target=read, daemon=True).start()

    def close(self):
        if self.busy and not messagebox.askyesno('Close launcher', 'Stop the active run and close the launcher?'):
            return
        if getattr(self, 'demo', None):
            self.demo.close()
        if getattr(self, 'manual', None) and self.manual.poll() is None:
            self.manual.terminate()
        self.stop(); self.root.destroy()


# ------------------------------------------------------- evaluation demo ----

def demo_runs():
    """EAGLE run folders with saved per-query predictions, newest first."""
    runs = [p for p in (HERE / 'output').glob('eagle-*') if p.is_dir()
            and ((p / 'predictions.json').exists() or any(p.glob('eval_parts/*-*.json')))]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def demo_label(run):
    m = _load(run / 'metrics.json').get('final', {}) if (run / 'metrics.json').exists() else {}
    state = '' if (run / 'COMPLETE').exists() else '  (evaluation running or stopped)'
    return f'{run.name}  ·  {m["queries"]} queries{state}' if m.get('queries') else f'{run.name}{state}'


class EvalDemo:
    """Window for browsing one EAGLE evaluation query by query. Frames are decoded and drawn by
    `eagle_demo.py --serve`, running in the GPU environment (needs PyAV, OpenCV, Pillow, no GPU)."""
    FILTERS = ('All queries', 'Found (stIoU ≥ 0.05)', 'Missed', 'No prediction')

    def __init__(self, master):
        self.win = tk.Toplevel(master)
        self.win.title('EAGLE evaluation demo · Ego4D VQ2D')
        self.runs = demo_runs()
        self.rows, self.photo, self.proc = [], None, None
        self.replies, self.next_id, self.inflight, self.queue = queue.Queue(), 0, None, []
        self.sort_key, self.sort_rev = 'key', False
        self.run_var = tk.StringVar(value=demo_label(self.runs[0]))
        self.filter_var = tk.StringVar(value=self.FILTERS[0])
        self.search_var = tk.StringVar()
        self.summary = tk.StringVar(value='')
        self.status = tk.StringVar(value='Starting the demo backend…')

        outer = ttk.Frame(self.win, padding=10); outer.pack(fill='both', expand=True)
        top = ttk.Frame(outer); top.pack(fill='x')
        ttk.Label(top, text='Run').pack(side='left')
        run_box = ttk.Combobox(top, textvariable=self.run_var, values=[demo_label(r) for r in self.runs], state='readonly', width=58)
        run_box.pack(side='left', padx=(6, 14)); run_box.bind('<<ComboboxSelected>>', lambda e: self.load_run())
        ttk.Label(top, text='Show').pack(side='left')
        f = ttk.Combobox(top, textvariable=self.filter_var, values=self.FILTERS, state='readonly', width=20)
        f.pack(side='left', padx=(6, 14)); f.bind('<<ComboboxSelected>>', lambda e: self.fill())
        ttk.Label(top, text='Object').pack(side='left')
        e = ttk.Entry(top, textvariable=self.search_var, width=18); e.pack(side='left', padx=(6, 14))
        self.search_var.trace_add('write', lambda *a: self.fill())
        ttk.Button(top, text='Random query', command=self.random_query).pack(side='left')
        ttk.Button(top, text='Open image', command=self.open_image).pack(side='left', padx=(6, 0))
        ttk.Label(outer, textvariable=self.summary, style='Sub.TLabel').pack(anchor='w', pady=(6, 4))

        body = ttk.PanedWindow(outer, orient='horizontal'); body.pack(fill='both', expand=True)
        left = ttk.Frame(body); body.add(left, weight=0)
        cols = (('object', 'Object', 150), ('result', 'Result', 80), ('stiou', 'stIoU', 60), ('tiou', 'tIoU', 60), ('score', 'Score', 60))
        self.tree = ttk.Treeview(left, columns=[c[0] for c in cols], show='headings', selectmode='browse')
        for key, label, width in cols:
            self.tree.heading(key, text=label, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=width, stretch=key == 'object', anchor='w' if key in ('object', 'result') else 'e')
        ys = ttk.Scrollbar(left, command=self.tree.yview); self.tree.configure(yscrollcommand=ys.set)
        ys.pack(side='right', fill='y'); self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', lambda e: self.show_selected())
        right = ttk.Frame(body); body.add(right, weight=1)
        self.canvas = tk.Canvas(right, background='#f6f7f9', highlightthickness=0)
        cx = ttk.Scrollbar(right, orient='horizontal', command=self.canvas.xview)
        cy = ttk.Scrollbar(right, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=cx.set, yscrollcommand=cy.set)
        cy.pack(side='right', fill='y'); cx.pack(side='bottom', fill='x'); self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<MouseWheel>', lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, 'units'))
        ttk.Label(outer, textvariable=self.status, style='Sub.TLabel').pack(anchor='w', pady=(6, 0))
        ttk.Label(outer, text='Per-query tIoU / stIoU / success use the official VQ2D definitions (../VQLoC/metrics); '
                  'the share of "found" queries equals the official Success @ 0.05.', style='Sub.TLabel').pack(anchor='w')

        scale = float(self.win.tk.call('tk', 'scaling')) / (96 / 72)
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        w, h = min(int(1900 * scale), sw - 40), min(int(1180 * scale), sh - 90)
        self.win.geometry(f'{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - 90 - h) // 2)}')
        self.win.protocol('WM_DELETE_WINDOW', self.close)
        self.start_backend()
        self.load_run()
        self.win.after(100, self.poll)

    # backend: one JSON request per line, one 'DEMO {...}' reply per line
    def start_backend(self):
        logs = HERE / 'output' / 'launcher-logs'; logs.mkdir(parents=True, exist_ok=True)
        self.errlog = (logs / (time.strftime('%Y%m%d-%H%M%S') + '-eval-demo.log')).open('w', encoding='utf-8')
        env = os.environ.copy(); env['PYTHONDONTWRITEBYTECODE'] = '1'; env['PYTHONIOENCODING'] = 'utf-8'
        self.proc = subprocess.Popen([TRAIN_PYTHON, '-u', './eagle_demo.py', '--serve'], cwd=HERE, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errlog,
                                     text=True, encoding='utf-8', errors='replace',
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        def read():
            for line in self.proc.stdout:
                if line.startswith('DEMO '):
                    self.replies.put(json.loads(line[5:]))
            self.replies.put(dict(dead=True))
        threading.Thread(target=read, daemon=True).start()

    def request(self, **req):
        if req['op'] == 'render':                 # only the latest selection matters
            self.queue = [q for q in self.queue if q['op'] != 'render']
        self.queue.append(req); self.pump()

    def pump(self):
        if self.inflight is not None or not self.queue or self.proc is None or self.proc.poll() is not None:
            return
        req = self.queue.pop(0); self.next_id += 1; req['id'] = self.next_id; self.inflight = req
        try:
            self.proc.stdin.write(json.dumps(req) + '\n'); self.proc.stdin.flush()
        except OSError:
            self.inflight = None

    def poll(self):
        if not self.win.winfo_exists():
            return
        try:
            while True:
                self.on_reply(self.replies.get_nowait())
        except queue.Empty:
            pass
        self.win.after(100, self.poll)

    def on_reply(self, r):
        if r.get('dead'):
            self.status.set(f'Demo backend stopped; see {Path(self.errlog.name).name} in output/launcher-logs.'); return
        if r.get('ready'):
            return
        req, self.inflight = self.inflight, None
        if r.get('error'):
            self.status.set(f'Error: {r["error"]}')
        elif 'index' in r:
            self.set_index(json.loads(Path(r['index']).read_text(encoding='utf-8')))
        elif 'png' in r and req and req.get('key') == self.selected():
            self.show_png(r['png'], r['stats'])
        self.pump()

    # run and query list
    def current_run(self):
        names = [demo_label(r) for r in self.runs]
        return self.runs[names.index(self.run_var.get())] if self.run_var.get() in names else self.runs[0]

    def load_run(self):
        run = self.current_run()
        self.rows = []; self.fill(); self.canvas.delete('all'); self.summary.set('')
        cache = HERE / 'output' / 'eval-demo' / f'{run.name}-index.json'
        newest = max((p.stat().st_mtime for p in [run / 'predictions.json', run / 'eval_parts'] if p.exists()), default=0)
        if (run / 'COMPLETE').exists() and cache.exists() and cache.stat().st_mtime > newest:
            self.set_index(json.loads(cache.read_text(encoding='utf-8')))
        else:
            self.status.set(f'Scoring every query of {run.name} (about 10 s)…')
            self.request(op='index', run=f'output/{run.name}')

    def set_index(self, index):
        if index['summary']['run'] != self.current_run().name:
            return
        self.rows = index['rows']; s = index['summary']
        self.summary.set(f'{s["queries"]} {s["split"]} queries  ·  found {s["success"]:.2f}% (official Success)  ·  '
                         f'mean tIoU {s["mean_tiou"]:.3f}  ·  mean stIoU {s["mean_stiou"]:.3f}')
        self.status.set('Select a query to see its crop, score timeline and frames.')
        self.fill()
        if self.tree.get_children():
            first = self.tree.get_children()[0]; self.tree.selection_set(first); self.tree.see(first)

    def visible_rows(self):
        f, q = self.FILTERS.index(self.filter_var.get()), self.search_var.get().strip().lower()
        keep = [lambda r: True, lambda r: r['success'], lambda r: not r['success'] and r['pred_span'], lambda r: not r['pred_span']][f]
        rows = [r for r in self.rows if keep(r) and q in (r['object'] or '').lower()]
        key = {'object': lambda r: (r['object'] or '').lower(), 'result': lambda r: r['success']}.get(self.sort_key, lambda r: r[self.sort_key])
        return sorted(rows, key=key, reverse=self.sort_rev)

    def fill(self):
        keep = self.selected()
        self.tree.delete(*self.tree.get_children())
        for r in self.visible_rows():
            result = 'found' if r['success'] else ('missed' if r['pred_span'] else 'no pred.')
            self.tree.insert('', 'end', iid=r['key'], values=(r['object'] or '—', result, f'{r["stiou"]:.3f}', f'{r["tiou"]:.3f}', f'{r["score"]:.3f}'))
        if keep and self.tree.exists(keep):
            self.tree.selection_set(keep); self.tree.see(keep)

    def sort_by(self, key):
        self.sort_rev = not self.sort_rev if self.sort_key == key else key in ('stiou', 'tiou', 'score')
        self.sort_key = key; self.fill()

    def selected(self):
        sel = self.tree.selection() if self.win.winfo_exists() else ()
        return sel[0] if sel else None

    def random_query(self):
        items = self.tree.get_children()
        if items:
            import random
            k = random.choice(items); self.tree.selection_set(k); self.tree.see(k)

    def show_selected(self):
        key = self.selected()
        if key:
            self.status.set(f'Decoding frames for {key}…')
            self.request(op='render', run=f'output/{self.current_run().name}', key=key)

    def show_png(self, png, stats):
        self.png = Path(png)
        self.photo = tk.PhotoImage(file=png)
        self.canvas.delete('all'); self.canvas.create_image(0, 0, image=self.photo, anchor='nw')
        self.canvas.configure(scrollregion=(0, 0, self.photo.width(), self.photo.height()))
        self.status.set(f'{stats["key"]}  ·  {stats["object"] or "object"}  ·  stIoU {stats["stiou"]:.3f}  ·  image saved to output/eval-demo/{self.png.name}')

    def open_image(self):
        if getattr(self, 'png', None) and self.png.exists():
            if os.name == 'nt': os.startfile(str(self.png))
            else: subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(self.png)])

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close(); self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
        if not self.errlog.closed:
            self.errlog.close()
        if self.win.winfo_exists():
            self.win.destroy()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ui-test', action='store_true', help='Construct the interface, verify results load, then close')
    parser.add_argument('--integration-test', action='store_true', help='Run EPIC evaluation and Ego-Exo4D check through GUI callbacks, then close')
    args = parser.parse_args()
    root = tk.Tk()
    app = Launcher(root)
    if args.ui_test:
        assert app.table.get_children(), 'No saved metrics loaded'
        cmds = app.all_commands(checkpoint='x.pt', run_dir='output/eagle-x')
        assert len(cmds) == 17, len(cmds)
        print('\n'.join(f'{k}: {format_command(v)}' for k, v in cmds.items() if k.startswith(('TempRet', 'EAGLE'))))
        root.after(500, root.destroy)
    if args.integration_test:
        test_actions = ['EPIC pretrained evaluation', 'Ego-Exo4D dataset check']
        test_results = []
        started = time.monotonic()
        test_output = HERE / 'output' / 'launcher-integration-test.json'
        def next_test():
            if time.monotonic() - started > 180:
                app.stop()
                test_output.write_text(json.dumps({'passed': False, 'error': 'timeout'}, indent=2))
                root.destroy(); return
            if app.busy:
                root.after(500, next_test); return
            if test_results and test_results[-1]['status'] == 'running':
                test_results[-1]['status'] = app.status.get()
                if app.status.get() != 'Completed successfully':
                    test_actions.clear()
            if test_actions:
                action = test_actions.pop(0)
                test_results.append(dict(action=action, status='running'))
                app.start(action)
                root.after(500, next_test)
            else:
                result = dict(passed=len(test_results) == 2 and all(r['status'] == 'Completed successfully' for r in test_results),
                              tests=test_results, saved_result_rows=len(app.table.get_children()),
                              dataset_summary=app.dataset_status.get())
                test_output.write_text(json.dumps(result, indent=2))
                print(json.dumps(result, indent=2), flush=True)
                root.destroy()
        root.after(200, next_test)
    root.mainloop()

if __name__ == '__main__':
    main()
