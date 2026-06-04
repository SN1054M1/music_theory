import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import sounddevice as sd
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    from scipy.io.wavfile import write as wav_write
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


SAMPLE_RATE = 44100
DURATION = 2.0
HARMONIC_COUNT = 8

NOTE_TO_SEMITONE = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

SEMITONE_TO_NOTE = {
    0: "C",
    1: "C#",
    2: "D",
    3: "Eb",
    4: "E",
    5: "F",
    6: "F#",
    7: "G",
    8: "Ab",
    9: "A",
    10: "Bb",
    11: "B",
}

ROOT_OPTIONS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

INTERVAL_LABELS = {
    0: "1",
    1: "b2",
    2: "2",
    3: "b3",
    4: "3",
    5: "4",
    6: "b5",
    7: "5",
    8: "#5",
    9: "6",
    10: "b7",
    11: "7",
    13: "b9",
    14: "9",
    15: "#9",
    17: "11",
    18: "#11",
    20: "b13",
    21: "13",
}

CHORD_TYPES = {
    "Single": [0],

    "Major": [0, 4, 7],
    "Minor": [0, 3, 7],
    "Diminished": [0, 3, 6],
    "Augmented": [0, 4, 8],
    "Sus2": [0, 2, 7],
    "Sus4": [0, 5, 7],

    "6": [0, 4, 7, 9],
    "m6": [0, 3, 7, 9],
    "Add9": [0, 4, 7, 14],
    "mAdd9": [0, 3, 7, 14],
    "69": [0, 4, 7, 9, 14],
    "m69": [0, 3, 7, 9, 14],

    "Maj7": [0, 4, 7, 11],
    "7": [0, 4, 7, 10],
    "m7": [0, 3, 7, 10],
    "mMaj7": [0, 3, 7, 11],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
    "7sus4": [0, 5, 7, 10],
    "7sus2": [0, 2, 7, 10],
    "7-5": [0, 4, 6, 10],
    "7+5": [0, 4, 8, 10],
    "aug7": [0, 4, 8, 10],
    "Maj7b5": [0, 4, 6, 11],
    "Maj7#5": [0, 4, 8, 11],

    "9": [0, 4, 7, 10, 14],
    "m9": [0, 3, 7, 10, 14],
    "Maj9": [0, 4, 7, 11, 14],
    "11": [0, 4, 7, 10, 14, 17],
    "13": [0, 4, 7, 10, 14, 21],
    "9sus4": [0, 5, 7, 10, 14],
    "13sus4": [0, 5, 7, 10, 14, 21],
}

QUICK_TRIADS = [
    "Major", "Minor", "Augmented",
    "Diminished", "Sus2", "Sus4",
]

QUICK_SEVENTHS = [
    "Maj7", "7", "m7",
    "mMaj7", "dim7", "m7b5",
]

CHORD_CATEGORY_TREE = {
    "All": {
        "All Chords": list(CHORD_TYPES.keys()),
    },
    "Triads": {
        "Core": ["Single", "Major", "Minor", "Diminished", "Augmented"],
        "Suspended": ["Sus2", "Sus4"],
    },
    "Sevenths": {
        "Major / Dominant": ["Maj7", "7", "Maj7b5", "Maj7#5"],
        "Minor / Diminished": ["m7", "mMaj7", "m7b5", "dim7"],
        "Suspended / Altered": ["7sus2", "7sus4", "7-5", "7+5", "aug7"],
    },
    "Extensions": {
        "Six / Add": ["6", "m6", "Add9", "mAdd9", "69", "m69"],
        "Ninth": ["9", "m9", "Maj9", "9sus4"],
        "Eleventh / Thirteenth": ["11", "13", "13sus4"],
    },
}

INVERSION_LABELS = ["Root Pos", "1st Inv", "2nd Inv", "3rd Inv"]

BLACK_KEY_PCS = {1, 3, 6, 8, 10}

PRESETS = {
    "Pure Sine": {
        "amps": [1.00, 0, 0, 0, 0, 0, 0, 0],
        "attack": 0.01,
        "release": 0.10,
        "decay_base": 0.15,
        "decay_tilt": 0.00,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.0,
        "vibrato_hz": 0.0,
        "vibrato_depth": 0.0,
    },
    "Soft Square": {
        "amps": [1.00, 0.0, 0.33, 0.0, 0.20, 0.0, 0.14, 0.0],
        "attack": 0.008,
        "release": 0.10,
        "decay_base": 0.20,
        "decay_tilt": 0.03,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.0,
        "vibrato_hz": 0.0,
        "vibrato_depth": 0.0,
    },
    "Bright Saw": {
        "amps": [1.00, 0.50, 0.33, 0.25, 0.20, 0.17, 0.14, 0.12],
        "attack": 0.008,
        "release": 0.10,
        "decay_base": 0.22,
        "decay_tilt": 0.02,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.0,
        "vibrato_hz": 0.0,
        "vibrato_depth": 0.0,
    },
    "Soft Woodwind": {
        "amps": [1.00, 0.18, 0.10, 0.05, 0.02, 0.01, 0, 0],
        "attack": 0.03,
        "release": 0.12,
        "decay_base": 0.08,
        "decay_tilt": 0.10,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.015,
        "vibrato_hz": 0.0,
        "vibrato_depth": 0.0,
    },
    "Flute": {
        "amps": [1.00, 0.12, 0.08, 0.05, 0.03, 0.02, 0.01, 0.00],
        "attack": 0.05,
        "release": 0.14,
        "decay_base": 0.05,
        "decay_tilt": 0.14,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.025,
        "vibrato_hz": 5.0,
        "vibrato_depth": 0.002,
    },
    "Clarinet": {
        "amps": [1.00, 0.08, 0.42, 0.05, 0.28, 0.04, 0.18, 0.03],
        "attack": 0.025,
        "release": 0.12,
        "decay_base": 0.07,
        "decay_tilt": 0.08,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.012,
        "vibrato_hz": 4.8,
        "vibrato_depth": 0.0012,
    },
    "Oboe": {
        "amps": [1.00, 0.35, 0.28, 0.22, 0.16, 0.12, 0.09, 0.07],
        "attack": 0.02,
        "release": 0.12,
        "decay_base": 0.08,
        "decay_tilt": 0.06,
        "inharmonicity": 0.0,
        "detune_cents": 0.0,
        "attack_noise": 0.018,
        "vibrato_hz": 5.5,
        "vibrato_depth": 0.0015,
    },
    "Violin": {
        "amps": [1.00, 0.45, 0.34, 0.27, 0.21, 0.17, 0.13, 0.10],
        "attack": 0.03,
        "release": 0.16,
        "decay_base": 0.10,
        "decay_tilt": 0.03,
        "inharmonicity": 0.0001,
        "detune_cents": 2.0,
        "attack_noise": 0.008,
        "vibrato_hz": 5.8,
        "vibrato_depth": 0.0035,
    },
    "Piano": {
        "amps": [1.00, 0.38, 0.24, 0.17, 0.12, 0.08, 0.05, 0.03],
        "attack": 0.004,
        "release": 0.18,
        "decay_base": 0.28,
        "decay_tilt": 0.18,
        "inharmonicity": 0.0006,
        "detune_cents": 0.0,
        "attack_noise": 0.020,
        "vibrato_hz": 0.0,
        "vibrato_depth": 0.0,
    },
    "Brass": {
        "amps": [1.00, 0.55, 0.40, 0.28, 0.20, 0.14, 0.10, 0.07],
        "attack": 0.02,
        "release": 0.12,
        "decay_base": 0.10,
        "decay_tilt": 0.05,
        "inharmonicity": 0.0,
        "detune_cents": 0.4,
        "attack_noise": 0.015,
        "vibrato_hz": 5.2,
        "vibrato_depth": 0.0010,
    },
}

PHYSICAL_PARAM_HINTS = {
    "Attack": "How long the sound takes to rise to its stable level.",
    "Release": "How long the sound takes to fade after the note tail begins.",
    "Decay Base": "Overall rate at which the partials lose energy over time.",
    "Decay Tilt": "Extra decay applied to higher harmonics so bright tones soften faster.",
    "Inharmonicity": "How much partials drift away from exact integer multiples of the root.",
    "Detune (cents)": "Small pitch offsets between harmonics, useful for richer or rougher tone color.",
    "Attack Noise": "Short broadband noise at note onset, similar to breath, bow, or hammer noise.",
    "Vibrato Hz": "Speed of periodic pitch modulation.",
    "Vibrato Depth": "Strength of vibrato pitch movement.",
}


def midi_to_freq(midi_note):
    return 440.0 * (2 ** ((midi_note - 69) / 12))


def midi_to_note_name(midi_note):
    octave = midi_note // 12 - 1
    return f"{SEMITONE_TO_NOTE[midi_note % 12]}{octave}"


def root_to_midi(root_name, octave):
    semitone = NOTE_TO_SEMITONE[root_name]
    return 12 * (octave + 1) + semitone


class ScrollableFrame(ttk.Frame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self._bind_mousewheel()

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _is_descendant(self, widget):
        current = widget
        while current is not None:
            if current == self.canvas or current == self.inner or current == self.vsb:
                return True
            parent_name = current.winfo_parent()
            if not parent_name:
                break
            try:
                current = current._nametowidget(parent_name)
            except Exception:
                break
        return False

    def _bind_mousewheel(self):
        def _on_mousewheel(event):
            widget = self.winfo_containing(event.x_root, event.y_root)
            if widget is None or not hasattr(widget, "winfo_class"):
                return

            widget_class = widget.winfo_class()

            if not self._is_descendant(widget):
                return

            if widget_class in {"TCombobox", "Spinbox", "TSpinbox", "Scale", "Entry", "TEntry"}:
                return

            if event.delta:
                step = int(-event.delta / 120)
            else:
                if event.num == 4:
                    step = -1
                elif event.num == 5:
                    step = 1
                else:
                    step = 0

            if step != 0:
                self.canvas.yview_scroll(step, "units")

        self.canvas.bind_all("<MouseWheel>", _on_mousewheel)
        self.canvas.bind_all("<Button-4>", _on_mousewheel)
        self.canvas.bind_all("<Button-5>", _on_mousewheel)


class HarmonicTimbreDemo:
    def __init__(self, master):
        self.master = master
        self.master.title("Timbre and Chord Teaching Demo")

        sw = self.master.winfo_screenwidth()
        sh = self.master.winfo_screenheight()
        w = int(sw * 0.94)
        h = int(sh * 0.90)
        self.master.geometry(f"{w}x{h}+20+20")
        self.master.minsize(1420, 900)

        self.slider_vars = []
        self.current_wave = None
        self.current_env = None
        self.current_note_labels = []
        self.current_note_freqs = []
        self.current_note_midis = []
        self.current_intervals = []

        self.status_var = tk.StringVar(value="Ready")
        self.current_preset_name = tk.StringVar(value="Pure Sine")
        self.note_list_var = tk.StringVar(value="")
        self.current_label_var = tk.StringVar(value="")

        self.root_name_var = tk.StringVar(value="C")
        self.octave_var = tk.IntVar(value=4)
        self.chord_type_var = tk.StringVar(value="Major")
        self.chord_family_var = tk.StringVar(value="Triads")
        self.chord_subgroup_var = tk.StringVar(value="Core")
        self.inversion_var = tk.IntVar(value=0)

        self.attack_var = tk.DoubleVar(value=0.01)
        self.release_var = tk.DoubleVar(value=0.10)
        self.decay_base_var = tk.DoubleVar(value=0.10)
        self.decay_tilt_var = tk.DoubleVar(value=0.05)
        self.inharmonicity_var = tk.DoubleVar(value=0.0)
        self.detune_var = tk.DoubleVar(value=0.0)
        self.attack_noise_var = tk.DoubleVar(value=0.0)
        self.vibrato_hz_var = tk.DoubleVar(value=0.0)
        self.vibrato_depth_var = tk.DoubleVar(value=0.0)

        self.show_guides_var = tk.BooleanVar(value=True)
        self.wave_align_var = tk.StringVar(value="peak")
        self.show_partial_guides_var = tk.BooleanVar(value=True)

        self.inversion_buttons = []

        self._setup_style()
        self._build_ui()
        self._init_presets()
        self.update_sound_and_plot()

    def _setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TFrame", background="#f2f4f7")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Subtle.TLabel", foreground="#53606c", background="#ffffff")
        style.configure("Play.TButton", font=("Segoe UI", 15, "bold"), padding=(18, 18))
        style.configure("Tool.TButton", padding=(10, 8))

    def _wheel_direction(self, event):
        if event.delta > 0:
            return -1
        if event.delta < 0:
            return 1
        if getattr(event, "num", None) == 4:
            return -1
        if getattr(event, "num", None) == 5:
            return 1
        return 0

    def _bind_combobox_wheel(self, widget, values, variable):
        def handler(event):
            step = self._wheel_direction(event)
            if step == 0:
                return "break"

            current_values = list(widget.cget("values")) or list(values)
            if not current_values:
                return "break"

            try:
                idx = current_values.index(variable.get())
            except ValueError:
                idx = 0
            new_idx = min(max(idx + step, 0), len(current_values) - 1)
            variable.set(current_values[new_idx])
            self.update_sound_and_plot()
            return "break"

        widget.bind("<MouseWheel>", handler)
        widget.bind("<Button-4>", handler)
        widget.bind("<Button-5>", handler)

    def _bind_spinbox_wheel(self, widget, variable, min_value, max_value):
        def handler(event):
            step = self._wheel_direction(event)
            if step == 0:
                return "break"
            current = int(variable.get())
            new_value = min(max(current + step, min_value), max_value)
            variable.set(new_value)
            self.update_sound_and_plot()
            return "break"

        widget.bind("<MouseWheel>", handler)
        widget.bind("<Button-4>", handler)
        widget.bind("<Button-5>", handler)

    def _build_ui(self):
        self.master.configure(bg="#f2f4f7")

        main = ttk.Frame(self.master, padding=12, style="App.TFrame")
        main.pack(fill="both", expand=True)

        left_column = ttk.Frame(main, width=520, style="Panel.TFrame")
        left_column.pack(side="left", fill="y", expand=False, padx=(0, 12))
        left_column.pack_propagate(False)

        scroll_host = ttk.Frame(left_column, style="Panel.TFrame")
        scroll_host.pack(side="top", fill="both", expand=True)

        left = ScrollableFrame(scroll_host)
        left.pack(fill="both", expand=True)

        dock_frame = ttk.LabelFrame(left_column, text="Transport", padding=10)
        dock_frame.pack(side="bottom", fill="x", pady=(10, 0))

        right = ttk.Frame(main, style="Panel.TFrame")
        right.pack(side="right", fill="both", expand=True)

        container = left.inner

        title_frame = ttk.Frame(container)
        title_frame.pack(fill="x", pady=(0, 12))

        ttk.Label(
            title_frame,
            text="Timbre and Chord Teaching Demo",
            style="Header.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            title_frame,
            text=(
                "Choose a root and chord, switch presets, adjust harmonics, "
                "and inspect stable waveform, spectrum, partial profile, and note map."
            ),
            justify="left",
            style="Subtle.TLabel",
            wraplength=470
        ).pack(anchor="w", pady=(6, 0))

        pitch_frame = ttk.LabelFrame(container, text="Pitch and Chord", padding=10)
        pitch_frame.pack(fill="x", pady=(0, 10))

        row1 = ttk.Frame(pitch_frame)
        row1.pack(fill="x", pady=4)

        ttk.Label(row1, text="Root", width=8).pack(side="left")
        root_box = ttk.Combobox(
            row1,
            textvariable=self.root_name_var,
            values=ROOT_OPTIONS,
            width=8,
            state="readonly"
        )
        root_box.pack(side="left", padx=(0, 10))
        root_box.bind("<<ComboboxSelected>>", lambda e: self.update_sound_and_plot())
        self._bind_combobox_wheel(root_box, ROOT_OPTIONS, self.root_name_var)

        ttk.Label(row1, text="Octave", width=8).pack(side="left")
        octave_box = ttk.Spinbox(
            row1,
            from_=2,
            to=6,
            textvariable=self.octave_var,
            width=6,
            command=self.update_sound_and_plot
        )
        octave_box.pack(side="left")
        octave_box.bind("<Return>", lambda e: self.update_sound_and_plot())
        octave_box.bind("<FocusOut>", lambda e: self.update_sound_and_plot())
        self._bind_spinbox_wheel(octave_box, self.octave_var, 2, 6)

        row2 = ttk.Frame(pitch_frame)
        row2.pack(fill="x", pady=(6, 2))

        ttk.Label(row2, text="Family", width=8).pack(side="left")
        family_values = list(CHORD_CATEGORY_TREE.keys())
        family_box = ttk.Combobox(
            row2,
            textvariable=self.chord_family_var,
            values=family_values,
            width=10,
            state="readonly"
        )
        family_box.pack(side="left", padx=(0, 10))
        family_box.bind("<<ComboboxSelected>>", lambda e: self._on_family_changed())
        self._bind_combobox_wheel(family_box, family_values, self.chord_family_var)

        ttk.Label(row2, text="Group", width=7).pack(side="left")
        self.chord_subgroup_box = ttk.Combobox(
            row2,
            textvariable=self.chord_subgroup_var,
            values=[],
            width=16,
            state="readonly"
        )
        self.chord_subgroup_box.pack(side="left", fill="x", expand=True)
        self.chord_subgroup_box.bind("<<ComboboxSelected>>", lambda e: self._on_subgroup_changed())

        row3 = ttk.Frame(pitch_frame)
        row3.pack(fill="x", pady=(6, 2))

        ttk.Label(row3, text="Chord", width=8).pack(side="left")
        chord_values = list(CHORD_TYPES.keys())
        chord_box = ttk.Combobox(
            row3,
            textvariable=self.chord_type_var,
            values=chord_values,
            width=24,
            state="readonly"
        )
        chord_box.pack(side="left", fill="x", expand=True)
        chord_box.bind("<<ComboboxSelected>>", lambda e: self._on_chord_changed())
        self._bind_combobox_wheel(chord_box, chord_values, self.chord_type_var)
        self.chord_box = chord_box

        root_quick_frame = ttk.LabelFrame(container, text="Quick Root Buttons", padding=10)
        root_quick_frame.pack(fill="x", pady=(0, 10))

        root_cols = 4
        for idx, note in enumerate(ROOT_OPTIONS):
            r = idx // root_cols
            c = idx % root_cols
            ttk.Button(
                root_quick_frame,
                text=note,
                width=7,
                command=lambda n=note: self.set_root(n)
            ).grid(row=r, column=c, padx=4, pady=4, sticky="ew")

        for col in range(root_cols):
            root_quick_frame.columnconfigure(col, weight=1)

        chord_quick_frame = ttk.LabelFrame(container, text="Quick Chord Buttons", padding=10)
        chord_quick_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            chord_quick_frame,
            text="Triads",
            style="Subtle.TLabel"
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))

        triad_cols = 3
        for idx, chord_name in enumerate(QUICK_TRIADS):
            r = 1 + idx // triad_cols
            c = idx % triad_cols
            ttk.Button(
                chord_quick_frame,
                text=chord_name,
                width=12,
                command=lambda n=chord_name: self.set_chord_type(n)
            ).grid(row=r, column=c, padx=4, pady=4, sticky="ew")

        seventh_label_row = 1 + (len(QUICK_TRIADS) - 1) // triad_cols + 1
        ttk.Separator(chord_quick_frame, orient="horizontal").grid(
            row=seventh_label_row,
            column=0,
            columnspan=3,
            sticky="ew",
            pady=(10, 10)
        )

        ttk.Label(
            chord_quick_frame,
            text="Seventh Chords",
            style="Subtle.TLabel"
        ).grid(row=seventh_label_row + 1, column=0, columnspan=3, sticky="w", pady=(0, 6))

        for idx, chord_name in enumerate(QUICK_SEVENTHS):
            r = seventh_label_row + 2 + idx // triad_cols
            c = idx % triad_cols
            ttk.Button(
                chord_quick_frame,
                text=chord_name,
                width=12,
                command=lambda n=chord_name: self.set_chord_type(n)
            ).grid(row=r, column=c, padx=4, pady=4, sticky="ew")

        for col in range(3):
            chord_quick_frame.columnconfigure(col, weight=1)

        inversion_frame = ttk.LabelFrame(container, text="Inversions", padding=10)
        inversion_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            inversion_frame,
            text="All available inversions are enabled automatically for the selected chord.",
            style="Subtle.TLabel",
            wraplength=470
        ).pack(anchor="w", pady=(0, 8))

        inversion_grid = ttk.Frame(inversion_frame)
        inversion_grid.pack(fill="x")

        for idx, label in enumerate(INVERSION_LABELS):
            button = ttk.Button(
                inversion_grid,
                text=label,
                command=lambda n=idx: self.set_inversion(n)
            )
            button.grid(row=0, column=idx, padx=4, pady=4, sticky="ew")
            inversion_grid.columnconfigure(idx, weight=1)
            self.inversion_buttons.append(button)

        wave_ref_frame = ttk.LabelFrame(container, text="Waveform Guides", padding=10)
        wave_ref_frame.pack(fill="x", pady=(0, 10))

        ttk.Checkbutton(
            wave_ref_frame,
            text="Show cycle guides",
            variable=self.show_guides_var,
            command=self.update_sound_and_plot
        ).pack(anchor="w", pady=(0, 8))

        align_row = ttk.Frame(wave_ref_frame)
        align_row.pack(fill="x")
        ttk.Label(align_row, text="Guide align", width=12).pack(side="left")

        for text, value in [("Zero", "zero"), ("Peak", "peak"), ("Trough", "trough")]:
            ttk.Radiobutton(
                align_row,
                text=text,
                value=value,
                variable=self.wave_align_var,
                command=self.update_sound_and_plot
            ).pack(side="left", padx=(0, 10))

        ttk.Checkbutton(
            wave_ref_frame,
            text="Show root partial guides in spectrum",
            variable=self.show_partial_guides_var,
            command=self.update_sound_and_plot
        ).pack(anchor="w", pady=(8, 0))

        mixer_frame = ttk.LabelFrame(container, text="Harmonic Mixer", padding=10)
        mixer_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            mixer_frame,
            text="Eight harmonic sliders are split into two rows so all controls stay visible.",
            style="Subtle.TLabel",
            wraplength=470
        ).pack(anchor="w", pady=(0, 8))

        mixer_grid = ttk.Frame(mixer_frame)
        mixer_grid.pack(fill="x")

        for i in range(HARMONIC_COUNT):
            row = i // 4
            col = i % 4

            channel = ttk.Frame(mixer_grid)
            channel.grid(row=row, column=col, padx=10, pady=6, sticky="n")

            ttk.Label(channel, text=f"{i + 1}f").pack()

            var = tk.DoubleVar(value=0.0)
            self.slider_vars.append(var)

            scale = tk.Scale(
                channel,
                from_=1.0,
                to=0.0,
                resolution=0.01,
                orient="vertical",
                variable=var,
                length=168,
                showvalue=True,
                command=lambda _=None: self.update_sound_and_plot()
            )
            scale.pack()

        for col in range(4):
            mixer_grid.columnconfigure(col, weight=1)

        phys_frame = ttk.LabelFrame(container, text="Physical Detail Parameters", padding=10)
        phys_frame.pack(fill="x", pady=(0, 10))

        self._add_param_slider(phys_frame, "Attack", self.attack_var, 0.001, 0.15, 0.001)
        self._add_param_slider(phys_frame, "Release", self.release_var, 0.02, 0.50, 0.01)
        self._add_param_slider(phys_frame, "Decay Base", self.decay_base_var, 0.00, 0.60, 0.01)
        self._add_param_slider(phys_frame, "Decay Tilt", self.decay_tilt_var, 0.00, 0.40, 0.01)
        self._add_param_slider(phys_frame, "Inharmonicity", self.inharmonicity_var, 0.0, 0.0030, 0.0001)
        self._add_param_slider(phys_frame, "Detune (cents)", self.detune_var, 0.0, 8.0, 0.1)
        self._add_param_slider(phys_frame, "Attack Noise", self.attack_noise_var, 0.0, 0.10, 0.001)
        self._add_param_slider(phys_frame, "Vibrato Hz", self.vibrato_hz_var, 0.0, 8.0, 0.1)
        self._add_param_slider(phys_frame, "Vibrato Depth", self.vibrato_depth_var, 0.0, 0.01, 0.0005)

        phys_help = ttk.LabelFrame(container, text="Parameter Notes", padding=10)
        phys_help.pack(fill="x", pady=(0, 10))

        ttk.Label(
            phys_help,
            text=(
                "Attack: onset speed | Release: fade-out time | Decay Base: overall energy loss\n"
                "Decay Tilt: extra high-partial damping | Inharmonicity: deviation from exact harmonic series\n"
                "Detune: small pitch spread | Attack Noise: onset texture | Vibrato Hz/Depth: modulation speed and amount"
            ),
            justify="left",
            wraplength=470
        ).pack(anchor="w")

        preset_frame = ttk.LabelFrame(container, text="Preset Timbres", padding=10)
        preset_frame.pack(fill="x", pady=(0, 10))

        preset_names = list(PRESETS.keys())
        preset_cols = 2
        for idx, preset_name in enumerate(preset_names):
            r = idx // preset_cols
            c = idx % preset_cols
            ttk.Button(
                preset_frame,
                text=preset_name,
                command=lambda n=preset_name: self.apply_named_preset(n)
            ).grid(row=r, column=c, padx=4, pady=4, sticky="ew")

        for col in range(preset_cols):
            preset_frame.columnconfigure(col, weight=1)

        help_frame = ttk.LabelFrame(container, text="How to Use", padding=10)
        help_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            help_frame,
            text=(
                "1. Pick a root and chord.\n"
                "2. Use the wheel directly on Root, Octave, Family, Group, and Chord.\n"
                "3. Use inversion buttons to compare voicing changes.\n"
                "4. The waveform view shows the stable waveform after attack.\n"
                "5. Spectrum guides can show root partial positions.\n"
                "6. Note map uses white and dark circles to indicate white-key and black-key notes."
            ),
            justify="left",
            wraplength=470
        ).pack(anchor="w")

        dock_row = ttk.Frame(dock_frame)
        dock_row.pack(fill="x")

        ttk.Button(
            dock_row,
            text="Stop",
            style="Tool.TButton",
            command=self.stop_sound
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))

        ttk.Button(
            dock_row,
            text="Export WAV",
            style="Tool.TButton",
            command=self.save_wav
        ).pack(side="left", fill="x", expand=True, padx=3)

        ttk.Button(
            dock_row,
            text="Reset to Sine",
            style="Tool.TButton",
            command=self.preset_sine
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

        status_frame = ttk.Frame(dock_frame)
        status_frame.pack(fill="x", pady=(10, 0))

        ttk.Label(status_frame, text="Preset:").grid(row=0, column=0, sticky="w")
        ttk.Label(
            status_frame,
            textvariable=self.current_preset_name,
            foreground="#1f4e79"
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))

        ttk.Label(status_frame, text="State:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(
            status_frame,
            textvariable=self.status_var,
            foreground="#7a1f1f"
        ).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))

        ttk.Button(
            dock_frame,
            text="Play Preview",
            style="Play.TButton",
            command=self.play_sound
        ).pack(fill="x", pady=(14, 0))

        info_frame = ttk.LabelFrame(right, text="Current Selection", padding=10)
        info_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(info_frame, text="Current chord:").grid(row=0, column=0, sticky="nw")
        ttk.Label(
            info_frame,
            textvariable=self.current_label_var,
            foreground="#1f4e79"
        ).grid(row=0, column=1, sticky="nw", padx=(8, 0))

        ttk.Label(info_frame, text="Notes:").grid(row=1, column=0, sticky="nw", pady=(6, 0))
        ttk.Label(
            info_frame,
            textvariable=self.note_list_var,
            foreground="#444444",
            justify="left",
            wraplength=930
        ).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))

        viz_frame = ttk.LabelFrame(right, text="Visualization", padding=8)
        viz_frame.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(10.6, 8.8), dpi=100)
        gs = self.fig.add_gridspec(
            2,
            2,
            left=0.05,
            right=0.985,
            top=0.965,
            bottom=0.065,
            hspace=0.33,
            wspace=0.24
        )
        self.ax_wave = self.fig.add_subplot(gs[0, 0])
        self.ax_fft = self.fig.add_subplot(gs[0, 1])
        self.ax_harmonics = self.fig.add_subplot(gs[1, 0])
        self.ax_note_map = self.fig.add_subplot(gs[1, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._refresh_chord_filters()
        self._sync_chord_filters_to_current_type()

    def _add_param_slider(self, parent, label_text, variable, vmin, vmax, res):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)

        ttk.Label(row, text=label_text, width=15).pack(side="left")

        scale = tk.Scale(
            row,
            from_=vmin,
            to=vmax,
            resolution=res,
            orient="horizontal",
            variable=variable,
            length=270,
            showvalue=True,
            command=lambda _=None: self.update_sound_and_plot()
        )
        scale.pack(side="left", fill="x", expand=True)

    def _init_presets(self):
        self.apply_named_preset("Pure Sine")

    def _refresh_chord_filters(self):
        family = self.chord_family_var.get()
        subgroups = CHORD_CATEGORY_TREE.get(family, {})
        subgroup_values = list(subgroups.keys())
        current_subgroup = self.chord_subgroup_var.get()

        if current_subgroup not in subgroup_values and subgroup_values:
            self.chord_subgroup_var.set(subgroup_values[0])

        self.chord_subgroup_box.configure(values=subgroup_values)
        self._bind_combobox_wheel(self.chord_subgroup_box, subgroup_values, self.chord_subgroup_var)

        subgroup = self.chord_subgroup_var.get()
        chord_values = subgroups.get(subgroup, list(CHORD_TYPES.keys()))
        self.chord_box.configure(values=chord_values)

        if self.chord_type_var.get() not in chord_values and chord_values:
            self.chord_type_var.set(chord_values[0])

    def _sync_chord_filters_to_current_type(self):
        current_chord = self.chord_type_var.get()

        # Prefer specific categories first. "All" is only a fallback bucket.
        for family, subgroups in CHORD_CATEGORY_TREE.items():
            if family == "All":
                continue
            for subgroup, chord_names in subgroups.items():
                if current_chord in chord_names:
                    self.chord_family_var.set(family)
                    self.chord_subgroup_var.set(subgroup)
                    self._refresh_chord_filters()
                    return

        # Fallback when a chord is not assigned to a specific family/group.
        all_groups = CHORD_CATEGORY_TREE.get("All", {})
        for subgroup, chord_names in all_groups.items():
            if current_chord in chord_names:
                self.chord_family_var.set("All")
                self.chord_subgroup_var.set(subgroup)
                self._refresh_chord_filters()
                return

    def _on_family_changed(self):
        self._refresh_chord_filters()
        self._normalize_inversion()
        self.update_sound_and_plot()

    def _on_subgroup_changed(self):
        self._refresh_chord_filters()
        self._normalize_inversion()
        self.update_sound_and_plot()

    def _on_chord_changed(self):
        self._normalize_inversion()
        self._sync_chord_filters_to_current_type()
        self.update_sound_and_plot()

    def _max_inversion(self):
        intervals = CHORD_TYPES[self.chord_type_var.get()]
        return max(0, len(intervals) - 1)

    def _normalize_inversion(self):
        max_inv = self._max_inversion()
        if self.inversion_var.get() > max_inv:
            self.inversion_var.set(max_inv)
        self._update_inversion_buttons()

    def _update_inversion_buttons(self):
        max_inv = self._max_inversion()
        current_inv = self.inversion_var.get()

        for idx, button in enumerate(self.inversion_buttons):
            if idx <= max_inv:
                button.state(["!disabled"])
            else:
                button.state(["disabled"])

            if idx == current_inv and idx <= max_inv:
                button.state(["pressed"])
            else:
                button.state(["!pressed"])

    def set_root(self, note):
        self.root_name_var.set(note)
        self.update_sound_and_plot()

    def set_chord_type(self, chord_name):
        self.chord_type_var.set(chord_name)
        self._sync_chord_filters_to_current_type()
        self._normalize_inversion()
        self.update_sound_and_plot()

    def set_inversion(self, inversion_index):
        max_inv = self._max_inversion()
        self.inversion_var.set(min(inversion_index, max_inv))
        self._update_inversion_buttons()
        self.update_sound_and_plot()

    def apply_named_preset(self, name):
        preset = PRESETS[name]
        self.current_preset_name.set(name)

        for i, val in enumerate(preset["amps"]):
            self.slider_vars[i].set(val)

        self.attack_var.set(preset["attack"])
        self.release_var.set(preset["release"])
        self.decay_base_var.set(preset["decay_base"])
        self.decay_tilt_var.set(preset["decay_tilt"])
        self.inharmonicity_var.set(preset["inharmonicity"])
        self.detune_var.set(preset["detune_cents"])
        self.attack_noise_var.set(preset["attack_noise"])
        self.vibrato_hz_var.set(preset["vibrato_hz"])
        self.vibrato_depth_var.set(preset["vibrato_depth"])

        self.update_sound_and_plot()
        self.status_var.set("Preset loaded")

    def preset_sine(self):
        self.apply_named_preset("Pure Sine")

    def current_label(self):
        root = self.root_name_var.get()
        octave = self.octave_var.get()
        chord = self.chord_type_var.get()
        inversion = self.inversion_var.get()

        if chord == "Single":
            return f"{root}{octave}"

        if inversion == 0:
            return f"{root}{octave} {chord}"
        return f"{root}{octave} {chord} ({INVERSION_LABELS[inversion]})"

    def build_wave(self):
        t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
        wave = np.zeros_like(t)
        rng = np.random.default_rng(42)

        root_midi = root_to_midi(self.root_name_var.get(), int(self.octave_var.get()))
        chord_intervals = CHORD_TYPES[self.chord_type_var.get()]
        chord_midis = [root_midi + interval for interval in chord_intervals]

        inversion = min(self.inversion_var.get(), max(0, len(chord_midis) - 1))
        for idx in range(inversion):
            chord_midis[idx] += 12
        chord_midis.sort()

        chord_freqs = [midi_to_freq(midi_note) for midi_note in chord_midis]

        attack = float(self.attack_var.get())
        release = float(self.release_var.get())
        decay_base = float(self.decay_base_var.get())
        decay_tilt = float(self.decay_tilt_var.get())
        inharm = float(self.inharmonicity_var.get())
        detune_cents = float(self.detune_var.get())
        attack_noise = float(self.attack_noise_var.get())
        vibrato_hz = float(self.vibrato_hz_var.get())
        vibrato_depth = float(self.vibrato_depth_var.get())

        env_global = np.ones_like(t)
        attack_n = max(1, int(attack * SAMPLE_RATE))
        release_n = max(1, int(release * SAMPLE_RATE))
        env_global[:attack_n] = np.linspace(0, 1, attack_n)
        env_global[-release_n:] = np.linspace(1, 0, release_n)

        noise_env = np.exp(-t * 30.0)
        noise = rng.normal(0, 1, len(t)) * noise_env * attack_noise

        if vibrato_hz > 0 and vibrato_depth > 0:
            vibrato = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_hz * t)
        else:
            vibrato = np.ones_like(t)

        note_labels = []

        for midi_note, note_freq in zip(chord_midis, chord_freqs):
            note_wave = np.zeros_like(t)

            for idx, var in enumerate(self.slider_vars):
                harmonic_num = idx + 1
                amp = float(var.get())
                if amp <= 0:
                    continue

                freq = note_freq * harmonic_num * np.sqrt(1.0 + inharm * (harmonic_num ** 2))

                if detune_cents > 0:
                    cents = ((-1) ** harmonic_num) * detune_cents * 0.5
                    freq *= 2 ** (cents / 1200.0)

                harmonic_decay = np.exp(-t * (decay_base + decay_tilt * (harmonic_num - 1)))
                inst_freq = freq * vibrato
                phase = 2 * np.pi * np.cumsum(inst_freq) / SAMPLE_RATE
                harmonic = amp * np.sin(phase) * harmonic_decay
                note_wave += harmonic

            note_labels.append(f"{midi_to_note_name(midi_note)} ({note_freq:.1f} Hz)")
            wave += note_wave

        wave += noise
        wave *= env_global

        peak = np.max(np.abs(wave))
        if peak > 0:
            wave = wave / peak * 0.85

        return (
            t,
            wave.astype(np.float32),
            env_global,
            note_labels,
            chord_midis,
            chord_freqs,
            chord_intervals,
        )

    def _draw_note_map(self, chord_midis, chord_intervals):
        ax = self.ax_note_map
        ax.clear()

        if not chord_midis:
            ax.set_axis_off()
            return

        x_positions = np.arange(len(chord_midis))
        y_positions = []
        facecolors = []
        edgecolors = []
        textcolors = []

        for midi_note in chord_midis:
            pc = midi_note % 12
            is_black = pc in BLACK_KEY_PCS
            y_positions.append(1.0 if is_black else 0.0)
            if is_black:
                facecolors.append("#2b2b2b")
                edgecolors.append("#111111")
                textcolors.append("#ffffff")
            else:
                facecolors.append("#ffffff")
                edgecolors.append("#2d2d2d")
                textcolors.append("#222222")

        ax.scatter(
            x_positions,
            y_positions,
            s=1000,
            c=facecolors,
            edgecolors=edgecolors,
            linewidths=1.8,
            zorder=3
        )

        for idx, (midi_note, interval) in enumerate(zip(chord_midis, chord_intervals)):
            note_name = midi_to_note_name(midi_note)
            degree = INTERVAL_LABELS.get(interval, str(interval))
            text_color = textcolors[idx]
            y_pos = y_positions[idx]

            ax.text(
                x_positions[idx],
                y_pos,
                note_name,
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
                fontweight="bold",
                zorder=4
            )

            if y_pos > 0.5:
                degree_y = y_pos + 0.32
            else:
                degree_y = y_pos - 0.32

            ax.text(
                x_positions[idx],
                degree_y,
                degree,
                ha="center",
                va="center",
                fontsize=9,
                color="#5b3c7f",
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="#f5f0ff",
                    edgecolor="none",
                    alpha=0.95
                ),
                zorder=4
            )

        ax.axhline(0.5, color="#d7dce3", lw=1.0, ls="--", alpha=0.8)
        ax.text(-0.55, 1.0, "Black-key note", ha="right", va="center", fontsize=9, color="#444444")
        ax.text(-0.55, 0.0, "White-key note", ha="right", va="center", fontsize=9, color="#444444")

        ax.set_xlim(-0.8, len(chord_midis) - 0.2)
        ax.set_ylim(-0.7, 1.55)
        ax.set_title("Note Map by Key Color")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def update_sound_and_plot(self):
        (
            t,
            wave,
            env_global,
            note_labels,
            chord_midis,
            chord_freqs,
            chord_intervals,
        ) = self.build_wave()

        self.current_wave = wave
        self.current_env = env_global
        self.current_note_labels = note_labels
        self.current_note_midis = chord_midis
        self.current_note_freqs = chord_freqs
        self.current_intervals = chord_intervals

        self.current_label_var.set(self.current_label())
        self.note_list_var.set(" | ".join(note_labels))
        self._update_inversion_buttons()

        root_freq = chord_freqs[0] if chord_freqs else 261.63
        cycle_ms = 1000.0 / root_freq

        attack_time = float(self.attack_var.get())
        release_time = float(self.release_var.get())
        stable_start_s = min(max(attack_time * 1.8, 0.04), max(0.04, DURATION - release_time - 0.20))
        stable_end_s = max(stable_start_s + 0.05, DURATION - release_time - 0.03)

        stable_start_idx = int(stable_start_s * SAMPLE_RATE)
        stable_end_idx = int(stable_end_s * SAMPLE_RATE)
        stable_segment = wave[stable_start_idx:stable_end_idx]

        if len(stable_segment) < 10:
            stable_segment = wave
            stable_start_idx = 0

        show_ms = min(max(cycle_ms * 6.0, 20.0), 120.0)
        n = max(16, int(SAMPLE_RATE * show_ms / 1000))
        segment = stable_segment[:n]
        time_axis = np.arange(len(segment)) / SAMPLE_RATE * 1000.0

        self.ax_wave.clear()
        self.ax_wave.plot(time_axis, segment, lw=1.2, color="#1f77b4")

        align_mode = self.wave_align_var.get()
        if align_mode == "peak":
            offset_ms = cycle_ms * 0.25
        elif align_mode == "trough":
            offset_ms = cycle_ms * 0.75
        else:
            offset_ms = 0.0

        if self.show_guides_var.get():
            guide_index = 0
            while True:
                marker_ms = offset_ms + guide_index * cycle_ms
                if marker_ms > show_ms:
                    break
                line_alpha = 0.90 if guide_index == 0 else 0.35
                line_width = 1.3 if guide_index == 0 else 0.9
                line_color = "#c05d00" if guide_index == 0 else "#ffbb78"
                self.ax_wave.axvline(marker_ms, color=line_color, lw=line_width, ls="--", alpha=line_alpha)
                guide_index += 1

            guide_label = {
                "zero": "zero crossing",
                "peak": "peak",
                "trough": "trough",
            }[align_mode]

            if offset_ms <= show_ms:
                self.ax_wave.text(
                    offset_ms,
                    0.95,
                    f"guide aligned to {guide_label}",
                    transform=self.ax_wave.get_xaxis_transform(),
                    ha="left",
                    va="top",
                    fontsize=9,
                    color="#c05d00"
                )

        self.ax_wave.text(
            0.02,
            0.95,
            f"Stable view starts at {stable_start_s:.3f} s",
            transform=self.ax_wave.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#4e5b67"
        )

        self.ax_wave.set_title(f"Steady-State Waveform ({show_ms:.1f} ms window)")
        self.ax_wave.set_xlabel("Time (ms)")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_wave.grid(True, alpha=0.3)

        self.ax_fft.clear()
        fft_mag = np.abs(np.fft.rfft(wave))
        fft_freq = np.fft.rfftfreq(len(wave), d=1.0 / SAMPLE_RATE)
        max_freq = 4000
        mask = fft_freq <= max_freq
        self.ax_fft.plot(fft_freq[mask], fft_mag[mask], lw=1.0, color="#d62728")

        if self.show_partial_guides_var.get():
            for harmonic_num in range(1, HARMONIC_COUNT + 1):
                partial_freq = root_freq * harmonic_num
                if partial_freq > max_freq:
                    break
                guide_alpha = 0.55 if harmonic_num == 1 else 0.22
                guide_width = 1.1 if harmonic_num == 1 else 0.8
                self.ax_fft.axvline(partial_freq, color="#ff7f0e", lw=guide_width, ls=":", alpha=guide_alpha)
                self.ax_fft.text(
                    partial_freq,
                    0.05,
                    f"{harmonic_num}f",
                    transform=self.ax_fft.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#b75b00"
                )

        for midi_note, freq in zip(chord_midis, chord_freqs):
            if freq <= max_freq:
                note_name = midi_to_note_name(midi_note)
                self.ax_fft.axvline(freq, color="#9467bd", lw=0.9, ls="--", alpha=0.55)
                self.ax_fft.text(
                    freq,
                    0.94,
                    note_name,
                    transform=self.ax_fft.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="#6f4aa0"
                )

        self.ax_fft.set_title("Spectrum with Chord-Tone Markers")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Magnitude")
        self.ax_fft.grid(True, alpha=0.3)

        self.ax_harmonics.clear()
        harmonic_values = [float(var.get()) for var in self.slider_vars]
        labels = [f"{i + 1}f" for i in range(HARMONIC_COUNT)]
        bars = self.ax_harmonics.bar(labels, harmonic_values, color="#2ca02c", width=0.7)
        self.ax_harmonics.set_ylim(0, 1.05)
        self.ax_harmonics.set_title("Harmonic Profile")
        self.ax_harmonics.set_xlabel("Partial")
        self.ax_harmonics.set_ylabel("Amplitude")
        self.ax_harmonics.grid(True, axis="y", alpha=0.3)

        for bar, value in zip(bars, harmonic_values):
            self.ax_harmonics.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.03,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

        self._draw_note_map(chord_midis, chord_intervals)
        self.canvas.draw_idle()

    def play_sound(self):
        if self.current_wave is None:
            self.update_sound_and_plot()
        sd.play(self.current_wave, SAMPLE_RATE)
        self.status_var.set("Playing")

    def stop_sound(self):
        sd.stop()
        self.status_var.set("Stopped")

    def save_wav(self):
        if not SCIPY_AVAILABLE:
            self.status_var.set("Export failed: scipy not installed")
            messagebox.showerror(
                "Export WAV",
                "scipy is not installed.\nRun: pip install scipy"
            )
            return

        if self.current_wave is None:
            self.update_sound_and_plot()

        safe_label = (
            self.current_label()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("#", "sharp")
        )
        default_name = f"{self.current_preset_name.get()}_{safe_label}_demo.wav"

        file_path = filedialog.asksaveasfilename(
            title="Export WAV",
            defaultextension=".wav",
            initialfile=default_name,
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )

        if not file_path:
            self.status_var.set("Export cancelled")
            return

        try:
            data = np.int16(self.current_wave * 32767)
            wav_write(file_path, SAMPLE_RATE, data)
        except Exception as exc:
            self.status_var.set("Export failed")
            messagebox.showerror("Export WAV", f"Failed to save file:\n{exc}")
            return

        self.status_var.set(f"Exported {file_path}")
        messagebox.showinfo("Export WAV", f"Saved to:\n{file_path}")
        print(f"Exported: {file_path}")


def main():
    root = tk.Tk()
    app = HarmonicTimbreDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()