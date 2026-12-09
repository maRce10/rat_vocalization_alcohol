"""Analizar VUS: interfaz para detectar y clasificar vocalizaciones ultrasónicas de 50 kHz de ratas.

Programa de escritorio (tkinter) que aplica los modelos de usvdetect a las grabaciones escogidas.
Se empaqueta como programa de Windows con PyInstaller (ver build_windows.bat).
Uso de desarrollo: python usv_gui.py [--files a.flac b.flac] [--out carpeta]
Formato: grabaciones a 250 kHz se analizan tal cual; las de otra frecuencia (>= 150 kHz) se remuestrean a 250 kHz si
la opción de ajuste automático está activa; en grabaciones de varios canales se usa el canal escogido (o el promedio).
"""
import os, sys, threading, queue, time, traceback, subprocess, argparse
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

APP_NAME = "Analizar VUS"
VERSION = "0.2.0"
if getattr(sys, "frozen", False):                       # PyInstaller
    BASE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(BASE, "..", "usvtools", "inst", "python"))   # development: shared engine
sys.path.insert(0, BASE)
MODEL_DIR = os.environ.get("USVTOOLS_MODELS") or os.path.join(BASE, "modelos")
AUDIO_EXT = (".wav", ".flac", ".aif", ".aiff", ".w64", ".rf64")   # = usvdetect.AUDIO_EXT
CHANNELS = ["1", "2", "3", "4", "promedio de los canales"]


class Cancelled(Exception):
    pass


class App(tk.Tk):
    def __init__(self, files=(), out=""):
        super().__init__()
        self.title(f"{APP_NAME} {VERSION}: detección y clasificación de vocalizaciones ultrasónicas de 50 kHz")
        self.geometry("900x800"); self.minsize(760, 660)
        self.files, self.q, self.worker, self.cancel = [], queue.Queue(), None, threading.Event()
        style = ttk.Style(self)
        if "vista" in style.theme_names(): style.theme_use("vista")
        elif "clam" in style.theme_names(): style.theme_use("clam")
        style.configure("Big.TButton", font=("Segoe UI", 12, "bold"), padding=8)
        style.configure("H.TLabelframe.Label", font=("Segoe UI", 11, "bold"))
        style.configure("Horizontal.TProgressbar", background="#2e7d32")
        pad = dict(padx=10, pady=6)

        # 1. recordings
        f1 = ttk.LabelFrame(self, text="1. Grabaciones (wav, flac o aiff; idealmente a 250 kHz)", style="H.TLabelframe"); f1.pack(fill="both", expand=True, **pad)
        bar = ttk.Frame(f1); bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Agregar archivos...", command=self.add_files).pack(side="left")
        ttk.Button(bar, text="Agregar carpeta...", command=self.add_folder).pack(side="left", padx=6)
        self.recursive = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="incluir subcarpetas", variable=self.recursive).pack(side="left", padx=6)
        ttk.Button(bar, text="Quitar todas", command=self.clear).pack(side="right")
        ttk.Button(bar, text="Quitar seleccionadas", command=self.remove_sel).pack(side="right", padx=6)
        lf = ttk.Frame(f1); lf.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        self.lb = tk.Listbox(lf, selectmode="extended", height=8, activestyle="none")
        sb = ttk.Scrollbar(lf, command=self.lb.yview); self.lb.config(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.n_lbl = ttk.Label(f1, text="0 grabaciones"); self.n_lbl.pack(anchor="w", padx=6, pady=(0, 4))
        # format of the recordings
        ff = ttk.Frame(f1); ff.pack(fill="x", padx=6, pady=(0, 6))
        self.resample = tk.BooleanVar(value=True); self.channel = tk.StringVar(value="1")
        ttk.Checkbutton(ff, text="Ajustar automáticamente las grabaciones que no estén a 250 kHz (remuestrear; mínimo 150 kHz)",
                        variable=self.resample).pack(anchor="w")
        fr = ttk.Frame(ff); fr.pack(fill="x", pady=(2, 0))
        ttk.Label(fr, text="Canal a usar en grabaciones de varios canales:").pack(side="left")
        ttk.Combobox(fr, values=CHANNELS, textvariable=self.channel, width=22, state="readonly").pack(side="left", padx=6)
        ttk.Button(fr, text="Convertir todas a 250 kHz...", command=self.start_convert).pack(side="right")
        ttk.Button(fr, text="Revisar formato", command=self.check_format).pack(side="right", padx=6)

        # 2. output
        f2 = ttk.LabelFrame(self, text="2. Carpeta donde guardar los resultados", style="H.TLabelframe"); f2.pack(fill="x", **pad)
        self.out = tk.StringVar(value=out)
        ttk.Entry(f2, textvariable=self.out).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(f2, text="Escoger...", command=self.pick_out).pack(side="right", padx=6)

        # 3. options
        f3 = ttk.LabelFrame(self, text="3. Opciones", style="H.TLabelframe"); f3.pack(fill="x", **pad)
        self.task = tk.StringVar(value="classify"); self.what = tk.StringVar(value="sum")
        self.mode = tk.StringVar(value="accurate"); self.minutes = tk.StringVar(value="0")
        row1 = ttk.Frame(f3); row1.pack(fill="x", padx=6, pady=(4, 2))
        c1 = ttk.Frame(row1); c1.pack(side="left", anchor="n")
        ttk.Label(c1, text="Análisis").pack(anchor="w")
        ttk.Radiobutton(c1, text="Detectar y clasificar en subtipos", value="classify", variable=self.task, command=self.sync).pack(anchor="w")
        ttk.Radiobutton(c1, text="Solo detectar (contar VUS sin subtipos; mucho más rápido)", value="detect", variable=self.task, command=self.sync).pack(anchor="w")
        c2 = ttk.Frame(row1); c2.pack(side="left", padx=30, anchor="n")
        self.mode_lbl = ttk.Label(c2, text="Modelo de clasificación"); self.mode_lbl.pack(anchor="w")
        self.rb_acc = ttk.Radiobutton(c2, text="Preciso (4 modelos)", value="accurate", variable=self.mode); self.rb_acc.pack(anchor="w")
        self.rb_fast = ttk.Radiobutton(c2, text="Rápido (1 modelo; unas 4 veces más rápido)", value="fast", variable=self.mode); self.rb_fast.pack(anchor="w")
        row2 = ttk.Frame(f3); row2.pack(fill="x", padx=6, pady=(2, 4))
        c3 = ttk.Frame(row2); c3.pack(side="left", anchor="n")
        ttk.Label(c3, text="Resultados").pack(anchor="w")
        ttk.Radiobutton(c3, text="Solo las anotaciones (tablas de selección de Raven)", value="ann", variable=self.what).pack(anchor="w")
        ttk.Radiobutton(c3, text="Anotaciones y resumen por grabación (VUS por subtipo y por minuto)", value="sum", variable=self.what).pack(anchor="w")
        r = ttk.Frame(self); r.pack(fill="x", padx=16, pady=(0, 2))
        ttk.Label(r, text="Analizar solo los primeros ").pack(side="left")
        ttk.Spinbox(r, from_=0, to=600, width=5, textvariable=self.minutes).pack(side="left")
        ttk.Label(r, text=" minutos (0 = toda la grabación)").pack(side="left")

        # run / progress
        f4 = ttk.Frame(self); f4.pack(fill="x", **pad)
        self.go_btn = ttk.Button(f4, text="Analizar", style="Big.TButton", command=self.start); self.go_btn.pack(side="left")
        self.cancel_btn = ttk.Button(f4, text="Cancelar", command=self.do_cancel, state="disabled"); self.cancel_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(f4, text="Abrir la carpeta de resultados", command=self.open_out, state="disabled"); self.open_btn.pack(side="right")
        self.pb = ttk.Progressbar(self, mode="determinate", maximum=100); self.pb.pack(fill="x", padx=10)
        self.status = ttk.Label(self, text="Listo para analizar."); self.status.pack(anchor="w", padx=10, pady=(2, 0))
        self.log = tk.Text(self, height=8, state="disabled", wrap="word", font=("Consolas", 9)); self.log.pack(fill="both", expand=False, padx=10, pady=(4, 10))
        self.add(files)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def sync(self):
        st = "normal" if self.task.get() == "classify" else "disabled"
        for w in (self.mode_lbl, self.rb_acc, self.rb_fast): w.config(state=st)

    # ---- file list
    def add(self, paths):
        new = [os.path.normpath(p) for p in paths if p.lower().endswith(AUDIO_EXT) and os.path.normpath(p) not in self.files]
        self.files += new
        for p in new: self.lb.insert("end", p)
        self.n_lbl.config(text=f"{len(self.files)} grabaciones")

    def add_files(self):
        self.add(filedialog.askopenfilenames(title="Escoja las grabaciones",
                                             filetypes=[("Audio (wav, flac, aiff)", "*.wav *.flac *.aif *.aiff *.w64 *.rf64 *.WAV *.FLAC *.AIF *.AIFF"), ("Todos", "*.*")]))

    def add_folder(self):
        d = filedialog.askdirectory(title="Escoja la carpeta con las grabaciones", mustexist=True)
        if not d: return
        if self.recursive.get():
            ps = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in sorted(fs)]
        else:
            ps = [os.path.join(d, f) for f in sorted(os.listdir(d))]
        ps = [p for p in ps if p.lower().endswith(AUDIO_EXT)]
        if not ps: messagebox.showwarning(APP_NAME, "No hay archivos de audio (wav, flac, aiff) en esa carpeta."); return
        self.add(ps)

    def remove_sel(self):
        for i in reversed(self.lb.curselection()): self.lb.delete(i); del self.files[i]
        self.n_lbl.config(text=f"{len(self.files)} grabaciones")

    def clear(self):
        self.lb.delete(0, "end"); self.files = []; self.n_lbl.config(text="0 grabaciones")

    def pick_out(self):
        d = filedialog.askdirectory(title="Escoja la carpeta de resultados")
        if d: self.out.set(os.path.normpath(d))

    def write(self, msg):
        self.log.config(state="normal"); self.log.insert("end", msg + "\n"); self.log.see("end"); self.log.config(state="disabled")

    # ---- format of the recordings
    def channel_arg(self):
        c = self.channel.get()
        return "mean" if c.startswith("promedio") else int(c)

    def check_format(self):
        if not self.files: messagebox.showerror(APP_NAME, "Escoja primero las grabaciones."); return
        import soundfile as sf
        ok, adj, bad = 0, 0, 0
        self.write("Formato de las grabaciones (frecuencia de muestreo, canales, duración):")
        for f in self.files:
            try:
                i = sf.info(f); ch = self.channel_arg()
                if i.samplerate == 250000: estado = "lista"; ok += 1
                elif i.samplerate >= 150000 and self.resample.get(): estado = "se remuestreará a 250 kHz" + (" (sin información por encima de %d kHz)" % (i.samplerate // 2000) if i.samplerate < 230000 else ""); adj += 1
                elif i.samplerate >= 150000: estado = "NO se analizará (active el ajuste automático)"; bad += 1
                else: estado = "NO se puede analizar (frecuencia muy baja)"; bad += 1
                if i.channels > 1:
                    if ch != "mean" and ch > i.channels: estado += f"; NO tiene el canal {ch}"; bad += 1
                    else: estado += "; promedio de los canales" if ch == "mean" else f"; se usará el canal {ch} de {i.channels}"
                self.write(f"  {os.path.basename(f)}: {i.samplerate} Hz, {i.channels} canal(es), {i.duration / 60:.1f} min -> {estado}")
            except Exception as e:
                self.write(f"  {os.path.basename(f)}: no se puede leer ({e})"); bad += 1
        self.write(f"{ok} listas, {adj} se ajustarán, {bad} con problemas.")
        n_conv = sum(1 for f in self.files if self._needs_conversion(f))
        if n_conv and messagebox.askyesno(APP_NAME,
                f"{n_conv} de {len(self.files)} grabaciones no están a 250 kHz y un canal.\n\n"
                "¿Quiere convertir ahora todas las grabaciones a 250 kHz, un canal (copias FLAC en otra carpeta)?\n"
                "Los archivos originales no se modifican. Al terminar puede analizar las copias convertidas."):
            self.start_convert()

    def _needs_conversion(self, f):
        import soundfile as sf
        try:
            i = sf.info(f); return i.samplerate != 250000 or i.channels > 1
        except Exception:
            return False

    def start_convert(self):
        if not self.files: messagebox.showerror(APP_NAME, "Escoja primero las grabaciones."); return
        d = filedialog.askdirectory(title="Escoja la carpeta donde guardar las grabaciones convertidas")
        if not d: return
        self.cancel.clear(); self.go_btn.config(state="disabled"); self.cancel_btn.config(state="normal"); self.pb["value"] = 0; self.t0 = time.time()
        self.conv_dir = os.path.normpath(d)
        self.worker = threading.Thread(target=self.run_worker, args=(dict(files=list(self.files), out_dir=self.conv_dir, channel=self.channel_arg()), "convert"), daemon=True)
        self.worker.start(); self.after(200, self.poll)

    # ---- analysis (worker thread)
    def start(self):
        if not self.files: messagebox.showerror(APP_NAME, "Escoja primero las grabaciones."); return
        out = self.out.get().strip()
        if not out: messagebox.showerror(APP_NAME, "Escoja la carpeta donde guardar los resultados."); return
        try: mins = float(self.minutes.get().replace(",", ".") or 0)
        except ValueError: messagebox.showerror(APP_NAME, "El número de minutos no es válido."); return
        self.cancel.clear(); self.go_btn.config(state="disabled"); self.cancel_btn.config(state="normal"); self.open_btn.config(state="disabled")
        self.pb["value"] = 0; self.t0 = time.time()
        args = dict(files=list(self.files), out_dir=out, summary=self.what.get() == "sum", classify=self.task.get() == "classify",
                    n_models=1 if self.mode.get() == "fast" else None, max_seconds=mins * 60 if mins > 0 else None,
                    resample=self.resample.get(), channel=self.channel_arg())
        self.worker = threading.Thread(target=self.run_worker, args=(args, "analyze"), daemon=True); self.worker.start()
        self.after(200, self.poll)

    def run_worker(self, args, job="analyze"):
        def progress(i, n, msg):
            if self.cancel.is_set(): raise Cancelled()
            self.q.put(("progress", i / max(n, 1), msg))
        try:
            self.q.put(("progress", 0, "Cargando el motor de análisis..."))
            import usvdetect
            if job == "convert":
                t = usvdetect.convert(progress=progress, **args); self.q.put(("converted", t))
            else:
                res = usvdetect.run(model_dir=MODEL_DIR, progress=progress, **args); self.q.put(("done", res))
        except Cancelled:
            self.q.put(("cancelled",))
        except Exception as e:
            self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "progress":
                    self.pb["value"] = 100 * m[1]; self.status.config(text=m[2])
                    if ":" in m[2] and "VUS" in m[2]: self.write(m[2])
                else:
                    self.finish(m); return
        except queue.Empty:
            pass
        self.after(200, self.poll)

    def finish(self, m):
        self.go_btn.config(state="normal"); self.cancel_btn.config(state="disabled")
        mins = (time.time() - self.t0) / 60
        if m[0] == "done":
            r = m[1]; self.pb["value"] = 100; self.open_btn.config(state="normal")
            txt = f"Listo: {r['n_ok']} de {r['n_files']} grabaciones analizadas en {mins:.1f} min ({r['device'].upper()}, " + \
                  (f"{r['n_model_sets']} modelo(s) de clasificación)." if r["classify"] else "solo detección).")
            self.status.config(text=txt); self.write(txt)
            if r.get("n_adjusted"): self.write(f"{r['n_adjusted']} grabaciones con ajuste de formato (ver ajustes_de_formato.csv).")
            if r["errors"]:
                self.write(f"{len(r['errors'])} grabaciones con error (ver errors.csv):")
                for e in r["errors"]: self.write(f"  {e['archivo']}: {e['error']}")
            messagebox.showinfo(APP_NAME, txt + f"\n\nResultados en:\n{self.out.get()}")
        elif m[0] == "converted":
            t = m[1]; n_ok = int((t.convertido != "").sum()); self.pb["value"] = 100
            txt = f"Listo: {n_ok} de {len(t)} grabaciones convertidas a 250 kHz, FLAC, un canal (detalle en conversion.csv)."
            self.status.config(text=txt); self.write(txt)
            for _, r_ in t[t.convertido == ""].iterrows(): self.write(f"  {r_.archivo}: {r_.ajuste}")
            conv = [p for p in t.convertido if p]
            if conv and messagebox.askyesno(APP_NAME, txt + f"\n\nArchivos en:\n{self.conv_dir}\n\n"
                                            "¿Quiere reemplazar la lista de grabaciones por las copias convertidas, para analizarlas?"):
                self.clear(); self.add(conv)
                self.write(f"Lista de grabaciones reemplazada por las {len(conv)} copias convertidas (a 250 kHz).")
        elif m[0] == "cancelled":
            self.status.config(text="Análisis cancelado."); self.write("Análisis cancelado (las grabaciones ya terminadas quedaron guardadas).")
        else:
            self.status.config(text="Error."); self.write(m[1]); messagebox.showerror(APP_NAME, m[1].split("\n")[0])

    def do_cancel(self):
        self.cancel.set(); self.status.config(text="Cancelando al terminar la grabación actual...")

    def open_out(self):
        d = self.out.get()
        if sys.platform.startswith("win"): os.startfile(d)
        elif sys.platform == "darwin": subprocess.Popen(["open", d])
        else: subprocess.Popen(["xdg-open", d])

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_NAME, "Hay un análisis en curso. ¿Desea salir de todas formas?"): return
        self.destroy()


if __name__ == "__main__":
    import multiprocessing; multiprocessing.freeze_support()
    ap = argparse.ArgumentParser(); ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--out", default="")
    ap.add_argument("--detect", action="store_true"); ap.add_argument("--fast", action="store_true"); ap.add_argument("--minutes", default="0"); ap.add_argument("--autorun", action="store_true")
    a = ap.parse_args()
    app = App(a.files, a.out)
    if a.fast: app.mode.set("fast")
    if a.detect: app.task.set("detect"); app.sync()
    app.minutes.set(a.minutes)
    if a.autorun: app.after(1500, app.start)
    app.mainloop()
