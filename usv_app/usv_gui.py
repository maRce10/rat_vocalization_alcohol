"""Analizar VUS: interfaz para detectar y clasificar vocalizaciones ultrasónicas de 50 kHz de ratas, y contar las de 22 kHz.

Programa de escritorio (tkinter) que aplica los modelos de usvdetect a las grabaciones escogidas.
Se empaqueta como programa de Windows con PyInstaller (ver build_windows.bat).
Uso de desarrollo: python usv_gui.py [--files a.flac b.flac] [--out carpeta]
Formato: solo se analizan grabaciones a 250 kHz (en las de varios canales se usa el primero). Al agregar grabaciones se
revisa su frecuencia de muestreo; las que no estén a 250 kHz hay que homogeneizarlas (copias a 250 kHz en una subcarpeta
convertidas_250kHz junto a los originales).
"""
import os, sys, threading, queue, time, traceback, subprocess, argparse
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

APP_NAME = "Analizar VUS"
VERSION = "0.5.0"
if getattr(sys, "frozen", False):                       # PyInstaller
    BASE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(BASE, "..", "usvtools", "inst", "python"))   # development: shared engine
sys.path.insert(0, BASE)
MODEL_DIR = os.environ.get("USVTOOLS_MODELS") or os.path.join(BASE, "modelos")
AUDIO_EXT = (".wav", ".flac", ".aif", ".aiff", ".w64", ".rf64")   # = usvdetect.AUDIO_EXT
HOMOG_DIR = "convertidas_250kHz"                                   # = usvdetect.HOMOG_DIR
MARK = {"listo": "✓", "convertido": "✓", "convertir": "⚠", "no_se_puede": "✗"}


class Cancelled(Exception):
    pass


class App(tk.Tk):
    def __init__(self, files=(), out=""):
        super().__init__()
        self.title(f"{APP_NAME} {VERSION}: vocalizaciones ultrasónicas de 50 kHz (detección y subtipos) y de 22 kHz (conteo)")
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
        f1 = ttk.LabelFrame(self, text="1. Grabaciones (wav, flac o aiff; a 250 kHz)", style="H.TLabelframe"); f1.pack(fill="both", expand=True, **pad)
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
        self.review = None
        self.fmt_lbl = tk.Label(ff, text="Agregue las grabaciones: su formato se revisa al agregarlas.", anchor="w", justify="left", font=("Segoe UI", 10, "bold"))
        self.fmt_lbl.pack(fill="x")
        fr = ttk.Frame(ff); fr.pack(fill="x", pady=(2, 0))
        ttk.Label(fr, text="En grabaciones de varios canales se analiza el primer canal.").pack(side="left")
        self.homog_btn = ttk.Button(fr, text="Homogeneizar (convertir a 250 kHz)", command=self.start_homogenize, state="disabled")
        self.homog_btn.pack(side="right")

        # 2. output
        f2 = ttk.LabelFrame(self, text="2. Carpeta donde guardar los resultados", style="H.TLabelframe"); f2.pack(fill="x", **pad)
        self.out = tk.StringVar(value=out)
        ttk.Entry(f2, textvariable=self.out).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(f2, text="Escoger...", command=self.pick_out).pack(side="right", padx=6)

        # 3. options
        f3 = ttk.LabelFrame(self, text="3. Opciones", style="H.TLabelframe"); f3.pack(fill="x", **pad)
        self.task = tk.StringVar(value="classify50"); self.what = tk.StringVar(value="sum"); self.bedding = tk.BooleanVar(value=False)
        self.mode = tk.StringVar(value="accurate"); self.minutes = tk.StringVar(value="0")
        row1 = ttk.Frame(f3); row1.pack(fill="x", padx=6, pady=(4, 2))
        c1 = ttk.Frame(row1); c1.pack(side="left", anchor="n")
        ttk.Label(c1, text="Análisis").pack(anchor="w")
        for txt, val in (("Contar VUS de 50 kHz (rápido)", "count50"), ("Contar VUS de 22 kHz (rápido)", "count22"),
                         ("Contar VUS de 50 y de 22 kHz (rápido)", "count50_22"), ("Clasificar VUS de 50 kHz en subtipos", "classify50"),
                         ("Clasificar VUS de 50 kHz en subtipos y contar VUS de 22 kHz", "classify50_count22")):
            ttk.Radiobutton(c1, text=txt, value=val, variable=self.task, command=self.sync).pack(anchor="w")
        ttk.Checkbutton(c1, text="Las grabaciones tienen burucha", variable=self.bedding, command=self.sync).pack(anchor="w", pady=(6, 0))
        self.bed_lbl = ttk.Label(c1, text="", foreground="#b26a00", wraplength=420, justify="left"); self.bed_lbl.pack(anchor="w")
        c2 = ttk.Frame(row1); c2.pack(side="left", padx=30, anchor="n")
        self.mode_lbl = ttk.Label(c2, text="Modelo de clasificación"); self.mode_lbl.pack(anchor="w")
        self.rb_acc = ttk.Radiobutton(c2, text="Preciso (4 modelos)", value="accurate", variable=self.mode); self.rb_acc.pack(anchor="w")
        self.rb_fast = ttk.Radiobutton(c2, text="Rápido (1 modelo; unas 4 veces más rápido)", value="fast", variable=self.mode); self.rb_fast.pack(anchor="w")
        row2 = ttk.Frame(f3); row2.pack(fill="x", padx=6, pady=(2, 4))
        c3 = ttk.Frame(row2); c3.pack(side="left", anchor="n")
        ttk.Label(c3, text="Resultados").pack(anchor="w")
        ttk.Radiobutton(c3, text="Solo las anotaciones (tablas de selección de Raven)", value="ann", variable=self.what).pack(anchor="w")
        ttk.Radiobutton(c3, text="Anotaciones y resumen por grabación (VUS por minuto y, si se clasifica, por subtipo)", value="sum", variable=self.what).pack(anchor="w")
        r = ttk.Frame(self); r.pack(fill="x", padx=16, pady=(0, 2))
        ttk.Label(r, text="Analizar solo los primeros ").pack(side="left")
        ttk.Spinbox(r, from_=0, to=600, width=5, textvariable=self.minutes).pack(side="left")
        ttk.Label(r, text=" minutos (0 = toda la grabación)").pack(side="left")

        # run / progress
        f4 = ttk.Frame(self); f4.pack(fill="x", **pad)
        self.go_btn = ttk.Button(f4, text="Analizar", style="Big.TButton", command=self.start); self.go_btn.pack(side="left")
        self.cancel_btn = ttk.Button(f4, text="Cancelar", command=self.do_cancel, state="disabled"); self.cancel_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(f4, text="Abrir la carpeta de resultados", command=self.open_out, state="disabled"); self.open_btn.pack(side="right")
        style.configure("Big.Horizontal.TProgressbar", background="#2e7d32", thickness=22)
        pbf = ttk.Frame(self); pbf.pack(fill="x", padx=10)
        self.pb = ttk.Progressbar(pbf, mode="determinate", maximum=100, style="Big.Horizontal.TProgressbar"); self.pb.pack(side="left", fill="x", expand=True)
        self.pct = ttk.Label(pbf, text="", width=6, anchor="e", font=("Segoe UI", 11, "bold")); self.pct.pack(side="right", padx=(8, 0))
        self.status = ttk.Label(self, text="Listo para analizar."); self.status.pack(anchor="w", padx=10, pady=(2, 0))
        self.log = tk.Text(self, height=8, state="disabled", wrap="word", font=("Consolas", 9)); self.log.pack(fill="both", expand=False, padx=10, pady=(4, 10))
        self.add(files)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def sync(self):
        st = "normal" if self.task.get().startswith("classify") else "disabled"
        for w in (self.mode_lbl, self.rb_acc, self.rb_fast): w.config(state=st)
        self.bed_lbl.config(text=("⚠ Precaución: el contador de VUS de 22 kHz tiene un desempeño pobre en grabaciones con burucha "
                                  "(solo se validó sin burucha)." if self.bedding.get() and "22" in self.task.get() else ""))

    # ---- file list
    def add(self, paths, review=True):
        new = [os.path.normpath(p) for p in paths if p.lower().endswith(AUDIO_EXT) and os.path.normpath(p) not in self.files]
        self.files += new
        if review: self.refresh_review(ask=bool(new))
        else: self.show_list()

    def add_files(self):
        self.add(filedialog.askopenfilenames(title="Escoja las grabaciones",
                                             filetypes=[("Audio (wav, flac, aiff)", "*.wav *.flac *.aif *.aiff *.w64 *.rf64 *.WAV *.FLAC *.AIF *.AIFF"), ("Todos", "*.*")]))

    def add_folder(self):
        d = filedialog.askdirectory(title="Escoja la carpeta con las grabaciones", mustexist=True)
        if not d: return
        if self.recursive.get():
            ps = []
            for r, ds, fs in os.walk(d):
                ds[:] = [x for x in ds if x != HOMOG_DIR]          # copies made by "Homogeneizar" are found from their originals
                ps += [os.path.join(r, f) for f in sorted(fs)]
        else:
            ps = [os.path.join(d, f) for f in sorted(os.listdir(d))]
        ps = [p for p in ps if p.lower().endswith(AUDIO_EXT)]
        if not ps: messagebox.showwarning(APP_NAME, "No hay archivos de audio (wav, flac, aiff) en esa carpeta."); return
        self.add(ps)

    def remove_sel(self):
        for i in reversed(self.lb.curselection()): del self.files[i]
        self.refresh_review(ask=False)

    def clear(self):
        self.files = []; self.refresh_review(ask=False)

    def show_list(self):
        self.lb.delete(0, "end")
        st = {} if self.review is None else dict(zip(self.review.original, self.review.itertuples()))
        for i, p in enumerate(self.files):
            r = st.get(p)
            if r is None: self.lb.insert("end", p); continue
            extra = {"listo": f"   ({r.motivo})" if r.motivo else "", "convertido": "   (se analiza la copia a 250 kHz)", "convertir": f"   ({r.motivo}: hay que homogeneizar)",
                     "no_se_puede": f"   (NO se puede analizar: {r.motivo})"}[r.estado]
            self.lb.insert("end", f"{MARK[r.estado]} {p}{extra}")
            self.lb.itemconfig(i, foreground={"convertir": "#b26a00", "no_se_puede": "#c62828"}.get(r.estado, "black"))
        self.n_lbl.config(text=f"{len(self.files)} grabaciones")

    def pick_out(self):
        d = filedialog.askdirectory(title="Escoja la carpeta de resultados")
        if d: self.out.set(os.path.normpath(d))

    def write(self, msg):
        self.log.config(state="normal"); self.log.insert("end", msg + "\n"); self.log.see("end"); self.log.config(state="disabled")

    # ---- format of the recordings
    def channel_arg(self):
        return 1          # recordings with several channels: the first channel is analyzed

    def refresh_review(self, ask=True):
        """review sampling rate / channels of the listed recordings and show what has to be done"""
        if not self.files:
            self.review = None; self.show_list(); self.homog_btn.config(state="disabled")
            self.fmt_lbl.config(text="Agregue las grabaciones: su formato se revisa al agregarlas.", fg="black"); return
        self.status.config(text="Revisando el formato de las grabaciones..."); self.update_idletasks()
        import usvdetect
        self.review = usvdetect.check_files(self.files, self.channel_arg()); self.show_list()
        n = self.review.estado.value_counts(); n_conv, n_bad = int(n.get("convertir", 0)), int(n.get("no_se_puede", 0))
        n_ok = len(self.files) - n_conv - n_bad
        if n_conv == 0 and n_bad == 0:
            self.fmt_lbl.config(text=f"✓ Las {n_ok} grabaciones están a 250 kHz: listas para analizar.", fg="#2e7d32")
        else:
            parts = []
            if n_conv: parts.append(f"⚠ {n_conv} no están a 250 kHz: presione \"Homogeneizar\"")
            if n_bad: parts.append(f"✗ {n_bad} no se pueden analizar (quítelas de la lista)")
            self.fmt_lbl.config(text="; ".join(parts) + f".  {n_ok} listas.", fg="#c62828")
        self.homog_btn.config(state="normal" if n_conv else "disabled"); self.status.config(text="Listo.")
        if not ask: return
        for r in self.review.itertuples():
            if r.estado != "listo" or r.motivo: self.write(f"{MARK[r.estado]} {os.path.basename(r.original)}: {r.motivo or r.estado}")
        if n_bad:
            bad = self.review[self.review.estado == "no_se_puede"]
            lst = "\n".join(f"  {os.path.basename(r.original)}: {r.motivo}" for r in bad.head(10).itertuples()) + ("\n  ..." if len(bad) > 10 else "")
            if messagebox.askyesno(APP_NAME, f"{n_bad} grabaciones no se pueden analizar:\n{lst}\n\n¿Quitarlas de la lista?"):
                self.files = [f for f in self.files if f not in set(bad.original)]; self.refresh_review(ask=False)
        if n_conv and messagebox.askyesno(APP_NAME,
                f"{n_conv} de {len(self.files)} grabaciones no están a 250 kHz.\n\n"
                "Los modelos se entrenaron con grabaciones a 250 kHz y solo analizan grabaciones a esa frecuencia, así que hay que homogeneizarlas: "
                f"se guardan copias a 250 kHz en una subcarpeta \"{HOMOG_DIR}\" junto a cada original "
                "(los originales no se modifican).\n\n¿Homogeneizar ahora?"):
            self.start_homogenize()

    def start_homogenize(self):
        if self.review is None or not (self.review.estado == "convertir").any(): return
        self.cancel.clear(); self.go_btn.config(state="disabled"); self.homog_btn.config(state="disabled"); self.cancel_btn.config(state="normal")
        self.pb["value"] = 0; self.t0 = time.time()
        self.worker = threading.Thread(target=self.run_worker, args=(dict(files=list(self.files), channel=self.channel_arg()), "homogenize"), daemon=True)
        self.worker.start(); self.after(200, self.poll)

    # ---- analysis (worker thread)
    def start(self):
        if not self.files: messagebox.showerror(APP_NAME, "Escoja primero las grabaciones."); return
        self.refresh_review(ask=False)
        n_conv = int((self.review.estado == "convertir").sum()); n_bad = int((self.review.estado == "no_se_puede").sum())
        if n_bad:
            messagebox.showerror(APP_NAME, f"{n_bad} grabaciones no se pueden analizar (marcadas con ✗). Quítelas de la lista antes de analizar."); return
        if n_conv:
            if messagebox.askyesno(APP_NAME, f"{n_conv} grabaciones no están a 250 kHz (marcadas con ⚠). "
                                   "No se puede analizar hasta homogeneizarlas.\n\n¿Homogeneizar ahora?"): self.start_homogenize()
            return
        out = self.out.get().strip()
        if not out: messagebox.showerror(APP_NAME, "Escoja la carpeta donde guardar los resultados."); return
        try: mins = float(self.minutes.get().replace(",", ".") or 0)
        except ValueError: messagebox.showerror(APP_NAME, "El número de minutos no es válido."); return
        self.cancel.clear(); self.go_btn.config(state="disabled"); self.cancel_btn.config(state="normal"); self.open_btn.config(state="disabled")
        self.pb["value"] = 0; self.t0 = time.time()
        todo = {}                                           # analyzed file -> original (an original and its copy both listed -> once)
        for an, orig in zip(self.review.analizar, self.review.original):
            if an not in todo or todo[an] == an: todo[an] = orig     # prefer the original's name over the copy's
        bedding = bool(self.bedding.get())
        if bedding and "22" in self.task.get():
            if not messagebox.askokcancel(APP_NAME, "PRECAUCIÓN\n\nEl desempeño del contador de VUS de 22 kHz en grabaciones con burucha es pobre: "
                                          "solo se validó en grabaciones sin burucha (F1 = 0.85). Con burucha encontró muy pocas de las "
                                          "llamadas anotadas (F1 = 0.27), así que esos conteos no son confiables y hay que revisar las "
                                          "detecciones en Raven.\n\n¿Analizar de todos modos?", icon="warning"): return self.reset_buttons()
            self.write("PRECAUCIÓN: conteo de VUS de 22 kHz en grabaciones con burucha; el desempeño del contador es pobre con burucha.")
        if len(todo) < len(self.review): self.write(f"{len(self.review) - len(todo)} grabaciones repetidas (un original y su copia a 250 kHz): se analizan una sola vez.")
        args = dict(files=list(todo), originals=list(todo.values()), out_dir=out, summary=self.what.get() == "sum", analysis=self.task.get(), bedding=bedding, n_models=1 if self.mode.get() == "fast" else None, max_seconds=mins * 60 if mins > 0 else None,
                    channel=1)
        self.worker = threading.Thread(target=self.run_worker, args=(args, "analyze"), daemon=True); self.worker.start()
        self.after(200, self.poll)

    def reset_buttons(self):
        self.go_btn.config(state="normal"); self.cancel_btn.config(state="disabled")

    def run_worker(self, args, job="analyze"):
        def progress(i, n, msg):
            if self.cancel.is_set(): raise Cancelled()
            self.q.put(("progress", i / max(n, 1), msg))
        try:
            self.q.put(("progress", 0, "Cargando el motor de análisis..."))
            import usvdetect
            if job == "homogenize":
                t = usvdetect.homogenize(progress=progress, **args); self.q.put(("homogenized", t))
            else:
                res = usvdetect.analyze(model_dir=MODEL_DIR, progress=progress, **args); self.q.put(("done", res))
        except Cancelled:
            self.q.put(("cancelled",))
        except Exception as e:
            self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "progress":
                    fr = max(0.0, min(1.0, m[1])); self.pb["value"] = 100 * fr; self.pct.config(text=f"{100 * fr:.0f} %")
                    el = time.time() - self.t0; eta = ""
                    if fr > 0.02 and el > 10:
                        rest = el * (1 - fr) / fr
                        eta = f"   (faltan unos {rest / 60:.0f} min)" if rest >= 90 else f"   (faltan unos {max(rest, 1):.0f} s)"
                    self.status.config(text=m[2] + eta)
                    if ":" in m[2] and "VUS" in m[2]: self.write(m[2])
                else:
                    self.finish(m); return
        except queue.Empty:
            pass
        self.after(200, self.poll)

    def finish(self, m):
        self.go_btn.config(state="normal"); self.cancel_btn.config(state="disabled")
        if m[0] in ("done", "homogenized"): self.pct.config(text="100 %")
        mins = (time.time() - self.t0) / 60
        if m[0] == "done":
            r = m[1]; self.pb["value"] = 100; self.open_btn.config(state="normal")
            what = {"count50": "conteo de VUS de 50 kHz", "count22": "conteo de VUS de 22 kHz", "count50_22": "conteo de VUS de 50 y 22 kHz",
                    "classify50": "clasificación de VUS de 50 kHz", "classify50_count22": "clasificación de VUS de 50 kHz y conteo de VUS de 22 kHz"}[r["analysis"]]
            txt = f"Listo: {r['n_ok']} de {r['n_files']} grabaciones analizadas en {mins:.1f} min ({r['device'].upper()}, {what})."
            self.status.config(text=txt); self.write(txt)
            if r["errors"]:
                self.write(f"{len(r['errors'])} grabaciones con error (ver errors.csv):")
                for e in r["errors"]: self.write(f"  {e['archivo']}: {e['error']}")
            if r.get("warning"):
                self.write(r["warning"]); messagebox.showwarning(APP_NAME, txt + f"\n\nResultados en:\n{self.out.get()}\n\n" + r["warning"])
            else:
                messagebox.showinfo(APP_NAME, txt + f"\n\nResultados en:\n{self.out.get()}")
        elif m[0] == "homogenized":
            self.pb["value"] = 100; self.refresh_review(ask=False)
            t = self.review; n_conv = int((t.estado == "convertir").sum())
            txt = (f"Listo: grabaciones homogeneizadas en {mins:.1f} min. " +
                   ("Todas están listas para analizar." if n_conv == 0 else f"{n_conv} no se pudieron convertir (ver el registro abajo)."))
            self.status.config(text=txt); self.write(txt + f" Las copias están en las subcarpetas \"{HOMOG_DIR}\" (detalle en conversion.csv).")
            low = t[(t.estado == "convertido") & (t.frecuencia_Hz < 230000)]
            if len(low): self.write(f"Atención: {len(low)} grabaciones tenían menos de 230 kHz; sus copias no tienen sonido por encima de la mitad de la frecuencia original y se pueden perder llamadas muy agudas.")
            messagebox.showinfo(APP_NAME, txt)
        elif m[0] == "cancelled":
            self.homog_btn.config(state="normal" if self.review is not None and (self.review.estado == "convertir").any() else "disabled")
            self.status.config(text="Cancelado."); self.write("Cancelado (las grabaciones ya terminadas quedaron guardadas).")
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


def selftest(report):
    """used by the build (GitHub Actions): load the engine and all models and analyze a short synthetic recording
    with both analyses; writes OK or the error to `report` (the program has no console)."""
    import tempfile, numpy as np, soundfile as sf
    try:
        import usvdetect
        d = tempfile.mkdtemp(); f = os.path.join(d, "prueba.wav")
        sf.write(f, (0.01 * np.random.default_rng(0).standard_normal(250000 * 3)).astype("float32"), 250000)
        out = []
        for an in ("count50_22", "classify50_count22"):
            o = os.path.join(d, an)
            r = usvdetect.analyze([f], o, MODEL_DIR, analysis=an, bedding=True, device="cpu")
            if r["errors"] or r["n_ok"] != 1: raise RuntimeError(f"{an}: {r['errors']}")
            for tab in ("prueba.Table.1.selections.txt", "prueba.22kHz.Table.1.selections.txt", "resumen_50_y_22kHz.csv", "ADVERTENCIA_22kHz.txt"):
                if not os.path.exists(os.path.join(o, tab)): raise RuntimeError(f"{an}: no {tab}")
            out.append(f"{an}: ok, " + ", ".join(f"{s['call_type']} kHz {s['n_model_sets']} model set(s)" for s in r["stages"]))
        det = usvdetect.CallDetector(MODEL_DIR, device="cpu")            # false-positive filter (recordings without bedding)
        if det.verifier is None: raise RuntimeError("no false-positive filter in detector_liviano.json")
        rg = np.random.default_rng(1); T = 5000; pr = rg.random((3, T)).astype("float32"); S = rg.integers(0, 255, (usvdetect.NF, T)).astype("uint8")
        import pandas as pd
        kept = det.verify(pr, S, pd.DataFrame({"start": [0.5, 1.0, 2.0], "end": [0.53, 1.05, 2.02]}))
        out.append(f"false-positive filter: ok ({len(kept)} of 3 synthetic detections kept)")
        open(report, "w").write("OK\n" + "\n".join(out) + "\n"); return 0
    except Exception:
        open(report, "w").write("ERROR\n" + traceback.format_exc()); return 1


if __name__ == "__main__":
    import multiprocessing; multiprocessing.freeze_support()
    if "--selftest" in sys.argv: sys.exit(selftest(sys.argv[sys.argv.index("--selftest") + 1]))
    ap = argparse.ArgumentParser(); ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--out", default="")
    ap.add_argument("--analysis", default="", choices=["", "count50", "count22", "count50_22", "classify50", "classify50_count22"]); ap.add_argument("--bedding", action="store_true"); ap.add_argument("--fast", action="store_true"); ap.add_argument("--minutes", default="0"); ap.add_argument("--autorun", action="store_true")
    a = ap.parse_args()
    app = App(a.files, a.out)
    if a.fast: app.mode.set("fast")
    if a.analysis: app.task.set(a.analysis)
    if a.bedding: app.bedding.set(True)
    app.sync()
    app.minutes.set(a.minutes)
    if a.autorun: app.after(1500, app.start)
    app.mainloop()
