# PyInstaller spec: programa "Analizar VUS" (carpeta con AnalizarVUS.exe + motor + modelos)
import os
eng = "." if os.path.exists("usvdetect.py") else os.path.join("..", "usvtools", "inst", "python")
a = Analysis(["usv_gui.py"], pathex=[eng],
             datas=[(os.path.join(eng, "usvdetect.py"), "."), (os.path.join(eng, "rule_lookup.json"), "."), ("modelos", "modelos")],
             hiddenimports=["usvdetect", "scipy.signal", "scipy.ndimage", "soundfile"],
             excludes=["torchvision", "matplotlib", "IPython", "jupyter", "notebook", "tensorboard", "torch.utils.tensorboard"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="AnalizarVUS", console=False, icon=None)
coll = COLLECT(exe, a.binaries, a.datas, name="AnalizarVUS")
