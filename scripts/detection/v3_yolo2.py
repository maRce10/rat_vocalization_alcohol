"""Step B2: YOLO v2 = localisation only (1 class 'subunit') + box-mask CNN classification.
 - YOLOv8m initialised from COCO weights, tiles 640 frames x 215 rows stretched to 640 x 640 (3x on frequency),
   tiles with complex sub-units oversampled x2, cls gain 1.5.
 - Box-mask CNN: ResNet18 on 100-ms native-resolution windows with a TIME x FREQUENCY mask of the sub-unit box
   (jittered in time and frequency), trained on manual sub-units of the training sessions.
Outputs (cache): yolo2_boxes_val_test.pkl (boxes per recording, val + test), boxcnn.pt"""
import os, sys, pickle, time, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_common import *
V3 = os.path.expanduser("~/perch_work/v3"); Y = os.path.join(V3, "yolo2"); os.makedirs(Y, exist_ok=True)
CLASSES = ["complex", "flat", "trill"]
split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv")); split = split[split.n > 0]
su = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"),
                 usecols=["sound.files", "start", "end", "bottom.freq", "top.freq", "subtype.label"])
rng = np.random.default_rng(2); W, ST, HOUT = 640, 320, 640
def tile_img(s, a):
    t = s[:, a:a + W]
    if t.shape[1] < W: t = np.pad(t, ((0, 0), (0, W - t.shape[1])))
    return cv2.resize(t, (W, HOUT), interpolation=cv2.INTER_LINEAR)

if not os.path.exists(os.path.join(Y, "data.yaml")):
    t0 = time.time()
    for setn in ["train", "val"]:
        os.makedirs(os.path.join(Y, "images", setn), exist_ok=True); os.makedirs(os.path.join(Y, "labels", setn), exist_ok=True)
        for f in split.flac[split.set == setn]:
            s = file_spectrogram(os.path.join(AUDIO_DIR, f)); T = s.shape[1]; a_ = su[su["sound.files"] == f]
            x0, x1 = time_to_frame(a_.start.values), time_to_frame(a_.end.values)
            y0, y1 = freq_to_row(a_["top.freq"].values), freq_to_row(a_["bottom.freq"].values)
            cx = (a_["subtype.label"] == "complex").values
            for a in range(0, T - 1, ST):
                inside = (x1 > a + 2) & (x0 < a + W - 2)
                if not inside.any() and rng.random() > 0.05: continue
                lines = []
                for k in np.where(inside)[0]:
                    bx0, bx1 = max(x0[k] - a, 0), min(x1[k] - a, W)
                    if bx1 - bx0 < 2: continue
                    lines.append(f"0 {(bx0 + bx1) / 2 / W:.5f} {(y0[k] + y1[k]) / 2 / NF:.5f} {(bx1 - bx0) / W:.5f} {max(y1[k] - y0[k], 2) / NF:.5f}")
                reps = 2 if (setn == "train" and (inside & cx).any()) else 1
                img = tile_img(s, a)
                for r in range(reps):
                    name = f"{os.path.splitext(f)[0]}_{a}_{r}"
                    cv2.imwrite(os.path.join(Y, "images", setn, name + ".png"), img)
                    open(os.path.join(Y, "labels", setn, name + ".txt"), "w").write("\n".join(lines))
        print(setn, len(os.listdir(os.path.join(Y, "images", setn))), f"tiles ({(time.time() - t0) / 60:.1f} min)", flush=True)
    open(os.path.join(Y, "data.yaml"), "w").write(f"path: {Y}\ntrain: images/train\nval: images/val\nnames: {{0: subunit}}\n")

from ultralytics import YOLO
wpath = os.path.join(Y, "run", "weights", "best.pt")
if not os.path.exists(wpath):
    m = YOLO(os.path.join(V3, "weights", "yolov8m.pt"))
    m.train(data=os.path.join(Y, "data.yaml"), epochs=25, imgsz=640, batch=16, amp=False, plots=False, project=Y, name="run",
            exist_ok=True, patience=6, workers=8, fliplr=0.0, flipud=0.0, mosaic=0.5, close_mosaic=5, scale=0.1, translate=0.1,
            hsv_h=0, hsv_s=0, hsv_v=0.3, degrees=0, cls=1.5, seed=1, verbose=False)
m = YOLO(wpath)

boxes = {}
for f in split.flac[split.set.isin(["val", "test"])]:
    s = file_spectrogram(os.path.join(AUDIO_DIR, f)); T = s.shape[1]; rows = []
    starts = list(range(0, max(T - W, 0) + 1, ST))
    for i in range(0, len(starts), 32):
        batch = [cv2.cvtColor(tile_img(s, a), cv2.COLOR_GRAY2BGR) for a in starts[i:i + 32]]
        for a, r in zip(starts[i:i + 32], m.predict(batch, imgsz=640, conf=0.05, iou=0.6, verbose=False)):
            if len(r.boxes) == 0: continue
            b = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            cx = (b[:, 0] + b[:, 2]) / 2; lo = 0 if a == 0 else W / 4; hi = W if a == starts[-1] else 3 * W / 4; k = (cx >= lo) & (cx < hi)
            for (x0, y0, x1, y1), ff in zip(b[k], cf[k]):
                rows.append((frame_to_time(x0 + a), frame_to_time(x1 + a), row_to_freq(y1 * NF / HOUT), row_to_freq(y0 * NF / HOUT), ff))
    boxes[f] = pd.DataFrame(rows, columns=["start", "end", "bottom.freq", "top.freq", "conf"])
    print(f, len(boxes[f]), flush=True)
pickle.dump(boxes, open(os.path.join(V3, "yolo2_boxes_val_test.pkl"), "wb"))
print("yolo2 done", flush=True)
