# Training a Custom PPE Model

## Why this is required

The standard COCO-pretrained YOLOv8 checkpoints (`yolov8n.pt`, `yolov8s.pt`,
etc.) are trained on the 80 COCO classes, which include `person` but
**nothing related to helmets, safety vests, or gloves**. Running
`yolov8n.pt` and looking for a "helmet" class will simply never find one —
this is a fundamental limitation of the pretrained weights, not a
configuration issue. Phase 1 of this project is explicit about this: it
only ever uses the COCO model to detect `person`.

To get helmet/vest/glove detection and PPE compliance classification (the
`W` / `WH` / `WV` / `WHV` states in `app/schemas.py`), you must supply a
model that was fine-tuned on a PPE-labeled dataset via `PPE_MODEL_PATH`.

## Recommended public datasets

- **Hard Hat Workers Dataset** (Roboflow Universe) — helmet / no-helmet, person
- **Safety Helmet Detection** (Kaggle) — helmet-focused
- **Construction Site Safety (PPE) datasets** on Roboflow Universe — several
  community datasets cover person/helmet/vest/gloves jointly; search
  "PPE detection" and check the license before use

Class naming matters: `app/ppe_logic.py`'s `classify_ppe_label()` matches
class names containing `helmet`/`hardhat`, `vest`/`hi-vis`, and `glove`
(case-insensitive substring match). Explicit-negative classes such as
`NO-Hardhat`, `NO-Safety Vest` or `no_helmet` are recognised and never
counted as PPE present. If your dataset uses different class names, either
rename them during dataset prep or extend `classify_ppe_label()`.

## Training with Ultralytics

```bash
pip install ultralytics

# If using Roboflow to manage the dataset:
pip install roboflow
python - <<'EOF'
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
project = rf.workspace().project("your-ppe-dataset")
dataset = project.version(1).download("yolov8")
EOF

yolo detect train \
    data=<dataset>/data.yaml \
    model=yolov8n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    name=ppe_safety
```

The trained weights land at `runs/detect/ppe_safety/weights/best.pt`. Copy
that file to `backend/models/ppe.pt` (or any path) and set:

```
PPE_MODEL_PATH=models/ppe.pt
```

Restart the backend — PPE association and violation alerts activate
automatically (see `app/main.py`'s lifespan function, which selects the PPE
model as the primary detector whenever `PPE_MODEL_PATH` is set).

## Validation before trusting the output

Do not deploy a freshly trained model straight to a live safety alerting
pipeline without validation:

1. Evaluate mAP/precision/recall on a held-out validation split
   (`yolo val model=best.pt data=<dataset>/data.yaml`).
2. Run it against footage from your actual site/camera angle/lighting —
   public datasets often don't match your site's camera height, distance,
   or PPE colors/styles.
3. Check false-negative behavior specifically: a missed helmet detection
   silently suppresses a real violation alert, which is the failure mode
   that matters most for safety.
4. Tune `PPE_MIN_CONFIDENCE`, `PPE_CONTAINMENT_THRESHOLD`, and
   `PPE_ASSOCIATION_IOU` (see `.env.example`) against your validation
   footage, not just the training metrics.
5. Re-validate after any dataset or camera change. Model performance is not
   guaranteed to transfer between sites.

This system is decision support only. A PPE model, however well validated,
is not a certified safety device and must not be the sole safety control on
a site — see `docs/operations.md`.
