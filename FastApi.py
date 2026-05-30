
# =========================================================
# FASTAPI + AI SOFA REPLACER
# RUN USING:
#
# python3 FastApi.py
# =========================================================

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.staticfiles import StaticFiles

from fastapi.responses import FileResponse

import shutil
import os
import cv2
import numpy as np
import torch
import uuid
import uvicorn

from ultralytics import YOLO

from segment_anything import (
    sam_model_registry,
    SamPredictor
)

# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI()

# =========================================================
# ENABLE CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# CREATE FOLDERS
# =========================================================

os.makedirs("uploads", exist_ok=True)

os.makedirs("outputs", exist_ok=True)

os.makedirs("weights", exist_ok=True)

# =========================================================
# STATIC OUTPUTS
# =========================================================

app.mount(
    "/outputs",
    StaticFiles(directory="outputs"),
    name="outputs"
)

# =========================================================
# ALLOWED EXTENSIONS
# =========================================================

ALLOWED_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]

# =========================================================
# DEVICE
# =========================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", DEVICE)

# =========================================================
# LOAD YOLO
# =========================================================

print("Loading YOLO...")

yolo = YOLO("yolov8n.pt")

# =========================================================
# LOAD SAM
# =========================================================

print("Loading SAM...")

sam = sam_model_registry["vit_b"](
    checkpoint="weights/sam_vit_b_01ec64.pth"
)

sam.to(device=DEVICE)

predictor = SamPredictor(sam)

# =========================================================
# DETECT SOFA
# =========================================================

def detect_sofa(img):

    results = yolo(img)

    best = None

    best_conf = 0

    for b in results[0].boxes:

        cls = int(b.cls[0])

        conf = float(b.conf[0])

        name = results[0].names[cls]

        if name in ["sofa", "couch"]:

            if conf > best_conf:

                best_conf = conf

                best = (
                    b.xyxy[0]
                    .cpu()
                    .numpy()
                )

    if best is None:

        raise Exception(
            "No sofa detected"
        )

    return best.astype(int)

# =========================================================
# GET MASK
# =========================================================

def get_mask(img, box):

    rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    predictor.set_image(rgb)

    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=True
    )

    mask = (
        masks[np.argmax(scores)]
        .astype(np.uint8)
        * 255
    )

    return mask

# =========================================================
# REFINE MASK
# =========================================================

def refine_mask(mask):

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5,5), np.uint8),
        iterations=2
    )

    vertical_kernel = np.array([
        [0,1,0],
        [0,1,0],
        [0,1,0]
    ], dtype=np.uint8)

    mask = cv2.dilate(
        mask,
        vertical_kernel,
        iterations=1
    )

    return mask

# =========================================================
# REMOVE OLD SOFA
# =========================================================

def remove_old_sofa(img, mask):

    dilated = cv2.dilate(
        mask,
        np.ones((7,7), np.uint8),
        iterations=2
    )

    cleaned = cv2.inpaint(
        img,
        dilated,
        5,
        cv2.INPAINT_TELEA
    )

    return cleaned

# =========================================================
# CROP OBJECT
# =========================================================

def crop_object(img, mask):

    ys, xs = np.where(mask > 0)

    x1 = np.min(xs)
    x2 = np.max(xs)

    y1 = np.min(ys)
    y2 = np.max(ys)

    cropped_img = img[y1:y2, x1:x2]

    cropped_mask = mask[y1:y2, x1:x2]

    return cropped_img, cropped_mask

# =========================================================
# RESIZE OBJECT
# =========================================================

def resize_to_target(
    obj,
    mask,
    target_box
):

    tx1, ty1, tx2, ty2 = target_box

    target_w = tx2 - tx1

    target_h = ty2 - ty1

    h, w = obj.shape[:2]

    scale = min(
        target_w / w,
        target_h / h
    ) * 0.94

    nw = int(w * scale)

    nh = int(h * scale)

    obj = cv2.resize(
        obj,
        (nw, nh),
        interpolation=cv2.INTER_LANCZOS4
    )

    mask = cv2.resize(
        mask,
        (nw, nh),
        interpolation=cv2.INTER_NEAREST
    )

    return obj, mask

# =========================================================
# SOFT ALPHA
# =========================================================

def soft_alpha(mask):

    alpha = (
        mask.astype(np.float32)
        / 255.0
    )

    alpha = cv2.GaussianBlur(
        alpha,
        (5,5),
        1
    )

    return np.clip(alpha, 0, 1)

# =========================================================
# FINAL BLEND
# =========================================================

def realistic_blend(
    bg,
    fg,
    mask,
    x,
    y
):

    h, w = fg.shape[:2]

    x = max(
        0,
        min(bg.shape[1]-w, x)
    )

    y = max(
        0,
        min(bg.shape[0]-h, y)
    )

    roi = bg[y:y+h, x:x+w].copy()

    alpha = soft_alpha(mask)

    alpha = alpha[...,None]

    fg = fg.astype(np.float32)

    roi = roi.astype(np.float32)

    out = (
        fg * alpha
        + roi * (1 - alpha)
    )

    bg[y:y+h, x:x+w] = (
        out.astype(np.uint8)
    )

    return bg

# =========================================================
# AI PIPELINE
# =========================================================

def run_pipeline(
    room_path,
    sofa_path,
    output_name
):

    safe_name = output_name.strip()

    if safe_name == "":

        safe_name = str(uuid.uuid4())

    output_path = (
        f"outputs/{safe_name}.png"
    )

    room = cv2.imread(room_path)

    sofa = cv2.imread(sofa_path)

    if room is None:

        raise Exception(
            "Room image not found"
        )

    if sofa is None:

        raise Exception(
            "Sofa image not found"
        )

    print("Detecting old sofa...")

    room_box = detect_sofa(room)

    room_mask = get_mask(
        room,
        room_box
    )

    room_mask = refine_mask(room_mask)

    print("Removing old sofa...")

    clean_room = remove_old_sofa(
        room,
        room_mask
    )

    print("Detecting new sofa...")

    new_box = detect_sofa(sofa)

    new_mask = get_mask(
        sofa,
        new_box
    )

    new_mask = refine_mask(new_mask)

    sofa_crop, mask_crop = crop_object(
        sofa,
        new_mask
    )

    sofa_resized, mask_resized = (
        resize_to_target(
            sofa_crop,
            mask_crop,
            room_box
        )
    )

    x1, y1, x2, y2 = room_box

    rw = sofa_resized.shape[1]

    rh = sofa_resized.shape[0]

    paste_x = (
        x1 + (x2 - x1 - rw) // 2
    )

    paste_y = y2 - rh

    final = realistic_blend(
        clean_room,
        sofa_resized,
        mask_resized,
        paste_x,
        paste_y
    )

    cv2.imwrite(
        output_path,
        final
    )

    print("DONE:", output_path)

    return output_path

# =========================================================
# INDEX ROUTE
# =========================================================

@app.get("/")
async def home():

    return FileResponse(
        "templates/index.html"
    )

# =========================================================
# GENERATE ROUTE
# =========================================================

@app.post("/generate")
async def generate(
    room: UploadFile = File(...),
    sofa: UploadFile = File(...),
    output_name: str = Form("")
):

    # =====================================
    # VALIDATE ROOM IMAGE
    # =====================================

    room_ext = os.path.splitext(
        room.filename
    )[1].lower()

    if room_ext not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                "Room image must be "
                "JPG, JPEG or PNG"
            )
        )

    # =====================================
    # VALIDATE SOFA IMAGE
    # =====================================

    sofa_ext = os.path.splitext(
        sofa.filename
    )[1].lower()

    if sofa_ext not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                "Sofa image must be "
                "JPG, JPEG or PNG"
            )
        )

    print("Receiving Images...")

    room_path = (
        f"uploads/"
        f"{uuid.uuid4()}_"
        f"{room.filename}"
    )

    sofa_path = (
        f"uploads/"
        f"{uuid.uuid4()}_"
        f"{sofa.filename}"
    )

    with open(room_path, "wb") as buffer:

        shutil.copyfileobj(
            room.file,
            buffer
        )

    with open(sofa_path, "wb") as buffer:

        shutil.copyfileobj(
            sofa.file,
            buffer
        )

    print("Images Saved")

    output_path = run_pipeline(
        room_path,
        sofa_path,
        output_name
    )

    return {
        "output":
        f"http://127.0.0.1:8000/{output_path}"
    }

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    uvicorn.run(
        "FastApi:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )


