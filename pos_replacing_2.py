
import os
import cv2
import numpy as np
import torch

from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

# =========================================================
# CONFIG
# =========================================================

ROOM_IMAGE = "/home/maxlapsales1008/Desktop/projects/Object_Replacement/image1.jpg"
SOFA_IMAGE = "/home/maxlapsales1008/Desktop/projects/Object_Replacement/image4.jpg"

OUTPUT_IMAGE = "final_result.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# LOAD MODELS
# =========================================================

print("Loading YOLO...")
yolo = YOLO("yolov8n.pt")

print("Loading SAM...")
sam = sam_model_registry["vit_b"](
    checkpoint="/home/maxlapsales1008/Desktop/projects/Object_Replacement/weights/sam_vit_b_01ec64.pth"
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
                best = b.xyxy[0].cpu().numpy()

    if best is None:
        raise Exception("No sofa detected")

    return best.astype(int)

# =========================================================
# SAM MASK
# =========================================================

def get_mask(img, box):

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    predictor.set_image(rgb)

    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=True
    )

    mask = masks[np.argmax(scores)].astype(np.uint8) * 255

    return mask

# =========================================================
# REFINE MASK
# =========================================================

def refine_mask(mask):

    # remove small holes/noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5,5), np.uint8),
        iterations=2
    )

    # preserve legs
    vertical_kernel = np.array([
        [0,1,0],
        [0,1,0],
        [0,1,0]
    ], dtype=np.uint8)

    mask = cv2.dilate(mask, vertical_kernel, iterations=1)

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
# CROP ONLY OBJECT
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

def resize_to_target(obj, mask, target_box):

    tx1, ty1, tx2, ty2 = target_box

    target_w = tx2 - tx1
    target_h = ty2 - ty1

    h, w = obj.shape[:2]

    # ⭐ SLIGHTLY SMALLER FOR REALISM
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
# COLOR MATCH
# =========================================================

def color_match(fg, bg_roi):

    fg_lab = cv2.cvtColor(fg, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2LAB).astype(np.float32)

    fg_mean = np.mean(fg_lab[:,:,0])
    bg_mean = np.mean(bg_lab[:,:,0])

    fg_lab[:,:,0] *= (bg_mean / (fg_mean + 1e-5))

    fg_lab = np.clip(fg_lab, 0, 255)

    matched = cv2.cvtColor(
        fg_lab.astype(np.uint8),
        cv2.COLOR_LAB2BGR
    )

    return matched

# =========================================================
# CONTACT SHADOW
# =========================================================

def add_shadow(bg, mask, x, y):

    h, w = mask.shape

    shadow = np.zeros((h, w), dtype=np.uint8)

    # shadow only at bottom
    shadow[int(h*0.75):,:] = mask[int(h*0.75):,:]

    shadow = cv2.GaussianBlur(shadow, (41,41), 0)

    shadow = (shadow * 0.35).astype(np.uint8)

    overlay = bg.copy()

    x2 = min(bg.shape[1], x+w)
    y2 = min(bg.shape[0], y+h)

    sx = x2 - x
    sy = y2 - y

    if sx <= 0 or sy <= 0:
        return bg

    overlay[y:y2, x:x2] = cv2.subtract(
        overlay[y:y2, x:x2],
        np.stack([shadow[:sy,:sx]]*3, axis=2)
    )

    return overlay

# =========================================================
# SOFT ALPHA
# =========================================================

def soft_alpha(mask):

    alpha = mask.astype(np.float32) / 255.0

    # light blur only
    alpha = cv2.GaussianBlur(alpha, (5,5), 1)

    alpha = np.clip(alpha, 0, 1)

    return alpha

# =========================================================
# FINAL BLEND
# =========================================================

def realistic_blend(bg, fg, mask, x, y):

    h, w = fg.shape[:2]

    x = max(0, min(bg.shape[1]-w, x))
    y = max(0, min(bg.shape[0]-h, y))

    roi = bg[y:y+h, x:x+w].copy()

    # color harmonization
    fg = color_match(fg, roi)

    alpha = soft_alpha(mask)

    alpha = alpha[...,None]

    fg = fg.astype(np.float32)
    roi = roi.astype(np.float32)

    out = fg * alpha + roi * (1 - alpha)

    bg[y:y+h, x:x+w] = out.astype(np.uint8)

    return bg

# =========================================================
# LOAD IMAGES
# =========================================================

room = cv2.imread(ROOM_IMAGE)
sofa = cv2.imread(SOFA_IMAGE)

if room is None:
    raise Exception("Room image not found")

if sofa is None:
    raise Exception("Sofa image not found")

# =========================================================
# DETECT OLD SOFA
# =========================================================

print("Detecting old sofa...")

room_box = detect_sofa(room)

room_mask = get_mask(room, room_box)

room_mask = refine_mask(room_mask)

# =========================================================
# REMOVE OLD SOFA
# =========================================================

print("Removing old sofa...")

clean_room = remove_old_sofa(room, room_mask)

# =========================================================
# DETECT NEW SOFA
# =========================================================

print("Detecting new sofa...")

new_box = detect_sofa(sofa)

new_mask = get_mask(sofa, new_box)

new_mask = refine_mask(new_mask)

# =========================================================
# CROP ONLY SOFA OBJECT
# =========================================================

sofa_crop, mask_crop = crop_object(
    sofa,
    new_mask
)

# =========================================================
# RESIZE SOFA
# =========================================================

sofa_resized, mask_resized = resize_to_target(
    sofa_crop,
    mask_crop,
    room_box
)

# =========================================================
# POSITION
# =========================================================

x1, y1, x2, y2 = room_box

rw = sofa_resized.shape[1]
rh = sofa_resized.shape[0]

# center align
paste_x = x1 + (x2 - x1 - rw) // 2

# floor align
paste_y = y2 - rh

# =========================================================
# ADD SHADOW
# =========================================================

shadowed = add_shadow(
    clean_room.copy(),
    mask_resized,
    paste_x,
    paste_y
)

# =========================================================
# FINAL BLEND
# =========================================================

final = realistic_blend(
    shadowed,
    sofa_resized,
    mask_resized,
    paste_x,
    paste_y
)

# =========================================================
# SAVE OUTPUT
# =========================================================

cv2.imwrite(OUTPUT_IMAGE, final)

print("DONE:", OUTPUT_IMAGE)

cv2.imshow("RESULT", final)

cv2.waitKey(0)

cv2.destroyAllWindows()



 
