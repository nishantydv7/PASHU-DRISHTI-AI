"""Restore the original two-stage Cattle Breed Detection System."""
import base64
import io
import os
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
from torchvision.models import efficientnet_b0
from ultralytics import YOLO

ROOT = Path(__file__).parent
CLASSES = ["Ayrshire", "Brown Swiss", "Holstein Friesian", "Jersey", "Red Dane", "Bargur", "Gir", "Hallikar", "Ongole", "Tharparkar"]
THRESHOLD = 0.60
DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
Image.MAX_IMAGE_PIXELS = 20_000_000
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
lock = threading.Lock()
classifier = efficientnet_b0(weights=None)
classifier.classifier[1] = torch.nn.Linear(classifier.classifier[1].in_features, len(CLASSES))
classifier.load_state_dict(torch.load(ROOT / "models/breed_classifier_10_b0.pth", map_location=DEVICE, weights_only=True))
classifier.eval()
lsd_model = efficientnet_b0(weights=None)
lsd_model.classifier[1] = torch.nn.Linear(lsd_model.classifier[1].in_features, 2)
lsd_model.load_state_dict(torch.load(ROOT / "models/lsd_screening_b0.pth", map_location=DEVICE, weights_only=True))
lsd_model.eval()
LSD_LABELS = ["No visible LSD signs predicted", "Possible visible LSD signs"]
LSD_CAUTION = "Research screening only. Not a diagnosis or virus test. No visible signs do not rule out disease. Consult a veterinarian for confirmation."
detector = YOLO(str(ROOT / "models/yolov8n.pt"))
cow_ids = [int(i) for i, name in detector.names.items() if name.lower() == "cow"]
if not cow_ids:
    raise RuntimeError("Detector does not have a cow class.")

def encode(im):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

def gradcam(crop, x, target):
    activation = []
    def record(module, inputs, output):
        activation.append(output)
    hook = classifier.features[-1].register_forward_hook(record)
    try:
        classifier.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = classifier(x)
            a = activation[-1]
            g = torch.autograd.grad(logits[0, target], a)[0]
            cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(1).relu()[0].detach().numpy()
        cam = cam / max(float(cam.max()),1e-8)
    finally:
        hook.remove()
    c = Image.fromarray((cam*255).astype(np.uint8)).resize(crop.size,Image.Resampling.BILINEAR)
    v = np.asarray(c).astype(np.float32)/255
    rgb = np.stack([np.clip(2*v,0,1), np.clip(2-abs(4*v-2),0,1), np.clip(2*(1-v),0,1)],axis=-1)
    rgba = np.asarray(crop).astype(np.float32)
    alpha = (v*.68)[...,None]
    return Image.fromarray(np.uint8(np.clip(rgba*(1-alpha)+rgb*255*alpha,0,255)))

def predict(im, live=False):
    with lock:
        result = detector.predict(im, conf=.25, classes=cow_ids, device="cpu", verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            other=detector.predict(im,conf=.50,iou=.5,device="cpu",verbose=False)[0].boxes
            objects=[]
            if other is not None:
                for b,score,class_id in zip(other.xyxy.cpu().numpy(),other.conf.cpu().numpy(),other.cls.cpu().numpy()):
                    if int(class_id) in cow_ids: continue
                    x1,y1,x2,y2=map(float,b)
                    if x2<=x1 or y2<=y1: continue
                    objects.append({"label":detector.names[int(class_id)],"confidence":round(float(score)*100,1),
                                    "box":[max(0,x1/im.width),max(0,y1/im.height),min(1,x2/im.width),min(1,y2/im.height)]})
            objects.sort(key=lambda obj:obj["confidence"],reverse=True)
            return {"status":"no_cow","message":"Other objects detected; waiting for a cow." if objects else "No cow detected. Try a clearer cattle photograph.","objects":objects[:5],"image":None if live else encode(im)}
        xyxy = boxes.xyxy.cpu().numpy()
        idx = int(np.argmax((xyxy[:,2]-xyxy[:,0])*(xyxy[:,3]-xyxy[:,1])))
        x1,y1,x2,y2=map(int,xyxy[idx])
        x1,y1=max(0,x1),max(0,y1)
        x2,y2=min(im.width,x2),min(im.height,y2)
        if x2<=x1 or y2<=y1:
            return {"status":"no_cow","message":"No valid cow crop detected.","image":None if live else encode(im)}
        crop = im.crop((x1,y1,x2,y2))
        x = transform(crop).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax((classifier(x)+classifier(x.flip(3)))/2,1)[0]
        best = int(probs.argmax())
        confidence = float(probs[best])
        visuals = {}
        if not live:
            overlay = gradcam(crop,x,best)
            marked = im.copy()
            draw = ImageDraw.Draw(marked)
            draw.rectangle((x1,y1,x2,y2),outline="#58E5AA",width=max(3,im.width//150))
            visuals = {"image":encode(marked),"crop":encode(crop),"heatmap":encode(overlay)}
        return {"status":"ok" if confidence>=THRESHOLD else "uncertain",
          "breed":CLASSES[best], "confidence":round(confidence*100,1),
          "detector_confidence":round(float(boxes.conf[idx])*100,1), "detected_count":len(boxes),
          "scores":[{"breed":c,"score":round(float(p)*100,1)} for c,p in zip(CLASSES,probs)],
          "box":[x1/im.width,y1/im.height,x2/im.width,y2/im.height], **visuals,
          "message":"Low confidence. Breed needs manual review." if confidence<THRESHOLD else "Prediction for the largest detected cow."}

app = FastAPI(title="Pashu Drishti (पशु दृष्टि)")
app.mount("/assets", StaticFiles(directory=ROOT/"assets"), name="assets")
@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT/"index.html").read_text()
@app.get("/health")
def health():
    return {"status":"ready","model":"EfficientNet-B0","classes":CLASSES,"lsd_screening":"ready"}
@app.post("/predict")
def api_predict(file: UploadFile = File(...), live: bool = False):
    raw = file.file.read(10*1024*1024+1)
    if len(raw) > 10*1024*1024: raise HTTPException(413,"Image must be 10 MB or smaller.")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("JPEG","PNG","WEBP"): raise ValueError("Unsupported format")
        if im.width*im.height > 20_000_000: raise ValueError("Image too large")
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1280,1280))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400,"Please upload a valid JPG, PNG or WebP image.")
    return predict(im, live)

def regional_review(im, boxes, scores, scaled_size, full_score, score_patch):
    """Review 10 overlapping regions on ambiguous cattle inputs."""
    if not len(boxes):
        return None
    idx = int(np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])))
    if float(scores[idx]) < 0.50:
        return None
    sw, sh = scaled_size
    box = tuple(int(float(v)*(im.width/sw if i%2==0 else im.height/sh)) for i,v in enumerate(boxes[idx]))
    cow = im.crop(box)
    w, h = cow.size
    if w < 112 or h < 112:
        return None
    regions = [cow]
    for x in (0, .2, .4):
        for y in (0, .2, .4):
            regions.append(cow.crop((int(w*x), int(h*y), int(w*(x+.6)), int(h*(y+.6)))))
    values = [float(score_patch(region)) for region in regions]
    avg = float(np.mean(values))
    support = sum(v > .5 for v in values)
    strong = sum(v >= .8 for v in values)
    weighted = .25*full_score + .75*avg
    # High-sensitivity visual screening flag: agreement across spatial regions
    # with a weighted aggregate, or corroboration of an already positive-leaning image.
    # Screen positive on a consistent regional pattern, not a single high crop.
    # This more sensitive exploratory rule was tested separately on healthy images.
    candidate = max(full_score, avg if support>=8 and avg>=.8 else full_score)
    return {"regions":len(values),"supporting_regions":support,"strong_regions":strong,
            "average":round(avg*100,1),"full_image_score":round(full_score*100,1),
            "weighted_score":round(weighted*100,1),"consensus":support>=8 and avg>=.8,
            "promoted":candidate>=.8,"selected_score":candidate,
            "purpose":"possible visual signs screening; not diagnostic"}

@app.post("/screen-lsd")
def api_screen_lsd(file: UploadFile = File(...)):
    raw = file.file.read(10*1024*1024+1)
    if len(raw) > 10*1024*1024:
        raise HTTPException(413, "Image must be 10 MB or smaller.")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("JPEG","PNG","WEBP") or im.width*im.height > 20_000_000:
            raise ValueError("Unsupported image")
        im = ImageOps.exif_transpose(im).convert("RGB")
        # The LSD model was trained on entire field images, including lesion close-ups.
        x = transform(im).unsqueeze(0)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Please upload a valid JPG, PNG or WebP image.")
    review = None
    with lock, torch.inference_mode():
        probs = torch.softmax(lsd_model(x),dim=1)[0]
        if float(probs.max()) < .80:
            det = im.copy()
            det.thumbnail((1280,1280))
            found = detector.predict(det,conf=.25,classes=cow_ids,device="cpu",verbose=False)[0].boxes
            if found is not None and len(found):
                review = regional_review(im,found.xyxy.cpu().numpy(),found.conf.cpu().numpy(),det.size,float(probs[1]),
                    lambda patch: torch.softmax(lsd_model(transform(patch).unsqueeze(0)),dim=1)[0,1])
    if review and review['promoted']:
        p = review['selected_score']
        probs = torch.tensor([1-p,p],dtype=torch.float64)
    index = int(probs.argmax()); confidence = float(probs[index])
    # Asymmetric visual triage: 45–60% is an uncertain decision band.
    lsd_score = float(probs[1])
    uncertain = .45 <= lsd_score <= .60
    return {"status":"uncertain" if uncertain else "screened",
            "result":"Uncertain — manual review needed" if uncertain else LSD_LABELS[index],
            "confidence":round(confidence*100,1),
            "scores":[{"label":l,"score":round(float(v)*100,1)} for l,v in zip(LSD_LABELS,probs)],
            "regional_review":review,
            "disclaimer":LSD_CAUTION}
