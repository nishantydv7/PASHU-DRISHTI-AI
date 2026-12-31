"""Memory-efficient ONNX inference for the existing Pashu Drishti UI."""
import base64
import io
import threading
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT=Path(__file__).parent
CLASSES = ["Ayrshire", "Brown Swiss", "Holstein Friesian", "Jersey", "Red Dane", "Bargur", "Gir", "Hallikar", "Ongole", "Tharparkar"]
THRESHOLD=0.60
# Standard COCO class order used by YOLOv8n.
COCO_LABELS=("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(",")
Image.MAX_IMAGE_PIXELS=20_000_000
cv2.setNumThreads(1)
lock=threading.Lock()
LSD_LABELS=["No visible LSD signs predicted", "Possible visible LSD signs"]
LSD_CAUTION="Research screening only. Not a diagnosis or virus test. No visible signs do not rule out disease. Consult a veterinarian for confirmation."
def session(name):
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    return ort.InferenceSession(str(ROOT/"models"/name),sess_options=options,providers=["CPUExecutionProvider"])
breed=session("breed_classifier_10_b0.onnx")
lsd=session("lsd_screening_b0.onnx")
detector=session("yolov8n.onnx")
MEAN=np.array([.485,.456,.406],dtype=np.float32).reshape(1,3,1,1)
STD=np.array([.229,.224,.225],dtype=np.float32).reshape(1,3,1,1)

def transform(im):
    a=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    return np.ascontiguousarray((a.transpose(2,0,1)[None]-MEAN)/STD)

def softmax(logits):
    exp=np.exp(logits-logits.max())
    return exp/exp.sum()

def detect(im):
    a=np.asarray(im)
    h,w=a.shape[:2]; scale=min(640/h,640/w)
    nw,nh=round(w*scale),round(h*scale)
    dw,dh=(640-nw)%32,(640-nh)%32
    left,top=round(dw/2-.1),round(dh/2-.1)
    a=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_LINEAR)
    a=cv2.copyMakeBorder(a,top,round(dh/2+.1),left,round(dw/2+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
    x=np.ascontiguousarray(a.transpose(2,0,1)[None],dtype=np.float32)/255.
    out=detector.run(None,{detector.get_inputs()[0].name:x})[0][0].T
    cls=out[:,4:]; confidence=cls.max(axis=1); labels=cls.argmax(axis=1)
    def class_boxes(class_id,threshold):
        mask=(labels==class_id)&(confidence>threshold)
        b=out[mask,:4].copy(); scores=confidence[mask]
        if not len(b): return np.empty((0,4)),np.empty(0)
        b[:,:2]-=b[:,2:]/2
        idx=cv2.dnn.NMSBoxes(b.tolist(),scores.tolist(),threshold,.5)
        idx=np.asarray(idx,dtype=int).reshape(-1)
        b=b[idx]; scores=scores[idx]
        b[:,2:]+=b[:,:2]
        b[:,[0,2]]=(b[:,[0,2]]-left)/(nw/w)
        b[:,[1,3]]=(b[:,[1,3]]-top)/(nh/h)
        b[:,[0,2]]=np.clip(b[:,[0,2]],0,w); b[:,[1,3]]=np.clip(b[:,[1,3]],0,h)
        return b,scores
    cows,cow_scores=class_boxes(19,.25)
    if len(cows): return cows,cow_scores,[]
    objects=[]
    for class_id in np.unique(labels[confidence>.50]):
        if class_id==19: continue
        boxes,scores=class_boxes(class_id,.50)
        for (x1,y1,x2,y2),score in zip(boxes,scores):
            if x2<=x1 or y2<=y1: continue
            objects.append({"label":COCO_LABELS[int(class_id)],"confidence":round(float(score)*100,1),
                            "box":[float(x1/w),float(y1/h),float(x2/w),float(y2/h)]})
    objects.sort(key=lambda obj:obj["confidence"],reverse=True)
    return cows,cow_scores,objects[:5]

def encode(im):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

def gradcam(crop,cam):
    cam=cam/max(float(cam.max()),1e-8)
    c = Image.fromarray((cam*255).astype(np.uint8)).resize(crop.size,Image.Resampling.BILINEAR)
    v = np.asarray(c).astype(np.float32)/255
    rgb = np.stack([np.clip(2*v,0,1), np.clip(2-abs(4*v-2),0,1), np.clip(2*(1-v),0,1)],axis=-1)
    rgba = np.asarray(crop).astype(np.float32)
    alpha = (v*.68)[...,None]
    return Image.fromarray(np.uint8(np.clip(rgba*(1-alpha)+rgb*255*alpha,0,255)))

def predict(im, live=False):
    with lock:
        xyxy, scores, objects = detect(im)
        if len(xyxy) == 0:
            return {"status":"no_cow","message":"Other objects detected; waiting for a cow." if objects else "No cow detected. Try a clearer cattle photograph.","objects":objects,"image":None if live else encode(im)}
        idx = int(np.argmax((xyxy[:,2]-xyxy[:,0])*(xyxy[:,3]-xyxy[:,1])))
        x1,y1,x2,y2=map(int,xyxy[idx])
        x1,y1=max(0,x1),max(0,y1)
        x2,y2=min(im.width,x2),min(im.height,y2)
        if x2<=x1 or y2<=y1:
            return {"status":"no_cow","message":"No valid cow crop detected.","image":None if live else encode(im)}
        crop = im.crop((x1,y1,x2,y2))
        x = transform(crop)
        logits, cams=breed.run(None,{"image":x})
        flip=breed.run(["logits"],{"image":np.ascontiguousarray(x[:,:,:,::-1])})[0]
        probs=softmax((logits[0]+flip[0])/2)
        best = int(probs.argmax())
        confidence = float(probs[best])
        visuals = {}
        if not live:
            overlay = gradcam(crop,cams[0,best])
            marked = im.copy()
            draw = ImageDraw.Draw(marked)
            draw.rectangle((x1,y1,x2,y2),outline="#58E5AA",width=max(3,im.width//150))
            visuals = {"image":encode(marked),"crop":encode(crop),"heatmap":encode(overlay)}
        return {"status":"ok" if confidence>=THRESHOLD else "uncertain",
          "breed":CLASSES[best], "confidence":round(confidence*100,1),
          "detector_confidence":round(float(scores[idx])*100,1), "detected_count":len(xyxy),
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
        x = transform(im)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Please upload a valid JPG, PNG or WebP image.")
    review = None
    with lock:
        probs = softmax(lsd.run(None,{"image":x})[0][0])
        if float(probs.max()) < .80:
            det = im.copy()
            det.thumbnail((1280,1280))
            boxes, scores, _ = detect(det)
            review = regional_review(im, boxes, scores, det.size, float(probs[1]),
                lambda patch: softmax(lsd.run(None,{"image":transform(patch)})[0][0])[1])
    if review and review['promoted']:
        p = review['selected_score']
        probs = np.array([1-p,p],dtype=np.float64)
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
