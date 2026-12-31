# Pashu Drishti (पशु दृष्टि) — Cattle Breed Detection System
Pashu Drishti is an explainable computer vision system for cattle detection and breed classification, combining YOLOv8, EfficientNet-B0 and Grad-CAM for image-based and live-camera inference. 

## Run locally
Use Python 3.11 or 3.12 in a dedicated virtual environment.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c 'from ultralytics import YOLO; YOLO("models/yolov8n.pt")'
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000, upload a clear cattle image, and inspect its predicted breed and attribution map.

## Model and dataset
- Original training notebook is archived separately and not included.
- Active classifier: `models/breed_classifier_10_b0.pth` (10-class fine-tuned EfficientNet-B0). The original 5-class checkpoint is archived separately and no longer bundled with the local app.
- Class output order: Ayrshire, Brown Swiss, Holstein Friesian, Jersey, Red Dane, Bargur, Gir, Hallikar, Ongole, Tharparkar.
- The 10-breed training deduplicated 7,230 images and used YOLO cow crops. Test subset: 958 detected crops, 96.76% accuracy and 95.83% macro F1; these are provisional, not independent animal-level results because historical training overlap and incomplete animal IDs are possible.
- Added Indian data: Kam et al., Indigenous Indian Cattle Breed Dataset, DOI 10.17632/xc3j9v382w.1 (CC BY 4.0).
- Original dataset: 2,365 images, before YOLO crop filtering. Dataset is not bundled.
- Original notebook reports ~86% validation accuracy, but no saved evaluation output was present.
- Restoration sanity check: 22/25 random raw dataset images classified correctly; this is not an independent or held-out evaluation and does not replace the original validation metric.
- An uncertain score below 60% is flagged for manual review. Image classification is not definitive breed identification.
- The app uses the largest cow detection, matching the original notebook design.

## Attribution and deployment
Original model and notebook recovered from the prior team project. Do not publish collaborator code, weights, dataset images, or evaluation claims without appropriate permission and attribution. YOLOv8 is provided by Ultralytics; check the terms that apply before public distribution or hosted deployment. YOLO weights are not included; the local setup command downloads them from the official Ultralytics package.

## Historical five-class restoration test
Using the same balanced random sample of 25 original dataset photos (seed 42):
- 24/25 images produced a cow detection.
- 23/25 inputs had the correct predicted breed (23/24 detected inputs).
- All detected inputs returned a Grad-CAM image and five class scores.
- The home page, health endpoint, invalid-image handling and no-cow condition passed.

This is a smoke test on the original dataset, which may include training examples; it is **not** a clean test set or an accuracy claim.

## Using the console
Choose **Upload Image** and select up to 10 photographs (10 MB each). Run identification for a single image or Analyse all for a batch; requests run sequentially and the image chooser lets you review each breed, Grad-CAM and visible LSD result separately, or choose **Live Camera** and click **Start Camera** to grant access. Camera access requires localhost or a secure browser context. The camera continuously samples preview frames for cow-priority breed or other-object detection. Tap the preview or press **Freeze & Explain** to freeze one frame for breed, Grad-CAM and LSD screening. The largest detected cow is prioritised. Resume or stop the camera when finished. Frames are not saved. The theme follows your device until you select a theme in this browser.


## Lumpy Skin Symptoms Screening
Separate EfficientNet-B0 checkpoint: `models/lsd_screening_b0.pth`. Full-image screening, separate from breed identification; not a diagnosis or virus test. Dataset: Paul and Biswas (2026), Mendeley Data DOI 10.17632/ggpwpscjvm.1 (CC BY 4.0), 692 healthy and 476 LSD-labeled field photographs. Provisional image-level test on 176 photos: 98.86% accuracy; 98.82% macro F1, 2 false negatives among 72 LSD photos. Animal-level independence not established. The external published crossbred case returned uncertain and a phone-camera image of a published Gir case was predicted negative; these results cannot be used as clinical or live-camera accuracy. For ambiguous full-image predictions, a cow-specific ten-region screening rule compares overlapping crop scores. When at least 8 of 10 overlapping regions score above 50% and their mean score is at least 80%, the app flags possible visual signs. Otherwise the full-image score remains unchanged. The screening indicator is red above 60%, green below 45%, and uncertain from 45–60% inclusive. These are research screening thresholds, not clinically validated. Exploratory comparison on the same image-level splits: validation (175 images) flags 71/71 LSD-labelled cases versus 69/71 previously, with 5/104 versus 2/104 false-red alerts; test (176 images) flags 72/72 LSD-labelled cases versus 70/72, with 2/104 healthy false-red alerts versus zero previously and zero healthy uncertain outputs under the 45–60% review band. This is a reused dataset split, not an independent performance claim; external clinical validation remains necessary. Thresholds and model scores are not clinically validated. Consult a veterinarian for confirmation.

## Low-memory deployment

The Docker build exports the same trained PyTorch weights to ONNX and serves the existing UI via `app_onnx.py`. The local PyTorch app remains available. The ONNX version implements the same two-stage detector, crop, classifier, Grad-CAM attribution and separate LSD screening endpoint. The build downloads YOLO weights from Ultralytics; no raw images are included. See Ultralytics' applicable license terms before redistributing or deploying. This remains a research prototype, not veterinary diagnosis.

### Demo tips and camera screening
The demo profile is a guest UI only, with no sign-in or account database. Two licensed photographs are retained in the repository solely for reproducible smoke tests; they are not displayed in the app:
- Gir cattle with published LSD lesions: Goswami et al., *A Review on Lumpy Skin Disease*, Acta Scientific Veterinary Sciences 4(11), 2022, Figure 3, [source](https://actascientific.com/ASVS/ASVS-04-0531.php), CC BY 4.0. Original figure retained. The full figure works for breed identification; its skin-lesion inset is recommended for LSD screening because the model missed signs on the full-body photograph in testing.
- Jersey cow: Pymouss, *Grouville - Vache jersiaise 20181231.jpg*, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Grouville_-_Vache_jersiaise_20181231.jpg), CC BY-SA 4.0. Resized preview; no visible nodules predicted, not proof of disease-free status.

Live camera is opt-in. If a cow is detected, breed analysis takes priority. Otherwise high-confidence COCO objects appear in red (e.g., person, cell phone); no results are fabricated. Live preview shows lightweight detection and breed results only. Freeze & Explain creates a Grad-CAM result and screens the same frame for visible LSD signs when a cow is detected. For a skin-only close-up without a detected cow or other object, use Screen symptoms on the selected frame. No LSD classification is automatically run for confidently detected non-cow objects. The application does not intentionally persist uploads or camera frames; requests are processed transiently.
