"""Export the unchanged trained models for low-memory CPU serving."""
from pathlib import Path
import torch
from torchvision.models import efficientnet_b0
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent / 'models'
torch.set_num_threads(1)

class BreedExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        a = self.model.features(x)
        logits = self.model.classifier(self.model.avgpool(a).flatten(1))
        # Grad-CAM for the final feature layer of GAP + linear classifier:
        # gradient per feature pixel equals the corresponding classifier weight / area.
        maps = torch.nn.functional.conv2d(a, self.model.classifier[1].weight[:, :, None, None]).relu()
        return logits, maps

def export():
    for name,n in [('breed_classifier_10_b0',10),('lsd_screening_b0',2)]:
        model=efficientnet_b0(weights=None)
        model.classifier[1]=torch.nn.Linear(model.classifier[1].in_features,n)
        model.load_state_dict(torch.load(ROOT/f'{name}.pth',map_location='cpu',weights_only=True))
        model.eval()
        out = BreedExport(model).eval() if n==10 else model
        torch.onnx.export(out, torch.zeros(1,3,224,224), str(ROOT/f'{name}.onnx'),
                          input_names=['image'], output_names=['logits','cams'] if n==10 else ['logits'],
                          opset_version=17, dynamo=False)
    model=YOLO(str(ROOT/'yolov8n.pt'))
    model.export(format='onnx',imgsz=640,dynamic=True,simplify=False,opset=17,device='cpu',nms=False)
if __name__=='__main__':
    export()
