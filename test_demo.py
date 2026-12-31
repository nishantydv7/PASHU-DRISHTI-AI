from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
import io, resource
import app_onnx as model
client=TestClient(model.app)
def jpeg(im):
 b=io.BytesIO();im.save(b,format='JPEG');return b.getvalue()
def request(path,data):
 r=client.post(path,files={'file':('test.jpg',data,'image/jpeg')})
 assert r.status_code==200,r.text
 return r.json()
assert client.get('/health').json()['status']=='ready'
html=client.get('/').text
for id in ['demo-toggle','profile-toggle','lsd-card','freezeAndExplain','object-overlays','live-pulse']:
 assert id in html
for f in ['pashu-wordmark.webp','demo-jersey.jpg','demo-gir-lsd.jpg']:
 assert client.get('/assets/'+f).status_code==200
blank=jpeg(Image.new('RGB',(256,256),'white'))
r=request('/predict?live=true',blank);assert r['status']=='no_cow' and r.get('objects')==[]
gir=Image.open('assets/demo-gir-lsd.jpg').convert('RGB')
jersey=Image.open('assets/demo-jersey.jpg').convert('RGB')
for name,im in [('Gir',gir),('Jersey',jersey)]:
 r=request('/predict',jpeg(im));assert r['breed']==name and len(r['scores'])==10 and r['heatmap'].startswith('data:image/jpeg;base64,') and not r.get('objects'),r
 print(name,'breed',r['confidence'],'Grad-CAM okay',flush=True)
for desc,im,expected in [('Gir lesion close-up',gir.crop((12,21,212,207)),'Possible visible LSD signs'),('Jersey comparison',jersey,'No visible LSD signs predicted')]:
 r=request('/screen-lsd',jpeg(im));assert r['result']==expected,r
 print(desc,r['result'],r['confidence'],flush=True)
print('Peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
