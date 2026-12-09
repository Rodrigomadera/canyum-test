import cv2, numpy as np, sys
op, gp, mo_p, mg_p, out = sys.argv[1:6]
o = cv2.imread(op,0).astype(np.float32)/255
g = cv2.imread(gp,0).astype(np.float32)/255
mo = cv2.imread(mo_p,0).astype(np.float32)/255
mg = cv2.imread(mg_p,0).astype(np.float32)/255
H,W = o.shape
# 1) snap the matte to the REAL edge in the photo (dark skin vs black bg is visible once boosted)
guide = np.clip(np.log1p(o*60)/np.log1p(60),0,1).astype(np.float32)
ref = cv2.ximgproc.guidedFilter(guide, mo, 6, 2e-4)
ref = np.clip((ref-0.35)/0.3,0,1); alpha = ref*ref*(3-2*ref)   # crisp ~1-2px transition
cv2.imwrite('alpha_ref.png',(alpha*255).astype(np.uint8))
bo=(alpha>0.5).astype(np.uint8); bg=(mg>0.5).astype(np.uint8)
a4 = cv2.resize(alpha,(W*4,H*4),interpolation=cv2.INTER_CUBIC)
d4 = cv2.distanceTransform((a4>0.5).astype(np.uint8),cv2.DIST_L2,5)/4.0
d = cv2.resize(d4,(W,H),interpolation=cv2.INTER_AREA)   # sub-pixel smooth distance (no stair-steps)
# 2) how strong ChatGPT's rim is at each point of the contour (amount only, no pixels copied)
edge_g = bg - cv2.erode(bg,np.ones((3,3),np.uint8))
_, lab = cv2.distanceTransformWithLabels((1-edge_g).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
ys,xs = np.nonzero(edge_g); lx=np.r_[0,xs].astype(np.float32); ly=np.r_[0,ys].astype(np.float32)
edge_o = bo - cv2.erode(bo,np.ones((3,3),np.uint8))
_, lab_o = cv2.distanceTransformWithLabels((1-edge_o).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
yo,xo = np.nonzero(edge_o); bx=np.r_[0,xo].astype(np.int32)[lab_o]; by=np.r_[0,yo].astype(np.int32)[lab_o]
k = lab[by,bx]; gbx=lx[k]; gby=ly[k]
ms = cv2.GaussianBlur(mg,(0,0),12)
nx=cv2.Sobel(ms,cv2.CV_32F,1,0,ksize=5); ny=cv2.Sobel(ms,cv2.CV_32F,0,1,ksize=5)
n=np.sqrt(nx**2+ny**2)+1e-6; nx/=n; ny/=n
ix=nx[gby.astype(int),gbx.astype(int)]; iy=ny[gby.astype(int),gbx.astype(int)]
peak = np.zeros_like(o)
for dd in (3,5,7):   # brightest part of GPT's rim just inside its edge
    s = cv2.remap(g,(gbx+ix*dd).astype(np.float32),(gby+iy*dd).astype(np.float32),cv2.INTER_LINEAR)
    peak = np.maximum(peak,s)
bandmask = (d<40)&(bo>0)
A = np.where(bandmask, peak, 0).astype(np.float32); w = bandmask.astype(np.float32)
A = cv2.GaussianBlur(A,(0,0),10)/(cv2.GaussianBlur(w,(0,0),10)+1e-4)   # smooth ALONG the contour
A = np.clip((A-0.08)/0.6,0,1)**0.8
# 3) render a crisp rim profile on the original's geometry
core = np.exp(-(d/3.5)**1.3)          # thin bright line hugging the edge
wrap = np.exp(-d/20.0)*0.45           # light wrapping onto the surface
prof = (core*1.25 + wrap)
hp = o - cv2.GaussianBlur(o,(0,0),2.0)  # fine texture: pores, stubble, hair, fabric
tex = np.clip(1 + hp*7, 0.45, 1.8)
rim = np.clip(A*prof*tex,0,1)*alpha    # alpha = clean cutoff at the real edge
# 4) slight shadow deepening like the reference
eps=0.02
gain=np.clip((cv2.GaussianBlur(g,(0,0),35)+eps)/(cv2.GaussianBlur(o,(0,0),35)+eps),0.7,1.08)
base=o*gain
res=1-(1-base)*(1-rim)
cv2.imwrite(out,(np.clip(res,0,1)*255+0.5).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,97])
