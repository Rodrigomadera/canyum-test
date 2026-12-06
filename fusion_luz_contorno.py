import cv2, numpy as np, sys
op, gp, mo_p, mg_p, out = sys.argv[1:6]
o = cv2.imread(op,0).astype(np.float32)/255
g = cv2.imread(gp,0).astype(np.float32)/255
mo = cv2.imread(mo_p,0).astype(np.float32)/255
mg = cv2.imread(mg_p,0).astype(np.float32)/255
H,W = o.shape
bo=(mo>0.5).astype(np.uint8); bg=(mg>0.5).astype(np.uint8)
# distance inside the ORIGINAL silhouette
d_o = cv2.distanceTransform(bo,cv2.DIST_L2,5)
# nearest GPT boundary pixel for every pixel
edge_g = bg - cv2.erode(bg,np.ones((3,3),np.uint8))
dist_e, lab = cv2.distanceTransformWithLabels((1-edge_g).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
ys,xs = np.nonzero(edge_g)               # label k corresponds to k-th zero pixel in scan order
lut_x = np.zeros(len(xs)+1,np.float32); lut_y=np.zeros(len(ys)+1,np.float32)
lut_x[1:]=xs; lut_y[1:]=ys
# nearest ORIGINAL boundary point for each pixel
edge_o = bo - cv2.erode(bo,np.ones((3,3),np.uint8))
_, lab_o = cv2.distanceTransformWithLabels((1-edge_o).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
yo,xo = np.nonzero(edge_o)
bx = np.r_[0,xo].astype(np.int32)[lab_o]; by = np.r_[0,yo].astype(np.int32)[lab_o]
# matching GPT boundary point for that original boundary point
k = lab[by,bx]; gbx = lut_x[k]; gby = lut_y[k]
# inward normal of GPT silhouette
ms = cv2.GaussianBlur(mg,(0,0),12)
nx = cv2.Sobel(ms,cv2.CV_32F,1,0,ksize=5); ny=cv2.Sobel(ms,cv2.CV_32F,0,1,ksize=5)
n = np.sqrt(nx**2+ny**2)+1e-6; nx/=n; ny/=n
inx = nx[gby.astype(int),gbx.astype(int)]; iny = ny[gby.astype(int),gbx.astype(int)]
# sample GPT at the same depth inside its own silhouette
mapx = (gbx + inx*d_o).astype(np.float32); mapy=(gby + iny*d_o).astype(np.float32)
T = cv2.remap(g,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
# rim = brightness ChatGPT has there beyond the original (smoothed: we want its light, not its skin)
Ts = cv2.GaussianBlur(T,(0,0),1.0); Os = cv2.GaussianBlur(o,(0,0),1.0)
add = np.clip(Ts-Os-0.015,0,1)
band = np.exp(-d_o/55.0)*bo
a = np.clip(cv2.GaussianBlur(mo,(0,0),0.8)*1.1,0,1)
add = cv2.GaussianBlur(add*band,(0,0),0.8)*a
# re-texture with the original skin/fabric/hair detail
add = cv2.ximgproc.guidedFilter(o,add.astype(np.float32),2,3e-4)
hp = o-cv2.GaussianBlur(o,(0,0),3)
add = np.clip(add*np.clip(1+hp*6,0.5,1.7),0,1)*a
# subtle global mood from ChatGPT (slightly deeper shadows), very low frequency
eps=0.02
gain=np.clip((cv2.GaussianBlur(g,(0,0),35)+eps)/(cv2.GaussianBlur(o,(0,0),35)+eps),0.65,1.1)
base=o*gain
add=np.clip(add*float(sys.argv[6]) if len(sys.argv)>6 else add,0,1)
res=1-(1-base)*(1-add)
cv2.imwrite(out,(np.clip(res,0,1)*255+0.5).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,97])
