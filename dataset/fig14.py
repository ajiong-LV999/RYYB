"""可选。python data/fig14.py 原刊.pdf，额外需要 pypdfium2 和 Pillow。坐标标定仅适用于指定版图 14。"""
from pathlib import Path
import sys
import numpy as np
import pypdfium2 as pdf

DATA = Path(__file__).resolve().parent
doc = pdf.PdfDocument(sys.argv[1])
page = doc[60]
images = [np.array(obj.get_bitmap(render=True).to_pil(), float)[:, :, :3] for obj in page.get_objects(filter=[3])]
assert [im.shape[:2] for im in images] == [(292,293), (293,299), (294,280)]


def trace(im):
    _,w,_=im.shape
    # 用色差分离曲线，剔除离群点
    v=im-np.maximum(np.roll(im,1,axis=2),np.roll(im,-1,axis=2))
    y=v.argmax(axis=0).astype(float)
    y[v.max(0)<4]=np.nan
    x=np.arange(w)
    for a in y.T:
        for _ in range(2):
            ok=np.isfinite(a)
            a[:]=np.interp(x,x[ok],a[ok])
            med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(a,3,mode='edge'),7),1)
            a[abs(a-med)>7]=np.nan
        ok=np.isfinite(a)
        a[:]=np.interp(x,x[ok],a[ok])
    return y


# 用右图的三条 CMF 同时估算横轴起点和间距。向左两幅图迁移该横轴是假设。
cmf = np.loadtxt(DATA/'cmf.csv', skiprows=1, delimiter=',')
ref = (291-trace(images[2]))/288*1.782


def match(a, b):
    x = a + np.arange(len(ref))*b
    y = np.column_stack([np.interp(x, cmf[:, 0], c) for c in cmf[:, 1:].T])
    return np.mean((y-ref)**2)**.5, a, b


err, a, b = min(match(a, b) for a in np.arange(370,392,.2) for b in np.arange(1.2,1.45,.002))
print('RMSE, wavelength offset, step:', err, a, b)
w = np.arange(380,731,5)
ss = []
for i in range(2):
    z = (289-trace(images[i]))/284
    z[:7] = 0
    x = a + np.arange(len(z))*b
    ss.append(np.column_stack([np.interp(w, x, np.convolve(c,[.25,.5,.25],'same'), left=0)
                               for c in z.T]).clip(0))
# 左边缘 G 线在 390 nm 被遮挡，取 385 和 395 nm 的均值
ss[0][2, 1] = (ss[0][1, 1]+ss[0][3, 1])/2
np.savetxt(DATA/'ssf_fig14.csv', np.column_stack((w,*ss)), delimiter=',', fmt='%.5f',
           header='nm,RGGB_R,RGGB_G,RGGB_B,RYYB_R,RYYB_Y,RYYB_B', comments='')
