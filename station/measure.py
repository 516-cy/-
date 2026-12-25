"""Planar gauge with a fixed camera. Last view is the measurement plane."""
import cv2 as cv
import numpy as np

def calibrate(views,cols,rows,pitch):
    if not (3<=cols<=30 and 3<=rows<=30 and 0<pitch<1000 and 6<=len(views)<=30):
        raise ValueError('需 6–30 张棋盘图及有效内角点数、格距')
    obj=np.zeros((cols*rows,3),np.float32)
    obj[:,:2]=np.mgrid[:cols,:rows].T.reshape(-1,2)*pitch
    size=views[0].shape[::-1]
    points=[]
    for gray in views:
        if gray.shape[::-1]!=size: raise ValueError('标定图分辨率不一致')
        ok,p=cv.findChessboardCornersSB(gray,(cols,rows))
        if not ok: raise ValueError('棋盘角点不足')
        points.append(p)
    rms,k,d,_,_=cv.calibrateCamera([obj]*len(points),points,size,None,None)
    plane=cv.undistortPoints(points[-1],k,d,P=k)
    if not np.isfinite(k).all() or not np.isfinite(d).all() or np.std(np.asarray(points),axis=0).mean()<1:
        raise ValueError('棋盘姿态变化不足，请重新标定')
    h,_=cv.findHomography(plane,obj[:,:2])
    if h is None or not np.isfinite(rms) or rms>1 or not cv.checkRange(k)[0]:
        raise ValueError('标定失败或重投影 RMS 超过教学门限 1 px')
    return dict(size=size,K=k.tolist(),D=d.tolist(),H=h.tolist(),rms_px=rms,pitch_mm=pitch,views=len(views))

def gauge(points,nominal,tolerance,truth=None):
    if not (0<nominal<1e5 and 0<=tolerance<nominal): raise ValueError('请检查名义尺寸及公差')
    xy=np.asarray(points,float).reshape(-1,2)
    if len(xy)<12 or not np.isfinite(xy).all():raise ValueError('圆周证据不足')
    x,y=xy.T
    (a,b,c),_,rank,_=np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)
    if rank<3:raise ValueError('圆拟合退化')
    radius=np.sqrt(a*a+b*b+c)
    residual=float(np.sqrt(np.mean((np.hypot(x-a,y-b)-radius)**2)))
    value=float(radius*2)
    delta=value-nominal
    status='REVIEW' if residual>radius*.025 else ('NG' if abs(delta)>tolerance+1e-8 else 'OK')
    return dict(diameter_mm=value,nominal_mm=nominal,tolerance_mm=tolerance,deviation_mm=delta,
                relative_deviation=delta/nominal,fit_rms_mm=residual,label=status,
                truth_mm=truth,absolute_error_mm=abs(value-truth) if truth else None,
                relative_error=abs(value-truth)/truth if truth else None)

def inspect(gray,cal,nominal,tolerance,truth=None):
    if list(gray.shape[::-1])!=list(cal['size']):raise ValueError('图像与标定尺寸不符')
    if int(gray.max())-int(gray.min())<25:raise ValueError('对比度不足，请调整光照并复核标定')
    u=cv.undistort(gray,np.array(cal['K']),np.array(cal['D']))
    blur=cv.GaussianBlur(u,(5,5),1)
    t,bw=cv.threshold(blur,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    contours,_=cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    choices=[p for p in contours if cv.contourArea(p)>100]
    if len(choices)!=1:raise ValueError('需暗背景上的单个明亮圆件')
    p=choices[0].reshape(-1,2)
    x,y=p.T
    if min(x.min(),y.min(),u.shape[1]-x.max(),u.shape[0]-y.max())<3:raise ValueError('圆件触边')
    grad=np.stack([cv.Sobel(blur,cv.CV_64F,i,1-i)[y,x]/8 for i in (1,0)],axis=1)
    step=((t-blur[y,x].astype(float))/np.maximum((grad**2).sum(1),1))[:,None]*grad
    mm=cv.perspectiveTransform((p+np.clip(step,-1,1)).reshape(-1,1,2),np.array(cal['H']))
    return dict(gauge(mm,nominal,tolerance,truth),rms_px=cal['rms_px'],data_source='user_input')

def fixture(diameter):
    angle=np.arange(360)*np.pi/180
    p=np.c_[np.sin(angle),np.cos(angle)]*diameter/2
    return dict(gauge(p,20,.1,diameter),data_source='synthetic',method='模拟平面圆周坐标，未经过相机')
