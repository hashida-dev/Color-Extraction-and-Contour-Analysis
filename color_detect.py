import cv2
import numpy as np

img = cv2.imread("sample_input.jpg")
colorimg = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)

lower = np.array([80,100,150])
upper = np.array([120,255,255])

mask = cv2.inRange(colorimg,lower,upper)
kernel = np.ones((3,3),np.uint8)
closing = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)

contour,_ = cv2.findContours(closing,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

mask2 = np.zeros_like(mask)

for contours in contour:
    area = cv2.contourArea(contours)
    if(10 < area < 70000):
        mask2 = cv2.drawContours(mask2,[contours],-1,255,-1)
img = cv2.bitwise_and(img,img,mask=mask2)

cv2.imwrite("result2.jpg",img)