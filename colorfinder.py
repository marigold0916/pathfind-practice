import cv2
import os

img_path = r"C:\Users\Jeon\Downloads\T1park.png"
image = cv2.imread(img_path)
cv2.imshow('img', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
    

