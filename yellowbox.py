import cv2
import numpy as np

img = cv2.imread(r"C:\Users\Jeon\Downloads\yellow2.jpg")
cv2.namedWindow("orig_img", cv2.WINDOW_NORMAL)
cv2.imshow('orig_img', img)

img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
cv2.namedWindow("cvt img", cv2.WINDOW_NORMAL)
cv2.imshow("GRAY", img_gray)

noise_removal = cv2.bilateralFilter(img_gray, 9, 75, 75)
cv2.namedWindow("Noise Removed", cv2.WINDOW_NORMAL)
cv2.imshow("noise removal", noise_removal)

ret, threshold_img = cv2.threshold(noise_removal, 0, 255, cv2.THRESH_OTSU)
cv2.namedWindow("img after thshold", cv2.WINDOW_NORMAL)
cv2.imshow('th img', threshold_img)

canny_img = cv2.Canny(threshold_img, 250, 255)
cv2.namedWindow("img after canny", cv2.WINDOW_NORMAL)
cv2.imshow("img after canny", canny_img)

kernel = np.ones((3,3), np.uint8)
dilated_img = cv2.dilate(canny_img, kernel, iterations=1)
cv2.namedWindow("Dilation", cv2.WINDOW_NORMAL)
cv2.imshow("Dilation", dilated_img)

contours, h = cv2.findContours(dilated_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:1]
pt = (180, 3 * img.shape[0] // 4)

for cnt in contours:
    # 수정된 부분: cv2.approxPolyDP 사용
    approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)
    print(f"Original contour points: {len(cnt)}")
    print(f"Approximated points: {len(approx)}")

    if len(approx) == 4:  # 사각형
        print("Rectangle")
        cv2.drawContours(img, [cnt], -1, (255, 0, 0), 3)
        cv2.putText(img, 'Rectangle', pt, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 255, 255], 2)
    elif len(approx) == 3:  # 삼각형
        print("Triangle")
        cv2.drawContours(img, [cnt], -1, (255, 0, 0), 3)
        cv2.putText(img, 'Triangle', pt, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 255, 255], 2)
    elif len(approx) > 10:  # 원형
        print("Circle")
        cv2.drawContours(img, [cnt], -1, (255, 0, 0), 3)
        cv2.putText(img, 'Circle', pt, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 255, 255], 2)
    else:
        print("Other shape")
        cv2.drawContours(img, [cnt], -1, (255, 0, 0), 3)
        cv2.putText(img, 'Other', pt, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 255, 255], 2)

cv2.namedWindow("shape", cv2.WINDOW_NORMAL)
cv2.imshow('Shape', img)

corners = cv2.goodFeaturesToTrack(threshold_img, 6, 0.06, 25)
if corners is not None:
    corners = np.float32(corners)
    for item in corners:
        x, y = item[0]
        cv2.circle(img, (int(x), int(y)), 10, (255, 255, 0), -1)

cv2.namedWindow("Corners", cv2.WINDOW_NORMAL)
cv2.imshow("Corners", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
