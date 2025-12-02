import cv2
import numpy as np

def detect_white_stoplines_threshold(image_path=r"C:\Users\Jeon\Downloads\stopline3.jpg", threshold=220):
    # 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return None
    
    # 그레이스케일로 변환
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 임계값을 이용한 이진화
    _, binary_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    # ✓ 올바른 이미지 표시
    cv2.imshow('Original', gray)
    cv2.imshow('Detection Result', binary_mask)
    cv2.waitKey(0)          # ✓ 대문자 K
    cv2.destroyAllWindows()
    
    return binary_mask

# 함수 호출
mask = detect_white_stoplines_threshold(r"C:\Users\Jeon\Downloads\stopline3.jpg", 220)
