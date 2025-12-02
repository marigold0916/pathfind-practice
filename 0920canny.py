import cv2
import numpy as np

def detect_white_stoplines_threshold(image_path=r"C:\Users\Jeon\Downloads\stopline2.jpg", threshold=220):
    # 이미지 로드
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 전처리
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny 엣지 검출
    edges = cv2.Canny(blurred, 50, 150)
    
    # 허프 직선 변환
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                           minLineLength=50, maxLineGap=10)
    
    # 결과 이미지에 선 그리기
    result = image.copy()
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        print(f"검출된 직선 수: {len(lines)}")
    
    cv2.imshow('Original', image)
    cv2.imshow('Canny Edges', edges)
    cv2.imshow('Detected Lines', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return edges, lines

# 실행
edges, lines = detect_white_stoplines_threshold(image_path=r"C:\Users\Jeon\Downloads\stopline2.jpg")