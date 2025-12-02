import cv2
import numpy as np

def detect_white_stoplines_math_coordinates(image_path=r"C:\Users\Jeon\Downloads\stopline3.jpg", 
                                          threshold=220, 
                                          roi_coords=(0.1, 0.1, 0.2, 0.15)):
    # 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return None
    
    # 그레이스케일로 변환
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 임계값을 이용한 이진화
    _, binary_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    # 이미지 크기 가져오기
    img_height, img_width = binary_mask.shape
    print(f"이미지 크기: {img_width} x {img_height}")
    
    # 수학적 좌표계에서의 ROI 좌표 (x, y, w, h)
    # (0, 0) = 좌하단, (1, 1) = 우상단
    math_x, math_y, math_w, math_h = roi_coords
    
    print(f"수학적 좌표계 ROI: ({math_x:.2f}, {math_y:.2f}, {math_w:.2f}, {math_h:.2f})")
    print("  - (0,0) = 좌하단, (1,1) = 우상단")
    
    # 수학적 좌표계를 OpenCV 좌표계로 변환
    # 수학적 y좌표를 OpenCV y좌표로 변환: opencv_y = img_height - math_y
    
    # ROI의 시작점과 끝점 (수학적 좌표계)
    math_x_start = math_x
    math_y_start = math_y  # 좌하단 기준
    math_x_end = math_x + math_w
    math_y_end = math_y + math_h  # 상단으로 올라감
    
    # 경계 확인
    if math_x_end > 1.0 or math_y_end > 1.0 or math_x < 0 or math_y < 0:
        print(f"ROI가 좌표 범위를 벗어납니다: ({math_x_end:.2f}, {math_y_end:.2f})")
        return None
    
    # 수학적 좌표를 OpenCV 픽셀 좌표로 변환
    # X좌표: 그대로 변환
    opencv_x_start = int(math_x_start * img_width)
    opencv_x_end = int(math_x_end * img_width)
    
    # Y좌표: 뒤집기 (수학적 좌표계 → OpenCV 좌표계)
    # 수학적 y=0 (하단) → OpenCV y=img_height
    # 수학적 y=1 (상단) → OpenCV y=0
    opencv_y_start = int((1.0 - math_y_end) * img_height)  # 수학적 상단 → OpenCV 상단
    opencv_y_end = int((1.0 - math_y_start) * img_height)   # 수학적 하단 → OpenCV 하단
    
    # 픽셀 크기 계산
    w = opencv_x_end - opencv_x_start
    h = opencv_y_end - opencv_y_start
    
    print(f"변환된 OpenCV 픽셀 좌표:")
    print(f"  시작점: ({opencv_x_start}, {opencv_y_start})")
    print(f"  끝점: ({opencv_x_end}, {opencv_y_end})")
    print(f"  크기: {w} x {h}")
    
    # 경계 확인
    if w <= 0 or h <= 0:
        print("유효하지 않은 ROI 크기입니다.")
        return None
    
    # ROI 영역 추출
    roi_mask = binary_mask[opencv_y_start:opencv_y_end, opencv_x_start:opencv_x_end]
    
    # 하얀 픽셀 개수 세기
    white_pixel_count = cv2.countNonZero(roi_mask)
    total_pixels = w * h
    white_percentage = (white_pixel_count / total_pixels) * 100
    
    print(f"하얀 픽셀 개수: {white_pixel_count}")
    print(f"전체 픽셀 개수: {total_pixels}")
    print(f"하얀 픽셀 비율: {white_percentage:.2f}%")
    
    # 시각화를 위한 결과 이미지
    result_image = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(result_image, (opencv_x_start, opencv_y_start), 
                  (opencv_x_end, opencv_y_end), (0, 255, 0), 2)
    
    # 수학적 좌표계 정보 표시
    cv2.putText(result_image, f"Math: ({math_x:.1f},{math_y:.1f})", 
                (opencv_x_start, opencv_y_start-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(result_image, f"to ({math_x_end:.1f},{math_y_end:.1f})", 
                (opencv_x_end-80, opencv_y_end+15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # 결과 표시
    cv2.imshow('Original', gray)
    cv2.imshow('Binary Mask with Math Coordinates ROI', result_image)
    cv2.imshow('ROI Area', roi_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return white_pixel_count, roi_mask

# 좌표계 변환 시각화 함수
def visualize_coordinate_systems(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("이미지를 불러올 수 없습니다.")
        return
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_height, img_width = gray.shape
    
    # 시각화용 이미지
    vis_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    print("좌표계 변환 예시:")
    print("수학적 좌표계 → OpenCV 픽셀 좌표")
    
    # 테스트 포인트들
    test_points = [
        (0.0, 0.0, "좌하단"),
        (1.0, 1.0, "우상단"),
        (0.0, 1.0, "좌상단"), 
        (1.0, 0.0, "우하단"),
        (0.5, 0.5, "중앙")
    ]
    
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, (math_x, math_y, label) in enumerate(test_points):
        # 수학적 좌표를 OpenCV 좌표로 변환
        opencv_x = int(math_x * img_width)
        opencv_y = int((1.0 - math_y) * img_height)
        
        print(f"수학적 ({math_x:.1f}, {math_y:.1f}) {label} → OpenCV 픽셀 ({opencv_x}, {opencv_y})")
        
        # 점 표시
        cv2.circle(vis_image, (opencv_x, opencv_y), 5, colors[i], -1)
        cv2.putText(vis_image, f"({math_x:.1f},{math_y:.1f})", 
                   (opencv_x+10, opencv_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[i], 1)
    
    cv2.imshow('Coordinate System Visualization', vis_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 좌표계 변환 시각화
print("=== 좌표계 변환 시각화 ===")
visualize_coordinate_systems(r"C:\Users\Jeon\Downloads\stopline3.jpg")

print("\n=== 수학적 좌표계로 ROI 테스트 ===")
# 이제 (0.1, 0.1, 0.2, 0.15)는 다음을 의미합니다:
# - 시작점: 좌하단에서 우측으로 10%, 위로 10% 지점
# - 크기: 너비 20%, 높이 15%
white_count, roi_region = detect_white_stoplines_math_coordinates(
    r"C:\Users\Jeon\Downloads\stopline3.jpg", 
    220, 
    (0.1, 0.1, 0.2, 0.15)
)

print("\n=== 다양한 수학적 좌표 ROI 테스트 ===")
test_cases = [
    (0.0, 0.0, 0.1, 0.1),    # 좌하단 모서리
    (0.9, 0.9, 0.1, 0.1),    # 우상단 모서리  
    (0.4, 0.4, 0.2, 0.2),    # 중앙 영역
    (0.0, 0.0, 1.0, 0.2)     # 하단 전체 (정지선 검출에 유용)
]

for i, roi in enumerate(test_cases):
    print(f"\n--- 수학적 좌표 테스트 {i+1}: {roi} ---")
    detect_white_stoplines_math_coordinates(
        r"C:\Users\Jeon\Downloads\stopline3.jpg", 
        220, roi
    )
