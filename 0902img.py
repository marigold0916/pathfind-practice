#!/usr/bin/env python3
import cv2, numpy as np, argparse

class HoughLineNode:
    def __init__(self, image_path=r"C:\Users\Jeon\Downloads\stopline2.jpg"):
        # 전달된 인자를 그대로 사용 (덮어쓰기 금지)
        self.image_path = image_path
        print("STOPLINE DETECTION STARTED (LOCAL IMAGE)")
        frame = cv2.imread(self.image_path)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {self.image_path}")
        self.cb(frame)

        # 원 구조 유지: 콜백 이름 그대로, 입력만 프레임(np.ndarray)
    def cb(self, frame):
        # 1) 흰색 마스크 (HSV 사용 예시)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_white = np.array([0, 0, 200], np.uint8)
        upper_white = np.array([179, 40, 255], np.uint8)
        mask = cv2.inRange(hsv, lower_white, upper_white)

        # 2) 얇은 흰선 제거: 열기(침식→팽창), 커널을 충분히 크게
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))  # 두께에 맞게 조정
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 3) 가장 큰 컨투어만 남기기
        cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        keep = np.zeros_like(clean)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            cv2.drawContours(keep, [largest], -1, 255, thickness=cv2.FILLED)

        # 4) 마스크 적용 후 에지/허프(선분은 가장 긴 것만)
        masked = cv2.bitwise_and(frame, frame, mask=keep)
        gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 1.0)
        edges = cv2.Canny(blur, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                                minLineLength=120, maxLineGap=20)

        vis = frame.copy()
        if lines is not None:
            # 가장 긴 선분 하나만 선택
            lens = [np.hypot(x2-x1, y2-y1) for x1,y1,x2,y2 in lines[:,0]]
            x1,y1,x2,y2 = lines[int(np.argmax(lens)), 0]
            cv2.line
        cv2.imshow("mask_white", mask)
        cv2.imshow("mask_cleaned", keep)
        cv2.imshow("edges", edges)
        cv2.imshow("stop-line", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 필수 인자 대신 기본값 제공 → -i 없이도 실행 가능
    parser.add_argument(
        "-i", "--image",
        default=r"C:\Users\Jeon\Downloads\stopline2.jpg",
        help="Path to local JPG/PNG"
    )
    args = parser.parse_args()
    HoughLineNode(args.image)
