import cv2
import numpy as np
import math
import os

def white_only(image_path):
    img = cv2.imread(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


    yellow_low = np.array([15, 50, 50])
    yellow_high = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_low, yellow_high)

    white_low = np.array([0, 0, 220])
    white_high = np.array([180, 25, 255])
    white_mask = cv2.inRange(hsv, white_low, white_high)

    pure_white = cv2.bitwise_and(white_mask, cv2.bitwise_not(yellow_mask))


    h,w= img.shape[:2]
    roi_y = int(h* 0.85)
    pure_white[:roi_y, :] =0

    return pure_white, img


def line_from_mask(pure_white, orig_img):
    h, w = orig_img.shape[:2]
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 5))
    cleaned_mask = cv2.morphologyEx(pure_white, cv2.MORPH_CLOSE, h_kernel)

    noise_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(10,10))
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, noise_kernel)

    edges = cv2.Canny(cleaned_mask, 100, 200)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=100, maxLineGap = 100)

    line_count = len(lines) if lines is not None else 0
    print(f"hough: {line_count} of lines")

    stop_candidates = []

    if lines is not None and line_count > 0:
        for line in lines:
            x1 ,y1, x2, y2 = line[0]
            if abs(x2 - x1) > 0:
                slope =abs((y2 -y1) /(x2-x1))
                angle = math.degrees(math.atan(slope))
                if angle > 30:
                    continue

            length = math.sqrt((x2-x1)**2 + (y2-y1)**2)
            if length < 50:
                continue

            width = abs(x2-x1)
            if width < w*0.1:
                continue

            avg_y = (y1+y2)/2
            if avg_y <h * 0.5:
                continue

            stop_candidates.append({'coords':(x1, y1, x2, y2), 'length':length,
                                    'width':width,
                                    'angle':angle,
                                    'y_pos': avg_y})
            
            best_conf = None
            if stop_candidates:
                best_candidates = max(stop_candidates, key= lambda x:(x['y_pos'], x['width']))
                best_conf = best_candidates

                print(f"선택된 정지선:")
                print(f"  - 길이: {best_candidates['length']:.1f}px")
                print(f"  - 폭: {best_candidates['width']:.1f}px")
                print(f"  - 각도: {best_candidates['angle']:.2f}도")
                print(f"  - Y 위치: {best_candidates['y_pos']:.1f}")

                
    return best_conf , stop_candidates, cleaned_mask, edges
        
def visualize(orig_img, pure_white, cleaned_mask, edges, best_conf, all_candidates):
    h, w = orig_img.shape[:2]

    step_results = np.hstack([
        cv2.cvtColor(pure_white, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cleaned_mask, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    ])
    result = orig_img.copy()

    roi_y = int(h*0.85)
    cv2.line(result, (0,roi_y), (w, roi_y), (255, 255, 0), 2)
    cv2.putText(result, 'ROI', (10, roi_y -10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    
    for candidate in all_candidates:
        x1, y1, x2, y2 = candidate['coords']
        cv2.line(result, (x1,y1), (x2,y2), (255, 100, 100), 2)

    if best_conf:
        x1, y1, x2 ,y2 = best_conf['coords']
        cv2.line(result, (x1,y1),(x2,y2), (0,0,255), 8)
        cv2.putText(result, 'white stop line', (x1, y1-40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(result, f'Length: {best_conf["length"]:.0f}px', (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(0,255,0),2)
    else:
        cv2.putText(result , 'No line', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2,(0,0,255), 3)

    cv2.namedWindow('Processing', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Result',cv2.WINDOW_NORMAL)
    cv2.imshow('processing', step_results)
    cv2.imshow('result', result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return result

def count_pixels(mask):
    white_pixels = int(np.count_nonzero(mask))
    total_pixels = int(mask.size)
    ratio = white_pixels / total_pixels

    print(f"white: {white_pixels}")
    print(f"total: {total_pixels}")
    print(f"ratio: {ratio:.4f}({ratio*100:.2f}%)")

    return white_pixels, total_pixels, ratio

def main(image_path):
    if not os.path.exists(image_path):
        print("no img")
        return None

    pure_white, orig_img = white_only(image_path)
    print(f"image size: {orig_img.shape}")    
    white_count , total_count, white_ratio, = count_pixels(pure_white)

    best_conf, candidates, cleaned_mask, edges = line_from_mask(pure_white, orig_img)
    result_img = visualize(orig_img, pure_white, cleaned_mask, edges, best_conf, candidates)
    return {
        'stopline': best_conf,
        'candidates': candidates,
        'white_pixels': white_count,
        'white_ratio': white_ratio,
        'result_image': result_img
    }

if __name__ == "__main__":
    image_path = r"C:\Users\Jeon\Downloads\stopline2.jpg"
    try:
        result = main(image_path)
        if result and result['stopline']:
            print(f"\ndone")
        else:
            print(f"\nfailed")
    except Exception as e:
        print(f"error: {e}")

