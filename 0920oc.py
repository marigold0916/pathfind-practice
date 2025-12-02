import cv2
#!/usr/bin/env python3
import rospy, cv2, numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

class HoughLineNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.sub = rospy.Subscriber("", Image, self.cb, queue_size=1)
        rospy.loginfo("STOPLINE DETECTION STARTED")

    def cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except CvBridgeError as e:
            rospy.logerr(e); return

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 1.0)
        edges = cv2.Canny(blur, 50, 150)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                                minLineLength=40, maxLineGap=20)
        if lines is not None:
            for x1,y1,x2,y2 in lines[:,0]:
                cv2.line(frame, (x1,y1), (x2,y2), (0,255,255), 2)

        cv2.imshow("stop-line", frame)
        cv2.waitKey(1)

if __name__ == "__main__":
    rospy.init_node("stop-line")
    HoughLineNode()
    rospy.spin()
