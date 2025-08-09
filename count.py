import cv2
import numpy as np
from datetime import datetime

class VehicleDetector:
    def __init__(self, video_path):
        self.video_path = video_path

    def detect_vehicles(self):
        cap = cv2.VideoCapture(self.video_path)
        subtracao = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

        line_position = 550
        offset = 6
        car_count = 0

        while True:
            ret, frame1 = cap.read()
            if not ret:
                break

            # Convert to grayscale (black & white)
            grey = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(grey, (3, 3), 5)
            img_sub = subtracao.apply(blur)
            dilat = cv2.dilate(img_sub, np.ones((5, 5)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dilated = cv2.morphologyEx(dilat, cv2.MORPH_CLOSE, kernel)
            dilated = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            cv2.line(frame1, (25, line_position), (1200, line_position), (255, 127, 0), 3)

            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w >= 80 and h >= 80:
                    cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    center = (x + w // 2, y + h // 2)
                    if center[1] < (line_position + offset) and center[1] > (line_position - offset):
                        car_count += 1
                        print(f"Car Detected! Count: {car_count}")
                    cv2.circle(frame1, center, 3, (0, 0, 255), -1)  # Red dot on vehicles

            cv2.putText(frame1, "Vehicle Count: " + str(car_count),
                        (450, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
            
            # Show windows
            cv2.imshow("Black & White (Grayscale)", grey)
            cv2.imshow("Dilated", dilated)
            cv2.imshow("Video Original", frame1)

            if cv2.waitKey(1) == 27:  # ESC to quit
                break

        cv2.destroyAllWindows()
        cap.release()


# Usage example
if __name__ == "__main__":
    detector = VehicleDetector("video.mp4")
    detector.detect_vehicles()
