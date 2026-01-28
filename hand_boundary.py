
import cv2
import numpy as np

# Simple rectangle area
rx1, ry1 = 200, 100
rx2, ry2 = 440, 380

WARNING_DIST = 80
DANGER_DIST = 40

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

while True:
    ok, frame = cap.read()
    if not ok:
        print("Failed to read frame")
        break

    frame = cv2.flip(frame, 1)

    # Very simple skin mask (YCrCb)
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85])
    upper = np.array([255, 180, 135])
    mask = cv2.inRange(ycc, lower, upper)

    # Find biggest skin blob
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hand_center = None

    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 1500:
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                hand_center = (cx, cy)
                cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

    # Draw boundary rectangle
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)

    # Default status
    status = "SAFE"
    color = (0, 255, 0)

    # If hand is detected
    if hand_center:
        cx, cy = hand_center

        # Nearest point on boundary
        px = max(rx1, min(cx, rx2))
        py = max(ry1, min(cy, ry2))

        dist = int(np.hypot(cx - px, cy - py))

        if dist < DANGER_DIST:
            status = "DANGER"
            color = (0, 0, 255)
        elif dist < WARNING_DIST:
            status = "WARNING"
            color = (0, 255, 255)

    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Simple Hand Boundary", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
