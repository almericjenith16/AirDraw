import cv2
import mediapipe as mp
import numpy as np
import math

# ---------------- HAND TRACKING ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ---------------- LOAD EARTH IMAGE ----------------
earth = cv2.imread("earth.jpg")

if earth is None:
    print("❌ earth.jpg not found")
    exit()

# Resize base
earth = cv2.resize(earth, (400, 400))

# ---------------- VIDEO RECORD ----------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (640, 480))

# ---------------- VARIABLES ----------------
angle = 0
scale = 1.0
prev_x = 0
prev_dist = 0

# ---------------- MAIN LOOP ----------------
while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    move_x = 0

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape

            # Index finger
            x1 = int(handLms.landmark[8].x * w)
            y1 = int(handLms.landmark[8].y * h)

            # Middle finger
            x2 = int(handLms.landmark[12].x * w)
            y2 = int(handLms.landmark[12].y * h)

            # -------- ROTATION --------
            if prev_x != 0:
                move_x = (x1 - prev_x) / 5

            prev_x = x1

            # -------- ZOOM --------
            dist = math.hypot(x2 - x1, y2 - y1)

            if prev_dist != 0:
                scale += (dist - prev_dist) / 200

            prev_dist = dist

    else:
        prev_x = 0
        prev_dist = 0

    angle += move_x

    # -------- ROTATE EARTH --------
    h_e, w_e = earth.shape[:2]
    center = (w_e // 2, h_e // 2)

    M = cv2.getRotationMatrix2D(center, angle, scale)
    rotated = cv2.warpAffine(earth, M, (w_e, h_e))

    # -------- CREATE BLACK BACKGROUND --------
    canvas = np.zeros_like(img)

    # Place earth in center
    x_offset = img.shape[1]//2 - w_e//2
    y_offset = img.shape[0]//2 - h_e//2

    canvas[y_offset:y_offset+h_e, x_offset:x_offset+w_e] = rotated

    # Combine with camera
    final = cv2.addWeighted(img, 0.6, canvas, 0.8, 0)

    # -------- RECORD --------
    out.write(final)

    # -------- SHOW --------
    cv2.imshow("Virtual Earth", final)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# -------- CLEANUP --------
cap.release()
out.release()
cv2.destroyAllWindows()