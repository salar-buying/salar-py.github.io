import cv2
import mediapipe as mp
import pygame
import time
import numpy as np
import math

# راه‌اندازی pygame
pygame.init()
WIDTH, HEIGHT = 1280, 480
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("🫰 تشخیص بشکن دست")

# بارگذاری عکس و صدا
image = pygame.image.load("ئهخسهز/photo_2025-08-06_22-49-49.jpg")
image = pygame.transform.scale(image, (480, 480))

# mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# دوربین
cap = cv2.VideoCapture(0)

# وضعیت
show_image = False
image_timer = 0
trigger_cooldown = 2
last_trigger_time = 0

clock = pygame.time.Clock()
running = True

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

while running:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    snap_detected = False

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # نقاط شست (4) و وسط (12)
            thumb_tip = handLms.landmark[4]
            middle_tip = handLms.landmark[12]

            d = distance(thumb_tip, middle_tip)

            # اگر فاصله خیلی کم باشه → یعنی بشکن
            if d < 0.05:
                snap_detected = True

    current_time = time.time()
    if snap_detected and (current_time - last_trigger_time > trigger_cooldown):
        show_image = True
        image_timer = 60
        last_trigger_time = current_time

    # ساخت تصویر برای pygame
    cam_surface = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cam_surface = np.rot90(cam_surface)
    cam_surface = pygame.surfarray.make_surface(cam_surface)

    # رویدادها
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # رسم صفحه
    screen.fill((0, 0, 0))
    screen.blit(pygame.transform.scale(cam_surface, (640, 480)), (0, 0))

    if show_image:
        screen.blit(image, (700, 0))
        image_timer -= 1
        if image_timer <= 0:
            show_image = False

    pygame.display.update()
    clock.tick(30)

cap.release()
pygame.quit()