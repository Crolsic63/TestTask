import cv2
import numpy as np


def segment_meat(img_rgb, img_enhanced):
    """
    Сегментация кусочков мяса на основе цветовых характеристик
    """
    # Преобразование в HSV
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Диапазон 1: (красные/алые участки)
    lower_red1 = np.array([0, 170, 170])
    upper_red1 = np.array([10, 255, 255])

    # Диапазон 2: (более темные участки мяса)
    lower_red2 = np.array([160, 50, 50])
    upper_red2 = np.array([180, 255, 220])

    # Маски для красных оттенков
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # Объединение масок
    red_mask = cv2.bitwise_or(mask1, mask2)

    lower_yellow = np.array([20, 80, 180])
    upper_yellow = np.array([35, 255, 255])
    fat_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_brown = np.array([10, 100, 50])
    upper_brown = np.array([20, 255, 150])
    skin_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    red_mask = cv2.bitwise_and(red_mask, cv2.bitwise_not(fat_mask))
    red_mask = cv2.bitwise_and(red_mask, cv2.bitwise_not(skin_mask))

    binary_adaptive = cv2.adaptiveThreshold(
        img_enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    combined_mask = cv2.bitwise_and(red_mask, binary_adaptive)

    kernel_close = np.ones((5, 5), np.uint8)
    kernel_open = np.ones((3, 3), np.uint8)

    cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)

    min_area = 700  # Минимальная площадь объектов

    filtered_mask = np.zeros_like(cleaned_mask)
    for i in range(1, num_labels):  # пропускаем фон (i=0)
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == i] = 255

    return filtered_mask

def calculate_areas(mask):
    """
    Подсчет площади каждого кусочка мяса в пикселях
    """
    # Поиск контуров
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    areas = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 50:  # Игнорируем слишком маленькие области
            areas.append(area)

    return areas, contours