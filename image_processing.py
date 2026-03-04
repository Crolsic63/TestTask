import cv2


def load_and_preprocess(image_path):
    """
    Загрузка и предварительная обработка изображения
    """
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img, img_rgb, img_gray

def reduce_noise(img_gray):
    """
    Минимизация влияния шумов и смаза
    """
    # Медианный фильтр для уменьшения шума
    denoised = cv2.medianBlur(img_gray, 5)

    # Билатеральный фильтр для сохранения границ при сглаживании
    bilateral = cv2.bilateralFilter(denoised, 9, 75, 75)

    # Усиление контраста с помощью CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(bilateral)

    return enhanced