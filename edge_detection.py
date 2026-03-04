import cv2
import numpy as np
from scipy import ndimage


def detect_edges_roberts(img):
    """
    Границы Робертса
    """
    # Ядра Робертса
    roberts_cross_v = np.array([[1, 0], [0, -1]])
    roberts_cross_h = np.array([[0, 1], [-1, 0]])

    img_float = img.astype('float64')

    vertical = ndimage.convolve(img_float, roberts_cross_v)
    horizontal = ndimage.convolve(img_float, roberts_cross_h)

    edges = np.sqrt(np.square(horizontal) + np.square(vertical))
    edges = (edges / edges.max()) * 255

    return edges.astype(np.uint8)

def detect_edges_sobel(img):
    """
    Границы Собеля
    """
    # Градиент по x и y
    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # Величина градиента
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    magnitude = (magnitude / magnitude.max()) * 255

    return magnitude.astype(np.uint8)

def detect_edges_canny(img, threshold1=30, threshold2=100):
    """
    Границы Канни
    """
    edges = cv2.Canny(img, threshold1, threshold2)
    return edges