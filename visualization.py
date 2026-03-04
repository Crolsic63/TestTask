import cv2
import numpy as np
import matplotlib.pyplot as plt


def visualize_results(img_rgb, img_gray, img_enhanced, roberts_edges, sobel_edges,
                      canny_edges, meat_mask, contours):
    """
    Визуализация результатов
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # Исходное изображение
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Исходное изображение')
    axes[0, 0].axis('off')

    # Улучшенное изображение
    axes[0, 1].imshow(img_enhanced, cmap='gray')
    axes[0, 1].set_title('После шумоподавления и усиления')
    axes[0, 1].axis('off')

    # Робертс
    axes[0, 2].imshow(roberts_edges, cmap='gray')
    axes[0, 2].set_title('Робертс')
    axes[0, 2].axis('off')

    # Собель
    axes[0, 3].imshow(sobel_edges, cmap='gray')
    axes[0, 3].set_title('Собель')
    axes[0, 3].axis('off')

    # Канни
    axes[1, 0].imshow(canny_edges, cmap='gray')
    axes[1, 0].set_title('Канни')
    axes[1, 0].axis('off')

    # Маска мяса
    axes[1, 1].imshow(meat_mask, cmap='gray')
    axes[1, 1].set_title('Сегментированное мясо')
    axes[1, 1].axis('off')

    # Контуры
    img_with_contours = img_rgb.copy()
    cv2.drawContours(img_with_contours, contours, -1, (0, 255, 0), 2)
    axes[1, 2].imshow(img_with_contours)
    axes[1, 2].set_title('Контуры кусочков мяса')
    axes[1, 2].axis('off')

    # Совмещение границ Канни и мяса
    overlay = cv2.cvtColor(canny_edges, cv2.COLOR_GRAY2RGB)
    overlay[:, :, 1] = np.maximum(overlay[:, :, 1], meat_mask)
    axes[1, 3].imshow(overlay)
    axes[1, 3].set_title('Границы Канни + мясо')
    axes[1, 3].axis('off')

    plt.tight_layout()
    plt.show()