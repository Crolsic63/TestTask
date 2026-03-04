from image_processing import load_and_preprocess, reduce_noise
from edge_detection import detect_edges_roberts, detect_edges_sobel, detect_edges_canny
from meat_segmentation import segment_meat, calculate_areas
from visualization import visualize_results


def main(image_path):
    img, img_rgb, img_gray = load_and_preprocess(image_path)
    img_enhanced = reduce_noise(img_gray)

    roberts_edges = detect_edges_roberts(img_enhanced)
    sobel_edges = detect_edges_sobel(img_enhanced)
    canny_edges = detect_edges_canny(img_enhanced, threshold1=30, threshold2=100)

    meat_mask = segment_meat(img_rgb, img_enhanced)

    areas, contours = calculate_areas(meat_mask)

    print(f"Найдено кусочков мяса: {len(areas)}")
    print("Площади кусочков мяса в пикселях:")
    for i, area in enumerate(areas):
        print(f"  Кусочек {i + 1}: {area:.2f} пикселей")

    visualize_results(img_rgb, img_gray, img_enhanced, roberts_edges,
                      sobel_edges, canny_edges, meat_mask, contours)

    return areas, contours

if __name__ == "__main__":
    image_path = "C:/Users/User/PycharmProjects/TestTask/Images/vlcsnap-2026-03-02-14h39m50s805.png"
    areas, contours = main(image_path)