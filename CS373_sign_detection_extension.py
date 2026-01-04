import matplotlib

matplotlib.use('TkAgg')
from matplotlib import pyplot
from matplotlib.patches import Rectangle
import numpy as np
import cv2


# --- Core Helper Functions ---

def read_image_robustly(image_path):
    """Reads PNG and JPG images using OpenCV, which is very robust."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    return image


def save_intermediate_steps(original, gray, blurred, edges, cleaned, filename="intermediate_steps.jpg"):
    """Saves a single JPG showing the main intermediate steps."""
    fig, axes = pyplot.subplots(2, 3, figsize=(18, 10))
    steps = {
        'Original Image': cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
        'Grayscale': gray,
        'Gaussian Blur': blurred,
        'Canny Edges': edges,
        'Morphological Closing': cleaned,
    }
    ax_flat = axes.flatten()
    for i, (title, img) in enumerate(steps.items()):
        ax_flat[i].imshow(img, cmap='gray' if img.ndim == 2 else None)
        ax_flat[i].set_title(title)
        ax_flat[i].axis('off')
    for i in range(len(steps), len(ax_flat)):
        ax_flat[i].axis('off')

    pyplot.tight_layout()
    pyplot.savefig(filename, dpi=150)
    pyplot.close()
    print(f"Intermediate steps saved to '{filename}'")


# --- BBox Post-Processing Functions ---

def merge_nearby_boxes(contours, merge_distance=25):  # <-- REDUCED merge_distance
    """Merges bounding boxes of contours that are very close to each other."""
    if len(contours) <= 1: return contours
    boxes = [cv2.boundingRect(c) for c in contours]
    merged_indices = set()
    final_contours = []
    for i in range(len(boxes)):
        if i in merged_indices: continue
        group_indices = {i}
        for j in range(i + 1, len(boxes)):
            if j in merged_indices: continue
            x1, y1, w1, h1 = boxes[i]
            x2, y2, w2, h2 = boxes[j]
            center1_x, center1_y = x1 + w1 / 2, y1 + h1 / 2
            center2_x, center2_y = x2 + w2 / 2, y2 + h2 / 2
            if np.sqrt((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) < merge_distance:
                group_indices.add(j)

        if len(group_indices) > 1:
            all_contours_in_group = np.vstack([contours[k] for k in group_indices])
            merged_indices.update(group_indices)
            final_contours.append(all_contours_in_group)
        else:
            final_contours.append(contours[i])
    return final_contours


def remove_overlapping_boxes(contours, overlap_threshold=0.2):
    """Removes smaller bounding boxes that heavily overlap with larger ones."""
    if len(contours) <= 1: return contours
    boxes = [cv2.boundingRect(c) for c in contours]
    areas = [w * h for x, y, w, h in boxes]
    sorted_indices = np.argsort(areas)[::-1]
    keep_indices = []
    suppressed_indices = set()
    for i in sorted_indices:
        if i in suppressed_indices: continue
        keep_indices.append(i)
        x1, y1, w1, h1 = boxes[i]
        for j in sorted_indices:
            if i == j or j in suppressed_indices: continue
            x2, y2, w2, h2 = boxes[j]
            x_inter = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            y_inter = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            intersection_area = x_inter * y_inter
            smaller_area = areas[j]
            if smaller_area > 0 and (intersection_area / smaller_area) > overlap_threshold:
                suppressed_indices.add(j)
    return [contours[i] for i in keep_indices]


# --- Classification and Final Display Functions ---

def get_dominant_color(bgr_image, bbox):
    """Calculates the dominant color in a bounding box from a BGR NumPy image."""
    x, y, w, h = bbox
    # Ensure the ROI is valid and within image bounds
    roi = bgr_image[max(0, y):min(y + h, bgr_image.shape[0]), max(0, x):min(x + w, bgr_image.shape[1])]
    if roi.size == 0: return (0, 0, 0), "INVALID_BBOX"

    avg_b, avg_g, avg_r = np.mean(roi, axis=(0, 1))

    # 1. Check for neutral colors (white/black/grey) first.
    # They have R, G, B values that are very close to each other.
    if abs(avg_r - avg_g) < 25 and abs(avg_g - avg_b) < 25:
        if avg_r > 160: return (avg_r, avg_g, avg_b), "WHITE"
        if avg_r < 70: return (avg_r, avg_g, avg_b), "BLACK"
        # Could add a "GREY" category here if needed

    # 2. Check for specific, non-neutral colors.
    # Orange: High R, medium G, low B.
    if avg_r > 165 and avg_g > 100 and avg_g < 145 and avg_b <= 115:
        return (avg_r, avg_g, avg_b), "ORANGE"

    # Yellow: High R and G, low B.
    if avg_r > 150 and avg_g > 150 and avg_b < 100:
        return (avg_r, avg_g, avg_b), "YELLOW"

    # 3. Check for dominant primary colors with stricter rules.
    # Red: R is SIGNIFICANTLY higher than both G and B.
    if avg_r > 140 and avg_r > (avg_g * 1.5) and avg_r > (avg_b * 1.5):
        return (avg_r, avg_g, avg_b), "RED"

    # Blue: B is SIGNIFICANTLY higher than both R and G.
    if avg_b >= 180 and avg_b >= (avg_r * 1.2) and avg_b >= (avg_g * 1.1):
        return (avg_r, avg_g, avg_b), "BLUE"

    return (avg_r, avg_g, avg_b), "OTHER"


def classify_sign(bbox, color_name):
    """Classifies a sign based on its dominant color and bounding box aspect ratio."""
    w, h = bbox[2], bbox[3]
    aspect_ratio = float(w) / h if h > 0 else 0

    # Using your requested classification strings
    if color_name == "RED": return "Important signs (red)"
    if color_name == "BLUE": return "Compulsory signs (Blue)"
    if color_name == "ORANGE": return "Warning signs (orange)"

    if color_name == "YELLOW" and 0.8 <= aspect_ratio <= 1.2: return "Permanent Warning signs (yellow)"
    if color_name == "WHITE" and 0.6 <= aspect_ratio <= 1.5: return "Regulatory/Info (White)"

    if 0.5 < aspect_ratio < 2.5: return f"Sign ({color_name})"
    return "Unknown"


def create_final_output(bgr_image, classified_bboxes, save_file=False, filename="final_result.jpg"):
    """Displays and optionally saves the original image with bounding boxes and labels."""
    display_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    fig, ax = pyplot.subplots(1, figsize=(10, 10))
    ax.imshow(display_image)
    for item in classified_bboxes:
        bbox, sign_type = item['bbox'], item['type']
        x, y, w, h = bbox
        rect = Rectangle((x, y), w, h, linewidth=2, edgecolor='lime', facecolor='none')
        ax.add_patch(rect)
        ax.text(x, y - 7, sign_type, color='lime', fontsize=10, bbox=dict(facecolor='black', alpha=0.7, pad=2))
    pyplot.axis('off')
    pyplot.tight_layout()
    if save_file:
        pyplot.savefig(filename, dpi=150)
        print(f"Final result saved to '{filename}'")
    pyplot.show()
    pyplot.close()


# --- DETECTION PIPELINE ---

def process_image_for_signs(image_path, save_intermediate=False):
    """Runs the robust detection pipeline on a single image."""

    original_image = read_image_robustly(image_path)
    if original_image is None: return

    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), sigmaX=1.0)  # Using a small blur

    canny_edges = cv2.Canny(blurred, 50, 150)

    # Use a smaller kernel to avoid merging adjacent signs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # <-- SMALLER KERNEL
    closed_edges = cv2.morphologyEx(canny_edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidate_contours = []
    MIN_AREA = 200  # Lowered slightly for potentially smaller signs in easy set
    MAX_AREA = original_image.shape[0] * original_image.shape[1] * 0.3
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA < area < MAX_AREA): continue
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = float(w) / h if h > 0 else 0
        if not (0.3 < aspect_ratio < 3.0): continue
        hull = cv2.convexHull(c)
        if cv2.contourArea(hull) == 0: continue
        solidity = area / cv2.contourArea(hull)
        if solidity < 0.5: continue  # Relaxed solidity slightly
        candidate_contours.append(c)

    merged_contours = merge_nearby_boxes(candidate_contours)
    final_contours = remove_overlapping_boxes(merged_contours)


    classified_bboxes = []
    if final_contours:
        final_contours.sort(key=cv2.contourArea, reverse=True)
        for c in final_contours:
            bbox = cv2.boundingRect(c)
            ###
            rgb, color_name = get_dominant_color(original_image, bbox)
            if color_name == "BLACK":
                continue

            sign_type = classify_sign(bbox, color_name)
            classified_bboxes.append({'bbox': bbox, 'type': sign_type})
            ###
            print(f"  - BBox: {bbox}, Type: {sign_type} (Color: {color_name})")
        print(f"Final signs detected: {len(classified_bboxes)}")


    if save_intermediate:
        save_intermediate_steps(original_image, gray, blurred, canny_edges, closed_edges)

    create_final_output(original_image, classified_bboxes, save_file=save_intermediate)
    print("-" * 50)

#Original
# --- MAIN EXECUTION BLOCK WITH USER INTERFACE ---

if __name__ == "__main__":
    easy_files = ['sign_1.png', 'sign_2.png', 'sign_3.png', 'sign_4.png', 'sign_5.png']
    hard_files = ['hard_sign_1.png', 'hard_sign_2.png', 'hard_sign_3.png', 'hard_sign_4.png', 'hard_sign_5.png']


    while True:
        set_choice = input("Choose image set (easy/hard (WIP)): ").lower().strip()
        if set_choice == 'easy':
            folder, files = './Images/easy/', easy_files
            break
        elif set_choice == 'hard':
            folder, files = './Images/hard/', hard_files
            break
        else:
            print("Invalid input. Please type 'easy' or 'hard'.")

    while True:
        print("\nWhich image(s) do you want to test?")
        print("  - Type '0' to test ALL images in the set.")
        print("Note: when testing 1 image, it will save a final output and the intermediary steps")
        for i, name in enumerate(files, 1): print(f"  - Type '{i}' for {name}")

        image_choice = input(f"Enter your choice (0-{len(files)}): ")
        try:
            choice_num = int(image_choice)
            if 0 <= choice_num <= len(files):
                break
            else:
                print(f"Invalid number. Please enter a number from 0 to {len(files)}.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    images_to_process, save_files = [], False
    if choice_num == 0:
        print(f"\nProcessing ALL {set_choice} images...")
        images_to_process = [folder + name for name in files]
    else:
        selected_file = files[choice_num - 1]
        print(f"\nProcessing single image: {selected_file}")
        images_to_process.append(folder + selected_file)
        save_files = True

    for path in images_to_process:
        try:
            process_image_for_signs(path, save_intermediate=save_files)
        except FileNotFoundError:
            print(f"\nERROR: File not found - {path}")
        except Exception as e:
            print(f"\nAn unexpected error occurred while processing {path}: {e}")
            import traceback

            traceback.print_exc()