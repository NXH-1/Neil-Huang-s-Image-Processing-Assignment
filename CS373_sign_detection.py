# Built in packages
import math
import sys

## For running main in pycharm
import matplotlib
matplotlib.use('TkAgg')

# Matplotlib will need to be installed if it isn't already. This is the only package allowed for this base part of the
# assignment.
from matplotlib import pyplot
from matplotlib.patches import Rectangle

# import our basic, light-weight png reader library
import imageIO.png

TEST_MODE = False


class Queue:
    def __init__(self):
        self.items = []

    def isEmpty(self):
        return self.items == []

    def enqueue(self, item):
        self.items.insert(0, item)

    def dequeue(self):
        return self.items.pop()

    def size(self):
        return len(self.items)


def readRGBImageToSeparatePixelArrays(input_filename):
    image_reader = imageIO.png.Reader(filename=input_filename)
    # png reader gives us width and height, as well as RGB data in image_rows (a list of rows of RGB triplets)
    (image_width, image_height, rgb_image_rows, rgb_image_info) = image_reader.read()

    print("read image width={}, height={}".format(image_width, image_height))

    # our pixel arrays are lists of lists, where each inner list stores one row of greyscale pixels
    pixel_array_r = []
    pixel_array_g = []
    pixel_array_b = []

    for row in rgb_image_rows:
        pixel_row_r = []
        pixel_row_g = []
        pixel_row_b = []
        r = 0
        g = 0
        b = 0
        for elem in range(len(row)):
            # RGB triplets are stored consecutively in image_rows
            if elem % 3 == 0:
                r = row[elem]
            elif elem % 3 == 1:
                g = row[elem]
            else:
                b = row[elem]
                pixel_row_r.append(r)
                pixel_row_g.append(g)
                pixel_row_b.append(b)

        pixel_array_r.append(pixel_row_r)
        pixel_array_g.append(pixel_row_g)
        pixel_array_b.append(pixel_row_b)

    return (image_width, image_height, pixel_array_r, pixel_array_g, pixel_array_b)


# a useful shortcut method to create a list of lists based array representation for an image, initialized with a value
def createInitializedGreyscalePixelArray(image_width, image_height, initValue=0):
    new_pixel_array = []
    for _ in range(image_height):
        new_row = []
        for _ in range(image_width):
            new_row.append(initValue)
        new_pixel_array.append(new_row)

    return new_pixel_array


# Step 1.1 - Greyscale
def computeRGBToGreyscale(pixel_array_r, pixel_array_g, pixel_array_b, image_width, image_height):
    # Read input with helper function
    greyscale_pixel_array = createInitializedGreyscalePixelArray(image_width, image_height)

    for y in range(image_height):
        for x in range(image_width):
            r = pixel_array_r[y][x]
            g = pixel_array_g[y][x]
            b = pixel_array_b[y][x]

            # Use weights given and round
            val = 0.3 * r + 0.6 * g + 0.1 * b
            greyscale_pixel_array[y][x] = int(round(val))

    return greyscale_pixel_array


# Step 1.2 - Normalize
def scaleTo0And255And5_95Percentile(pixel_array, image_width, image_height):
    # Return initialized array appropriate for 0 size
    if image_width == 0 or image_height == 0:
        return createInitializedGreyscalePixelArray(image_width, image_height)

    # Collect H(q) for q in 0..255
    histogram = [0] * 256
    for r in range(image_height):
        for c in range(image_width):
            intensity = pixel_array[r][c]
            intensity = max(0, min(255, intensity))
            histogram[intensity] += 1

    # Compute C(q)
    cumulative_histogram = [0] * 256
    # Ensure H(q) not empty
    if histogram:
        cumulative_histogram[0] = histogram[0]
        for i in range(1, 256):
            cumulative_histogram[i] = cumulative_histogram[i - 1] + histogram[i]

    K = image_width * image_height
    if K == 0:
        return createInitializedGreyscalePixelArray(image_width, image_height)

    # Find q_alpha: smallest val q such that C(q) > alpha% of K
    target_alpha_pixels = 0.05 * K
    q_alpha = 0
    for i in range(256):
        if cumulative_histogram[i] > target_alpha_pixels:
            q_alpha = i
            break

    # Find q_beta: largest val q such that C(q) < beta% of K
    target_beta_pixels = 0.95 * K
    q_beta = 0
    for i in range(256):
        if cumulative_histogram[i] < target_beta_pixels:
            q_beta = i
        else:
            break

    stretched = createInitializedGreyscalePixelArray(image_width, image_height)

    # Handle the case where q_alpha >= q_beta
    if q_alpha >= q_beta:
        for r_idx in range(image_height):
            for c_idx in range(image_width):
                if pixel_array[r_idx][c_idx] <= q_alpha:
                    stretched[r_idx][c_idx] = 0
                else:
                    stretched[r_idx][c_idx] = 255
        return stretched

    # 4. Perform linear mapping: g(x,y) = (255 / (q_beta - q_alpha)) * (f(x,y) - q_alpha)
    denominator = float(q_beta - q_alpha)
    scale_factor = 255.0 / denominator
    for r in range(image_height):
        for c in range(image_width):
            f = pixel_array[r][c]
            if f <= q_alpha:
                stretched[r][c] = 0
            elif f >= q_beta:
                stretched[r][c] = 255
            else:
                val = (f - q_alpha) * scale_factor
                stretched[r][c] = int(round(val))

    return stretched


# Step 2.1 - compute the vertical sobel filter
def computeVerticalEdgesSobelAbsolute(pixel_array, image_width, image_height):
    out = createInitializedGreyscalePixelArray(image_width, image_height)
    for y in range(1, image_height - 1):
        for x in range(1, image_width - 1):
            gx = (
                    -pixel_array[y - 1][x - 1] + pixel_array[y - 1][x + 1] +
                    -2 * pixel_array[y][x - 1] + 2 * pixel_array[y][x + 1] +
                    -pixel_array[y + 1][x - 1] + pixel_array[y + 1][x + 1]
            )
            out[y][x] = abs(gx / 8.0)

    return out


# Step 2.2 - compute the horizontal sobel filter
def computeHorizontalEdgesSobelAbsolute(pixel_array, image_width, image_height):
    out = createInitializedGreyscalePixelArray(image_width, image_height)
    for y in range(1, image_height - 1):
        for x in range(1, image_width - 1):
            gy = (
                    pixel_array[y - 1][x - 1] + 2 * pixel_array[y - 1][x] + pixel_array[y - 1][x + 1] -
                    pixel_array[y + 1][x - 1] - 2 * pixel_array[y + 1][x] - pixel_array[y + 1][x + 1]
            )
            out[y][x] = abs(gy / 8.0)

    return out


# Step 2.3 - Edge detection
def computeEdgesSobelAbsolute(pixel_array_x, pixel_array_y, image_width, image_height):
    out = createInitializedGreyscalePixelArray(image_width, image_height)
    for r in range(image_height):
        for c in range(image_width):
            abs_gx_scaled = pixel_array_x[r][c]
            abs_gy_scaled = pixel_array_y[r][c]
            out[r][c] = abs_gx_scaled + abs_gy_scaled

    return out


# Step 3- compute StandardDeviationImage7x7
def computeStandardDeviationImage7x7(pixel_array, image_width, image_height):
    out = createInitializedGreyscalePixelArray(image_width, image_height)
    r = 3;
    size = (2 * r + 1) ** 2
    for y in range(r, image_height - r):
        for x in range(r, image_width - r):

            # compute mean and variance directly
            window = [pixel_array[yy][xx] for yy in range(y - r, y + r + 1) for xx in range(x - r, x + r + 1)]
            mu = sum(window) / size
            out[y][x] = math.sqrt(sum((v - mu) ** 2 for v in window) / size)

    return out


# Step 4 - compute the threshold values
def computeThresholdGE(pixel_array, threshold_value, image_width, image_height):
    binary = createInitializedGreyscalePixelArray(image_width, image_height)
    for y in range(image_height):
        for x in range(image_width):
            if pixel_array[y][x] >= threshold_value:
                binary[y][x] = 255
            else:
                binary[y][x] = 0

    return binary


# Step 5.1 - compute the dilation
def dilation(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):

    # Binary dilation with square kernel of radius kernel_radius, BoundaryZeroPadding
    def dilate_once(input_array):
        out = createInitializedGreyscalePixelArray(image_width, image_height)
        for y in range(image_height):
            for x in range(image_width):

                # Check neighborhood
                found = False
                for dy in range(-kernel_radius, kernel_radius + 1):
                    for dx in range(-kernel_radius, kernel_radius + 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < image_height and 0 <= nx < image_width:
                            if input_array[ny][nx] != 0:
                                found = True
                                break
                    if found:
                        break
                out[y][x] = 255 if found else 0

        return out

    result = pixel_array
    for _ in range(num_of_iterations):
        result = dilate_once(result)

    return result


# Step 5.2 - compute the erosion
def erosion(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):

    # Binary erosion with square kernel of radius kernel_radius, BoundaryZeroPadding
    def erode_once(input_array):
        out = createInitializedGreyscalePixelArray(image_width, image_height)
        for y in range(image_height):
            for x in range(image_width):

                # Assume erosion requires all non-zero in neighborhood
                ok = True
                for dy in range(-kernel_radius, kernel_radius + 1):
                    for dx in range(-kernel_radius, kernel_radius + 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < image_height and 0 <= nx < image_width:
                            if input_array[ny][nx] == 0:
                                ok = False
                                break
                        else:
                            ok = False
                            break
                    if not ok:
                        break
                out[y][x] = 255 if ok else 0

        return out

    result = pixel_array
    for _ in range(num_of_iterations):
        result = erode_once(result)

    return result


# Step 6 - compute connected component labelling
def computeConnectedComponentLabeling(binary_array, image_width, image_height):
    ccResult = createInitializedGreyscalePixelArray(image_width, image_height, initValue=0)
    component_labels = []
    label = 1
    for y in range(image_height):
        for x in range(image_width):
            if binary_array[y][x] != 0 and ccResult[y][x] == 0:
                # start new component
                component_labels.append(label)
                # flood fill
                queue = [(y, x)]
                ccResult[y][x] = label
                while queue:
                    cy, cx = queue.pop(0)
                    # explore 8 neighbors
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if (0 <= ny < image_height and \
                                0 <= nx < image_width and \
                                binary_array[ny][nx] != 0 and \
                                ccResult[ny][nx] == 0):
                                ccResult[ny][nx] = label
                                queue.append((ny, nx))
                label += 1

    return ccResult, component_labels


# Step 7 - get bounding boxes
def returnBBoxCoords(image, component_labels, image_width, image_height):
    min_component_size = 250
    if not component_labels:
        return []

    component_sizes = {}
    for y_coord in range(image_height):
        for x_coord in range(image_width):
            lbl = image[y_coord][x_coord]
            if lbl > 0:
                component_sizes[lbl] = component_sizes.get(lbl, 0) + 1

    large_components = [lbl for lbl in component_labels if component_sizes.get(lbl, 0) >= min_component_size]

    if not large_components:
        return []

    bounds = {label: [image_width, image_height, 0, 0] for label in large_components}
    for y_coord in range(image_height):
        for x_coord in range(image_width):
            lbl = image[y_coord][x_coord]
            if lbl in bounds:
                min_x, min_y, max_x, max_y = bounds[lbl]
                bounds[lbl][0] = min(min_x, x_coord)
                bounds[lbl][1] = min(min_y, y_coord)
                bounds[lbl][2] = max(max_x, x_coord)
                bounds[lbl][3] = max(max_y, y_coord)

    # To store (area, bbox)
    bounding_box_tuples = []
    for label in large_components:
        bbox = bounds[label]
        if not (bbox[0] <= bbox[2] and bbox[1] <= bbox[3]):
            continue

        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height

        bounding_box_tuples.append((area, bbox))

    bounding_box_tuples.sort(key=lambda x: x[1], reverse=True)

    return [bbox for area, bbox in bounding_box_tuples]


def displayGreyscaleImage(image):
    fig, axs = pyplot.subplots(1, 1)
    axs.imshow(image, cmap='gray')
    pyplot.axis('off')
    pyplot.tight_layout()
    pyplot.show()


# Helper method to convert greyscale to rgb
def stack_rgb(pixel_array_r, pixel_array_g, pixel_array_b, image_height, image_width):
    rgb_pixel_array = [
        [[0, 0, 0] for _ in range(image_width)]
        for _ in range(image_height)
    ]

    for y in range(image_height):
        for x in range(image_width):
            # pull each channel value
            r = pixel_array_r[y][x]
            g = pixel_array_g[y][x]
            b = pixel_array_b[y][x]
            # assign the RGB triplet
            rgb_pixel_array[y][x] = [r, g, b]

    return rgb_pixel_array


# This is our code skeleton that performs the road sign detection.
def main(input_path, output_path):
    # This is the default input image, you may want to test more images by add the image file name to the 'image_names' list.
    image_names = ['sign_1']

    for image_name in image_names:
        input_filename = f'./Images/easy/{image_name}.png'
        if TEST_MODE:
            input_filename = input_path
        # we read in the png file, and receive three pixel arrays for red, green and blue components, respectively
        # each pixel array contains 8 bit integer values between 0 and 255 encoding the color values
        (image_width, image_height, px_array_r, px_array_g, px_array_b) = readRGBImageToSeparatePixelArrays(
            input_filename)

        ##################################################################
        ##################################################################
        ##################################################################
        ## convert images to grayscale format
        image = computeRGBToGreyscale(px_array_r, px_array_g, px_array_b, image_width, image_height)

        ## compute images 5_95 percent
        image = scaleTo0And255And5_95Percentile(image, image_width, image_height)
        # displayGreyscaleImage(image) # step 1: display test
        ### Edge Detection (Sobel Filter)###
        image_x = computeVerticalEdgesSobelAbsolute(image, image_width, image_height)
        image_y = computeHorizontalEdgesSobelAbsolute(image, image_width, image_height)

        # compute the image from sobel vertical and horizontal results
        image = computeEdgesSobelAbsolute(image_x, image_y, image_width, image_height)
        # displayGreyscaleImage(image) # step 2: display test

        # apply Standard deviation filter
        image = computeStandardDeviationImage7x7(image, image_width, image_height)
        # displayGreyscaleImage(image) # step 3: display test

        # apply the threshold to images, you can use threshold value as 31.
        image = computeThresholdGE(image, 31, image_width, image_height)
        # displayGreyscaleImage(image) # step 4: display test

        # apply dilation and erosion, number of dilation and erosion are 3 and the kernel_radius is 4
        image = dilation(image, image_width, image_height, kernel_radius=4, num_of_iterations=3)
        image = erosion(image, image_width, image_height, kernel_radius=4, num_of_iterations=3)
        # displayGreyscaleImage(image) # step 5: display test

        # compute the component labels for images
        image, component_labels = computeConnectedComponentLabeling(image, image_width, image_height)
        # displayGreyscaleImage(image) # step 6 display test

        # find the bounding boxs of the images
        ############################################
        ### Bounding box coordinates information ###
        ### bounding_box[0] = min x ###
        ### bounding_box[1] = min y ###
        ### bounding_box[2] = max x ###
        ### bounding_box[3] = max y ###
        ############################################
        bounding_box_list = returnBBoxCoords(image, component_labels, image_width, image_height)
        print('Bounding box location:', bounding_box_list)

        px_array = px_array_r
        # step 7: display test ------------------------------------------------------------------------------- #
        # rgb_image = stack_rgb(px_array_r, px_array_g, px_array_b, image_height, image_width)
        #
        # px_array = rgb_image  # px_array_r for greyscale and rgb_image for rbg final output
        # fig, axs = pyplot.subplots(1, 1)
        # axs.imshow(px_array, aspect='equal')
        #
        # # Loop through all bounding boxes
        # for bounding_box in bounding_box_list:
        #     bbox_min_x = bounding_box[0]
        #     bbox_min_y = bounding_box[1]
        #     bbox_max_x = bounding_box[2]
        #     bbox_max_y = bounding_box[3]
        #
        #     bbox_xy = (bbox_min_x, bbox_min_y)
        #     bbox_width = bbox_max_x - bbox_min_x
        #     bbox_height = bbox_max_y - bbox_min_y
        #
        #     rect = Rectangle(bbox_xy, bbox_width, bbox_height, linewidth=2, edgecolor='r', facecolor='none')
        #     axs.add_patch(rect)
        #
        # pyplot.axis('off')
        # pyplot.tight_layout()
        # ----------------------------------------------------------------------------------------------------- #

        # draw the bounding boxs on the images
        if not TEST_MODE:
            # Saving output image to the above directory
            # pyplot.savefig(default_output_path, bbox_inches='tight', pad_inches=0)

            # Show image with bounding box on the screen
            pyplot.imshow(px_array, cmap='gray', aspect='equal')
            pyplot.show()
        else:
            # Please, DO NOT change this code block!
            pyplot.savefig(output_path, bbox_inches='tight', pad_inches=0)
            # pyplot.imshow(px_array, cmap='gray', aspect='equal')
            # pyplot.show()


if __name__ == "__main__":
    num_of_args = len(sys.argv) - 1
    input_path = None
    output_path = None
    if num_of_args > 0:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        TEST_MODE = True

    main(input_path, output_path)
