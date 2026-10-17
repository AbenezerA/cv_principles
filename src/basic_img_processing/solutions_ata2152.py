from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import src.basic_img_processing.utils as utils

# --------------------------------------------------------------------------
# Academic Honesty Policy
# --------------------------------------------------------------------------

# The below credentials are equivalent to signing the academic honesty policy
STUDENT_NAME = "Abenezer Amanuel"  # TODO: Fill in your name
STUDENT_UNI = "ata2152"  # TODO: Fill in your UNI


def sign_academic_honesty_policy():
    assert (
        STUDENT_NAME is not None and STUDENT_UNI is not None
    ), "Please fill in your STUDENT_NAME and STUDENT_UNI at the top of solutions_UNI.py"
    print(
        f"I, {STUDENT_NAME} ({STUDENT_UNI}), certify that I have read and agree to the"
        " Code of Academic Integry."
    )


# --------------------------------------------------------------------------
# Walkthrough 1: Image processing
# --------------------------------------------------------------------------
def walkthrough1a():
    """
    Image processing: convolution, Gaussian smoothing

    Image credit: http://commons.wikimedia.org/wiki/File:Beautiful-pink-flower_-_West_Virginia_-_ForestWander.jpg
    """
    # Load the image
    img = utils.imread(utils.get_data_path("flower.png"))

    # Convert the image to grayscale
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Define the sigma values
    sigma = [6, 12, 24]

    # Define the kernel sizes
    k = [int(np.ceil(2 * np.pi * s)) // 2 * 2 + 1 for s in sigma]

    # Create a figure with 2 rows and 2 columns of subplots
    fig, axs = plt.subplots(2, 2)

    # Display the original image
    axs[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[0, 0].axis("off")
    axs[0, 0].set_title("Original")

    # Loop through the sigma values and apply Gaussian blur
    for i in range(len(sigma)):
        # Generate a Gaussian kernel
        h = cv2.GaussianBlur(img_gray, (k[i], k[i]), sigma[i])

        # Display the blurred image
        axs[(i + 1) // 2, (i + 1) % 2].imshow(h, cmap="gray")
        axs[(i + 1) // 2, (i + 1) % 2].axis("off")
        axs[(i + 1) // 2, (i + 1) % 2].set_title(f"sigma = {sigma[i]}")

    # Set the plot layout and save the figure
    fig.tight_layout()
    plt.savefig(utils.get_result_path("w1a_blur-flowers.png"))

    # Show result plot
    plt.show()


def walkthrough1b():
    """
    Edge detection

    Image credit: CAVE Lab
    """
    # Load the image
    img = utils.imread(utils.get_data_path("hello.png"))

    # Display the color image
    fig, axs = plt.subplots(2, 2, figsize=(8, 8))
    axs[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[0, 0].axis("off")
    axs[0, 0].set_title("Color Image")

    # Convert the image to grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    axs[0, 1].imshow(gray_img, cmap="gray")
    axs[0, 1].axis("off")
    axs[0, 1].set_title("Grayscale Image")

    # Sobel edge detection
    thresh = 0.05 * np.max(gray_img)
    edge_img = cv2.Sobel(gray_img, cv2.CV_64F, 1, 1, ksize=3)
    edge_img[edge_img < thresh] = 0
    edge_img[edge_img >= thresh] = 255
    edge_img = edge_img.astype(np.uint8)
    axs[1, 0].imshow(edge_img, cmap="gray")
    axs[1, 0].axis("off")
    axs[1, 0].set_title("Sobel Edge Detection")

    # Canny edge detection
    thresh1 = 0.05 * np.max(gray_img)
    thresh2 = 0.1 * np.max(gray_img)
    edge_img = cv2.Canny(gray_img, thresh1, thresh2)
    axs[1, 1].imshow(edge_img, cmap="gray")
    axs[1, 1].axis("off")
    axs[1, 1].set_title("Canny Edge Detection")

    # Save the resulting image
    plt.savefig(utils.get_result_path("w1b_hello-edges.png"))

    # Show result plot
    plt.show()


# --------------------------------------------------------------------------
# Challenge 1: Line Detection
# --------------------------------------------------------------------------
def find_edge_pixels(img: np.ndarray) -> np.ndarray:
    """
    Use the Canny edge detection function from OpenCV

    Args:
        img (np.ndarray): The input image.

    Returns:
        np.ndarray: The edge image returned by Canny.
    """
    thresh1 = 0.25 * np.max(img)
    thresh2 = 0.6 * np.max(img)
    edge_img = cv2.Canny(img, thresh1, thresh2)
    return edge_img


def generate_hough_accumulator(edge_img: np.ndarray) -> np.ndarray:
    """
    Generate the Hough accumulator for the edge image.

    Args:
        edge_img (np.ndarray): The edge image resultant from Canny edge detection.

    Returns:
        np.ndarray: The Hough accumulator (scaled from 0 to 255).
    """
    rows, cols = edge_img.shape
    rho_max = int(np.round(np.sqrt(rows**2 + cols**2)))  # rho_max = diagonal of image

    rho_range = np.arange(0, 2 * rho_max)                # rho range: [0, 2 * diagonal)
    theta_range = np.linspace(0, np.pi, 400)             # theta range: random samples between [0, pi)

    accumulator = np.zeros((len(rho_range), len(theta_range)))  
    for y in range(rows):
        for x in range(cols):
            if edge_img[y][x] > 0:
                for theta_idx in range(len(theta_range)):
                    theta = theta_range[theta_idx]
                    rho = y * np.cos(theta) - x * np.sin(theta)
                    rho_index = int(rho) + rho_max              # Shift rho to account for negative vals
                    accumulator[rho_index][theta_idx] += 1

    return accumulator.astype(np.uint8)


def line_finder(orig_img: np.ndarray, hough_img: np.ndarray) -> np.ndarray:
    """
    Find the lines in the original image using the Hough accumulator.

    Args:
        orig_img (np.ndarray): The original image to find lines in.
        hough_img (np.ndarray): The Hough accumulator.

    Returns:
        np.ndarray: The original image overlaid with lines.
    """
    rows, cols = hough_img.shape
    half_accumulator_rows = rows // 2
    theta_range = np.linspace(0, np.pi, 400)

    # Applying non-maximum Suppression using a 40x10 window (and a threshold) to find peaks in the accumulator
    half_window_rho = 20   
    half_window_theta = 5    # Smaller window size in direction of theta prevents multiple "neighboring" line detections
    threshold = 35 
    peaks = np.zeros_like(hough_img)
    for i in range(half_window_rho, rows - half_window_rho):
        for j in range(half_window_theta, cols - half_window_theta):
            window = hough_img[i - half_window_rho: i + half_window_rho + 1, j - half_window_theta: j + half_window_theta + 1]
            center_val = hough_img[i][j]
            if center_val == np.max(window) and center_val > threshold:
                peaks[i][j] = center_val

    for rho_idx in range(rows):
        for theta_idx in range(cols):
            val = peaks[rho_idx][theta_idx]
            if val > 0:
                theta = theta_range[theta_idx]
                rho = rho_idx - half_accumulator_rows   # Shifting back rho values
                y1 = int(rho / np.cos(theta))
                y2 = int((rho + (rows) * np.sin(theta)) / np.cos(theta))
                cv2.line(orig_img, (0, y1), (rows, y2), (255,0,0), 1)

    return orig_img


# --------------------------------------------------------------------------
# Challenge 2: Coin Counting
# --------------------------------------------------------------------------
def generate_coin_hough_accumulator_2b(
    orig_img: np.ndarray,
    coins_info: Dict[int, Dict[str, Any]],
    radius_range: int = 0,
) -> Dict[Tuple[int, int, int], int]:
    """
    Generate the Circle Hough accumulators for coin detection

    Args:
        orig_img (np.ndarray): The original image to find coins in.
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        radius_range (int, optional): The range of radius to search for. Defaults to 0.

    Returns:
        Dict[Tuple[int, int, int], int]: The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.
    """
    max_val = np.max(orig_img)
    thresh1 = 0.5 * max_val
    thresh2 = 0.8 * max_val
    edge_img = cv2.Canny(orig_img, thresh1, thresh2)
    edge_indices = np.argwhere(edge_img > 0)

    rows, cols = edge_img.shape
    radii = list(coins_info.keys())
    # print("radii:", radii)

    phi_range = np.linspace(0, 2*np.pi, 180) 
    accumulator = {}
    for y, x in edge_indices:
        for r in radii:
            for phi in phi_range:
                a = int(x - r * np.cos(phi))
                b = int(y - r * np.sin(phi))
                if 0 <= a < cols and 0 <= b < rows:
                    accumulator[(a, b, r)] = 1 + accumulator.get((a, b, r), 0)

    return accumulator


def coin_finder_2b(
    coin_hough: Dict[Tuple[int, int, int], int]
) -> List[Tuple[int, int, int, int]]:
    """
    Find the coins using the Circle Hough accumulator.

    Args:
        coin_hough (Dict[Tuple[int, int, int], int]): The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.

    Returns:
        List[Tuple[int, int, int, int]]: Information of the detected coins -- a list of (x, y, r, votes).
    """
    detected_coins = []
    rows, cols = 1552, 2080
    radii = [81, 98, 111]

    accumulator_r0 = np.zeros((rows, cols))
    accumulator_r1 = np.zeros((rows, cols))
    accumulator_r2 = np.zeros((rows, cols))
    
    for (a, b, r), votes in coin_hough.items():
        if r == radii[0]:
            accumulator_r0[b][a] = votes
        elif r == radii[1]:
            accumulator_r1[b][a] = votes
        elif r == radii[2]:
            accumulator_r2[b][a] = votes

    half_window = 10
    threshold = np.mean([np.max(accumulator_r0), np.max(accumulator_r1), np.max(accumulator_r2)]) * 0.5
    for i in range(half_window, rows - half_window):
        for j in range(half_window, cols - half_window):
            window = accumulator_r0[i - half_window: i + half_window + 1, j - half_window: j + half_window + 1]
            center_val = accumulator_r0[i][j]
            if center_val == np.max(window) and center_val > threshold:
                detected_coins.append((j, i, radii[0], center_val))
                break

            window = accumulator_r1[i - half_window: i + half_window + 1, j - half_window: j + half_window + 1]
            center_val = accumulator_r1[i][j]
            if center_val == np.max(window) and center_val > threshold:
                detected_coins.append((j, i, radii[1], center_val))
                break

            window = accumulator_r2[i - half_window: i + half_window + 1, j - half_window: j + half_window + 1]
            center_val = accumulator_r2[i][j]
            if center_val == np.max(window) and center_val > threshold:
                detected_coins.append((j, i, radii[2], center_val))
                break
        
    return detected_coins


def get_total_value_2b(
    coins_info: Dict[int, Dict[str, Any]],
    detected_coins: List[Tuple[int, int, int, int]],
    radius_range: int = 10,
) -> float:
    """
    Find the total value of all the detected coins

    Args:
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        detected_coins (List[Tuple[int, int, int, int]]): Information of the detected coins -- a
            list of (x, y, r, votes).
        radius_range (int, optional): The range of radius to search for. Defaults to 10.

    Returns:
        float: The total value in USD.
    """
    total_value = 0
    for coin in detected_coins:
        total_value += coins_info[coin[2]]["value"] * 0.01

    return round(total_value, 2)


def generate_coin_hough_accumulator_2c(
    orig_img: np.ndarray,
    coins_info: Dict[int, Dict[str, Any]],
    radius_range: int = 0,
) -> Dict[Tuple[int, int, int], int]:
    """
    Generate the Circle Hough accumulators for coin detection

    Args:
        orig_img (np.ndarray): The original image to find coins in.
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        radius_range (int, optional): The range of radius to search for. Defaults to 0.

    Returns:
        Dict[Tuple[int, int, int], int]: The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.
    """
    return generate_coin_hough_accumulator_2b(orig_img, coins_info, radius_range)


def coin_finder_2c(
    coin_hough: Dict[Tuple[int, int, int], int]
) -> List[Tuple[int, int, int, int]]:
    """
    Find the coins using the Circle Hough accumulator.

    Args:
        coin_hough (Dict[Tuple[int, int, int], int]): The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.

    Returns:
        List[Tuple[int, int, int, int]]: Information of the detected coins -- a list of (x, y, r, votes).
    """
    return coin_finder_2b(coin_hough)


def get_total_value_2c(
    coins_info: Dict[int, Dict[str, Any]],
    detected_coins: List[Tuple[int, int, int, int]],
    radius_range: int = 10,
) -> float:
    """
    Find the total value of all the detected coins

    Args:
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        detected_coins (List[Tuple[int, int, int, int]]): Information of the detected coins -- a
            list of (x, y, r, votes).
        radius_range (int, optional): The range of radius to search for. Defaults to 10.

    Returns:
        float: The total value in USD.
    """
    return get_total_value_2b(coins_info, detected_coins, radius_range)


def generate_coin_hough_accumulator_2d(
    orig_img: np.ndarray,
    coins_info: Dict[int, Dict[str, Any]],
    radius_range: int = 0,
) -> Dict[Tuple[int, int, int], int]:
    """
    Generate the Circle Hough accumulators for coin detection

    Args:
        orig_img (np.ndarray): The original image to find coins in.
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        radius_range (int, optional): The range of radius to search for. Defaults to 0.

    Returns:
        Dict[Tuple[int, int, int], int]: The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.
    """
    gray_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
    # Apply gaussian blur to smooth out text and barcode to prevent erroneous edge detection
    blurred_img = cv2.GaussianBlur(gray_img, (7, 7), 4)

    _, binary_img = cv2.threshold(blurred_img, 100, 255, cv2.THRESH_BINARY_INV)

    # Apply opening and closing (i.e. dilation + erosion) to remove unwanted text and barcode
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    opened_img = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    closed_img = cv2.morphologyEx(opened_img, cv2.MORPH_CLOSE, kernel)

    max_val = np.max(closed_img)
    thresh1 = 0.5 * max_val
    thresh2 = 0.7 * max_val
    edge_img = cv2.Canny(closed_img, thresh1, thresh2)
    
    edge_indices = np.argwhere(edge_img > 0)

    rows, cols = edge_img.shape
    radii = list(coins_info.keys())

    phi_range = np.linspace(0, 2*np.pi, 180) 
    accumulator = {}
    for y, x in edge_indices:
        for r in radii:
            for phi in phi_range:
                a = int(x - r * np.cos(phi))
                b = int(y - r * np.sin(phi))
                if 0 <= a < cols and 0 <= b < rows:
                    accumulator[(a, b, r)] = 1 + accumulator.get((a, b, r), 0)

    return accumulator


def coin_finder_2d(
    coin_hough: Dict[Tuple[int, int, int], int]
) -> List[Tuple[int, int, int, int]]:
    """
    Find the coins using the Circle Hough accumulator.

    Args:
        coin_hough (Dict[Tuple[int, int, int], int]): The Circle Hough accumulator. A dictionary mapping the
            (centroid_x, centroid_y, radius) to the number of votes.

    Returns:
        List[Tuple[int, int, int, int]]: Information of the detected coins -- a list of (x, y, r, votes).
    """
    return coin_finder_2b(coin_hough)


def get_total_value_2d(
    coins_info: Dict[int, Dict[str, Any]],
    detected_coins: List[Tuple[int, int, int, int]],
    radius_range: int = 10,
) -> float:
    """
    Find the total value of all the detected coins

    Args:
        coins_info (Dict[int, Dict[str, Any]]): The dictionary containing the information
            of coins.
        detected_coins (List[Tuple[int, int, int, int]]): Information of the detected coins -- a
            list of (x, y, r, votes).
        radius_range (int, optional): The range of radius to search for. Defaults to 10.

    Returns:
        float: The total value in USD.
    """
    return get_total_value_2b(coins_info, detected_coins, radius_range)
