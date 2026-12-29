# If any of packages fail to import, it is like that you have not correctly
# installed the course anaconda environment.
import argparse
from typing import Callable, List, Tuple

import cv2
import numpy as np
import processors_impl as processors
import utils


def run(fns: List[Tuple[str, Callable]]):
    """
    Usage:
    python run.py -h                               : show help and list all the registered functions
    python run.py --run_fn prologue                : execute a specific function
    python run.py --run_fn prologue get_edge       : execute a set of specific functions
    python run.py --run_all                        : execute all the registered functions
    """
    np.set_printoptions(precision=4, suppress=True)

    for fn_name, fn_callable in fns:
        utils.print_banner(fn_name)
        fn_callable()
        utils.print_banner()
        print()


# ===========================================================================
# Prologue: Image processing
# ===========================================================================
def prologue():
    processors.prologue_a()   # Convolution and Gaussian Smoothing
    processors.prologue_b()   # Line Detection


# ===========================================================================
# Line Detection
# Image credit: CLEVR dataset (https://cs.stanford.edu/people/jcjohns/clevr/)
# ===========================================================================
def get_edge():
    img_list = ["clevr_1", "clevr_2", "clevr_3", "clevr_4", "clevr_5"]
    for i in range(len(img_list)):
        img = utils.imread(
            utils.get_data_path(f"{img_list[i]}.png"), cv2.IMREAD_GRAYSCALE
        )
        edge_img = processors.find_edge_pixels(img)

        utils.imwrite(utils.get_result_path(f"edge-{img_list[i]}.png"), edge_img)
        utils.imshow(edge_img)


def get_accumulator():
    img_list = ["clevr_1", "clevr_2", "clevr_3", "clevr_4", "clevr_5"]
    for i in range(len(img_list)):
        img = utils.imread(
            utils.get_result_path(f"edge-{img_list[i]}.png"), cv2.IMREAD_GRAYSCALE
        )
        hough_accumulator = processors.generate_hough_accumulator(img)

        # Save the hough accumulator array as an image to visualize.
        utils.imwrite(
            utils.get_result_path(f"accumulator-{img_list[i]}.png"),
            hough_accumulator,
        )
        utils.imshow(hough_accumulator)


def get_lines():
    img_list = ["clevr_1", "clevr_2", "clevr_3", "clevr_4", "clevr_5"]
    for i in range(len(img_list)):
        orig_img = utils.imread(utils.get_data_path(f"{img_list[i]}.png"))
        hough_img = utils.imread(
            utils.get_result_path(f"accumulator-{img_list[i]}.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        line_img = processors.line_finder(orig_img, hough_img)

        utils.imwrite(utils.get_result_path(f"line-{img_list[i]}.png"), line_img)
        utils.imshow(line_img)


# ===========================================================================
# Coin Counting and Detection
# ===========================================================================
def get_radii():
    # Get the radii of coins in coins_1.png for use as a baseline for the rest 
    # of the coin counting methods, and print them to stdout.
    utils.get_baseline_radii(debug=True)


def detect_coins_2():
    # Get baseline radii
    coins_info = utils.get_baseline_radii(debug=False)

    # Generate circle Hough Transform accumulator
    img_name = "coins_2"
    img = utils.imread(utils.get_data_path(f"{img_name}.png"))
    coin_hough = processors.generate_coin_hough_accumulator(img, coins_info)

    # Detect coins from the Hough accumulator
    detected_coins = processors.find_coins(coin_hough)

    # Annotate the detected coins using different colors
    coin_img = utils.annotate_coins(img, detected_coins, coins_info, radius_range=10)

    # Calculate the total monetary value of the detected coins
    total_value = processors.get_coin_value(coins_info, detected_coins)
    print(f"Total value detected: ${total_value}")
    print(f"Actual total value: $2.05")

    # Save the circle image
    utils.imwrite(utils.get_result_path(f"detected-{img_name}.png"), coin_img)

    # Display the image
    utils.imshow(coin_img)


def detect_coins_3():
    # Get baseline radii
    coins_info = utils.get_baseline_radii(debug=False)

    # Circle Hough Transform
    img_name = "coins_3"
    img = utils.imread(utils.get_data_path(f"{img_name}.png"))
    coin_hough = processors.generate_coin_hough_accumulator(img, coins_info)
    detected_coins = processors.find_coins(coin_hough)
    coin_img = utils.annotate_coins(img, detected_coins, coins_info, radius_range=10)
    total_value = processors.get_coin_value(coins_info, detected_coins, radius_range=10)
    print(f"Total value detected: ${total_value}")
    print(f"Actual total value: $2.9")

    # Save the circle image
    utils.imwrite(utils.get_result_path(f"detected-{img_name}.png"), coin_img)

    # Display the image
    utils.imshow(coin_img)


def detect_coins_4():
    # Get baseline radii
    coins_info = utils.get_baseline_radii(debug=False)

    # Circle Hough Transform
    img_name = "coins_4"
    img = utils.imread(utils.get_data_path(f"{img_name}.png"))
    coin_hough = processors.generate_coin_hough_accumulator_coins_4(img, coins_info)
    detected_coins = processors.find_coins(coin_hough)
    coin_img = utils.annotate_coins(img, detected_coins, coins_info, radius_range=10)
    total_value = processors.get_coin_value(coins_info, detected_coins, radius_range=10)
    print(f"Total value detected: ${total_value}")
    print(f"Actual total value: $2.9")

    # Save the circle image
    utils.imwrite(utils.get_result_path(f"detected-{img_name}.png"), coin_img)

    # Display the image
    utils.imshow(coin_img)


if __name__ == "__main__":
    REGISTRY = {
        "prologue": prologue,
        "get_edge": get_edge,
        "get_accumulator": get_accumulator,
        "get_lines": get_lines,
        "get_radii": get_radii,
        "detect_coins_2": detect_coins_2,
        "detect_coins_3": detect_coins_3,
        "detect_coins_4": detect_coins_4,
    }

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run_fn",
        type=str,
        nargs="+",
        choices=list(REGISTRY.keys()),
        help=f"The name of the functions that you would like to execute. Allowed values: {', '.join(REGISTRY)}",
        metavar="",
    )
    parser.add_argument(
        "--run_all",
        action="store_true",
        help="Shortcut to run all functions. Equivalent to '--run_fn {list of all functions}'.",
    )
    args = parser.parse_args()
    assert (
        args.run_fn is not None or args.run_all is True
    ), "Script expects arguments! See `python run.py -h` for help."

    if args.run_all:
        fns = list(REGISTRY.items())
    else:
        fns = [(fn_name, REGISTRY[fn_name]) for fn_name in args.run_fn]

    run(fns)
