import cv2


def preprocess_board(image):

    if image is None:
        raise ValueError("Input image is empty")

    if len(image.shape) == 2:
        gray = image.copy()

    elif image.shape[2] == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    elif image.shape[2] == 4:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2GRAY
        )

    else:
        raise ValueError("Unsupported image format")

    # Histogram Equalization
    equalized = cv2.equalizeHist(gray)

    # Gaussian Smoothing
    smoothed = cv2.GaussianBlur(
        equalized,
        (3, 3),
        0
    )

    # Convert grayscale to 3 channels
    model_input = cv2.cvtColor(
        smoothed,
        cv2.COLOR_GRAY2BGR
    )

    return {
        "gray": gray,
        "equalized": equalized,
        "processed": smoothed,
        "model_input": model_input
    }