import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np

'''
Find_Images(path)
Find all the files of a given type in the directory
----------------------------------------------------
Currently support: png, jpg, jpeg. 
Input: 
    Path: A string storing the path to where the 
    images are stored at. 
Output: 
    files: List of names of the give file. This is 
    useful when the given direcoty contains a large
    amount of files. 
'''


def Find_Images(dir):
    ls = []
    images = []

    for file in os.listdir(dir):
        if file.lower().endswith(".png"):
            path = os.path.join(dir, file)
            img = cv2.imread(path, cv2.IMREAD_COLOR)  # force 3-channel BGR

            if img is None:
                print("Failed to load:", path)
                continue

            # make sure it's uint8
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            ls.append(file)
            images.append(img)

    print("Loaded", len(images), "images")
    return ls, images




'''
Find_Feature(image, num = m)
Based on the method that was selected, choose num visual
feature from each given images. 
----------------------------------------------------
Currently Support:
Input: 
    Image: List of arrays containing the images that
    was rade in. Arrays are 3D for colored images
    and 2D for grayscale images. The list follows
    the order in which the images are taken. 
    num: int object representing the number of feature
    points to be selected form each image, set to 100 
    by default. 
Output:
    Features: List of lists containing feature 
    points selected by the algorithm of choice. 
    Feature points of each image is stored as 
    list of lists, which was then stored in 
    another list. 
'''

def Find_Feature(images):
    """
    images: list of BGR uint8 images (H, W, 3)
    returns: list of [keypoints, descriptors] for each image
    """
    features = []
    orb = cv2.ORB_create(nfeatures=2000)

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, des = orb.detectAndCompute(gray, None)
        features.append([kps, des])

    return features

'''
def Find_Feature(images, nfeatures=3000, use_clahe=True):
    """
    images: list of BGR uint8 images (H, W, 3)
    returns: list of [keypoints, descriptors] for each image

    Improved version:
      - ORB tuned for more robust feature extraction
      - Optional CLAHE contrast enhancement
      - Handles cases where no keypoints/descriptors are found
    """
    features = []

    # ORB tuned for SfM-style matching (more features, slightly lower FAST threshold)
    orb = cv2.ORB_create(
        nfeatures=nfeatures,        # allow more keypoints overall
        scaleFactor=1.2,           # default, good tradeoff
        nlevels=8,                 # multi-scale pyramid
        edgeThreshold=31,
        firstLevel=0,
        WTA_K=2,
        scoreType=cv2.ORB_HARRIS_SCORE,
        patchSize=31,
        fastThreshold=10           # lower than default (20) → more keypoints in low-texture areas
    )

    # Prepare CLAHE once (if enabled)
    clahe = None
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    for img in images:
        # Ensure BGR uint8
        if img is None:
            features.append([[], None])
            continue
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Optional local contrast enhancement to help ORB on dark/low-contrast images
        if clahe is not None:
            gray = clahe.apply(gray)

        # Detect + compute ORB keypoints and descriptors
        kps, des = orb.detectAndCompute(gray, None)

        # In some images (very blurred / textureless), ORB may find nothing
        if kps is None:
            kps = []
        # des can be None if kps is empty; keep that as-is so you can check later

        features.append([kps, des])

    return features
'''

def Find_Match(features, ratio_thresh=0.8):
    """
    features: list of [keypoints, descriptors] for each image
              features[i][0] = list of cv2.KeyPoint
              features[i][1] = np.array of descriptors

    returns: matches_per_pair: list of lists
             matches_per_pair[i] = matches between image i and i+1
             each match is a dict:
                 'img1_idx', 'img2_idx', 'kp1_idx', 'kp2_idx', 'pt1', 'pt2', 'distance'
    """
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches_per_pair = []

    for i in range(len(features) - 1):
        kp1, des1 = features[i]
        kp2, des2 = features[i + 1]

        if des1 is None or des2 is None:
            print(f"Warning: no descriptors in pair {i}-{i+1}")
            matches_per_pair.append([])
            continue

        # KNN matching
        knn = bf.knnMatch(des1, des2, k=2)

        good_matches = []
        for m, n in knn:
            if m.distance < ratio_thresh * n.distance:
                pt1 = kp1[m.queryIdx].pt
                pt2 = kp2[m.trainIdx].pt
                good_matches.append({
                    "img1_idx": i,
                    "img2_idx": i + 1,
                    "kp1_idx": m.queryIdx,
                    "kp2_idx": m.trainIdx,
                    "pt1": pt1,
                    "pt2": pt2,
                    "distance": m.distance,
                })

        print(f"Pair {i}-{i+1}: {len(good_matches)} good matches")
        matches_per_pair.append(good_matches)

    return matches_per_pair

def sample_fmap_nn(fmap, x, y, downscale=4):
    """
    fmap: torch.Tensor, shape (C, Hf, Wf)
    (x, y): coordinates in original image space (float)
    downscale: factor between image and fmap resolution (4 for your encoder)

    returns: torch.Tensor, shape (C,) feature vector
    """
    # image coords -> feature map coords
    u = x / downscale
    v = y / downscale

    # nearest neighbor indices
    j = int(round(u))  # width index
    i = int(round(v))  # height index

    C, Hf, Wf = fmap.shape

    # clamp to valid range
    i = max(0, min(Hf - 1, i))
    j = max(0, min(Wf - 1, j))

    # fmap: (C, Hf, Wf)
    return fmap[:, i, j]  # (C,)


