#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python Calibration Tool
- Supports Intrinsic calibration (folder of images → Calib_Intrinsics.ini)
- Supports Extrinsic calibration (two folders: each contains Calib_Intrinsics.ini + stereo image pairs)

Requirements:
    pip install opencv-python numpy

This tool will:
1. Ask user: Intrinsic or Extrinsic calibration
2. Intrinsic: open folder → read all images → calibrate → write Calib_Intrinsics.ini
3. Extrinsic: choose Folder1 (cam1), Folder2 (cam2) → read intrinsics from .ini → load image1_x / image2_x → stereoCalibrate → save Calib_Extrinsics.ini
"""

import cv2
import numpy as np
import os
import configparser
from tkinter import Tk, filedialog

# Chessboard settings
# adjust if needed
pattern_size = (7, 10)

# ----------------------- Utility Functions -----------------------


def select_folder(title="Select folder"):
    root = Tk()
    root.withdraw()
    folder = filedialog.askdirectory(title=title)
    return folder


def write_intrinsic_ini(path, cameraMatrix, distCoeffs):
    config = configparser.ConfigParser()

    config["distortion"] = {
        "K1": distCoeffs[0][0],
        "K2": distCoeffs[0][1],
        "K3": distCoeffs[0][4] if len(distCoeffs[0]) > 4 else 0,
        "K4": 0,
        "K5": 0,
        "K6": 0,
        "P1": distCoeffs[0][2],
        "P2": distCoeffs[0][3],
    }

    config["intrinsic"] = {
        "Cx": cameraMatrix[0][2],
        "Cy": cameraMatrix[1][2],
        "Fx": cameraMatrix[0][0],
        "Fy": cameraMatrix[1][1],
    }

    with open(path, "w") as f:
        config.write(f)


def load_intrinsic_ini(path):
    config = configparser.ConfigParser()
    config.read(path)

    K = np.eye(3, dtype=np.float64)
    K[0, 0] = float(config["intrinsic"]["Fx"])
    K[1, 1] = float(config["intrinsic"]["Fy"])
    K[0, 2] = float(config["intrinsic"]["Cx"])
    K[1, 2] = float(config["intrinsic"]["Cy"])

    D = np.zeros((1, 5), dtype=np.float64)
    D[0, 0] = float(config["distortion"]["K1"])
    D[0, 1] = float(config["distortion"]["K2"])
    D[0, 2] = float(config["distortion"]["P1"])
    D[0, 3] = float(config["distortion"]["P2"])
    D[0, 4] = float(config["distortion"]["K3"])

    return K, D


def write_extrinsic_ini(path, R, T, K1, D1, K2, D2):
    config = configparser.ConfigParser()

    config["R_Stereo"] = {
        "R1": R[0, 0],
        "R2": R[0, 1],
        "R3": R[0, 2],
        "R4": R[1, 0],
        "R5": R[1, 1],
        "R6": R[1, 2],
        "R7": R[2, 0],
        "R8": R[2, 1],
        "R9": R[2, 2],
    }

    config["T_Stereo"] = {
        "T1": T[0][0],
        "T2": T[1][0],
        "T3": T[2][0],
    }

    config["distortion1"] = {
        "K1": D1[0][0],
        "K2": D1[0][1],
        "K3": D1[0][4],
        "K4": 0,
        "K5": 0,
        "K6": 0,
        "P1": D1[0][2],
        "P2": D1[0][3],
    }
    config["distortion2"] = {
        "K1": D2[0][0],
        "K2": D2[0][1],
        "K3": D2[0][4],
        "K4": 0,
        "K5": 0,
        "K6": 0,
        "P1": D2[0][2],
        "P2": D2[0][3],
    }

    config["intrinsic1"] = {
        "Cx": K1[0][2],
        "Cy": K1[1][2],
        "Fx": K1[0][0],
        "Fy": K1[1][1],
    }
    config["intrinsic2"] = {
        "Cx": K2[0][2],
        "Cy": K2[1][2],
        "Fx": K2[0][0],
        "Fy": K2[1][1],
    }

    with open(path, "w") as f:
        config.write(f)


# ----------------------- Intrinsic Calibration -----------------------


def intrinsic_calibration():
    folder = select_folder("Select folder containing calibration images")
    if not folder:
        print("No folder selected.")
        return
    images = []
    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".png", ".bmp")):
            images.append(os.path.join(folder, f))

    if len(images) == 0:
        print("No images found.")
        return
    print("images found")
    square_size = 1.0

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []
    imgpoints = []

    for img_path in images:
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria=(
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001,
                ),
            )
            imgpoints.append(corners2)

    ret, K, D, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    ini_path = os.path.join(folder, "Calib_Intrinsics.ini")
    write_intrinsic_ini(ini_path, K, D)

    print("Intrinsic calibration saved to", ini_path)


# ----------------------- Extrinsic Calibration -----------------------


def extrinsic_calibration():
    folder1 = select_folder("Select Camera1 folder (must contain Calib_Intrinsics.ini)")
    folder2 = select_folder("Select Camera2 folder (must contain Calib_Intrinsics.ini)")
    folder3 = select_folder("Select Extrinsic folder")
    intr1_path = os.path.join(folder1, "Calib_Intrinsics.ini")
    intr2_path = os.path.join(folder2, "Calib_Intrinsics.ini")

    K1, D1 = load_intrinsic_ini(intr1_path)
    K2, D2 = load_intrinsic_ini(intr2_path)

    # Load stereo image pairs
    images1 = sorted([f for f in os.listdir(folder3) if f.startswith("image1_")])
    images2 = sorted([f for f in os.listdir(folder3) if f.startswith("image2_")])

    assert len(images1) == len(images2), "Image count mismatch between cam1 and cam2"
    if len(images1) == 0:
        print("No images found.")
        return
    print("images found")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    square_size = 1.0
    objpoints = []
    imgpoints1 = []
    imgpoints2 = []

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    for f1, f2 in zip(images1, images2):
        img1 = cv2.imread(os.path.join(folder3, f1))
        img2 = cv2.imread(os.path.join(folder3, f2))

        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        ret1, c1 = cv2.findChessboardCorners(gray1, pattern_size)
        ret2, c2 = cv2.findChessboardCorners(gray2, pattern_size)

        cv2.drawChessboardCorners(img1, pattern_size, c1, ret1)
        cv2.imshow("corners1", img1)
        cv2.drawChessboardCorners(img2, pattern_size, c2, ret2)
        cv2.imshow("corners2", img2)
        cv2.waitKey(1)

        if ret1 and ret2:
            c1 = cv2.cornerSubPix(gray1, c1, (11, 11), (-1, -1), criteria)
            c2 = cv2.cornerSubPix(gray2, c2, (11, 11), (-1, -1), criteria)
            objpoints.append(objp.copy())
            imgpoints1.append(c1)
            imgpoints2.append(c2)

    # Check per-image corner quality using single-camera calibration reprojection error
    print("\nChecking individual image reprojection errors...")

    ret1_cam, K1_tmp, D1_tmp, rvecs1, tvecs1 = cv2.calibrateCamera(
        objpoints,
        imgpoints1,
        gray1.shape[::-1],
        K1,
        D1,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    ret2_cam, K2_tmp, D2_tmp, rvecs2, tvecs2 = cv2.calibrateCamera(
        objpoints,
        imgpoints2,
        gray2.shape[::-1],
        K2,
        D2,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    print(images1)
    for i in range(len(objpoints)):
        # Left cam error
        reprojected1, _ = cv2.projectPoints(objpoints[i], rvecs1[i], tvecs1[i], K1, D1)
        err1 = cv2.norm(imgpoints1[i], reprojected1, cv2.NORM_L2) / len(reprojected1)

        # Right cam error
        reprojected2, _ = cv2.projectPoints(objpoints[i], rvecs2[i], tvecs2[i], K2, D2)
        err2 = cv2.norm(imgpoints2[i], reprojected2, cv2.NORM_L2) / len(reprojected2)

        print(
            f"Image {i:02d} — Left Error: {err1:.4f} px  |  Right Error: {err2:.4f} px"
        )

    input()

    # Stereo calibration
    flags = 0
    flags |= cv2.CALIB_FIX_INTRINSIC
    flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    flags |= cv2.CALIB_FIX_K1
    flags |= cv2.CALIB_FIX_K2
    flags |= cv2.CALIB_FIX_K3
    flags |= cv2.CALIB_FIX_K4
    flags |= cv2.CALIB_FIX_K5
    flags |= cv2.CALIB_FIX_K6
    retval, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints1,
        imgpoints2,
        K1,
        D1,
        K2,
        D2,
        gray1.shape[::-1],
        flags=flags,
    )
    print("retval : ", retval)

    # Save
    out_path = os.path.join(folder3, "Calib_Extrinsics.ini")
    write_extrinsic_ini(out_path, R, T, K1, D1, K2, D2)

    print("Extrinsic calibration saved to", out_path)


# ----------------------- Main -----------------------
if __name__ == "__main__":
    print("Select Calibration Mode:")
    print("1. Intrinsic Calibration")
    print("2. Extrinsic Calibration")

    mode = input("Enter 1 or 2: ")

    if mode == "1":
        intrinsic_calibration()
    elif mode == "2":
        extrinsic_calibration()
    else:
        print("Invalid selection.")
