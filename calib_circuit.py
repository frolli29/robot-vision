"""Calibration interactive de l'homographie d'un discorectangle."""

import argparse
import configparser
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np


SEGMENT_LENGTH_M = 5.27
RADIUS_M = 1.53

Frame = Tuple[int, np.ndarray]
Source = Union[int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcule et sauvegarde l'homographie plan discorectangle -> image."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Index de camera USB (ex. 0) ou chemin d'une video. Defaut : 0.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Nombre d'images a afficher. Defaut : 5.",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=30,
        help="Intervalle en images pour une camera ou une video de longueur inconnue. Defaut : 30.",
    )
    parser.add_argument(
        "--output",
        default="calib_circuit.ini",
        help="Fichier INI de destination. Defaut : calib_circuit.ini.",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples doit etre au moins 1.")
    if args.frame_skip < 1:
        parser.error("--frame-skip doit etre au moins 1.")
    return args


def parse_source(source: str) -> Source:
    try:
        return int(source)
    except ValueError:
        return source


def sample_frames(source: Source, num_samples: int, frame_skip: int) -> List[Frame]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source video : {source}")

    frames: List[Frame] = []
    try:
        total_frames = 0 if isinstance(source, int) else int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            indices = np.unique(
                np.linspace(0, total_frames - 1, num_samples, dtype=int)
            )
            selected = {int(index) for index in indices}
            last_index = max(selected)
            current_index = 0
            while current_index <= last_index:
                ok, frame = capture.read()
                if not ok:
                    break
                if current_index in selected:
                    frames.append((current_index, frame))
                current_index += 1
        else:
            current_index = 0
            next_sample = 0
            while len(frames) < num_samples:
                ok, frame = capture.read()
                if not ok:
                    break
                if current_index >= next_sample:
                    frames.append((current_index, frame))
                    next_sample = current_index + frame_skip
                current_index += 1
    finally:
        capture.release()

    if not frames:
        raise RuntimeError("Aucune image n'a pu etre lue dans la source video.")
    return frames


def world_points(segment_length: float, radius: float) -> np.ndarray:
    return np.array(
        [
            [0.0, 2.0 * radius],
            [segment_length, 2.0 * radius],
            [segment_length, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )


def discorectangle_points(segment_length: float, radius: float, samples: int = 50) -> np.ndarray:
    samples = max(2, samples)

    top = np.column_stack(
        (np.linspace(0.0, segment_length, samples), np.full(samples, 2.0 * radius))
    )

    right_angles = np.linspace(np.pi / 2.0, -np.pi / 2.0, samples)
    right = np.column_stack(
        (
            segment_length + radius * np.cos(right_angles),
            radius + radius * np.sin(right_angles),
        )
    )

    bottom = np.column_stack(
        (np.linspace(segment_length, 0.0, samples), np.zeros(samples))
    )

    left_angles = np.linspace(-np.pi / 2.0, -3.0 * np.pi / 2.0, samples)
    left = np.column_stack(
        (
            radius * np.cos(left_angles),
            radius + radius * np.sin(left_angles),
        )
    )

    return np.vstack((top, right, bottom, left)).astype(np.float32)


def compute_homography(plan_points: np.ndarray, image_points: np.ndarray) -> np.ndarray:
    if len(plan_points) != 4 or len(image_points) != 4:
        raise ValueError("Quatre correspondances sont necessaires.")
    homography, _ = cv2.findHomography(plan_points, image_points, 0)
    if (
        homography is None
        or not np.all(np.isfinite(homography))
        or abs(np.linalg.det(homography)) < 1e-12
    ):
        raise RuntimeError("Le calcul de l'homographie a echoue. Verifiez les points clicks.")
    return homography


def project_discorectangle(
    homography: np.ndarray, segment_length: float, radius: float
) -> np.ndarray:
    curve = discorectangle_points(segment_length, radius)
    projected = cv2.perspectiveTransform(curve.reshape(1, -1, 2), homography)
    return projected.reshape(-1, 2)


def write_calibration(
    path: Path,
    homography: np.ndarray,
    source: Source,
    frame_index: int,
    image_index: int,
    segment_length: float,
    radius: float,
) -> None:
    config = configparser.ConfigParser()
    config["calibration"] = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(source),
        "frame_index": str(frame_index),
        "image_index": str(image_index),
        "segment_length": str(segment_length),
        "radius": str(radius),
        "convention": "H plan vers image ; utiliser l'inverse pour image vers plan",
    }
    config["homography"] = {
        f"h{row + 1}{column + 1}": format(homography[row, column], ".17g")
        for row in range(3)
        for column in range(3)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        config.write(stream)


class CalibrationApp:
    def __init__(
        self,
        frames: List[Frame],
        plan_points: np.ndarray,
        segment_length: float,
        radius: float,
        source: Source,
        output: Path,
    ) -> None:
        self.frames = frames
        self.plan_points = plan_points
        self.segment_length = segment_length
        self.radius = radius
        self.source = source
        self.output = output
        self.index = 0
        self.points: List[Tuple[int, int]] = []
        self.dragged_point = -1
        self.homography = None
        self.homography_frame = None
        self.projected_curve = None
        self.message = ""
        self.window_name = "Calibration du circuit"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragged_point = -1
            for index, (point_x, point_y) in enumerate(self.points):
                if (x - point_x) ** 2 + (y - point_y) ** 2 <= 144:
                    self.dragged_point = index
                    break
            if self.dragged_point >= 0:
                return
            if len(self.points) < 4:
                self.points.append((x, y))
                if len(self.points) == 4:
                    self.compute()
            return

        if event == cv2.EVENT_MOUSEMOVE and self.dragged_point >= 0:
            self.points[self.dragged_point] = (x, y)
            return

        if event == cv2.EVENT_LBUTTONUP and self.dragged_point >= 0:
            self.dragged_point = -1
            if len(self.points) == 4:
                self.compute()

    def compute(self) -> None:
        try:
            image_points = np.array(self.points, dtype=np.float32)
            self.homography = compute_homography(self.plan_points, image_points)
            self.projected_curve = project_discorectangle(
                self.homography, self.segment_length, self.radius
            )
            self.homography_frame = (self.index, self.frames[self.index][0])
            self.message = "Homographie calculee. Appuyez sur S pour enregistrer."
        except (RuntimeError, ValueError, cv2.error) as error:
            self.homography = None
            self.homography_frame = None
            self.projected_curve = None
            self.message = str(error)

    def reset(self) -> None:
        self.points = []
        self.dragged_point = -1
        self.homography = None
        self.homography_frame = None
        self.projected_curve = None
        self.message = "Selection reinitialisee."

    def navigate(self, offset: int) -> None:
        self.index = (self.index + offset) % len(self.frames)
        self.dragged_point = -1
        self.message = ""

    def save(self) -> None:
        if self.homography is None or self.homography_frame is None:
            self.message = "Calculez d'abord l'homographie avec quatre points."
            return
        image_position, frame_index = self.homography_frame
        write_calibration(
            self.output,
            self.homography,
            self.source,
            frame_index,
            image_position,
            self.segment_length,
            self.radius,
        )
        self.message = f"Calibration enregistree : {self.output}"
        print(self.message)
        print(self.homography)

    def render(self) -> np.ndarray:
        _, frame = self.frames[self.index]
        image = frame.copy()

        if self.projected_curve is not None:
            curve = np.round(self.projected_curve).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [curve], True, (0, 255, 0), 2)

        for number, (x, y) in enumerate(self.points, start=1):
            cv2.circle(image, (x, y), 7, (0, 0, 255), -1)
            cv2.putText(
                image,
                str(number),
                (x + 7, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        frame_index, _ = self.frames[self.index]
        lines = [
            f"Image {self.index + 1}/{len(self.frames)} - index {frame_index}",
            "Clics : 1 haut gauche, 2 haut droit, 3 bas droit, 4 bas gauche",
            f"Points selectionnes : {len(self.points)}/4",
            "Glisser un point avec la souris pour le deplacer",
            "P/N : image precedente/suivante | R : reset | S : sauvegarder | Q : quitter",
        ]
        if self.message:
            lines.append(self.message)

        for line_index, line in enumerate(lines):
            cv2.putText(
                image,
                line,
                (10, 30 + 30 * line_index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return image

    def run(self) -> None:
        try:
            while True:
                cv2.imshow(self.window_name, self.render())
                key = cv2.waitKey(30)
                if key == -1:
                    continue
                key &= 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("p"):
                    self.navigate(-1)
                elif key == ord("n"):
                    self.navigate(1)
                elif key == ord("r"):
                    self.reset()
                elif key == ord("s"):
                    self.save()
                elif key == ord("c") and len(self.points) == 4:
                    self.compute()
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    source = parse_source(args.source)
    print(f"Dimensions fixees : L = {SEGMENT_LENGTH_M} m, r = {RADIUS_M} m")
    print("Lecture et selection d'images regulierement espacees...")
    frames = sample_frames(source, args.samples, args.frame_skip)
    plan_points = world_points(SEGMENT_LENGTH_M, RADIUS_M)

    print("Ordre des quatre clics :")
    for number, point in enumerate(plan_points, start=1):
        print(f"  {number} : ({point[0]:.6g}, {point[1]:.6g})")
    print("Sur chaque image, P/N navigue, R reinitialise, S sauvegarde et Q quitte.")
    print("Les points sont conserves lors de la navigation et deplacables a la souris.")

    app = CalibrationApp(
        frames,
        plan_points,
        SEGMENT_LENGTH_M,
        RADIUS_M,
        source,
        Path(args.output),
    )
    app.run()


if __name__ == "__main__":
    main()
