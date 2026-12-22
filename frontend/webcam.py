"""Live webcam client: classifies what is inside the square, in real time.

Run from the project root:   python -m frontend.webcam
Keys:  M = next model   Q or Esc = quit
"""
import argparse
import time

import cv2

from api.inference import MODEL_NAMES, QUANTIZED, RECYCLING_BIN, Classifier

PANEL, FOOTER = 104, 30  # height of the dark strips above and below the picture
SMOOTHING = 0.7  # share of the previous frames in the shown result, so that the label does not flicker
WHITE, GREEN, AMBER, DARK = (239, 239, 239), (35, 172, 10), (21, 179, 251), (25, 25, 25)


def draw(frame, box, class_names, p, model, fps, min_confidence):
    """Draw the square, the top three classes with their confidence, and the status line."""
    top = p.argsort()[::-1][:3]
    sure = p[top[0]] >= min_confidence
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0, y0), (x1, y1), GREEN if sure else AMBER, 3)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], PANEL), DARK, -1)
    cv2.rectangle(frame, (0, frame.shape[0] - FOOTER), (frame.shape[1], frame.shape[0]), DARK, -1)
    headline = f"{class_names[top[0]]}  {p[top[0]]:.0%}" if sure else "Not sure - move the item into the square"
    cv2.putText(frame, headline, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, WHITE, 2, cv2.LINE_AA)
    if sure:
        cv2.putText(frame, RECYCLING_BIN.get(class_names[top[0]], ""), (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    others = "   ".join(f"{class_names[i]} {p[i]:.0%}" for i in top[1:])
    cv2.putText(frame, f"next: {others}", (14, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{model} | {fps:.0f} FPS | M: model  Q: quit", (14, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="mobilenet_v2", choices=[*MODEL_NAMES, QUANTIZED])
    parser.add_argument("--source", default="0", help="camera number, or the path of a video file")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    args = parser.parse_args()

    classifier = Classifier()
    names = list(classifier.models)
    if args.model not in names:
        raise SystemExit(f"Model '{args.model}' was not found in models/. Available: {names or 'none'}")
    model = args.model

    camera = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open camera or video '{args.source}'. Close other apps that use it, or try --source 1.")

    average, fps, last = None, 0.0, time.perf_counter()
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        side = int(min(height - PANEL - FOOTER, width) * 0.95)     # the largest square between the two strips
        x0, y0 = (width - side) // 2, PANEL + (height - PANEL - FOOTER - side) // 2
        p = classifier.probabilities(frame[y0:y0 + side, x0:x0 + side], model)
        average = p if average is None else SMOOTHING * average + (1 - SMOOTHING) * p

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
        last = now
        draw(frame, (x0, y0, x0 + side, y0 + side), classifier.class_names, average, model, fps, args.min_confidence)
        cv2.imshow("Waste classification", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty("Waste classification", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m"):
            model, average = names[(names.index(model) + 1) % len(names)], None
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
