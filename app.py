from flask import Flask, render_template, Response, jsonify
import cv2

from detect import process_frame, latest_counts

app = Flask(__name__)


def generate_frames():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Camera could not be opened.")
        return

    print("Camera opened successfully.")

    while True:

        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read camera frame.")
            break

        # YOLO + ByteTrack
        frame = process_frame(frame)

        # Convert frame to JPEG
        success, buffer = cv2.imencode(".jpg", frame)

        if not success:
            continue

        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame +
            b"\r\n"
        )

    camera.release()


@app.route("/")
def index():

    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/counts")
def counts():

    return jsonify(latest_counts)


if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )