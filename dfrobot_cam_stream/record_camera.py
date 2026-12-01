import cv2
import time

# Replace with the IP address printed by your ESP32
STREAM_URL = "http://10.0.0.12:81/stream"

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("Could not connect to ESP32 camera.")
    exit()

# Read first frame
ret, frame = cap.read()

if not ret:
    print("Could not retrieve a frame.")
    cap.release()
    exit()

height, width = frame.shape[:2]

# Save video at 10 FPS
fps = 5.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    "esp32_grayscale_video.mp4",
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Could not create video file.")
    cap.release()
    exit()

print("Recording started!")
print("Press Q to stop recording.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Stream disconnected.")
        break

    # Display live video
    cv2.imshow("ESP32 Grayscale Camera", frame)

    # Save frame to MP4
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video saved!")
