import cv2
from ultralytics import YOLO
model = YOLO("yolo11n.pt")

# results = model("test.jpg")

# results[0].show()

# this above 2 comments are used for pic analyze

camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()

    if not ret:
      break

    results = model(frame, verbose = False)

    plot_frame = results[0].plot()

    cv2.imshow("YOLO", plot_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
       break

camera.release()
cv2.destroyAllWindows
