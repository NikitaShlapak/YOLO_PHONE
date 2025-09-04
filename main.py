from ultralytics import YOLO
from requests import get
import cv2
import numpy as np

CAM_IP = "192.168.1.153:8080"
RECT_THICK = 2
TEXT_THICK = 2
TEXT_SCALE = 2
UI_COLOR = (0.,255.,0.)

def get_frames(ip:str=CAM_IP):
    while True:
        frame = get(f"http://{ip}/photo.jpg")
        nparr = np.frombuffer(frame.content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        yield image


if __name__ == '__main__':
    model = YOLO("yolo11n.pt")
    model.eval()
    frames = get_frames()
    for frame in frames:
        ress = model(frame)
        for res in ress:
            # print(res.boxes, res.names)
            for box, cls_ in zip(res.boxes.xyxy, res.boxes.cls):
                cv2.rectangle(
                    frame, 
                    (int(box[0]), int(box[1])), 
                    (int(box[2]), int(box[3])), 
                    color=UI_COLOR, 
                    thickness=RECT_THICK
                    )
                cv2.putText(
                    frame, 
                    res.names[int(cls_)],  
                    (int(box[0]), int(box[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    TEXT_SCALE,
                    color=UI_COLOR,
                    thickness=TEXT_THICK
                    )
        cv2.imshow('CAMERA', frame)
        if cv2.waitKey(1) == ord('q'):
            cv2.destroyAllWindows()
            break