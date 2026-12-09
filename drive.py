import base64
import sys
from io import BytesIO

import eventlet
import numpy as np
import socketio
from flask import Flask
from keras.models import load_model
from PIL import Image

from src.preprocessor import img_preprocess_no_imread

sio = socketio.Server()
app = Flask(__name__)
SPEED_LIMIT = 40
# How strongly steering lowers the speed limit, higher brakes harder in turns
TURN_SLOWDOWN = 2


@sio.on('telemetry')
def telemetry(sid, data):
    if not data:
        # The simulator sends empty telemetry while W or S is held down
        sio.emit('manual', data={})
        return
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess_no_imread(image)
    image = np.array([image])
    speed = float(data['speed'])
    steering_angle = float(model.predict(image, verbose=0)[0][0])
    # Lower the speed limit in sharp turns, where the model under-steers. Cutting
    # the throttle directly instead would leave too little power on inclines
    turn_speed_limit = SPEED_LIMIT / (1 + TURN_SLOWDOWN * abs(steering_angle))
    throttle = 1.0 - speed/turn_speed_limit
    send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit('steer', data={'steering_angle': str(steering_angle), 'throttle': str(throttle)})


if __name__ == '__main__':
    model = load_model(sys.argv[1])
    app = socketio.WSGIApp(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)