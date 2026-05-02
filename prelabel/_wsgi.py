from label_studio_ml.api import init_app
from ml_backend import RoboticsBackend

app = init_app(model_class=RoboticsBackend)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=9090)