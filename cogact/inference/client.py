"""Lightweight HTTP client and image encoding for CogACT inference."""
import base64
import io


def encode_image(array):
    """Transport exact pixels; camera orientation and resizing belong to the adapter."""
    from PIL import Image

    stream = io.BytesIO()
    # Low PNG compression trades larger payloads for less CPU encoding work,
    # while preserving every decoded pixel.
    Image.fromarray(array).save(stream, format="PNG", compress_level=1)
    return base64.b64encode(stream.getvalue()).decode("ascii")


class ModelClient:
    """Own one verified HTTP connection; policies own seeds, history and actions.

    Use as a context manager so failed requests and rollouts also close the
    connection. Requests are never retried or reseeded by this transport layer.
    """

    def __init__(self, server, expected):
        import requests

        self.server = server.rstrip("/")
        self.session = requests.Session()
        try:
            response = self.session.get(self.server + "/config", timeout=30)
            response.raise_for_status()
            self.metadata = response.json()
            for key, value in expected.items():
                if self.metadata.get(key) != value:
                    raise ValueError("Unexpected model config: %s=%r" % (key, self.metadata.get(key)))
        except BaseException:
            self.session.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.session.close()

    def predict(self, payload):
        response = self.session.post(self.server + "/infer", json=payload, timeout=600)
        response.raise_for_status()
        return response.json()
