"""Startup smoke-test helper for the batched inference server."""

import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from cogact.models.vl_encoder.feature_types import FeatureType

__test__ = False


def _run_dummy_inference(
    service, image_sizes, num_images: int, num_tests: int,
    has_left: bool = True, has_right: bool = True,
) -> None:
    """Run startup inference checks and propagate failures to the caller."""
    print(f"[serve_batch] Running {num_tests} dummy inference(s) with {num_images} image(s) each...")
    rng = np.random.RandomState(0)
    sizes = image_sizes or [(320, 240)]
    if len(sizes) not in (1, num_images):
        raise ValueError(
            f"image_size has {len(sizes)} entries but dummy input has {num_images} views"
        )
    if len(sizes) == 1:
        sizes = sizes * num_images

    intrinsic = np.array(
        [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    world2cam = np.eye(4, dtype=np.float32)
    image_types = [FeatureType.IMAGE_HEAD]
    if num_images > 1:
        image_types.append(FeatureType.IMAGE_RIGHT)
    image_types.extend([FeatureType.IMAGE_LEFT] * max(0, num_images - 2))

    for index in range(num_tests):
        images = [
            Image.fromarray(rng.randint(0, 255, (height, width, 3), dtype=np.uint8))
            for width, height in sizes
        ]
        state = {}
        for arm, enabled in (("LEFT", has_left), ("RIGHT", has_right)):
            if enabled:
                state[f"ROBOT_{arm}_TRANS"] = rng.uniform(-0.5, 0.5, 3).astype(np.float32)
                state[f"ROBOT_{arm}_ROT_MAT"] = R.from_euler(
                    "xyz", rng.uniform(-0.5, 0.5, 3)
                ).as_matrix().astype(np.float32)
        start = time.time()
        service.step(
            image_list=[images],
            task_description=["dummy task description"],
            state=[state],
            image_types=[image_types],
            intrinsics_per_view=[[intrinsic.copy() for _ in range(num_images)]],
            extrinsics_per_view=[[world2cam.copy() for _ in range(num_images)]],
            verbose=False,
        )
        print(
            f"[serve_batch]   dummy inference {index + 1}/{num_tests} OK "
            f"({(time.time() - start) * 1000:.1f} ms)"
        )
