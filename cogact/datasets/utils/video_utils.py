import cv2
import ffmpeg
import decord
from skimage.color import gray2rgb
import numpy as np
from torchvision import transforms
from PIL import Image
import random
import os
from typing import List


def save_video(
    images: List[np.ndarray], 
    path='temp.mp4', 
    crf=18, 
    frame_rate=25
):
    height, width, _ = images[0].shape

    process = (
        ffmpeg
        .input(
            'pipe:0',
            format='rawvideo',
            pix_fmt='rgb24',
            s=f'{width}x{height}',
            framerate=frame_rate,
        )
        .output(
            path,
            vcodec='libx264',
            pix_fmt='yuv420p',
            crf=str(crf),
            preset='medium',
            movflags='faststart',
        )
        .overwrite_output()
        .run_async(pipe_stdin=True, pipe_stderr=True, quiet=True)
    )

    for frame in images:
        process.stdin.write(frame.tobytes())

    process.stdin.close()
    process.wait()

def get_video_length(name):
    video_reader = decord.VideoReader(name)
    num_frames = len(video_reader)
    del video_reader
    return num_frames

def load_video_decord_splited(name, frame_index, split_length, **kwargs):
    if split_length is None:
        return load_video_decord(name, frame_index=frame_index, **kwargs)
    if len(frame_index) == 1:
        video_index = frame_index[0] // split_length
        new_frame_index = frame_index[0] % split_length
        prefix, suffix = os.path.splitext(name)
        new_name = f"{prefix}_{video_index}{suffix}"
        return load_video_decord(new_name, frame_index=[new_frame_index], **kwargs)
    else:
        raise NotImplementedError("Only support single frame index for now")

def load_video_frame(name, frame_index):
    """Load a single frame from a video file.
    
    Args:
        name: Path to video file
        frame_index: Index of frame to load
        
    Returns:
        np.ndarray: Single frame as RGB image [H, W, 3]
    """
    if not os.path.exists(name):
        raise FileNotFoundError(f"Video file {name} does not exist.")
    
    video_reader = decord.VideoReader(name)
    num_frames = len(video_reader)
    
    # Clamp frame_index to valid range
    frame_index = max(0, min(frame_index, num_frames - 1))
    
    # Get single frame
    frame = video_reader[frame_index].asnumpy()
    
    # Handle grayscale
    if len(frame.shape) == 2:
        frame = gray2rgb(frame)
    
    # Handle RGBA by dropping alpha channel
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    
    del video_reader
    return frame

def load_video_decord(name, 
                      frame_index=None, 
                      num_random=2, 
                      load_full_video=False, 
                      sampling_step=1, 
                      max_frame_cnt=5,
                      is_continuous=False,
                      rotation=False,
                      st_list=None):
    if not os.path.exists(name):
        os.listdir(os.path.dirname(name))
        raise FileNotFoundError(f"Video file {name} does not exist.")
    video_reader = decord.VideoReader(name)
    num_frames = len(video_reader)
    if frame_index is None:
        if load_full_video:
            if sampling_step > 0:
                frame_index = list(range(0, num_frames, sampling_step))[:max_frame_cnt]
            else:
                # get max_frame_cnt indexs from range [0, num_frames) uniformly
                frame_index = np.linspace(0, num_frames, max_frame_cnt + 1, endpoint=False)[1:]
                frame_index = list(np.round(frame_index).astype(np.int32))
        else:
            if is_continuous:
                if st_list is not None:
                    st = np.random.choice(st_list)
                else:
                    st = np.random.randint(0, num_frames - num_random)
                frame_index = list(range(st, st + num_random))
            else:
                if st_list is not None:
                    frame_index = np.random.choice(st_list, replace=False, size=num_random)
                else:
                    frame_index = np.random.choice(num_frames, replace=False, size=num_random)
    video = video_reader.get_batch(frame_index).asnumpy()
    if len(video.shape) == 3:
        video = np.array([gray2rgb(frame) for frame in video])
    if video.shape[-1] == 4:
        video = video[..., :3]
    if rotation:
        video = np.flip(np.transpose(video, (0, 2, 1, 3)), axis=2)
    del video_reader
    return video, frame_index

def get_random_crop_size():  
    return random.randint(224, 448)

import torchvision.transforms.functional as F

class RandomRotateCropResize:
    """
    随机旋转 -> 自动去掉黑边 -> 随机裁剪 -> resize
    """
    def __init__(self, 
                 degrees=5, 
                output_size=None,
                 crop_scale=(0.9, 0.95),  # 随机裁剪比例范围
                 fill=(0, 0, 0)):
        self.degrees = degrees
        self.crop_scale = crop_scale
        self.fill = fill
        self.output_size = output_size

    def __call__(self, img: Image.Image):
        # 1️⃣ 随机角度
        angle = random.uniform(-self.degrees, self.degrees)

        # 2️⃣ 旋转
        rotated = F.rotate(img, angle)

        # 3️⃣ 随机裁剪比例（自动去掉黑边 + 随机增强）
        w, h = rotated.size
        scale = random.uniform(*self.crop_scale)
        crop_w, crop_h = int(w * scale), int(h * scale)
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        cropped = F.crop(rotated, top, left, crop_h, crop_w)

        if self.output_size is None:
            return cropped
        else:
            # 4️⃣ resize 到目标尺寸
            resized = F.resize(cropped, self.output_size)
            return resized

import re

def contains_color_word(text: str) -> bool:
    color_words = [
        'red', 'green', 'blue', 'yellow', 'orange', 'purple', 'pink',
        'black', 'white', 'gray', 'grey', 'brown', 'cyan', 'magenta',
        'gold', 'silver', 'beige', 'maroon', 'violet', 'indigo', 'turquoise',
        'navy', 'olive', 'teal', 'lime', 'ivory', 'bluish', 'reddish'
    ]

    pattern = r'\b(' + '|'.join(color_words) + r')\b'
    return re.search(pattern, text, flags=re.IGNORECASE) is not None

def image_augmentation_with_params(video, do_random_crop=False, instruction=None, brightness=0.4, contrast=0.4, saturation=0.5, hue=0.3, apply_jitter_prob=0.8, random_rotate_crop_prob=0.5, random_rotate_degrees=5, random_rotate_crop_size=224, random_rotate_crop_scale=(0.9, 0.95)):
    # Video need to be augmented with same random transformation
    # Pre-sample all random parameters so every frame gets identical augmentation
    if isinstance(video, list):
        assert len(video) >= 1, "Need at least one image for augmentation"
    elif isinstance(video, np.ndarray):
        assert video.shape[0] >= 1, "Need at least one image for augmentation"
    else:
        raise ValueError("Input should be list or np.ndarray")

    # 1. Pre-sample rotate-crop parameters
    do_crop = do_random_crop and (random.random() < random_rotate_crop_prob)
    if do_crop:
        crop_angle = random.uniform(-random_rotate_degrees, random_rotate_degrees)
        crop_scale = random.uniform(*random_rotate_crop_scale)

    # 2. Pre-sample color jitter parameters
    hue = 0 if instruction is None or contains_color_word(instruction) else hue
    do_jitter = random.random() < apply_jitter_prob
    if do_jitter:
        fn_idx, b, c, s, h = transforms.ColorJitter.get_params(
            brightness=(max(0, 1 - brightness), 1 + brightness),
            contrast=(max(0, 1 - contrast), 1 + contrast),
            saturation=(max(0, 1 - saturation), 1 + saturation),
            hue=(-hue, hue) if hue > 0 else None,
        )

    # 3. Apply the same sampled augmentation to every frame
    result = []
    for frame in video:
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(frame) if isinstance(frame, np.ndarray) else frame
        if do_crop:
            frame = F.rotate(frame, crop_angle)
            w, h_img = frame.size
            cw, ch = int(w * crop_scale), int(h_img * crop_scale)
            left, top = (w - cw) // 2, (h_img - ch) // 2
            frame = F.crop(frame, top, left, ch, cw)
            if random_rotate_crop_size is not None:
                frame = F.resize(frame, random_rotate_crop_size)
        if do_jitter:
            for fn_id in fn_idx:
                if fn_id == 0 and b is not None:
                    frame = F.adjust_brightness(frame, b)
                elif fn_id == 1 and c is not None:
                    frame = F.adjust_contrast(frame, c)
                elif fn_id == 2 and s is not None:
                    frame = F.adjust_saturation(frame, s)
                elif fn_id == 3 and h is not None:
                    frame = F.adjust_hue(frame, h)
        result.append(frame)
    return result

def image_augmentation(video, with_random_crop=False, instruction=None):
    # Video need to be augmented with same random transformation
    if isinstance(video, list):
        assert len(video) == 1, "Only support single image augmentation"
    elif isinstance(video, np.ndarray):
        assert video.shape[0] == 1, "Only support single image augmentation"
    else:
        raise ValueError("Input should be list or np.ndarray")
    # Hyperparameters copied from DINOv2
    # https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/main_dino.py#L424
    # remove hue because it will change the color of objects significantly
    transform_list = []
    if with_random_crop:
        transform_list += [
            transforms.RandomApply(
                [RandomRotateCropResize(degrees=5, output_size=224, crop_scale=(0.9, 0.95), fill=(0, 0, 0))],
                p=0.5
            )
        ]
    hue = 0 if instruction is None or contains_color_word(instruction) else 0.3
    transform_list += [
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.5, hue=hue)],
                p=0.8
            ),
    ]
    transform = transforms.Compose(transform_list)
    video = [transform(frame) for frame in video]
    return video

def save_video_k_fps(images, path='temp.mp4', fps=1):
    # image imageio instead of cv2
    import imageio
    writer = imageio.get_writer(path, fps=fps)
    for image in images:
        writer.append_data(image)
    writer.close()
    return path

def put_text_list(image, text_list):
    height = image.shape[0]
    new_text_list = []
    for text in text_list:
        if '\n' in text:
            new_text_list.extend(text.split('\n'))
        else:
            new_text_list.append(text)
    new_text_list = new_text_list[::-1]
    if height >= 480:
        h = 30
        for j, text in enumerate(new_text_list):
            image = cv2.putText(img=image, text=text, org=(10, height - h - j * h), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(50, 50, 50), thickness=2)
    else:
        h = 15
        for j, text in enumerate(new_text_list):
            image = cv2.putText(img=image, text=text, org=(10, height - h - j * h), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.3, color=(50, 50, 50), thickness=1)
    return image

def array2str(array: np.ndarray) -> str:
    if isinstance(array, np.bool_):
        return str(array)
    if isinstance(array, float):
        return f"{array:.3f}"
    if isinstance(array, np.float32):
        return f"{array:.3f}"
    if isinstance(array, np.ndarray):
        if array.ndim == 1:
            if len(array) == 7:
                l = []
                l.append("T: " + " ".join([f"{x:.3f}" for x in array[:3]]))
                l.append("R: " + " ".join([f"{x:.3f}" for x in array[3:6]]))
                l.append("G: " + f"{array[6]:.3f}")
                return "\n".join(l)
            else:
                return " ".join([f"{x:.3f}" for x in array])
        else:
            return "\n".join([array2str(x) for x in array])
    if len(array) == 7:
        l = []
        l.append("G: " + f"{array[6]:.3f}")
        l.append("R: " + " ".join([f"{x:.3f}" for x in array[3:6]]))
        l.append("T: " + " ".join([f"{x:.3f}" for x in array[:3]]))
        return "\n".join(l)
    else:
        return " ".join([f"{x:.3f}" for x in array])
