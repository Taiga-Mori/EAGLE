"""Small RetinaFace inference adapter based on retinaface-pytorch (MIT).

The network, prior-box and box utility modules are from
https://github.com/ternaus/retinaface. See LICENSE in this directory.
Only the network and inference adapter are included.
"""
import cv2
import numpy as np
import torch
from torch.utils import model_zoo

from .box_utils import decode, decode_landm
from .network import RetinaFace
from .prior_box import priorbox

_WEIGHTS_URL = (
    'https://github.com/ternaus/retinaface/releases/download/0.01/'
    'retinaface_resnet50_2020-07-20-f168fae3c.zip'
)
_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def pad_to_size(target_size, image):
    """Center-pad an image, retaining offsets for detections."""
    height, width = image.shape[:2]
    target_height, target_width = target_size
    if height > target_height or width > target_width:
        raise ValueError('Image exceeds target size')
    left = (target_width - width) // 2
    right = target_width - width - left
    top = (target_height - height) // 2
    bottom = target_height - height - top
    return {'image': cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT),
            'pads': (left, top, right, bottom)}


def unpad_from_size(pads, bboxes=None, keypoints=None):
    left, top, _, _ = pads
    result = {}
    if bboxes is not None:
        bboxes[:, (0, 2)] -= left
        bboxes[:, (1, 3)] -= top
        result['bboxes'] = bboxes
    if keypoints is not None:
        keypoints[:, 0] -= left
        keypoints[:, 1] -= top
        result['keypoints'] = keypoints
    return result


class Model:
    """RetinaFace inference model with the attributes used by EAGLE."""

    def __init__(self, max_size: int, device: str):
        self.model = RetinaFace(name='Resnet50', pretrained=False,
                                return_layers={'layer2': 1, 'layer3': 2, 'layer4': 3},
                                in_channels=256, out_channels=256).to(device)
        self.device = device
        self.max_size = max_size
        self.prior_box = priorbox(min_sizes=[[16, 32], [64, 128], [256, 512]],
                                  steps=[8, 16, 32], clip=False,
                                  image_size=(max_size, max_size)).to(device)
        self.variance = [0.1, 0.2]

    def transform(self, image):
        height, width = image.shape[:2]
        scale = self.max_size / max(height, width)
        size = (round(width * scale), round(height * scale))
        resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - _MEAN) / _STD
        return {'image': normalized}

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)

    def eval(self):
        self.model.eval()


def get_model(name: str, max_size: int, device: str = 'cpu') -> Model:
    if name != 'resnet50_2020-07-20':
        raise ValueError(f'Unknown RetinaFace model: {name}')
    model = Model(max_size, device)
    weights = model_zoo.load_url(_WEIGHTS_URL, progress=True, map_location='cpu')
    model.load_state_dict(weights)
    return model
