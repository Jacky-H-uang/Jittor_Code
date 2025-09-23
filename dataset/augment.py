import numpy as np
import jittor as jt
import random

from math import floor
from jittor import transform
from PIL import Image


class TrainTransform :
    def __init__(self,
                 resize: tuple = (224,224),
                 resize_mode: str = 'RandomResizedCrop',
                 gray_image: bool = False,
                 pad: int = 0,
                 scale: tuple = (0.08, 1.0),
                 ratio: tuple = (0.75, 1.333333),
                 hflip: float = 0.5,
                 vflip: float = None,
                 auto_aug: str = None,
                 random_affine: bool = True,
                 remode: bool = 0.2,
                 recount = 1,
                 interpolation: str = 'bicubic',
                 mean: tuple = (0.485, 0.456, 0.406),
                 std: tuple = (0.229, 0.224, 0.225),
                 ):
        
        interp_map = {
            "bilinear": Image.BILINEAR,
            "bicubic": Image.BICUBIC,
            "nearest": Image.NEAREST
        }
        interpolation = interp_map.get(interpolation, Image.BICUBIC)

        transform_list = []

        if gray_image:
            transform_list.append(transform.Gray())
        if hflip:
            transform_list.append(transform.RandomHorizontalFlip(p=hflip))
        if vflip:
            transform_list.append(transform.RandomVerticalFlip(p=vflip))
        if random_affine:
            transform_list.append(transform.RandomAffine(
                degrees=(-15,15), translate=(0.0, 0.2),
                scale=(0.75,1.0), interpolation=interpolation)
        )
        if resize_mode == 'RandomResizedCrop' :
            transform_list.append(
                transform.RandomResizedCrop(resize, scale=scale, ratio=ratio, interpolation=interpolation)
            )
        elif resize_mode == 'ResizeRandomCrop':
            transform_list.extend(
                [transform.Resize(resize, interpolation=interpolation), transform.RandomCrop(resize, pad_if_needed=True, padding=pad)]
            )

        transform_list.extend([
            transform.ToTensor(),
            transform.ImageNormalize(mean=mean, std=std)
        ])

        self.transform_fn = transform.Compose(transform_list)



    def __call__(self, x):
        return self.transform_fn(x)


class ValTransform:
    def __init__(self,
                 size: tuple = (224,224),
                 resize_mode: str = 'resize_shorter',
                 gray_image: bool = False,
                 crop_ptr: float = 0.875,
                 interpolation: str = 'bicubic',
                 mean: tuple = (0.485,0.456, 0.406),
                 std: tuple = (0.229, 0.224, 0.225),
                 ten_crop = False,
                 multi_crop = None,
                 ):
        interp_map = {
            "bilinear": Image.BILINEAR,
            "bicubic": Image.BICUBIC,
            "nearest": Image.NEAREST
        }
        interpolation = interp_map.get(interpolation, Image.BICUBIC)

        if not isinstance(size, (tuple, list)) :
            size = (size, size)

        resize = (int(floor(size[0] / crop_ptr)), int(floor(size[1] / crop_ptr)))

        if resize_mode == 'resize_shorter':
            resize = resize[0]
        transform_list = []

        if gray_image :
            transform_list.append(transform.Gray())

        transform_list.append(transform.Resize(resize))
        if ten_crop or multi_crop:
            if ten_crop :
                transform_list.append(transform.TenCrop(size))
            if multi_crop :
                transform_list.append(MultiCrop(size, multi_crop))
            transform_list.extend([
                transform.Lambda(lambda crops: jt.stack([transform.ToTensor()(crops) for crop in crops])),
                transform.ImageNormalize(mean, std),
            ])
        else:
            transform_list.extend([
                transform.CenterCrop(size),
                transform.ToTensor(),
                transform.ImageNormalize(mean, std)
            ])

        self.transform_fn = transform.Compose(transform_list)



    def __call__(self, x):
        return self.transform_fn(x)
    
