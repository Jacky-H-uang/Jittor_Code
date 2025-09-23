from .chest import nihchest, mimic
from .augment import TrainTransform, ValTransform
from sklearn.model_selection import train_test_split
from jittor import transform

import pandas as pd
from .odir5k import ODIR_Dataset



def _train_transform(image):
    
    normalize = transform.ImageNormalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    transform_pipeline = transform.Compose([
        transform.RandomResizedCrop((512, 512), scale=(0.08, 1.0), ratio=(0.75, 1.333333)),
        transform.RandomHorizontalFlip(),
        transform.RandomRotation(degrees=15),
        transform.ToTensor(),
        normalize,
    ])
    return transform_pipeline(image)
def _test_transform(image):
    normalize = transform.ImageNormalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    transform_pipeline = transform.Compose([
        transform.Resize((512, 512)),
        transform.ToTensor(),
        normalize,
    ])
    return transform_pipeline(image)



def get_datasets(args):
    # train_transform = TrainTransform(
    #     resize = tuple(args.train_size),
    #     resize_mode = args.train_resize_mode,
    #     gray_image = True,
    #     pad = args.random_crop_pad,
    #     scale = args.random_crop_scale,
    #     ratio = args.random_crop_ratio,
    #     hflip = args.hflip,
    #     vflip = args.vflip,
    #     auto_aug = args.auto_aug,
    #     random_affine = args.random_affine,
    #     interpolation = args.interpolation,
    #     mean = args.mean,
    #     std = args.std
    # )
    # val_transform = ValTransform(
    #     size = tuple(args.test_size),
    #     resize_mode = args.test_resize_mode,
    #     gray_image = True,
    #     crop_ptr = args.center_crop_ptr,
    #     interpolation = args.interpolation,
    #     mean = args.mean,
    #     std = args.std,
    #     ten_crop = args.ten_crop,
    #     multi_crop = args.multi_crop,
    # )


    if args.dataname == 'nihchest':
        # ! config your data path here.
        train_dataset = nihchest(
            args=args,
            root=args.dataset_dir,
            mode='train',
            transform=_train_transform
        )
        val_dataset = nihchest(
            args=args,
            root=args.dataset_dir,
            mode='valid',
            transform=_test_transform
        )
        test_dataset = nihchest(
            args=args,
            root=args.dataset_dir,
            mode='test',
            transform=_test_transform
        )
    elif args.dataname == 'mimic':
        train_dataset = mimic(
            root=args.dataset_dir,
            mode='train',
            transform=_train_transform
        )
        val_dataset = mimic(
            root=args.dataset_dir,
            mode='valid',
            transform=_test_transform
        )
    elif args.dataname == 'ODIR-5K':
        data = pd.read_excel(args.dataset_dir)
        data_train, data_val = train_test_split(data, test_size=0.2, random_state=42)
        train_dataset = ODIR_Dataset(
            dataframe=data_train,
            image_folder=args.image_path,
            transform=_train_transform,
        )
        val_dataset = ODIR_Dataset(
            dataframe=data_val,
            image_folder=args.image_path,
            transform=_test_transform,
        )
    else:
        raise NotImplementedError("Unknown dataname %s" % args.dataname)

    print("len(train_dataset):", len(train_dataset)) 
    print("len(val_dataset):", len(val_dataset))
    print("len(test_dataset):", len(test_dataset))
    
    return train_dataset, val_dataset, test_dataset
