from PIL import Image
import numpy as np
from preprocessing.transforms import make_transforms
from preprocessing.image_checks import check_image_batch


def test_transforms_and_shape():
    img=Image.fromarray(np.full((14,19,3),100,dtype=np.uint8))
    x=make_transforms(32,train=False)(img)
    assert tuple(x.shape)==(3,32,32)
    check_image_batch(x.unsqueeze(0),32)
