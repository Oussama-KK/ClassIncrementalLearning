import torch
from models.classifier import ExpandableClassifier


def test_expand_preserves_old_weights():
    torch.manual_seed(1)
    cls=ExpandableClassifier(8,2)
    weights=cls.layer.weight.detach().clone()
    bias=cls.layer.bias.detach().clone()
    cls.expand(4)
    assert cls.out_features==4
    assert torch.equal(cls.layer.weight[:2],weights)
    assert torch.equal(cls.layer.bias[:2],bias)
    assert cls(torch.randn(3,8)).shape==(3,4)
