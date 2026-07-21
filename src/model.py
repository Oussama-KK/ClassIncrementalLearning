
class IncrementalResNet(nn.Module):
  """
    ResNet-18 backbone with a dynamic linear classifier head.

    The backbone is loaded with ImageNet pretrained weights.
    The head grows automatically as new classes are added via expand_head().

    Args:
        freeze_backbone: If True, only train the classifier (fast but less accurate).
                         If False, fine-tune the whole network (better, slower).
        feature_dim:     Output dim of backbone. ResNet-18 → 512.
  """


  def __init__(self, freeze_backbone=False, feature_dim=512):
    super().__init__()
    self.feature_dim = feature_dim
    self.n_classes = 0

    # Load pretrained ResNet-18
    resnet = models.resnet18(weights = models.ResNet18_Weights.IMAGENET1K_V1)
    # Model without head classifier
    self.backbone = nn.Sequential(*list(resnet.children())[:-1])

    if freeze_backbone:
      self.freeze_backbone()

    self.head=None

  def expand_head (self, n_new_classes):
    """Add new output neurons while keeping old weights intact."""
    old_n, new_n = self.n_classes, self.n_classes + n_new_classes
    new_head = nn.Linear(self.feature_dim, new_n)
    if self.head is not None:
      with torch.no_grad():
        new_head.weight[:old_n] = self.head.weight
        new_head.bias[:old_n]   = self.head.bias

    self.head = new_head
    self.n_classes = new_n

  def forward (self, x):
    assert self.head is not None, "Head is not expanded"
    return self.head(self.backbone(x).flatten(1))


  def freeze_backcbone(self):
    for p in self.backbone.parameters():
      p.requires_grad = false

  def unfreeze_backbone (self):
    for p in self.backbone.parameters():
      p.requires_grad = true


