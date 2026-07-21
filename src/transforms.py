





#transforms


image_mean = [0.485, 0.456, 0.406]
image_std = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
    transforms.ToTensor(),
    transforms.Normalize(image_mean, image_std),
    ])

test_transforms = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize(image_mean, image_std),
    ])


class TaskSplitter:
  """
    Splits a dataset into sequential tasks for class-incremental learning.

    Args:
        dataset:        Full torchvision dataset (train or test)
        n_classes:      Total number of classes (43 for GTSRB)
        classes_per_task: How many new classes per task (e.g. 8)

    """
  def __init__(self, dataset, n_classes=43, classes_per_task=8):
      self.dataset = dataset
      self.n_tasks = n_classes // classes_per_task
      # Split classes into tasks: [[0..7], [8..15], ...]
      self.tasks = [
          list(range(i, min(i + classes_per_task, n_classes)))
          for i in range(0, n_classes, classes_per_task)
      ]

      # For each sample, store its index grouped by class label
      self.class_to_idx = {}
      for idx, (_, label) in enumerate(dataset):
          if label not in self.class_to_idx:
              self.class_to_idx[label] = []
          self.class_to_idx[label].append(idx)

      #Get all sample indices for a list of class ids.
  def _get_indices(self, class_ids):
      indices = []
      for c in class_ids:
          indices += self.class_to_idx.get(c, [])
      return indices

      #DataLoader for one task (new classes only) — used for training
  def get_task_loader(self, task_id, batch_size=64, shuffle=True):
      indices = self._get_indices(self.tasks[task_id])
      return DataLoader(Subset(self.dataset, indices),
                        batch_size=batch_size, shuffle=shuffle)

      #DataLoader for all classes seen so far — used for evaluation
  def get_seen_loader(self, task_id, batch_size=64, shuffle=False):
      seen_classes = []
      for t in range(task_id + 1):
          seen_classes += self.tasks[t]
      indices = self._get_indices(seen_classes)
      return DataLoader(Subset(self.dataset, indices),
                        batch_size=batch_size, shuffle=shuffle)




