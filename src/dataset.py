
# Load GTSRB
train_dataset = datasets.GTSRB(
    root="./data", split="train",
    transform=train_transforms, download=True
)
test_dataset = datasets.GTSRB(
    root="./data", split="test",
    transform=test_transforms, download=True
)

# Build splitters
train_splitter = TaskSplitter(train_dataset, n_classes=43, classes_per_task=8)
test_splitter  = TaskSplitter(test_dataset,  n_classes=43, classes_per_task=8)
