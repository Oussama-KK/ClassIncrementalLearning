# Class-Incremental Learning for Traffic Sign Recognition

## 1. Introduction

When a classifier learns to recognize new classes, its accuracy on previously learned classes can drop sharply. This phenomenon, known as *catastrophic forgetting*, is a central challenge in class-incremental learning.

This project investigates catastrophic forgetting in traffic sign recognition using a pretrained ResNet-18. The model first learns to recognize 13 sign classes. Five new classes are then introduced at each stage until the model must distinguish all 43.

We compare four training approaches. **Fine-Tuning** updates the model using only examples from the new classes. **Rehearsal** combines these new examples with a small set of stored images from earlier classes. **Rehearsal with Knowledge Distillation** also encourages the updated model to preserve the previous model’s predictions for earlier classes. Finally, the **All Seen baseline** trains a fresh pretrained model at each stage using all available examples from both old and new classes. This baseline helps us assess how much accuracy can be retained when access to past examples is limited.

## 2. Dataset and Experimental Setup

The German Traffic Sign Recognition Benchmark (GTSRB) contains 43 sign classes. Training begins with 13 classes at task T0. Each of the next six tasks introduces five more, so the classifier must distinguish all 43 classes by T6.

All four methods use a pretrained ResNet-18. The default training configuration uses 64 × 64 images, batches of 64, and stochastic gradient descent. Training runs for up to 50 epochs on T0 and 30 epochs per subsequent task, with early stopping based on validation loss.

After each task, we measure the percentage of correctly classified images in the official test set across **all classes introduced so far**. At T1, for example, the test covers all 18 classes, including the original 13. This common test protocol allows direct comparison across methods even though their training data differ.

## 3. Methods

| Approach | How it works |
| --- | --- |
| **Fine-Tuning** | Expand the previous model’s classifier to include the new classes, then train using **only new-class images**. The classification loss encourages correct predictions for these images, with no explicit mechanism to preserve earlier knowledge. |
| **All Seen baseline** | Start from a fresh pretrained ResNet-18 at each stage and train on **all available images from both old and new classes**. This provides a reference for the accuracy achievable with access to the full training history. |
| **Rehearsal** | Retain up to **430 labeled images from earlier classes** and mix them with new-class images during training. A classification loss compares predictions with the correct labels of both groups. Revisiting stored examples helps the model preserve its recognition of earlier classes. |
| **Rehearsal + Knowledge Distillation** | Use the **same mixture of new and stored images**, while keeping a frozen copy of the previous model as a teacher. Train with a combined loss, $L_{\text{total}} = L_{\text{classification}} + \lambda L_{\text{distillation}}$. The classification term encourages correct predictions from labels. The distillation term penalizes differences between the updated model’s and teacher’s predicted probabilities for earlier classes. The weight $\lambda$ controls this additional guidance, and only the updated model’s weights change. |

## 4. Results and Discussion

The figure presents the main result of this project, showing test accuracy on all classes learned so far after each incremental task.

![Comparison of the four learning methods](incremental_comparison.png)

*Figure 1. Test accuracy after each task, measured over all traffic sign classes introduced by that stage.*

**All Seen remains the reference**, maintaining approximately 95–97% accuracy throughout the experiment. At each stage, a fresh pretrained model is trained on all available examples from both old and new classes. This continued access to the complete training history produces the highest overall accuracy.

**Fine-Tuning shows a sharp decline consistent with catastrophic forgetting.** Accuracy drops from approximately 97% at T0 to 21% at T1, when the first new classes are introduced, and finishes near 8%. Training exclusively on new classes substantially reduces the model’s ability to classify the full set of previously encountered signs.

**Both rehearsal approaches greatly limit this performance degradation.** By repeatedly including stored examples from earlier classes, they maintain supervision for old categories while learning new ones. Rehearsal finishes at approximately 91% accuracy, while Rehearsal + Knowledge Distillation reaches about 88%.

**Rehearsal slightly outperforms Rehearsal + Knowledge Distillation under the tested settings.** One possible explanation is that replay already provides sufficient guidance for retaining earlier knowledge, while the additional distillation loss constrains the model’s adaptation to new classes. Matching the previous model’s predictions may also preserve some of its errors. These explanations remain hypotheses. Further experiments varying the distillation weight and temperature, and repeating training across several random seeds, would help explain the observed gap.

## 5. Conclusion

For this 43-class experiment, replaying a small set of labeled examples preserved much of the performance achieved by retraining with the full history. Among the methods with limited access to past data, rehearsal alone achieved the highest final test accuracy.

## 6. Project Structure and Usage

The four `train_*.py` scripts run the experiments. The `data/` and `preprocessing/` folders prepare the images and task splits, `models/` defines the classifier, and `methods/`, `memory/`, and `losses/` implement the learning strategies. The shared training loop is in `training/`.

From the project root, install the dependencies, train each method, and generate the comparison figure. The training scripts download GTSRB on first use.

```bash
python -m pip install -r requirements.txt
python train_fine_tuning.py
python train_all_seen.py
python train_rehearsal.py
python train_rehearsal_kd.py
python compare_models.py
```

Each run writes metrics, plots, and checkpoints under `outputs/` by default. Rerun the same training command with the same settings and output folder to resume from the last completed epoch in `checkpoints/latest.pt`. The file `best.pt` tracks the lowest training loss for the current task. The reported test scores use the validation-selected weights saved as `t0.pth` through `t6.pth`. The comparison figure and its CSV are in `outputs/comparisons/` under the corresponding comparison run.

## 7. References and Acknowledgments

- Stallkamp, J., Schlipsing, M., Salmen, J., and Igel, C. (2011). [The German Traffic Sign Recognition Benchmark: A Multi-Class Classification Competition](https://www.ini.rub.de/upload/file/1470692848_f03494010c16c36bab9e/StallkampEtAl_GTSRB_IJCNN2011.pdf).
- He, K., Zhang, X., Ren, S., and Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Hinton, G., Vinyals, O., and Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
