"""Model 3: replay plus old-class distillation from a frozen teacher."""
import copy
import torch
from losses.classification import classification_loss
from losses.distillation import distillation_loss

METHOD_NAME = "Rehearsal + Knowledge Distillation"
OUTPUT_SLUG = "rehearsal_kd"


def make_teacher(previous_student):
    teacher = copy.deepcopy(previous_student)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def compute_losses(student_logits, labels, images, teacher, old_class_count,
                   temperature=2.0, weight=1.0):
    """Return combined CE+KD loss used to update the student."""
    ce = classification_loss(student_logits, labels)
    if teacher is None:
        return {"total_loss": ce}
    with torch.no_grad():
        teacher_logits = teacher(images)
    kd = distillation_loss(student_logits, teacher_logits, old_class_count, temperature)
    return {"total_loss": ce + weight * kd}
