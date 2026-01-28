import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import time


def print_sample_weights_and_bias(layer, sample_count: int = 10):
    try:
        w = layer.weight.detach().cpu().numpy()
        print(f"First conv layer weight shape: {w.shape}")
        flat = w.flatten()
        print("Sample weights:", np.array2string(flat[:sample_count], precision=6, separator=', '))
    except Exception as e:
        print("Could not read weights:", e)

    if hasattr(layer, 'bias') and layer.bias is not None:
        try:
            b = layer.bias.detach().cpu().numpy()
            print(f"First conv layer bias shape: {b.shape}")
            print("Sample bias:", np.array2string(b.flatten()[:sample_count], precision=6, separator=', '))
        except Exception as e:
            print("Could not read bias:", e)


def find_first_conv(model):
    for m in model.model.modules():
        if isinstance(m, nn.Conv2d):
            return m
    # احتياطي: حاول مسارات السمات الشائعة داخل هيكل النموذج
    try:
        candidate = getattr(model.model, '0', None)
        if candidate is not None:
            if hasattr(candidate, 'conv'):
                return candidate.conv
            if hasattr(candidate, 'm') and hasattr(candidate.m, 'conv'):
                return candidate.m.conv
    except Exception:
        pass
    return None


def try_get_hyperparams(model):
    lr = None
    optimizer = None
    # محاولة البحث في مواقع محتملة داخل كائن النموذج (Ultralytics أو أغلفة أخرى)
    candidates = []
    candidates.append(getattr(model, 'args', None))
    candidates.append(getattr(model, 'trainer', None))
    candidates.append(getattr(model, 'yaml', None))
    candidates.append(getattr(model, 'model', None))

    for c in candidates:
        if c is None:
            continue
        # في حال كان الكائن شبيهاً بالقاموس (dict-like)
        try:
            if isinstance(c, dict):
                if lr is None and 'lr' in c:
                    lr = c.get('lr')
                if optimizer is None and 'optimizer' in c:
                    optimizer = c.get('optimizer')
        except Exception:
            pass
        # الوصول عبر السمات (attributes)
        try:
            if lr is None and hasattr(c, 'lr'):
                lr = getattr(c, 'lr')
            if optimizer is None and hasattr(c, 'optimizer'):
                optimizer = getattr(c, 'optimizer')
            if lr is None and hasattr(c, 'hyp') and isinstance(getattr(c, 'hyp'), dict):
                hyp = getattr(c, 'hyp')
                lr = lr or hyp.get('lr0') or hyp.get('lr')
        except Exception:
            pass

    return lr, optimizer


def main():
    cwd = os.getcwd()
    images_dir = os.path.join(cwd, 'images')
    results_dir = os.path.join(cwd, 'final_results')
    os.makedirs(results_dir, exist_ok=True)

    print("Initializing YOLOv8n model (will download weights if needed)...")
    model = YOLO('yolov8n.pt')
    # بنية YOLOv8 تستخدم دالة التفعيل SiLU (Sigmoid-weighted Linear Unit).
    # تُستخدم SiLU في الـ backbone و head في تنفيذات YOLOv8.

    # عرض معلومات النموذج وملخص الطبقات المطلوب للمناقشة
    print('\n=== Model Info (model.info()) ===')
    try:
        model.info()
    except Exception as e:
        print('model.info() failed:', e)

    print('\n=== Model Summary (model.summary()) ===')
    try:
        # بعض إصدارات Ultralytics توفر دالة الملخص على كائن YOLO مباشرة، وأخرى على النموذج الداخلي
        if hasattr(model, 'summary'):
            model.summary()
        elif hasattr(model, 'model') and hasattr(model.model, 'summary'):
            model.model.summary()
        else:
            print('Model summary not available in this Ultralytics version.')
    except Exception as e:
        print('model.summary() failed:', e)

    # طباعة أن النموذج مدرّب مسبقًا على مجموعة بيانات COCO
    print('\nNote: This YOLOv8n model is pretrained on the COCO dataset.')

    # Attempt to read learning rate and optimizer
    lr, opt = try_get_hyperparams(model)
    print('\n=== Training hyperparameters / optimizer info ===')
    if lr is not None:
        print(f'Detected Learning Rate (lr): {lr}')
    else:
        print('Learning Rate: Not found in model attributes. Typical default for YOLOv8 training: lr=0.01')

    if opt is not None:
        print(f'Detected Optimizer: {opt}')
    else:
        print('Optimizer: Not found in model attributes. Typical default for YOLOv8: SGD or AdamW')

    # استخراج أوزان وازاحات الطبقة التلافيفية الأولى (Conv2d)
    print('\n=== Extracting first convolutional layer weights/bias ===')
    first_conv = find_first_conv(model)
    if first_conv is None:
        print('Could not locate a Conv2d layer in model.model. Structure may differ.')
    else:
        print('Located first Conv2d layer. Printing sample values:')
        print_sample_weights_and_bias(first_conv, sample_count=12)
    # تشغيل الكشف على جميع الصور في مجلد images التي تنتهي بصيغ PNG أو JPG
    print('\n=== Running detection on images ===')
    files = [f for f in os.listdir(images_dir)
             if os.path.isfile(os.path.join(images_dir, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    files.sort()
    if not files:
        print('No PNG/JPG images found in images folder.')

    for fname in files:
        img_path = os.path.join(images_dir, fname)

        if not os.path.exists(img_path):
            print(f"Warning: image not found: {img_path} - skipping.")
            continue
        print(f"\nProcessing {fname}...")
        try:
            # ضبط عتبة الثقة إلى 0.5 لرفع دقة الاكتشاف
            start_time = time.time()
            results = model(img_path, conf=0.5)
            elapsed_ms = (time.time() - start_time) * 1000.0
        except Exception as e:
            print(f"Model inference failed on {fname}:", e)
            continue

        if len(results) == 0:
            print('No results returned by model for this image.')
            continue

        r = results[0]

        # طباعة أسماء الكائنات المكتشفة ونسب الثقة
        try:
            boxes = getattr(r, 'boxes', None)
            if boxes is None or len(boxes) == 0:
                print('لا توجد أجسام مكتشفة.')
            else:
                # الحقول boxes.cls و boxes.conf على شكل Tensors
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                for cid, conf in zip(cls_ids, confs):
                    name = model.names[cid] if hasattr(model, 'names') else str(cid)
                    # Print standardized English output for terminal
                    print(f'Object found: {name} | Confidence: {conf:.2f}')
                    # Clear messages for car or horse
                    if name.lower() == 'car':
                        print(f'*** Car detected — Confidence: {conf:.2f} ***')
                    if name.lower() == 'horse':
                        print(f'*** Horse detected — Confidence: {conf:.2f} ***')
                # print processing time for this image
                try:
                    print(f'Processing time: {elapsed_ms:.1f} ms')
                except Exception:
                    pass
        except Exception as e:
            print('تعذر تحليل نتائج الكشف:', e)

        # Save annotated image to final_results
        try:
            annotated = r.plot()
            # تعيد r.plot() صورة بصيغة RGB (numpy). تحويلها إلى BGR لحفظها عبر OpenCV
            if annotated is not None:
                annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
                out_path = os.path.join(results_dir, fname)
                cv2.imwrite(out_path, annotated_bgr)
                print(f'Annotated result saved to {out_path}')
            else:
                print('Plot returned no annotated image; result not saved.')
        except Exception as e:
            print('Could not save annotated image:', e)


if __name__ == '__main__':
    main()
