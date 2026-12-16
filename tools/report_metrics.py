"""Reproduce the numerical evidence and figures used in the report.

Run from the repository root:

    python tools/report_metrics.py

The encoder never reads reference.npz; it is used here only to score the
completed NumPy implementation against the teacher's FP32 outputs.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clip import CLIP  # noqa: E402
from report_figures import (  # noqa: E402
    draw_architecture,
    draw_retrieval_examples,
)

FONT = 'C:/Windows/Fonts/msyh.ttc'


def ui_font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def errors(actual, expected):
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {
        'shape': list(actual.shape),
        'dtype': str(actual.dtype),
        'max_abs': float(difference.max()),
        'mean_abs': float(difference.mean()),
    }


def draw_patch_grid(path, output, title):
    image = Image.open(path).convert('RGB')
    width, height = image.size
    if width <= height:
        size = (224, int(224 * height / width))
    else:
        size = (int(224 * width / height), 224)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left = round((size[0] - 224) / 2)
    top = round((size[1] - 224) / 2)
    image = image.crop((left, top, left + 224, top + 224))

    scale = 3
    side = 224 * scale
    header = 52
    canvas = Image.new('RGB', (side, side + header), 'white')
    canvas.paste(image.resize((side, side), Image.Resampling.NEAREST), (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 12), title, font=ui_font(21), fill=(15, 25, 35))
    for index in range(49):
        row, column = divmod(index, 7)
        x, y = column * 32 * scale, row * 32 * scale + header
        draw.rectangle([x, y, x + 32 * scale, y + 32 * scale], outline=(255, 220, 0), width=2)
        draw.text((x + 8, y + 5), str(index), font=ui_font(20), fill=(255, 255, 0),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    canvas.save(output)


def main():
    references_path = ROOT / 'demo_data/reference.npz'
    cases_path = ROOT / 'demo_data/cases.json'
    with cases_path.open(encoding='utf-8') as handle:
        demo = json.load(handle)

    start = time.perf_counter()
    model = CLIP()
    load_seconds = time.perf_counter() - start

    paths = [ROOT / 'demo_data' / row['image'] for row in demo['gallery']]
    texts = [row['text'] for row in demo['gallery']]
    with np.load(references_path, allow_pickle=False) as data:
        reference = {key: data[key] for key in data.files}

    preprocess_start = time.perf_counter()
    images = model.preprocess_image(paths[0])
    for path in paths[1:]:
        images = np.concatenate((images, model.preprocess_image(path)), axis=0)
    transform_seconds = time.perf_counter() - preprocess_start
    tokens = model.preprocess_text(texts)

    start = time.perf_counter()
    image_features = model.image_encoder(images)
    image_seconds = time.perf_counter() - start

    start = time.perf_counter()
    text_features = model.text_encoder(tokens)
    text_seconds = time.perf_counter() - start

    diagonal = (image_features * text_features).sum(axis=1)
    similarity = image_features @ text_features.T
    off_diagonal = similarity[~np.eye(len(similarity), dtype=bool)]
    norms = np.sqrt((image_features.astype(np.float64) ** 2).sum(axis=1))
    text_norms = np.sqrt((text_features.astype(np.float64) ** 2).sum(axis=1))

    cases = []
    for case in demo['cases']:
        query_index = case['query_index']
        if case['direction'] == 'text_to_image':
            scores = similarity[:, query_index]
        else:
            scores = similarity[query_index, :]
        order = model.rank(scores)
        top = int(order[0])
        top_score = float(scores[top])
        margin = top_score - float(scores[int(order[1])])
        cases.append({
            'case_id': case['case_id'],
            'direction': case['direction'],
            'expected_article_id': case['expected_article_id'],
            'expected_headline': demo['gallery'][query_index]['headline'],
            'top1_article_id': demo['gallery'][top]['article_id'],
            'top1_headline': demo['gallery'][top]['headline'],
            'top1_correct': demo['gallery'][top]['article_id'] == case['expected_article_id'],
            'score': top_score,
            'second_score': float(scores[int(order[1])]),
            'margin': margin,
            'query_text': demo['gallery'][query_index]['text'][:78] + '…'
            if case['direction'] == 'text_to_image' and len(demo['gallery'][query_index]['text']) > 78
            else demo['gallery'][query_index]['text'],
            'image_path': str(paths[query_index]),
            'direction_label': 'text → image' if case['direction'] == 'text_to_image' else 'image → text',
        })

    summary = {
        'model': {
            'name': 'fine-tuned OpenCLIP ViT-B-32',
            'parameters': int(sum(value.size for value in model.weights.values())),
            'embedding_dim': 512,
            'vocabulary': 49408,
            'logit_scale': float(np.exp(model.weights['logit_scale'])),
        },
        'tokens': errors(tokens, reference['tokens']),
        'image_embeddings': errors(image_features, reference['image_embeddings']),
        'text_embeddings': errors(text_features, reference['text_embeddings']),
        'loss': model.contrastive_loss(image_features, text_features),
        'similarity': {
            'diagonal_min': float(diagonal.min()),
            'diagonal_max': float(diagonal.max()),
            'diagonal_mean': float(diagonal.mean()),
            'off_diagonal_mean': float(off_diagonal.mean()),
            'off_diagonal_max': float(off_diagonal.max()),
        },
        'norms': {
            'image_min': float(norms.min()),
            'image_max': float(norms.max()),
            'text_min': float(text_norms.min()),
            'text_max': float(text_norms.max()),
        },
        'timing': {
            'model_load_seconds': load_seconds,
            'image_preprocess_seconds': transform_seconds,
            'ten_images_seconds': image_seconds,
            'ten_texts_seconds': text_seconds,
        },
        'cases': cases,
        'passed': sum(case['top1_correct'] for case in cases),
        'candidate_count': len(demo['gallery']),
        'environment': {
            'python': sys.version.split()[0],
            'numpy': np.__version__,
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': __import__('os').cpu_count(),
        },
    }

    docs = ROOT / 'docs'
    figures = docs / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    (docs / 'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    draw_architecture(figures / 'architecture.png')
    draw_patch_grid(paths[7], figures / 'patch_order.png',
                    '熊猫图片 → 7×7 个 32×32 patch（编号 = 输出行号）')
    draw_retrieval_examples(cases, figures / 'retrieval_examples.png')

    print(f"load {load_seconds:.2f}s; 10 images {image_seconds:.2f}s; 10 texts {text_seconds:.2f}s")
    for key in ('tokens', 'image_embeddings', 'text_embeddings'):
        row = summary[key]
        print(f"{key:18} max_abs={row['max_abs']:.3e} mean_abs={row['mean_abs']:.3e} {row['shape']}")
    print(f"loss={summary['loss']:.8e}; diagonal cosine {summary['similarity']['diagonal_min']:.6f}"
          f"..{summary['similarity']['diagonal_max']:.6f}; off-diagonal max "
          f"{summary['similarity']['off_diagonal_max']:.6f}")
    print(f"norms image {norms.min():.8f}..{norms.max():.8f}; text {text_norms.min():.8f}..{text_norms.max():.8f}")
    print(f"top-1 correct: {summary['passed']}/{len(cases)}")
    for case in cases:
        print(f"  {case['case_id']} {case['direction_label']:13} score={case['score']:.5f} "
              f"margin={case['margin']:.5f} {case['top1_correct']} {case['top1_headline']}")


if __name__ == '__main__':
    main()
