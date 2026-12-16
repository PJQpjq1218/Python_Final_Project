"""Report-only schematics and retrieval illustration built with matplotlib."""
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


IMAGE = '#e8f1fb'
TEXT = '#eaf6ec'
SHARED = '#f3edf9'
EDGE = '#3b4a5a'
INK = '#17212b'
MUTED = '#33404d'


def _box(ax, x, y, width, height, title, detail='', color='white', title_size=8.6, detail_size=6.8):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle='round,pad=0.035,rounding_size=0.35',
        linewidth=1.0, edgecolor=EDGE, facecolor=color,
    ))
    if detail:
        title_y = 0.73 if '\n' in detail else 0.62
        detail_y = 0.28 if '\n' in detail else 0.25
        ax.text(x + width / 2, y + height * title_y, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=INK)
        ax.text(x + width / 2, y + height * detail_y, detail, ha='center', va='center',
                fontsize=detail_size, color=MUTED)
    else:
        ax.text(x + width / 2, y + height / 2, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=INK)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
        linewidth=1.0, color=EDGE, shrinkA=0, shrinkB=0,
    ))


def draw_architecture(path):
    """Compact, print-sized overview of the two towers and the shared objective."""
    fig, ax = plt.subplots(figsize=(7.6, 3.35), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(1.0, 50)
    ax.axis('off')

    # Tower headers
    _box(ax, 1.5, 45.4, 47.0, 3.3,
         'Image tower · ViT-B/32 (12 layers, width 768)', color=IMAGE, title_size=8.5)
    _box(ax, 51.5, 45.4, 47.0, 3.3,
         'Text tower · 12 layers, width 512 (causal)', color=TEXT, title_size=8.5)

    # Image tower, row 1
    _box(ax, 1.5, 35.6, 10.2, 6.4, 'Image', '224 × 224', IMAGE)
    _box(ax, 14.1, 35.6, 14.6, 6.4, 'Patch embed', '49 patches\n+ CLS + pos', IMAGE)
    _box(ax, 31.1, 35.6, 14.9, 6.4, '12× Block', '12 heads, width 768', IMAGE)
    _arrow(ax, 11.7, 38.8, 14.1, 38.8)
    _arrow(ax, 28.7, 38.8, 31.1, 38.8)

    # Image tower, row 2: CLS pooling -> normalize/project
    _box(ax, 29.4, 25.5, 9.0, 6.2, 'CLS', 'token 0', IMAGE)
    _box(ax, 39.0, 25.5, 9.5, 6.2, 'LN + proj', '768 → 512\nL2 norm', IMAGE)
    _arrow(ax, 34.0, 35.6, 34.0, 31.7)
    _arrow(ax, 38.4, 28.6, 39.0, 28.6)

    # Text tower, row 1
    _box(ax, 51.5, 35.6, 11.7, 6.4, 'Text', 'caption +\nheadline', TEXT)
    _box(ax, 65.2, 35.6, 10.2, 6.4, 'BPE', '77 token ids', TEXT)
    _box(ax, 77.6, 35.6, 20.9, 6.4, '12× causal block', '8 heads, width 512', TEXT)
    _arrow(ax, 63.2, 38.8, 65.2, 38.8)
    _arrow(ax, 75.4, 38.8, 77.6, 38.8)

    # Text tower, row 2: first EOT pooling -> normalize/project
    _box(ax, 77.6, 25.5, 9.3, 6.2, 'EOT', 'first 49407', TEXT)
    _box(ax, 88.5, 25.5, 10.0, 6.2, 'LN + proj', '512 → 512\nL2 norm', TEXT)
    _arrow(ax, 82.2, 35.6, 82.2, 31.7)
    _arrow(ax, 86.9, 28.6, 88.5, 28.6)

    # Shared space (the projection boxes already apply L2 normalization)
    _box(ax, 1.5, 2.0, 97.0, 10.6,
         'Shared embedding space  ·  cosine retrieval and symmetric CLIP loss',
         r'$I, T \in R^{B\times 512}$;  every row has unit L2 norm' + '\n' +
         r'$S = I T^{\top}$;  top-1 over columns for text→image, rows for image→text;  '
         r'$\tau = \exp(\mathrm{logit\_scale}) = 100$',
         SHARED, title_size=8.6, detail_size=7.0)
    _arrow(ax, 43.75, 25.5, 43.75, 12.6)
    _arrow(ax, 93.5, 25.5, 93.5, 12.6)

    ax.text(1.5, 21.6, '12 heads, Pre-LN, GELU MLP', fontsize=6.8, color=MUTED)
    ax.text(51.5, 21.6, 'causal self-attention, no padding-key mask', fontsize=6.8, color=MUTED)

    fig.subplots_adjust(left=0.006, right=0.994, top=0.995, bottom=0.005)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def draw_retrieval_examples(cases, output):
    """One text->image and one image->text success, large enough to read in print."""
    selected = [cases[2], cases[7]]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.4), dpi=240)
    for axis, case in zip(axes, selected):
        image = Image.open(case['image_path']).convert('RGB')
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color('#b8c2cc')
            spine.set_linewidth(0.8)

        if case['direction'] == 'text_to_image':
            query = case['query_text']
            suffix = ''
            if len(query) > 58:
                boundary = query.find('. ')
                query = query[:boundary + 1] if boundary >= 0 else query[:55].rstrip() + '...'
                suffix = ' (truncated)'
            title = case['case_id'] + ' · query text' + suffix + '\n' + textwrap.fill(query, 44)
            output_label = 'Top-1 image'
        else:
            title = case['case_id'] + ' · query image'
            output_label = 'Top-1 text'
        axis.set_title(title, fontsize=8.2, loc='left', color=INK, pad=5)
        axis.set_xlabel(
            f"{output_label}: {textwrap.fill(case['top1_headline'], 42)}\n"
            f"Score = {case['score']:.4f}",
            fontsize=8.2, labelpad=5, color=INK,
        )

    fig.tight_layout(pad=1.0, h_pad=1.3, w_pad=1.0)
    fig.savefig(output, facecolor='white', bbox_inches='tight')
    plt.close(fig)
