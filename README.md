# NumPy OpenCLIP ViT-B/32 双向图文检索

课程大项目（Final Project）。在不使用 PyTorch、OpenCLIP 或 SciPy 的前提下，只用 **NumPy** 补齐并运行真实微调 OpenCLIP **ViT-B/32** 的图像塔、文本塔和对比学习目标，实现“以文搜图”和“以图搜文”两个方向的检索。

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![NumPy](https://img.shields.io/badge/NumPy-2.3.5-013243) ![tests](https://img.shields.io/badge/reference%20check-PASS-success)

代码仓库：[https://github.com/PJQpjq1218/Python_Final_Project](https://github.com/PJQpjq1218/Python_Final_Project)

## 已完成内容

课程框架共设置 9 个练习、45 个步骤空位。所有 TODO 均已补全，未修改预处理、LayerNorm、GELU、权重加载、排序和测试等已提供部分。

| 练习 | 文件与方法 | 实现内容 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | `[B,3,224,224] → [B,49,3072]`，先列后行、块内按 `C,H,W` 展开 |
| TODO-02 | `MultiHeadAttention.split_heads` | 连续 64 维切分为 12/8 个头，并将头轴移到 token 轴前 |
| TODO-03 | `MultiHeadAttention.__call__` | QKV 合并投影、缩放点积、数值稳定 softmax、头合并、输出投影 |
| TODO-04 | `TransformerBlock.__call__` | Pre-LN 的两条残差路径与 `GELU` MLP |
| TODO-05 | `ImageEncoder.embed` | patch 线性投影、拼接 CLS、加位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 12 层视觉 Transformer、取 CLS、`ln_post`、`visual.proj`、L2 归一化 |
| TODO-07 | `TextEncoder.__call__` | 12 层因果文本 Transformer、定位首个 EOT、`text_projection`、L2 归一化 |
| TODO-08 | `CLIP.similarity` | 归一化图文特征的余弦相似度矩阵 |
| TODO-09 | `CLIP.contrastive_loss` | 图像→文本、文本→图像两个方向的对称交叉熵 |

## 实测结果

运行 `python test.py --check`，10 张图、10 段文本和 10 个精选双向检索样例全部通过：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

数值对齐（独立教师 FP32 参考）：

| 项目 | 形状 | 最大绝对误差 | 平均绝对误差 |
| --- | --- | ---: | ---: |
| BPE token | `[10,77]` | 0 | 0 |
| 图像特征 | `[10,512]` | `3.786e-07` | `6.015e-08` |
| 文本特征 | `[10,512]` | `2.850e-07` | `4.334e-08` |

其他实测指标：

- 图像/文本特征 L2 范数均在 `0.99999996–1.00000007`。
- 配对余弦相似度 `0.743207–0.811886`，非配对最大 `0.678944`。
- 10 张图批量编码约 **3.2 s**，10 段文本批量编码约 **3.2 s**（CPU，OpenBLAS；测试机器为 24 线程，未启用 GPU）。
- 10/10 双向 Top-1 正确；Top-1 与第二名的余弦分数间隔为 `0.0962–0.2384`。
- 以上是课程精选的 10 个成功样例，不代表 20,000 条完整图库上的准确率。

## 运行

环境：Python ≥ 3.10（实测 3.12.14）、`numpy>=1.24,<3`（实测 2.3.5）、`Pillow>=9.2,<13`（实测 12.3.0）。不需要 GPU，也不导入 PyTorch/OpenCLIP。

```powershell
python -m pip install -r requirements.txt

# 1) 数值参考 + 5 个以文搜图 + 5 个以图搜文
python test.py --check

# 2) 任意文本查询：只输出最佳图片路径
python test.py --text "a panda relaxing in a park"

# 3) 任意图片查询：输出最佳 caption 与 headline
python test.py --image "C:\path\to\photo.jpg"

# 4) 连续交互；输入 q 退出
python test.py --interactive

# 5) 导出检索结果（图片、caption/headline、results.json）
python test.py --text "a basketball player" --output results
```

也可以不显式指定方向：交互模式会判断输入是否为本地图片路径，否则按文本处理；输入前加 `text:` 或 `image:` 可强制方向。

## 数据、权重与仓库大小

仓库包含全部代码、10 条 demo 图文样例和教师提供的独立参考特征。两个大文件按课程要求不重复托管：

| 文件 | 大小 | SHA-256 | 获取方式 |
| --- | ---: | --- | --- |
| `openclip.npz` | 613,030,292 B | `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd` | 从课程 `Python_Final_Project.zip` 解压后放到仓库根目录 |
| `data.csv` | 23,904,875 B | 见原压缩包 | 可选；仅在恢复 20,000 条完整图库时使用 |

`openclip.npz` 是唯一的 151,277,313 参数 FP32 微调模型，同时含原始 BPE merges。它超过 GitHub 单文件 100 MB 限制，因此未纳入 Git；`demo_data/reference.npz` 是教师独立参考输出，仅用于测试，不参与编码器计算。

若仓库缺少该文件，`python test.py --check` 会明确报错；将权重放到根目录后即可复现。

## 目录结构

```text
.
├── clip.py                  # 加载、余弦相似度、对称 CLIP loss、排序
├── image_encoder.py         # 视觉塔：patchify、MHA、Transformer、图像编码
├── text_encoder.py          # 文本塔：词/位置嵌入、因果层、EOT 池化
├── preprocess_image.py      # 短边缩放、中心裁剪、OpenCLIP 归一化
├── preprocess_text.py       # 49,408 词表 byte-level BPE、77 长度补齐
├── test.py                  # 参考检查、10 个检索样例、交互/导出入口
├── demo_data/               # 10 张图片、cases.json、reference.npz、来源说明
├── tools/
│   ├── report_metrics.py    # 复现报告数值与插图
│   └── report_figures.py    # 架构/检索示意图
├── docs/
│   ├── metrics.json         # 完整实测数据
│   ├── check.txt            # test.py --check 的原始输出
│   ├── figures/             # 架构图、patch 编号图、检索样例图
│   ├── report.pdf           # 实验报告（共 7 页，正文 5 页）
│   └── report_overleaf.zip  # 可直接上传 Overleaf 的 XeLaTeX 工程
├── report.pdf               # 报告 PDF 的根目录副本
├── requirements.txt
└── README.md
```

## 复现报告数据与插图

```powershell
python -m pip install -r requirements-report.txt
python tools/report_metrics.py
```

该脚本不读取参考答案来驱动编码器，只把 `reference.npz` 当作评分标尺；它生成 `docs/metrics.json`、`docs/figures/architecture.png`、`docs/figures/patch_order.png` 和 `docs/figures/retrieval_examples.png`。报告中的误差、分数、耗时均来自该脚本。

## 实现细节与易错点

1. **权重布局不同**：Transformer 线性层是 `[out,in]`，用 `W.T`；只有 `visual.proj` 和 `text_projection` 是 `[in,out]`，不可转置。
2. **head 是连续切分**：`[B,L,D] → [B,L,H,64] → [B,H,L,64]`；按步长交错切分会得到“形状正确、语义错误”的结果。
3. **4D 张量不能直接 `.T`**：`k.T` 会反转全部四个轴，必须使用 `k.transpose(0,1,3,2)`。
4. **patch 的顺序与展平**：`[B,3,7,32,7,32] → [B,7,7,3,32,32] → [B,49,3072]`，块序号从左上到右下，块内为 `C,H,W`。
5. **文本因果注意力**：12 层均以 `causal=True` 调用；不构造 padding-key mask，EOT 之前的历史被保留、之后全部屏蔽。
6. **EOT 池化**：取每个样本**第一个** `49407`，再 `ln_final`、`text_projection`、L2 归一化；投影权重不要转置。
7. **数值稳定**：softmax 先减行最大值；CLIP loss 同样先减最大值；全程维持 float32。
8. **性能限制**：课程提供的 `GELU` 用 Python 循环逐元素调用 `math.erf`，是主要耗时；为保持与参考的数值与教学约定一致，没有替换成近似公式。

## 实验报告

报告使用课程模板 `Experiment_Report_Template_SZU_Python2026(3).zip` 编写为可直接在 Overleaf 编译的 XeLaTeX 工程。源码在 `overleaf/`，打包文件在 `docs/report_overleaf.zip`；`docs/report.pdf` 是按同一模板、同一字体和同一份 `main.tex` 预编译的 7 页版本（封面 1 页 + 正文 5 页 + 批阅页 1 页）。

Overleaf 复现步骤：

1. 注册/登录 Overleaf，新建项目并选择 **Upload Project**。
2. 上传 `docs/report_overleaf.zip`，编译器选择 **XeLaTeX**（工程自带 `latexmkrc`）。
3. 重新编译即可得到相同的 PDF。

报告引用的三张插图、实测数据和代码检查日志均保存在仓库中；模板页眉页脚、封面和批阅页保持原样。

## 引用与致谢

模型、数据、10 样例参考特征和代码框架均由深圳大学 Python 程序设计课程提供；本仓库只补全 TODO 实现、测试与实验报告。课程模板由 Chao Fan、Kewei Ou 与 Ting Shu 制作。
