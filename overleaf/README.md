# 实验报告 Overleaf 工程

本目录是课程 `Experiment_Report_Template_SZU_Python2026(3).zip` 模板的可编辑版本，入口文件为 `main.tex`。

## 在 Overleaf 中编译

1. 登录 Overleaf，新建项目，选择 **Upload Project**。
2. 上传 `docs/report_overleaf.zip`（压缩包根目录即本目录）。
3. 打开项目的 Menu，将 **Compiler** 设为 **XeLaTeX**；项目已带 `latexmkrc`，通常会自动选择 XeLaTeX。
4. 点击 **Recompile**。首次编译会加载 `Noto Serif CJK SC` 字体和中文宏包，约需十余秒。

模板封面、页眉页脚、批阅页和“教务处制”均保留；封面已填入课程、项目、学院、专业、指导教师、报告人和学号。实验日期可按实际情况在 `main.tex` 的 `titlepage` 中修改。

## 文件

- `main.tex`：报告正文与版式（XeLaTeX）。
- `figs/architecture.png`：双塔与共享空间示意图。
- `figs/patch_order.png`：7×7 patch 与输出行号。
- `figs/retrieval_examples.png`：以文搜图和以图搜文各一个实例。
- `latexmkrc`：指定 XeLaTeX。

正文共 5 页（封面和批阅页不计），满足“正文 10 页以内”的要求。报告引用的实测数据来自仓库的 `tools/report_metrics.py`，原始数据见 `docs/metrics.json`。
