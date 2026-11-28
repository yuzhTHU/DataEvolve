# 目录约定

1. 根目录尽量保持整洁。如无必要，尽量避免在根目录中新增其它文件或文件夹
2. `data` 目录用于存储数据
3. `notes/YYMMDD*.md` 用于记录想法、尝试、关键实验结果
4. `papers/*.pdf` 用于存储相关文献以供查阅
5. `src/` 用于存储代码
6. `tests/` 用于存储单元测试和集成测试
7. `venv/` 用于 Python 环境
8. `analysis/YYMMDD*.ipynb` 用于管理分析实验结果的 Notebook；Notebook 绘制的图片保存到 `results/analysis/{ipynb-name}/*.{svg,png,pdf}` 中。绘图约定详见下文
9. `scripts/YYMMDD*.py` 用于存储实验脚本；启动参数、实验结果、运行日志等信息保存到 `results/scripts/{py-name}/{运行标识，如 YYMMDD-HHMMSS-ExpName}/` 目录中
10. 每个 `scripts/YYMMDD*.py` 搭配一个 `scripts/YYMMDD*.sh`，允许用户通过调用 `scripts/YYMMDD*.sh` 以启动 `scripts/YYMMDD*.py`。`scripts/YYMMDD*.sh` 的内容应当尽量简洁，例如，可以只包含一个 `python scripts/YYMMDD*.py --key1 args1 --key2 args2` 指令。


# 绘图约定

1. 使用 jupyter notebook 绘图
2. 使用 DPI=300
3. 视 Axes 内容的复杂程度，将 axes-width 设置为 {4cm, 6cm, 8cm}；宽高比设置为 {1, 1.414, 1.618, 2}。对于包含 colorbar 的 axes，这里的 axes-width 和宽高比不包含 colorbar 的尺寸。
4. 一个 figure 中最好包含至少 2 个 panel。除非用户要求，否则尽量避免绘制只包含单个 panel 的 figure。
5. 除非相邻 axes 之间的 colorbar 或者文字发生重叠，否则 axes 间距（水平 & 垂直）设置为 2cm
6. 使用 `linewdith=1` 绘制各种线条，包括但不限于：spline-line、grid-line、xticks、yticks、error-bar、box-edge、plot-line、scatter-edge、……
7. 使用 `fontsize={14,11}` 两种字号显示重要文字和不重要文字；不使用其它字号。
8. 对于复杂的绘图元素，例如含有大量节点的 scatter，使用 rasterized=True。
9. 图片中只使用两种字体：中文用微软雅黑、英文用 Arial（特殊情况下可使用 Arial Narrow 这种收窄字体以呈现一些特殊信息 / 较长信息）
10. 当画面中只需要一种颜色时，优先使用蓝色 `#546de5`；当需要第二种颜色时，优先使用红色 `#c44569`；当需要使用第三种颜色时，优先使用紫色 `#bb65b6`；当需要更多颜色时，依次使用 `#71a451, #5f99ce, #c57b3e`
11. 使用 `fig.savefig('../*.png', dpi=300, transparent=True); fig.savefig('../*.svg', dpi=300, transparent=True); fig.savefig('../*.pdf', dpi=300, transparent=True)` 保存图片；在用户需要时，还可通过 `from mpl2pptx import save_pptx; save_pptx(fig, '../*.pptx')` 将图片保存为可编辑 pptx。


# 开发约定

1. 修改的内容提交为 git commit 并推送到远程。只要不影响 main 分支，可以频繁地向远程推送 (例如使用 `{username}` 分支或 `dev` 分支)；影响 main 分支的操作则只能由用户手动完成。
2. 这是一个实验项目，重点放在学术探索而非工程开发。不需要关注前向兼容、历史兼容等问题。相比于兼容性和鲁棒性，应更重视代码的清晰性和可读性。
3. 允许在开发时同步设计单元测试，但在更新功能时不需要保持对单元测试的兼容，允许破坏、删除、重写现有的单元测试以适应新的功能。
