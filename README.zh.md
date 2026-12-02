# DataEvolve

[English](README.md)

DataEvolve 的目标是找到合适的数据预处理方案，从原始数据中提取出可预测的表示，即可根据当前状态预测下一帧增量。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
scripts/261128搜索.sh
```

每次运行在 `results/scripts/261128搜索/` 下新建目录。操作细节和诊断消息默认写入 `run.log`。`result.json` 保存候选成绩和失败原因，`best.json` 保存最佳方案的步骤。

按 Ctrl+C 以提前结束搜索。已评完的候选和失败原因保存在 `result.json`，有有效方案时也会保存 `best.json`。


## 代码结构

```mermaid
flowchart TD
    A["scripts/*.sh\n（脚本入口）"] --> B["scripts/*.py\n（实验脚本）"]
    B --> C["src/search/evolve.py\n（搜索循环）"]
    C --> D["src/api/\n（LLM API）"]
    C --> E["src/operations/\n（原语）"]
    C --> F["src/evaluator/\n（评分器）"]
    F --> G["src/metrics/\n（指标）"]
```
