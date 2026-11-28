
```mermaid
A[scripts/*.sh (脚本入口)] --> B[scripts/*.py (实验脚本)]
B --> C[src/search/evolve.py (搜索循环)]
C --> D[src/api/ (LLM API)]
C --> E[src/operations/ (数据处理原语)]
C --> F[src/evaluator/ (Evalutor)]
F --> G[src/metrics/ (Metrics)]
```
