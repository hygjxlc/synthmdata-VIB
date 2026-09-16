# synthmdata — 数据合成工具集

与 FDL-engine、noisecheck 平级的独立仓库，承载各模态数据合成工具。

## 工具

- `synthm/` — 振动机理合成（B 族轴承故障冲击响应模型，最小闭环）
  五步流程：①规则注入→②标定+生成→③后验真调 noisecheck→④标志评分→⑤归档三件套。

## 依赖约定（重要）

本仓库通过 `synthm/__init__.py` 运行时把 **FDL-engine 仓库根**插入 sys.path，
复用其 `app.fdl` 解析器（FDL-engine 无打包配置，不做 pip 安装）。
因此 **synthmdata 必须与 FDL-engine 保持平级目录关系**：

```
AIReady/
├── FDL-engine/    # FDL 解析器（sys.path 注入目标）
├── noisecheck/    # 后验校验（subprocess 平级调用）
└── synthmdata/    # 本仓库
```

FDL-engine 的 app.fdl 发生破坏性变更时，本仓库需同步回归测试。

## 运行

```powershell
cd synthmdata
.venv\Scripts\python.exe -m synthm run --task tasks\synthm_demo.yaml
```

产物落 `synthetic/<task_id>/`：Parquet + descriptors/<EVT_ID>.json
（generated_data_indicator=1）+ audit/<task_id>.run.json（Switch10 六项字段）。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```
