# synthmdata — 数据合成工具集

与 FDL-engine、noisecheck 平级的独立仓库，承载各模态数据合成工具。

## 工具

- `synthm/` — 振动机理合成（B 族轴承故障冲击响应模型，最小闭环）
  五步流程：①规则注入→②标定+生成→③后验真调 noisecheck→④标志评分→⑤归档三件套。
- `blade_crack/` — 叶片开裂声纹合成（冲击型：11.4Hz 冲击串 + 75.4Hz 共振 + BPF 谐波族）
  五步流程：①规则注入→②标定+生成→③后验真调 noisecheck（AUD）→④标志评分→⑤归档三件套（WAV + Parquet samples 列 + schema.json）
- `blade_ice/` — 叶片结冰声纹合成（谐波族 172.3/501/2008Hz + 0.433Hz 旋转周期调制 + 限幅压 crest）
  五步流程同 blade_crack；合成侧声明近场采集（run.json collection=near_field）
- `scada_sim/` — SCADA 时序机理仿真（氧化风机首模板：三态状态机 + 工况信号层 + 故障注入层）
  五步流程同前；noisecheck 侧经 `csv_scada` 委托通道校验（DCS CSV 格式 + 5 项检查；
  归档为 CSV + Parquet + schema.json 三件套），并附可视化评估包（3 图 + 统计卡）
- `gen_bt_sim/` — 风电发电机轴承温度（GEN-BT）工艺参数合成（单机组：功率主 + 轴承温度副）
  五步流程同前；noisecheck 侧走声明式 `channel_layout` 布局（`csv_scada@wind_gen_bt_csv`：
  冻结/量程/野值/运行域残差漂移 4 项），产物为 UTF-8 BOM CSV + Parquet + schema.json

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

`app` 是 FDL-engine 与 noisecheck 共用的顶层包名。后验子进程需要 PYTHONPATH 含
noisecheck，此时 `import app` 会命中 noisecheck/app（无 fdl 子包），因此
`gen_bt_sim.archive._fdl_modules()` 在导入前把 FDL-engine 提到 sys.path 最前，
并清掉已解析到其它仓库的 `app*`。

## 运行

```powershell
cd synthmdata
.venv\Scripts\python.exe -m synthm run --task tasks\synthm_demo.yaml
```

叶片声纹合成（blade_crack / blade_ice）：

```powershell
.venv\Scripts\python.exe -m blade_crack run --task tasks\blade_crack_demo.yaml
.venv\Scripts\python.exe -m blade_ice run --task tasks\blade_ice_demo.yaml
```

SCADA 时序仿真（氧化风机；演示组 scada_oxidation_fan_{demo,surge,sensor_spike,normal}）：

```powershell
.venv\Scripts\python.exe -m scada_sim run --task tasks\scada_oxidation_fan_demo.yaml
.venv\Scripts\python.exe -m scada_sim run --task tasks\scada_oxidation_fan_normal.yaml
```

GEN-BT 轴承温度（风电，标定源 `sample_real_out/wind_gen_bt_004.parquet`）：

```powershell
.venv\Scripts\python.exe -m gen_bt_sim run --task tasks\gen_bt_004_normal.yaml
.venv\Scripts\python.exe -m gen_bt_sim run --task tasks\gen_bt_004_bearing_drift.yaml
```

产物落 `synthetic/<task_id>/`：Parquet + descriptors/<EVT_ID>.json
（generated_data_indicator=1）+ audit/<task_id>.run.json（Switch10 六项字段）。
scada_sim 额外落 `audit/validation/`（GBK CSV 副本 + noisecheck 报告）与
`audit/evals/`（eval 图×3 + stats_card.md）。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest tests\scada_sim -q
.venv\Scripts\python.exe -m pytest tests\gen_bt_sim -q
.venv\Scripts\python.exe -m pytest tests\blade_crack tests\blade_ice -q
```

注：`tests/` 根目录另有迁移计划（synthm 包）的先行测试，待迁移完成后纳入；
全量回归见 `docs/superpowers/plans/2026-09-16-synthmdata数据合成工具集迁移.md`。
