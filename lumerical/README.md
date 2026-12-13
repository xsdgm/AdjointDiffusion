# Lumerical FDTD 验证、边缘优化与 Meep 交叉核验

本目录集中存放所有与 Ansys Lumerical FDTD 相关的脚本、输入材料体数据、掩膜与验证报告，以及用于对比 Meep 与 Lumerical 求解器一致性的交叉核验脚本。

## 目录结构

```text
lumerical/
├── README.md                                  # 本说明文档
├── wdm_12x12/                                 # 12x12 um TFLN WDM 的 Lumerical 3D 验证与边缘优化
│   ├── README.md                              # 物理堆叠参数、验证结果与工艺清理说明
│   ├── lsf/                                   # Lumerical 原生脚本 (.lsf)
│   │   ├── run_1310nm.lsf
│   │   ├── run_1550nm.lsf
│   │   ├── extract_1310nm.lsf
│   │   └── extract_1550nm.lsf
│   ├── data/                                  # 二值掩膜 (.npz) 与各向异性折射率体数据 (.mat)
│   ├── results/                               # 掩膜图、清洗报告与 2D BEI 复核结果
│   └── scripts/                               # 跨平台（Linux/Windows）Python/Shell 工具
│       ├── generate_inputs.py                 # 导出 3D 各向异性 .mat 输入，或准备 2-pixel 3D 验证目录
│       ├── clean_mask.py                      # 2-pixel / top150nm 最小线宽掩膜清洗
│       ├── summarize_results.py               # 汇总 3D 验证或边缘优化的 HDF5 .mat 模式结果
│       ├── edge_optimize_bei.py               # Lumerical 2D BEI SPSA 边缘优化
│       ├── full3d_adjoint_edge_opt.py         # Lumerical 全 3D 各向异性伴随边缘优化 (lumopt)
│       ├── generate_best_edge_3d.py           # 由最优 BEI 边缘重建 63° 侧壁 3D 体数据
│       └── continue_2pixel_full3d_after_stage1.sh
└── meep_cross_check/
    └── meep_lumerical_crosscheck.py           # Meep 与 Lumerical 求解器一致性诊断 CLI 工具
```

## 跨平台运行（Linux / Windows）

脚本不再硬编码个人主机路径，默认自动探测 Lumerical 安装目录，也可通过环境变量显式指定：

- `LUMERICAL_ROOT`：Lumerical 安装根目录（Linux 默认 `/opt/lumerical/v231`，Windows 默认 `D:/Lumerical/v231`）
- `LUMERICAL_BIN`：`fdtd-solutions` 可执行文件路径（可选）
- `LUMERICAL_API`：Lumerical Python API (`api/python`) 路径（可选）

### 常用命令示例

```bash
# 1. 生成 1310/1550 nm 各向异性 3D 折射率 .mat 输入
python lumerical/wdm_12x12/scripts/generate_inputs.py

# 2. 执行最小线宽掩膜清理（支持 2pixel / top150nm / all）
python lumerical/wdm_12x12/scripts/clean_mask.py --mode all

# 3. 汇总 Lumerical FDTD 提取的模式展开结果
python lumerical/wdm_12x12/scripts/summarize_results.py --mode validation

# 4. 运行 Meep 与 Lumerical 交叉核验诊断（dump-eps / fieldmap / forward-topo / noavg / tm-parity / binary-splitter）
python lumerical/meep_cross_check/meep_lumerical_crosscheck.py forward-topo
```
