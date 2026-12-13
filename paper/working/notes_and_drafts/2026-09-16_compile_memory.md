# 2026-09-16 工作日志

## 论文编译（manuscript）

- 编译器：本机无 TeX Live，使用便携版 Tectonic 0.17.0：`D:\Desktop\逆向设计\.tools\tectonic\tectonic.exe`。
- 命令（在 `manuscript/` 下执行）：
  `../.tools/tectonic/tectonic.exe --outdir build2 main.tex --keep-intermediates --keep-logs`
- 结果：`build2/main.pdf`，13 页，453.8 KiB，源码 `main.tex`（当日 14:29 版）。
- 日志检查：无 `!` 报错，无未定义引用/标签，无 Overfull/Underfull 盒子。仅 Fandol 字体形状回退告警（`TU/ptm/m/n`、`TU/ptm/bx/n`、`FandolSong-Regular(0)/m/sc` 未定义），属便携 bundle 缺字体，不影响出稿。
- 问题：`build/main.pdf` 被 PDF 阅读器占用，写入报 `os error 32` / `Device or resource busy`，无法覆盖（该文件停留在 13:31 的旧版）。需关闭占用程序后重编到 `build`。
- 已同步更新 `manuscript/README.md` 的编译记录段。

## 环境要点（可复用）

- 编译产物统一放 outdir；`build/main.pdf` 若被预览器占用即改用 `build2`，不要强删。
- 文档不依赖 BibTeX（文献内嵌 thebibliography）、不依赖外部图片（TikZ 绘图），单次 Tectonic 调用即可完成两次 TeX pass。
