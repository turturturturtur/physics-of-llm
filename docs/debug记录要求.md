# Debug 记录要求

本文档规定每次 debug 任务完成后，`./debug/` 汇总和单次诊断报告需要如何书写。适用于 bug 定位、训练失败排查、日志分析、报错修复、结果异常诊断。

## 1. 适用场景

以下任务应归入 debug：

- 用户提供报错、失败日志、异常指标或错误现象，需要定位原因。
- 训练、评测、数据处理或脚本运行失败，需要修复。
- 需要解释“为什么结果不对”或“为什么行为不符合预期”。
- 需要对已有代码错误逻辑做最小修复并验证。

如果任务主要是新增能力，应读 `./docs/develop记录要求.md`。如果任务主要是正式跑实验并记录结果，应读 `./docs/experiments记录要求.md`。

## 2. 目录结构

每次 debug 必须在 `./debug/` 下创建独立子目录：

```text
debug/
├── index.html
└── <清晰问题名>/
    ├── diagnosis.html
    ├── diagnosis.md          # 可选，但建议保留
    ├── fix_plan.md
    ├── logs/                 # 原始日志、stderr、DLC 日志等
    ├── repro/                # 最小复现脚本或命令
    └── artifacts/            # 验收产物、截图、指标等
```

如果已有 `debug/experiments/` 历史目录，可以继续兼容，但新任务优先使用 `debug/<清晰问题名>/`，避免和正式实验目录混淆。

## 3. Debug SOP

每次 debug 应按以下顺序执行并记录：

1. 切换到 `ntl-debug` 分支；如果当前工作区有其他未提交改动，不要覆盖，必要时先说明风险并只处理本任务相关文件。
2. 收集用户提供的信息、日志、命令、输入数据、环境变量和当前代码版本。
3. 阅读相关代码，不要只根据报错猜测原因。
4. 对纯 CPU 可复现问题，可以本机运行最小复现；需要 GPU 或 DLC 的问题，提交 DLC 实验并持续监控到结束。
5. 定位根因后，先写诊断报告和修复计划，再做最小必要修改。
6. 修复后运行验收，确认 bug 被修复；如果仍失败，继续记录新的观察和下一轮定位。

## 4. debug/index.html 汇总要求

`./debug/index.html` 是 debug 总览页面。每次 debug 结束后，必须新增一条记录，字段至少包含：

| 字段 | 要求 |
| --- | --- |
| 时间 | 使用明确时间，例如 `2026-06-19 17:34 CST` |
| 问题名称 | 简述报错或异常现象 |
| 错误逻辑 | 一句话说明根因，不要只写“已修复” |
| 修复方式 | 写明最小修改点或处理方式 |
| 验收结果 | 写明复现、测试、DLC 或日志检查结果 |
| 详情链接 | 指向 `diagnosis.html` |

更新规则：

- 新记录插入最上方，保持时间倒序。
- 保留历史记录，不覆盖其他 Agent 的条目。
- 链接使用相对路径，例如 `./train_loss_nan_20260619/diagnosis.html`。

## 5. diagnosis.html 必备内容

单次 debug 诊断页必须包含：

1. 顶部导航：返回 `../index.html`。
2. 基本信息：时间、分支、问题名称、关联日志路径。
3. 问题现象：用户看到的错误、失败命令、异常指标或错误输出。
4. 影响范围：涉及模块、数据、模型、训练阶段、评测任务或 CLI。
5. 定位过程：按时间顺序记录看了哪些代码、日志、命令和中间结论。
6. 根因解释：通俗说明为什么会错，必要时放出原有问题代码片段。
7. 修复计划：列出最小、鲁棒、无无关逻辑的修复步骤。
8. 修改清单：列出文件、修改前逻辑、修改后逻辑、原因。
9. 验收记录：列出复现命令、测试命令、DLC 任务、日志路径、指标结果和结论。
10. 残余风险：说明是否还有未覆盖场景、依赖外部状态或需要用户确认的点。

## 6. 证据要求

debug 不能只给结论，必须保留证据：

- 原始报错日志或 stderr。
- 复现命令和复现结果。
- 相关代码位置和错误逻辑说明。
- 修复后的测试、实验或日志证据。
- 如果需要 DLC，记录任务名、提交命令、队列状态、运行状态、失败原因和最终结果。

如果无法复现或无法运行验证，必须说明限制条件和当前最可信的证据，不能把未验证推断写成确定结论。

## 7. HTML 诊断页模板

后续 Agent 可复制以下结构到 `./debug/<清晰问题名>/diagnosis.html`。

```html
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>问题名称 - Debug 诊断报告</title>
  <style>
    body { margin: 0; background: #fee0d2; color: #2f3440; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", Arial, sans-serif; line-height: 1.65; }
    main { width: min(1080px, calc(100% - 32px)); margin: 0 auto; padding: 32px 0 48px; }
    section, header { margin-top: 18px; padding: 22px; border: 1px solid #fc9272; border-radius: 8px; background: #fff; }
    h1, h2 { color: #cb181d; }
    a { color: #cb181d; font-weight: 650; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 10px 12px; border: 1px solid #fc9272; text-align: left; vertical-align: top; }
    th { background: #fcbba1; color: #cb181d; }
    code { background: #fff5ef; padding: 2px 5px; border-radius: 5px; }
  </style>
</head>
<body>
  <main>
    <p><a href="../index.html">返回 Debug 总览</a></p>
    <header>
      <h1>问题名称</h1>
      <p>时间：YYYY-MM-DD HH:MM；分支：<code>ntl-debug</code>；目录：<code>./debug/example-bug/</code></p>
      <p>一句话总结问题、根因和修复结果。</p>
    </header>

    <section>
      <h2>问题现象</h2>
      <p>记录触发命令、报错信息、用户看到的异常行为和影响范围。</p>
    </section>

    <section>
      <h2>定位过程与证据</h2>
      <p>记录阅读的代码、关键日志、复现实验、堆栈和排除项。</p>
    </section>

    <section>
      <h2>根因分析</h2>
      <p>说明为什么出错；必要时贴出原有问题代码片段。</p>
    </section>

    <section>
      <h2>修复计划</h2>
      <ol>
        <li>待填：精简、明确、可验收的修复步骤。</li>
      </ol>
    </section>

    <section>
      <h2>修复清单</h2>
      <table>
        <thead><tr><th>文件</th><th>变更前</th><th>变更后</th><th>原因</th></tr></thead>
        <tbody>
          <tr><td>path/to/file.py</td><td>旧错误逻辑</td><td>新逻辑</td><td>修复原因</td></tr>
        </tbody>
      </table>
    </section>

    <section>
      <h2>验收记录</h2>
      <table>
        <thead><tr><th>命令 / 实验</th><th>结果</th><th>结论</th></tr></thead>
        <tbody>
          <tr><td><code>pytest ...</code></td><td>通过 / 失败 / 未运行及原因</td><td>是否证明 bug 已修复</td></tr>
        </tbody>
      </table>
    </section>

    <section>
      <h2>残余风险</h2>
      <p>记录仍未覆盖的场景、依赖外部状态的风险或需要用户确认的点。</p>
    </section>
  </main>
</body>
</html>
```

## 8. Markdown 记录模板

```markdown
# 问题名称

- 时间：YYYY-MM-DD HH:MM
- 分支：ntl-debug
- 目录：./debug/example-bug/

## 问题现象

记录触发命令、报错信息、用户看到的异常行为和影响范围。

## 定位过程与证据

记录阅读的代码、关键日志、复现实验、堆栈和排除项。

## 根因分析

说明为什么出错；必要时贴出原有问题代码片段。

## 修复计划

1. 待填：精简、明确、可验收的修复步骤。

## 修复清单

| 文件 | 变更前 | 变更后 | 原因 |
| --- | --- | --- | --- |
| path/to/file.py | 旧错误逻辑 | 新逻辑 | 修复原因 |

## 验收记录

| 命令 / 实验 | 结果 | 结论 |
| --- | --- | --- |
| `pytest ...` | 通过 / 失败 / 未运行及原因 | 是否证明 bug 已修复 |

## 残余风险

记录仍未覆盖的场景、依赖外部状态的风险或需要用户确认的点。
```

## 9. 修复原则

- 修复必须尽量小，围绕已定位根因，不引入无关重构。
- 对非法输入、缺失字段、路径错误、权重不归一等问题，按项目要求直接 raise exception 或 assert，不做静默兜底。
- 不要修改 `ms-swift/` 原生 core 代码，除非用户明确允许；未允许时优先在 `Patch/` 或外围脚本中验证。
- 提交或合并时只包含本次 debug 相关文件，不把其他 Agent 或用户的未提交改动一起提交。
