#!/usr/bin/env python3
"""Check a feature summary.md against the mechanical rules of the feature-test-analysis skill.

Usage: python check_summary.py <feature-analysis/<feature>/summary.md | feature-analysis/<feature>>
"""

import re
import sys
from pathlib import Path

COLUMNS = [
    "#",
    "用例",
    "检查点（一句话）",
    "测试方法",
    "硬件和关键配置",
    "级别",
    "无法覆盖",
    "测试用例路径",
    "差异/缺口",
]
SECTIONS = ["## 公共部分", "## 汇总表", "## 前置条件", "## 定位工具", "## 资料问题"]
METHODS = {"Mock model", "裁层模型", "CPU 串联", "NPU 串联"}
NPU_METHODS = {"裁层模型", "NPU 串联"}
LEVELS = {"L1", "L2"}
# 判据不可断言的词：出现即说明这一行还没写清怎么判定。
JUDGMENT_WORDS = ["正确", "没问题", "符合预期", "待判定", "疑似", "怀疑"]
# 自造词或从代码标识符直译的词。多个特性都有的新词加在这里。
COINED_WORDS = [
    "宽化",
    "本地化",
    "归属者",
    "读路径",
    "分片布局",
    "物化",
    "之字形",
    "交错",
    "落盘",
    "打通",
]
UNREGISTERED = "未登记"
TITLE = re.compile(r"^# .+：汇总$")
CASE_CODE = re.compile(r"^(?:[Gg]\d+|\d+)$")
CODE_NAME = re.compile(r"(?<![A-Za-z0-9_])G\d+(?![A-Za-z0-9_])")
BACKTICKED = re.compile(r"`([^`]+)`")
ASSERTABLE = re.compile(r"\d|相同|一致|报错|逐元素")
PIPE = re.compile(r"(?<!\\)\|")


def repo_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return Path.cwd()


def split_row(line):
    cells = PIPE.split(line.strip())
    if cells and cells[0] == "":
        cells = cells[1:]
    if cells and cells[-1] == "":
        cells = cells[:-1]
    return [cell.strip().replace("\\|", "|") for cell in cells]


def read_table(lines):
    """Return (header_line_number, rows) where rows are (line_number, cells)."""
    for index, line in enumerate(lines):
        if line.startswith("|") and split_row(line) == COLUMNS:
            rows = []
            for offset, row in enumerate(lines[index + 2 :], index + 3):
                if not row.startswith("|"):
                    break
                rows.append((offset, split_row(row)))
            return index + 1, rows
    return None, []


def check_header(lines, problems):
    if not lines or not TITLE.match(lines[0]):
        problems.append("标题应为 `# <特性>：汇总`")
    scope = [line for line in lines if line.startswith("> 范围：")]
    version = [line for line in lines if line.startswith("> 代码版本：")]
    if not scope:
        problems.append("文件头缺 `> 范围：` 一行")
    elif "NPU" not in scope[0]:
        problems.append("文件头的范围没有写明 NPU")
    if not version:
        problems.append("文件头缺 `> 代码版本：` 一行")
    elif "提交" not in version[0]:
        problems.append("文件头的代码版本没有写提交号")
    headings = {line.strip() for line in lines if line.startswith("## ")}
    for name in SECTIONS:
        if name not in headings:
            problems.append(f"缺 {name} 一节")


def check_paths(cell, where, root, problems, stats):
    if cell == UNREGISTERED:
        stats["unregistered"] += 1
        return
    paths = BACKTICKED.findall(cell)
    if not paths:
        problems.append(
            f'{where}：测试用例路径既不是"未登记"也没有用反引号给出仓库路径'
        )
        return
    for path in paths:
        stats["paths"] += 1
        if not path.startswith("test/registered/npu/"):
            problems.append(f"{where}：用例路径不在 test/registered/npu/ 下：{path}")
        name = Path(path).name
        if not (name.startswith("test_npu_") and name.endswith(".py")):
            problems.append(
                f"{where}：用例文件名应以 test_npu_ 开头、以 .py 结尾：{path}"
            )
        if not (root / path).is_file():
            problems.append(f"{where}：用例路径在仓库里不存在：{path}")


def check_rows(rows, root, problems, stats):
    seen = set()
    for number, (line_number, cells) in enumerate(rows, 1):
        where = f"第 {line_number} 行（汇总表第 {number} 行）"
        if len(cells) != len(COLUMNS):
            problems.append(f"{where}：列数是 {len(cells)}，应为 {len(COLUMNS)}")
            continue
        row = dict(zip(COLUMNS, cells))
        if row["#"] != str(number):
            problems.append(f"{where}：行号是 {row['#']}，应为纯数字 {number}")
        case = row["用例"]
        if not case:
            problems.append(f"{where}：用例名为空")
        elif CASE_CODE.match(case):
            problems.append(f"{where}：用例名 {case} 是编号或代号，改成语义名称")
        elif case in seen:
            problems.append(f"{where}：用例名 {case} 重复")
        else:
            seen.add(case)
        point = row["检查点（一句话）"]
        if "否则" not in point:
            problems.append(f'{where}：检查点没有写"否则"之后的后果')
        if not ASSERTABLE.search(point):
            problems.append(
                f"{where}：检查点没有可断言的判据（数值、相同、一致、报错或逐元素比较）"
            )
        method = row["测试方法"]
        if method not in METHODS:
            problems.append(f"{where}：测试方法 {method} 不在四种方法里")
        config = row["硬件和关键配置"]
        if method in NPU_METHODS and ("NPU" not in config or "卡" not in config):
            problems.append(f"{where}：{method}的硬件和关键配置没有写 NPU 和卡数")
        if method == "CPU 串联" and "CPU" not in config:
            problems.append(f"{where}：CPU 串联的硬件和关键配置没有写 CPU")
        if row["级别"] not in LEVELS:
            problems.append(f"{where}：级别 {row['级别']} 不是 L1 或 L2")
        if not row["无法覆盖"]:
            problems.append(f'{where}：无法覆盖为空，没有就写"无"')
        if not row["差异/缺口"]:
            problems.append(f"{where}：差异/缺口为空")
        check_paths(row["测试用例路径"], where, root, problems, stats)


def check_words(lines, problems):
    hits = 0
    for number, line in enumerate(lines, 1):
        for word in JUDGMENT_WORDS + COINED_WORDS:
            if word in line:
                problems.append(f"第 {number} 行：禁用词 {word}")
                hits += 1
        code = CODE_NAME.search(line)
        if code:
            problems.append(
                f"第 {number} 行：代号 {code.group(0)}，行号用纯数字、用例用语义名称"
            )
            hits += 1
    return hits


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    target = Path(sys.argv[1])
    path = target / "summary.md" if target.is_dir() else target
    if not path.is_file():
        print(f"找不到 {path}")
        sys.exit(2)
    lines = path.read_text(encoding="utf-8").splitlines()
    problems = []
    stats = {"paths": 0, "unregistered": 0}
    check_header(lines, problems)
    header_line, rows = read_table(lines)
    if header_line is None:
        problems.append("找不到汇总表表头，列名和顺序应为：" + " | ".join(COLUMNS))
    else:
        check_rows(rows, repo_root(), problems, stats)
    hits = check_words(lines, problems)
    print(
        f"检查点 {len(rows)} 行；已登记用例路径 {stats['paths']} 个；未登记 {stats['unregistered']} 行；禁用词和代号 {hits} 处"
    )
    if problems:
        print(f"不通过 {len(problems)} 项：")
        for item in problems:
            print("  - " + item)
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
