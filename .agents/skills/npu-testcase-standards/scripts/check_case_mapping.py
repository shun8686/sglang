#!/usr/bin/env python3
"""Check that every checkpoint row in a feature summary.md maps to registered NPU test files.

Usage: python check_case_mapping.py <feature-analysis/<feature>/summary.md> [--strict]
"""

import ast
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
NPU_METHODS = {"裁层模型", "NPU 串联"}
LEVELS = {"L1", "L2"}
UNREGISTERED = "未登记"
BACKTICKED = re.compile(r"`([^`]+)`")
PIPE = re.compile(r"(?<!\\)\|")
CARDS = re.compile(r"(\d+)\s*卡")
CODE_TOKEN = re.compile(r"(?<![A-Za-z0-9])[Gg]\d+(?![A-Za-z0-9])")
SUITE = re.compile(r"^(extra-b-test|nightly-test)-(\d+)-npu-a3$")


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


def literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None


def registrations(tree):
    found = []
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Name) and call.func.id == "register_npu_ci"):
            continue
        values = {}
        for keyword in call.keywords:
            if keyword.arg in ("est_time", "suite", "nightly"):
                values[keyword.arg] = literal(keyword.value)
        found.append(values)
    return found


def check_source(path, problems):
    """Check naming and entry of one test file; return its register_npu_ci calls."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    methods = 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            if not node.name.startswith("TestNPU"):
                problems.append(f"{path.name}: 测试类 {node.name} 应以 TestNPU 开头")
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    methods += 1
    if not methods:
        problems.append(f"{path.name}: 没有 test_ 开头的方法")
    if "__main__" not in source or "unittest.main(verbosity=3)" not in source:
        problems.append(
            f'{path.name}: 文件末尾缺 `if __name__ == "__main__": unittest.main(verbosity=3)`'
        )
    scan_code_names(path, source, problems)
    return registrations(tree)


def scan_code_names(path, source, problems):
    for number, line in enumerate(source.splitlines(), 1):
        token = CODE_TOKEN.search(line)
        if token:
            problems.append(
                f"{path.name}:{number}: 代号 {token.group(0)}，改用语义名称"
            )


def check_registration(path, regs, level, cards, suites_text, problems):
    if not regs:
        problems.append(f"{path.name}: 模块顶层没有 register_npu_ci(...) 调用")
        return
    wanted = f"{'extra-b-test' if level == 'L1' else 'nightly-test'}-{cards}-npu-a3"
    prefixes = set()
    matched = False
    for reg in regs:
        suite = reg.get("suite")
        if not isinstance(suite, str):
            problems.append(f"{path.name}: register_npu_ci 的 suite 不是字面量字符串")
            continue
        if f'"{suite}"' not in suites_text:
            problems.append(
                f"{path.name}: suite {suite} 不在 test/run_suite.py 的列表里"
            )
        match = SUITE.match(suite)
        if match:
            prefixes.add(match.group(1))
        if suite != wanted:
            continue
        matched = True
        nightly = reg.get("nightly", False) is True
        if level == "L2" and not nightly:
            problems.append(f"{path.name}: L2 用例的 {suite} 需要 nightly=True")
        if level == "L1" and nightly:
            problems.append(f"{path.name}: L1 用例的 {suite} 不应设 nightly=True")
    if len(prefixes) > 1:
        problems.append(
            f"{path.name}: 同时注册了 PR suite 和 nightly suite，两者不混用"
        )
    if not matched:
        problems.append(f"{path.name}: 没有注册 {wanted}（级别 {level}，{cards} 卡）")


def main():
    flags = [arg for arg in sys.argv[1:] if arg.startswith("--")]
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if not args:
        print(__doc__)
        sys.exit(2)
    strict = "--strict" in flags
    target = Path(args[0])
    path = target / "summary.md" if target.is_dir() else target
    if not path.is_file():
        print(f"找不到 {path}")
        sys.exit(2)
    root = repo_root()
    lines = path.read_text(encoding="utf-8").splitlines()
    header_line, rows = read_table(lines)
    if header_line is None:
        print("找不到汇总表表头，列名和顺序应为：" + " | ".join(COLUMNS))
        sys.exit(2)
    suites_text = (root / "test/run_suite.py").read_text(encoding="utf-8")
    problems = []
    referenced = set()
    directories = set()
    registered = unregistered = files = 0
    for number, (_, cells) in enumerate(rows, 1):
        if len(cells) != len(COLUMNS):
            problems.append(
                f"汇总表第 {number} 行：列数是 {len(cells)}，应为 {len(COLUMNS)}"
            )
            continue
        row = dict(zip(COLUMNS, cells))
        where = f"汇总表第 {number} 行（{row['用例']}）"
        if row["级别"] not in LEVELS:
            problems.append(f"{where}：级别 {row['级别']} 不是 L1 或 L2")
            continue
        cell = row["测试用例路径"]
        if cell == UNREGISTERED:
            unregistered += 1
            if strict:
                problems.append(f"{where}：未登记用例")
            elif row["差异/缺口"] in ("", "无", "一致"):
                problems.append(f"{where}：未登记用例，差异/缺口里要写原因")
            continue
        paths = BACKTICKED.findall(cell)
        if not paths:
            problems.append(
                f'{where}：测试用例路径既不是"未登记"也没有用反引号给出仓库路径'
            )
            continue
        cards = None
        if row["测试方法"] in NPU_METHODS:
            match = CARDS.search(row["硬件和关键配置"])
            if not match:
                problems.append(f"{where}：硬件和关键配置里没有卡数")
                continue
            cards = int(match.group(1))
        registered += 1
        for rel in paths:
            file = root / rel
            referenced.add(rel)
            directories.add(file.parent)
            if not file.is_file():
                problems.append(f"{where}：用例路径在仓库里不存在：{rel}")
                continue
            files += 1
            if not rel.startswith("test/registered/npu/") or not (
                file.name.startswith("test_npu_") and file.suffix == ".py"
            ):
                problems.append(
                    f"{where}：用例路径不符合 test/registered/npu/**/test_npu_*.py：{rel}"
                )
            file_problems = []
            regs = check_source(file, file_problems)
            if cards is not None:
                check_registration(
                    file, regs, row["级别"], cards, suites_text, file_problems
                )
            problems.extend(f"{where}：{item}" for item in file_problems)
    orphans = 0
    for directory in sorted(directories):
        for file in sorted(directory.glob("test_npu_*.py")):
            rel = file.relative_to(root).as_posix()
            if rel not in referenced:
                orphans += 1
                problems.append(f"孤儿用例文件（汇总表没有引用）：{rel}")
    for directory in sorted(
        {root / "python/sglang/test/ascend" / d.name for d in directories}
    ):
        if not directory.is_dir():
            continue
        for file in sorted(directory.glob("*.py")):
            scan_code_names(file, file.read_text(encoding="utf-8"), problems)
    print(
        f"汇总表 {len(rows)} 行；已登记 {registered} 行（用例文件 {files} 个）；"
        f"未登记 {unregistered} 行；孤儿文件 {orphans} 个"
    )
    if problems:
        print(f"不通过 {len(problems)} 项：")
        for item in problems:
            print("  - " + item)
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
