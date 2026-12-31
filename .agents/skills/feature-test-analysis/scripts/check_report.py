#!/usr/bin/env python3
"""Check a feature-analysis stage directory against the mechanical rules of this skill.

Usage: python check_report.py <stage-directory>
"""

import re
import subprocess
import sys
from pathlib import Path

JUDGMENT_WORDS = ["正确", "没问题", "符合预期"]
SCOPE_SECTIONS = ["## 范围", "## 方法可用性", "## 禁用词", "## 追加追问"]
FORBIDDEN_SUMMARY_SECTIONS = ["不测", "UT 和灰盒"]
SECTIONS = [
    "**一句话**",
    "**测什么**",
    "**为什么观测**",
    "**可观测指标**",
    "**测试方法**",
    "**覆盖范围**",
    "**无法覆盖**",
]
ANCHOR = re.compile(r"^([A-Za-z0-9_./-]+\.(?:py|mdx)):(\d+)$")
FACT_ROW = re.compile(r"^\| (F\d+\.\d+) \|")
CP_HEAD = re.compile(r"^## (\d+)\b")
ONELINER = re.compile(r"^\*\*一句话\*\*：\s*(.+)$")
SUMMARY_ROW = re.compile(r"^\| (\d+) \|")


def read(path):
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def grep(token):
    result = subprocess.run(
        ["git", "grep", "-F", "-l", "--", token], capture_output=True, text=True
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def read_banned_words(path, problems):
    lines = read(path)
    for index, line in enumerate(lines):
        if line.strip() != "## 禁用词":
            continue
        for candidate in lines[index + 1 :]:
            text = candidate.strip()
            if not text:
                continue
            if text.startswith("##"):
                break
            return [word.strip() for word in text.split("、") if word.strip()]
    problems.append(f"{path.name}: 缺 ## 禁用词 一节")
    return []


def check_scope(path, problems):
    headings = set(line.strip() for line in read(path))
    for name in SCOPE_SECTIONS:
        if name not in headings:
            problems.append(f"{path.name}: 缺 {name} 一节")


def check_summary_sections(path, problems):
    for line in read(path):
        if not line.startswith("##"):
            continue
        for name in FORBIDDEN_SUMMARY_SECTIONS:
            if name in line:
                problems.append(
                    f"{path.name}: 不应包含 {line.strip()} 一节（只在 skill 里）"
                )


def check_facts(path, problems):
    ids, n_path, n_tok = set(), 0, 0
    for line in read(path):
        row = FACT_ROW.match(line)
        if not row:
            continue
        ids.add(row.group(1))
        for token in re.findall(r"`([^`]+)`", line):
            anchor = ANCHOR.match(token)
            if anchor:
                n_path += 1
                target = Path(anchor.group(1))
                if not target.exists():
                    problems.append(f"{path.name}: 锚点文件不存在 {token}")
                    continue
                total = len(
                    target.read_text(encoding="utf-8", errors="replace").splitlines()
                )
                if int(anchor.group(2)) > total:
                    problems.append(
                        f"{path.name}: 锚点行号超出范围 {token}（文件 {total} 行）"
                    )
            else:
                n_tok += 1
                if not grep(token):
                    problems.append(f"{path.name}: 引用字符串在代码里搜不到 {token}")
    return ids, n_path, n_tok


def check_refs(ids, path, problems):
    count = 0
    for line in read(path):
        for ref in re.findall(r"F\d+\.\d+", line):
            count += 1
            if ref not in ids:
                problems.append(f"{path.name}: 引用了不存在的事实 {ref}")
    return count


def check_sections(path, problems):
    current, have, count = None, set(), 0

    def flush():
        if current:
            for name in SECTIONS:
                if name not in have:
                    problems.append(f"{path.name}: {current} 缺 {name}")

    for line in read(path):
        head = CP_HEAD.match(line)
        if head:
            flush()
            current, have, count = head.group(1), set(), count + 1
        elif current:
            for name in SECTIONS:
                if line.startswith(name):
                    have.add(name)
    flush()
    return count


def check_oneliners(cp_path, sum_path, problems):
    one, current = {}, None
    for line in read(cp_path):
        head = CP_HEAD.match(line)
        if head:
            current = head.group(1)
            continue
        match = ONELINER.match(line)
        if current and match:
            one[current] = match.group(1).strip()
    rows = 0
    for line in read(sum_path):
        if not SUMMARY_ROW.match(line):
            continue
        rows += 1
        cells = [cell.strip() for cell in line.split("|")]
        if one.get(cells[1]) != cells[3]:
            problems.append(
                f"{sum_path.name}: {cells[1]} 的一句话和 {cp_path.name} 不一致"
            )
    return len(one), rows


def check_words(directory, coined, problems):
    for path in sorted(directory.glob("*.md")):
        if path.name == "00-scope.md":
            continue
        words = coined + (JUDGMENT_WORDS if path.name[:2] in ("03", "04") else [])
        for number, line in enumerate(read(path), 1):
            for word in words:
                if word in line:
                    problems.append(f"{path.name}:{number}: 禁用词 {word}")


def main():
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    problems = []
    scope = directory / "00-scope.md"
    check_scope(scope, problems)
    coined = read_banned_words(scope, problems)
    ids, n_path, n_tok = check_facts(directory / "01-facts.md", problems)
    n_ref = sum(
        check_refs(ids, directory / name, problems)
        for name in (
            "00-scope.md",
            "02-dimensions.md",
            "03-checkpoints.md",
            "04-summary.md",
        )
    )
    n_cp = check_sections(directory / "03-checkpoints.md", problems)
    n_one, n_rows = check_oneliners(
        directory / "03-checkpoints.md", directory / "04-summary.md", problems
    )
    check_summary_sections(directory / "04-summary.md", problems)
    check_words(directory, coined, problems)
    print(
        f"事实 {len(ids)} 条；锚点 {n_path} 个；引用字符串 {n_tok} 个；引用事实 {n_ref} 处"
    )
    print(
        f"检查点 {n_cp} 条；汇总表 {n_rows} 行；一句话 {n_one} 条；禁用词 {len(coined)} 个"
    )
    if problems:
        print(f"不通过 {len(problems)} 项：")
        for item in problems:
            print("  - " + item)
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
