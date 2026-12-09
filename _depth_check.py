import re

lines = open("Front-end/user_homepage/translation.html", encoding="utf-8").read().splitlines()
depth = 0
start = None
for i, line in enumerate(lines, 1):
    if 'id="translatePageRoot"' in line:
        start = i
        depth = 0
    if start is None:
        continue
    for tag in re.findall(r"<(/?)(div|aside|dialog|button|section)\b", line):
        closing, name = tag
        if closing:
            depth -= 1
        else:
            depth += 1
    if depth == 0:
        print("root closes at line", i, repr(line.strip()))
        break
    if 'id="history-open"' in line or 'id="history-drawer"' in line or 'id="history-prediction-dialog"' in line:
        print("line", i, "depth", depth, repr(line.strip()[:60]))
