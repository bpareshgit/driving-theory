#!/usr/bin/env python3
"""Regenerate study lessons with similar questions grouped together."""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "driving_theory_questions.md").read_text(encoding="utf-8")
cls = json.loads((ROOT / "_classification.json").read_text(encoding="utf-8"))
manifest = json.loads((ROOT / "_manifest.json").read_text(encoding="utf-8"))

pattern = re.compile(r"^#### Question (.+)$", re.M)
matches = list(pattern.finditer(src))
blocks = {}
for i, m in enumerate(matches):
    qid = m.group(1).strip()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(src)
    blocks[qid] = src[m.start() : end]

STOP = set(
    """
    a an the to of in on at for and or is are be by with from as i you we they this that
    what which who how do does did must may can should have has had not only before after
    first then here there into onto over under your my me their its than also course
    action right thing situation correct allow proceed pass through make
    """.split()
)

THEME_MAP = {
    "priority": ["priority"],
    "give way": ["give"],
    "wait": ["wait", "waiting"],
    "left turn": ["left"],
    "right-before-left": ["right"],
    "overtaking": ["overtake", "overtaking", "overtaken"],
    "speed": ["speed"],
    "distance": ["distance", "following"],
    "braking": ["brake", "braking"],
    "parking": ["park", "parking"],
    "stopping": ["stop", "stopping"],
    "pedestrian": ["pedestrian", "pedestrians"],
    "cyclist": ["cyclist", "cyclists", "bicycle"],
    "alcohol": ["alcohol", "drunk", "drink"],
    "drugs": ["drug", "drugs", "medication"],
    "motorway": ["motorway", "autobahn"],
    "motorcycle": ["motorcycle", "motorbike", "motorcyclist"],
    "railway": ["railway", "railroad"],
    "tram": ["tram"],
    "bus": ["bus"],
    "children": ["child", "children", "school"],
    "weather": ["fog", "ice", "snow", "rain", "wet"],
    "darkness": ["darkness", "dark", "night"],
    "lighting": ["lighting", "headlight", "dipped", "beam"],
    "roundabout": ["roundabout", "circular"],
    "junction": ["junction", "crossroads"],
    "dirt track": ["dirt", "farm", "forest"],
    "driveway": ["driveway", "property"],
    "kerb": ["kerb", "sunken"],
    "sign": ["sign", "signage"],
    "tractor": ["tractor"],
    "truck": ["truck", "lorry"],
    "trailer": ["trailer"],
    "tyres": ["tyre", "tyres", "tire"],
    "scooter": ["scooter"],
}


def parse(qid):
    block = blocks[qid]
    after = re.split(r"\*\*Licenses:\*\*.*\n", block, maxsplit=1)
    qtext = ""
    if len(after) > 1:
        rest = after[1]
        qm = re.search(r"\*\*((?:(?!\*\*).)+)\*\*", rest)
        while qm and (
            qm.group(1).strip() in ("Options:", "Correct Answer(s):", "Explanation:")
            or qm.group(1).startswith("Points")
        ):
            rest = rest[qm.end() :]
            qm = re.search(r"\*\*((?:(?!\*\*).)+)\*\*", rest)
        if qm:
            qtext = qm.group(1).strip()
    opt_sec = re.search(r"\*\*Options:\*\*\n(.*?)(?:\n\*\*Correct|\Z)", block, re.S)
    options = re.findall(r"^- ([A-Z]\..+)$", opt_sec.group(1), re.M) if opt_sec else []
    corr_sec = re.search(
        r"\*\*Correct Answer\(s\):\*\*\n(.*?)(?:\n\*\*Explanation|\n---|\Z)", block, re.S
    )
    corrects = re.findall(r"^- ([A-Z]\..+)$", corr_sec.group(1), re.M) if corr_sec else []
    img = re.search(r"!\[.*?\]\((images/[^)]+)\)", block)
    return {
        "id": qid,
        "text": qtext,
        "options": options,
        "correct": corrects,
        "img": img.group(1) if img else None,
        "correct_letters": "".join(sorted(c[0] for c in corrects)),
        "has_img": bool(img),
    }


def tokenize(s):
    s = re.sub(r"\[[^\]]*\]", " ", s.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [t for t in s.split() if len(t) > 2 and t not in STOP]


def themes(q):
    toks = set(tokenize(q["text"] + " " + " ".join(q["options"])))
    found = []
    for name, aliases in THEME_MAP.items():
        if any(a in toks for a in aliases):
            found.append(name)
    return found


def vec(q):
    bag = defaultdict(float)
    for t in tokenize(q["text"]):
        bag[t] += 3.0
    for o in q["options"]:
        for t in tokenize(o[2:]):
            bag[t] += 1.0
    for tw in themes(q):
        bag["TH_" + tw.replace(" ", "_")] += 4.0
    bag["HAS_IMG" if q["has_img"] else "NO_IMG"] += 1.5
    bag["ANS_" + q["correct_letters"]] += 1.0
    return bag


def cosine(a, b):
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def stem_jaccard(qi, qj):
    a, b = set(tokenize(qi["text"])), set(tokenize(qj["text"]))
    return 0.0 if not a or not b else len(a & b) / len(a | b)


def sim_matrix(qs):
    n = len(qs)
    vecs = [vec(q) for q in qs]
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = cosine(vecs[i], vecs[j])
            sj = stem_jaccard(qs[i], qs[j])
            if sj >= 0.45:
                s = max(s, 0.5 + 0.45 * sj)
            oi = set(re.sub(r"^\w\.\s*", "", o).lower() for o in qs[i]["options"])
            oj = set(re.sub(r"^\w\.\s*", "", o).lower() for o in qs[j]["options"])
            if oi and oj:
                ojacc = len(oi & oj) / len(oi | oj)
                if ojacc >= 0.4:
                    s = max(s, s * 0.7 + ojacc * 0.35)
            shared = set(themes(qs[i])) & set(themes(qs[j]))
            if shared:
                s += 0.04 * min(3, len(shared))
            sim[i][j] = sim[j][i] = min(s, 1.0)
    return sim


class UF:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def cluster_and_order(ids):
    if len(ids) <= 1:
        return [{"label": "All", "ids": ids, "size": len(ids)}]
    qs = [parse(i) for i in ids]
    n = len(qs)
    sim = sim_matrix(qs)
    link_thresh = 0.52 if n >= 40 else 0.50 if n >= 20 else 0.46 if n >= 10 else 0.42
    uf = UF(n)
    pairs = sorted(
        ((sim[i][j], i, j) for i in range(n) for j in range(i + 1, n)), reverse=True
    )
    for s, i, j in pairs:
        if s < link_thresh:
            break
        ci, cj = uf.find(i), uf.find(j)
        if ci == cj:
            continue
        size_i = sum(1 for k in range(n) if uf.find(k) == ci)
        size_j = sum(1 for k in range(n) if uf.find(k) == cj)
        if size_i + size_j > max(8, n // 3) and s < link_thresh + 0.12:
            continue
        uf.union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    def order_cluster(members):
        if len(members) == 1:
            return members
        start = max(
            members,
            key=lambda i: sum(sim[i][j] for j in members if j != i) / (len(members) - 1),
        )
        used = {start}
        path = [start]
        while len(used) < len(members):
            last = path[-1]
            nxt = max((j for j in members if j not in used), key=lambda j: sim[last][j])
            path.append(nxt)
            used.add(nxt)
        return path

    cluster_lists = [order_cluster(m) for m in clusters.values()]

    def csim(a, b):
        return sum(sim[i][j] for i in a for j in b) / (len(a) * len(b))

    remaining = list(range(len(cluster_lists)))

    def score_start(ci):
        members = cluster_lists[ci]
        texty = sum(1 for i in members if not qs[i]["has_img"]) / len(members)
        cohes = (
            0
            if len(members) == 1
            else sum(sim[i][j] for i in members for j in members if i < j)
            / (len(members) * (len(members) - 1) / 2)
        )
        return cohes + 0.2 * texty + 0.01 * len(members)

    ordered_c = [max(remaining, key=score_start)]
    remaining.remove(ordered_c[0])
    while remaining:
        last = cluster_lists[ordered_c[-1]]
        nxt = max(remaining, key=lambda ci: csim(last, cluster_lists[ci]))
        ordered_c.append(nxt)
        remaining.remove(nxt)

    groups = []
    for ci in ordered_c:
        members = cluster_lists[ci]
        counts = defaultdict(int)
        for i in members:
            th = themes(qs[i])
            for t in th:
                counts[t] += 1
            if not th:
                for t in tokenize(qs[i]["text"])[:6]:
                    counts[t] += 1
        label_words = [
            w
            for w, c in sorted(counts.items(), key=lambda x: -x[1])
            if c >= max(1, (len(members) + 1) // 2)
        ][:3]
        if not label_words:
            label_words = [w for w, _ in sorted(counts.items(), key=lambda x: -x[1])[:3]]
        label = ", ".join(label_words).title() if label_words else f"Set {len(groups)+1}"
        if len(members) >= 2 and stem_jaccard(qs[members[0]], qs[members[min(1, len(members) - 1)]]) > 0.6:
            label = "Near-identical wording · " + label

        if len(members) > 10:
            sub = []
            cur = [members[0]]
            for k in range(1, len(members)):
                if sim[members[k - 1]][members[k]] < 0.40 and len(cur) >= 3:
                    sub.append(cur)
                    cur = [members[k]]
                else:
                    cur.append(members[k])
            sub.append(cur)
            if len(sub) > 1:
                for part in sub:
                    counts2 = defaultdict(int)
                    for i in part:
                        for t in themes(qs[i]) or tokenize(qs[i]["text"])[:5]:
                            counts2[t] += 1
                    lw = [w for w, _ in sorted(counts2.items(), key=lambda x: -x[1])[:3]]
                    lab = ", ".join(lw).title() if lw else label
                    groups.append(
                        {"label": lab, "ids": [qs[i]["id"] for i in part], "size": len(part)}
                    )
                continue

        groups.append(
            {"label": label, "ids": [qs[i]["id"] for i in members], "size": len(members)}
        )
    return groups


def write_lesson(m, groups):
    study = ROOT / "study"
    lines = [
        f"# {m['num']}. {m['topic']} — {m['scenario']}",
        "",
        "| | |",
        "|---|---|",
        f"| **Path** | [Start](../START_HERE.md) → [All topics](../README.md#all-topics-click-any) → [Roadmap](./00_ROADMAP.md) → **{m['num']}** |",
        f"| **Questions** | {m['count']} · **similar questions grouped** · pictures where available |",
        f"| **Section** | {m['section']} |",
        "",
        "> Look-alike questions sit next to each other (same rule, different wording or picture) so you can compare answers quickly.",
        "",
        "---",
        "",
        "## Sets in this lesson",
        "",
    ]
    for gi, g in enumerate(groups, 1):
        lines.append(f"{gi}. **{g['label']}** — {g['size']} Q")
    lines += ["", "---", ""]

    for gi, g in enumerate(groups, 1):
        lines += [f"## Set {gi}: {g['label']} ({g['size']})", ""]
        for qid in g["ids"]:
            q = parse(qid)
            lines += [f"### {qid}", "", f"**{q['text']}**", ""]
            if q["img"] and (ROOT / q["img"]).exists():
                lines += [f"![Question {qid}](../{q['img']})", ""]
            lines.append("**Options:**")
            for o in q["options"]:
                lines.append(f"- {o}")
            lines += ["", "**Correct:**"]
            for c in q["correct"]:
                lines.append(f"- {c}")
            lines += ["", "---", ""]

    lines += [
        f"## End of lesson {m['num']}",
        "",
        "| | |",
        "|---|---|",
        f"| Done | Tick **{m['num']}** on [00_ROADMAP.md](./00_ROADMAP.md) |",
        f"| Index | [All topics](../README.md#all-topics-click-any) |",
        "",
    ]
    (study / m["file"]).write_text("\n".join(lines), encoding="utf-8")


def main():
    for m in manifest:
        groups = cluster_and_order(cls["topics"][m["topic"]][m["scenario"]])
        write_lesson(m, groups)
        print(f"{m['num']:02d} {m['scenario'][:40]:40s} {len(groups):2d} sets")

    g = cluster_and_order(cls["topics"]["Right of way"]["Priority rules at junctions"])
    print("\nRight of way preview:")
    for x in g:
        print(f"  [{x['size']:2d}] {x['label']}")


if __name__ == "__main__":
    main()
