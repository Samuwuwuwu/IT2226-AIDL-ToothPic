"""Build a read-only, reproducible quality dashboard from the audited candidate views."""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PARENT = Path("data/splits/dental_family_candidate_grouped_v2")
COLOR = Path("data/splits/dental_family_color_screened_v1")
HEALTH = Path("data/audits/dental_health_parent_v1")
COLOR_AUDIT = Path("data/audits/dental_augmentation_screen_v3")
FOREST = Path("data/audits/dental_color_forest_v1")
PADDING = Path("data/splits/dental_padding_reduction_v1")
RESULTS = Path("ml/results")
CLASSES = ("caries", "calculus", "hypodontia", "mouth_ulcer", "tooth_discoloration", "gingivitis", "plaque")
FLAGS = ("color_extreme", "low_sharpness", "rotated_white", "rotated_black", "white_border",
         "extreme_exposure", "small_image", "near_uniform", "box_disagreement", "large_box", "qwen_media")
STAGES = ("parent", "color_screened", "strict_padding", "family_preferred")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def index_rows(rows):
    result = {}
    for row in rows:
        ident = row["image_id"]
        if ident in result:
            raise ValueError("Duplicate image ID: " + ident)
        result[ident] = row
    return result


def verify_run(root):
    manifest = read_json(root / "run.json")
    for name, expected in manifest["outputs"].items():
        if digest(root / name) != expected:
            raise ValueError("Checksum mismatch: " + str(root / name))
    return manifest


def split_rows(root):
    return index_rows(r for split in ("train", "valid", "test") for r in read_rows(root / (split + ".jsonl")))


def stage_stats(rows, flags):
    groups, class_groups, class_records = defaultdict(set), defaultdict(set), Counter()
    source_groups, source_class = defaultdict(set), defaultdict(set)
    primary, splits = Counter(), Counter()
    for ident, row in rows.items():
        group = row["split_group_id"]
        groups[group].add(ident)
        primary[row["primary_source"]] += 1
        splits[row["split"]] += 1
        labels = {a["target"] for a in row["annotations"]}
        if labels - set(CLASSES):
            raise ValueError("Unexpected target class")
        class_records.update(labels)
        for label in labels:
            class_groups[label].add(group)
        for a in row["annotations"]:
            source_groups[a["source"]].add(group)
            source_class[a["source"] + "/" + a["target"]].add(group)
    if any(len({rows[i]["split"] for i in members}) != 1 for members in groups.values()):
        raise ValueError("Photo group crosses splits")
    ids = set(rows)
    return {
        "records": len(rows), "groups": len(groups), "splits": dict(splits),
        "class_groups": {c: len(class_groups[c]) for c in CLASSES},
        "class_records": {c: class_records[c] for c in CLASSES},
        "primary_source_records": dict(sorted(primary.items())),
        "annotation_source_groups": {s: len(v) for s, v in sorted(source_groups.items())},
        "annotation_source_class_groups": {s: len(v) for s, v in sorted(source_class.items())},
        "flags": {f: {
            "records": len(ids & flagged),
            "groups_touched": sum(bool(members & flagged) for members in groups.values()),
            "groups_all_flagged": sum(members <= flagged for members in groups.values()),
            "class_records": {c: sum(i in flagged and any(a["target"] == c for a in rows[i]["annotations"])
                                      for i in ids) for c in CLASSES},
            "primary_source_records": dict(Counter(rows[i]["primary_source"] for i in ids & flagged)),
        } for f, flagged in flags.items()},
        "any_flag": len(ids & set().union(*flags.values())),
    }


def metric_summary(rows):
    keys = ("brightness_mean", "dark_fraction", "white_fraction", "channel_clip_fraction",
            "saturation_mean", "high_saturation_fraction", "sharpness_laplacian", "gray_std",
            "entropy_bits", "grid_excess", "min_side")
    result = {}
    for key in keys:
        values = sorted(r["metrics"][key] for r in rows.values())
        def quantile(p):
            n = (len(values) - 1) * p
            lo = int(n)
            return round(values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (n - lo), 5)
        result[key] = {"p01": quantile(.01), "p10": quantile(.1), "p50": quantile(.5),
                       "p90": quantile(.9), "p99": quantile(.99)}
    return result


def histogram(values, edges):
    """Use left-inclusive bins, with the last bin open above its lower edge."""
    counts = [0] * len(edges)
    for value in values:
        if value < edges[0]:
            raise ValueError("Histogram value below range")
        index = next((i - 1 for i, edge in enumerate(edges) if edge > value), len(edges) - 1)
        counts[index] += 1
    return [{"lower": edge, "upper": edges[i + 1] if i + 1 < len(edges) else None, "count": counts[i]}
            for i, edge in enumerate(edges)]


def distributions(base, color_rows, forest):
    fraction = [0, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1]
    clipping = [0, .001, .002, .005, .01, .02, .04, .08, .16, .32, .64, 1]
    scales = {
        "mean_saturation": fraction, "high_saturation": fraction, "chroma_clipped": clipping,
        "warm_clipped": clipping, "cool_clipped": clipping,
        "global_rank": fraction, "source_rank": fraction,
        "sharpness_laplacian": [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000],
        "gray_std": [0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 128],
        "entropy_bits": [0, 1, 2, 3, 4, 5, 6, 6.5, 7, 7.5, 8],
        "white_fraction": fraction, "min_side": [0, 48, 96, 128, 192, 256, 384, 512, 640, 1024, 2048, 4096],
    }
    result = {}
    for name, edges in scales.items():
        if name in ("global_rank", "source_rank"):
            values = [r[name] for r in forest.values()]
        elif name in ("mean_saturation", "high_saturation", "chroma_clipped", "warm_clipped", "cool_clipped"):
            values = [r["metrics"][name] for r in color_rows.values()]
        else:
            values = [r["metrics"][name] for r in base.values()]
        result[name] = histogram(values, edges)
    return result


def build_stats(parent, color, health, padding, results, color_audit=COLOR_AUDIT, forest=FOREST):
    roots = (parent, color, health, padding / "strict", padding / "family_preferred")
    manifests = {str(p): verify_run(p) for p in roots}
    if manifests[str(color)]["parent_run_sha256"] != digest(parent / "run.json"):
        raise ValueError("Color view belongs to another parent")
    if manifests[str(health)]["parent_run_sha256"] != digest(parent / "run.json"):
        raise ValueError("Health audit belongs to another parent")
    for p in roots[3:]:
        if manifests[str(p)]["parent_run_sha256"] != digest(color / "run.json"):
            raise ValueError("Padding view belongs to another color view")
    views = dict(zip(STAGES, (split_rows(p) for p in (parent, color, *roots[3:]))))
    base = views["parent"]
    for stage in STAGES[1:]:
        for ident, row in views[stage].items():
            if ident not in base or row != base[ident]:
                raise ValueError("View changed or added a record: " + ident)
    evidence = index_rows(read_rows(health / "metrics.jsonl"))
    if set(evidence) != set(base):
        raise ValueError("Health audit IDs differ from parent")
    excluded = index_rows(read_rows(color / "excluded.jsonl"))
    if set(excluded) != set(base) - set(views["color_screened"]):
        raise ValueError("Color exclusions do not match the view")
    flags = {f: {i for i, r in evidence.items() if f in r["flags"]} for f in FLAGS if f != "color_extreme"}
    flags = {"color_extreme": set(excluded), **flags}
    audit_manifest = verify_run(color_audit)
    forest_manifest = read_json(forest / "run.json")
    if audit_manifest["parent_run_sha256"] != digest(parent / "run.json"):
        raise ValueError("Color audit belongs to another parent")
    if forest_manifest["audit_sha256"] != digest(color_audit / "run.json"):
        raise ValueError("Forest belongs to another color audit")
    if forest_manifest["scores_sha256"] != digest(forest / "scores.jsonl"):
        raise ValueError("Forest score checksum mismatch")
    color_rows = index_rows(read_rows(color_audit / "metrics.jsonl"))
    forest_rows = index_rows(read_rows(forest / "scores.jsonl"))
    if set(color_rows) != set(base) or set(forest_rows) != set(base):
        raise ValueError("Color or forest IDs differ from parent")
    reasons = defaultdict(set)
    for ident, row in excluded.items():
        for reason in row["reasons"]:
            reasons[reason["reason"]].add(ident)
    overlaps = {a: {b: len(flags[a] & flags[b]) for b in FLAGS} for a in FLAGS}
    combinations = Counter(tuple(f for f in FLAGS if i in flags[f]) for i in base)
    stage_data = {s: stage_stats(views[s], flags) for s in STAGES}
    inputs = {str(p / "run.json"): digest(p / "run.json") for p in (*roots, color_audit, forest)}
    for p in (results / "dental_health_parent_v1/summary.json",
              results / "dental_candidate_merge_v1/grouped_comparison.json",
              results / "dental_augmentation_filter_v1/method_comparison.json",
              results / "dental_discoloration_candidates.json"):
        inputs[str(p)] = digest(p)
    health_summary = read_json(results / "dental_health_parent_v1/summary.json")
    if health_summary["records"] != len(base):
        raise ValueError("Health summary has a different population")
    return {
        "classes": CLASSES, "flag_order": FLAGS, "stage_order": STAGES, "stages": stage_data,
        "flag_overlap": overlaps,
        "flag_combinations": [{"flags": list(k), "records": v} for k, v in combinations.most_common()],
        "color_rule_records": {k: len(v) for k, v in sorted(reasons.items())},
        "pixel_percentiles": metric_summary(base),
        "distributions": distributions(base, color_rows, forest_rows),
        "color_rules": {"rules": manifests[str(color)]["rules"],
                        "forest_rank_cutoff": manifests[str(color)]["global_forest_rank_cutoff"],
                        "forest_trees": forest_manifest["trees"], "forest_seed": forest_manifest["seed"]},
        "health": {k: health_summary[k] for k in ("boxes", "box_flag_events", "qwen_matched", "qwen_status", "qwen_issues")},
        "merge_history": read_json(results / "dental_candidate_merge_v1/grouped_comparison.json"),
        "color_comparison": read_json(results / "dental_augmentation_filter_v1/method_comparison.json")["comparison"],
        "discoloration": read_json(results / "dental_discoloration_candidates.json"),
        "input_hashes": inputs,
    }


def chart_font(size, bold=False):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(value):
    return value.replace("_", " ").capitalize()


def render_overview(data, path):
    image = Image.new("RGB", (1800, 1690), "#edf2f7")
    draw = ImageDraw.Draw(image)
    fonts = {s: chart_font(s) for s in (16, 18, 20, 22, 24)}
    bold = {s: chart_font(s, True) for s in (22, 26, 30, 42)}
    ink, muted, blue, teal = "#18283b", "#50647a", "#2874b5", "#138776"
    colors = ("#2874b5", "#168c82", "#d58c32", "#785caa")
    stages = data["stages"]

    def text(x, y, value, size=20, color=ink, strong=False):
        draw.text((x, y), str(value), font=(bold if strong else fonts)[size], fill=color)

    def panel(x, y, w, h):
        draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill="white", outline="#d5dee8", width=2)

    def bar(x, y, width, height, fraction, color):
        draw.rounded_rectangle((x, y, x + width, y + height), radius=min(5, height // 2), fill="#e7edf4")
        if fraction > 0:
            draw.rounded_rectangle((x, y, x + max(1, width * min(1, fraction)), y + height),
                                   radius=min(5, height // 2), fill=color)

    text(34, 18, "Dental dataset quality | combined audit", 42, strong=True)
    text(36, 77, "One parent population. Flags overlap. Counts are images unless marked as photo groups.", 22, muted)
    panel(30, 130, 862, 535)
    text(52, 148, "1  Quality signals", 30, strong=True)
    text(52, 190, "Heuristics and screening signals, not confirmed defects", 18, muted)
    max_flag = max(stages["parent"]["flags"][f]["records"] for f in FLAGS)
    for n, flag in enumerate(FLAGS):
        y = 229 + n * 37
        count = stages["parent"]["flags"][flag]["records"]
        text(52, y - 3, label(flag), 20)
        bar(280, y + 2, 510, 17, count / max(1, max_flag), "#c85c48" if flag == "color_extreme" else blue)
        text(802, y - 4, f"{count:,}", 20)
    text(52, 639, "Some images appear in several rows.", 16, muted)

    panel(910, 130, 860, 535)
    text(934, 148, "2  View sizes", 30, strong=True)
    text(934, 190, "Padding views are alternatives after color screening.", 18, muted)
    for n, stage in enumerate(STAGES):
        y = 231 + n * 56
        count = stages[stage]["records"]
        text(934, y - 4, label(stage), 20)
        bar(1165, y + 2, 460, 20, count / stages["parent"]["records"], colors[n])
        text(1640, y - 5, f"{count:,}", 20)
    text(934, 461, "Photo groups", 22, strong=True)
    text(934, 497, " / ".join(f"{stages[s]['groups']:,}" for s in STAGES), 24, teal)
    text(934, 539, "Qwen covered " + str(data["health"]["qwen_matched"]) + " images.", 20)
    text(934, 573, " | ".join(f"{k}: {v}" for k, v in data["health"]["qwen_status"].items()), 18, muted)
    text(934, 621, "Photo groups are approximate and do not identify patients.", 18, muted)

    panel(30, 685, 1740, 535)
    text(52, 700, "3  Class balance across views", 30, strong=True)
    text(52, 741, "Unique photo groups per class; groups may overlap.", 18, muted)
    for n, stage in enumerate(STAGES):
        x = 680 + n * 264
        draw.rectangle((x, 747, x + 15, 762), fill=colors[n])
        text(x + 22, 743, label(stage), 18, muted)
    max_class = max(stages[s]["class_groups"][c] for s in STAGES for c in CLASSES)
    for j, c in enumerate(CLASSES):
        y = 782 + j * 60
        text(52, y + 12, label(c), 22)
        for n, stage in enumerate(STAGES):
            count = stages[stage]["class_groups"][c]
            yy = y + n * 13
            bar(320, yy, 1235, 10, count / max_class, colors[n])
            text(1568, yy - 4, f"{count:,}", 16, colors[n])

    panel(30, 1240, 862, 420)
    text(52, 1255, "4  Parent images by primary source", 26, strong=True)
    source = sorted(stages["parent"]["primary_source_records"].items(), key=lambda x: (-x[1], x[0]))
    top = source[:8] + ([("Other sources", sum(v for _, v in source[8:]))] if len(source) > 8 else [])
    for n, (name, count) in enumerate(top):
        y = 1303 + n * 36
        text(52, y - 4, name, 18)
        bar(305, y + 1, 480, 16, count / max(v for _, v in top), teal)
        text(797, y - 5, f"{count:,}", 18)

    panel(910, 1240, 860, 420)
    text(934, 1255, "5  Reading the results", 26, strong=True)
    lines = [
        f"Color screening removed {stages['parent']['records'] - stages['color_screened']['records']:,} images.",
        "Strict padding removes flagged rotations. The preferred view",
        "keeps them unless a clean sibling covers the same boxes.",
        "Discoloration is particularly affected by strict filtering.",
        "Flags and source labels can overlap. See the HTML for",
        "exact intersections, per-source counts, thresholds and",
        "pixel distributions. New discoloration leads remain unverified.",
    ]
    for n, line in enumerate(lines):
        text(934, 1307 + n * 39, line, 20, muted)
    image.save(path, optimize=True)


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dental dataset quality dashboard</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf2f7;color:#18283b;font:16px/1.5 system-ui,sans-serif}
main{max-width:1420px;margin:auto;padding:24px}h1,h2,h3{line-height:1.2}h1{margin:0}h2{margin:0 0 12px}
section{background:white;border:1px solid #d3dde8;border-radius:14px;margin:18px 0;padding:20px;overflow:auto}
.muted{color:#50647a}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.grid section{margin:0}.row{display:grid;grid-template-columns:minmax(110px,190px) 1fr 65px;gap:10px;align-items:center;margin:7px 0}
.track{background:#e7edf4;border-radius:5px;overflow:hidden;height:16px}.fill{height:100%;background:#2874b5}
.hist{display:flex;align-items:end;gap:3px;height:210px;margin:15px 0 5px;border-bottom:1px solid #a6b5c5}
.bin{flex:1;min-width:4px;background:#2874b5;border-radius:4px 4px 0 0}.bin:hover{background:#138776}
#candidates td{white-space:normal;min-width:120px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #dce4ee;white-space:nowrap}
th{background:#edf2f7;position:sticky;top:0}select{padding:8px;border:1px solid #a6b5c5;border-radius:6px;font:inherit}
a{color:#1769aa}img{max-width:100%;height:auto}details{margin:10px 0}code{overflow-wrap:anywhere}.tag{font-size:12px;background:#e7edf4;padding:3px 8px;border-radius:8px}
</style></head><body><main>
<h1>Dental dataset quality dashboard</h1>
<p class="muted">Read-only audit of one parent population. Flags overlap and are not confirmed defects. Photo groups do not establish patient identity.</p>
<p><a href="overview.png">Combined chart</a> &middot; <a href="stats.json">All statistics</a> &middot; <a href="run.json">Run provenance</a></p>
<section><img src="overview.png" alt="Combined quality, split, class and source chart"></section>
<div class="grid"><section><h2>Quality flags</h2><label>View <select id="view"></select></label>
<p class="muted" id="scope"></p><div id="flags"></div></section>
<section><h2>Flag overlap</h2><p class="muted">Number of parent images with both flags. Diagonal values are individual flag counts.</p><div id="overlap"></div></section></div>
<section><h2>Class balance</h2><p class="muted">Each photo group counts once per class. Classes can overlap.</p><div id="classes"></div></section>
<section><h2>Source provenance</h2><p class="muted">Annotation-source photo groups can overlap across sources. Primary-source image counts appear separately.</p>
<label>View <select id="sourceView"></select></label><div id="sources"></div><h3>Source and class groups</h3><div id="sourceClasses"></div></section>
<section><h2>Quality by class and source</h2><p class="muted">Counts are images carrying the class or primary source. A multi-class image can appear in several rows.</p>
<label>Flag <select id="flagView"></select></label><h3>Class</h3><div id="flagClasses"></div><h3>Primary source</h3><div id="flagSources"></div></section>
<section><h2>Pixel distributions</h2><p class="muted">Each histogram covers all parent images. Bins have unequal widths. Hover over a bar for its range and count.</p>
<label>Feature <select id="metricView"></select></label><div id="hist" class="hist"></div><div id="bins"></div>
<details><summary>Percentiles of image features</summary><div id="pixels"></div></details></section>
<section><h2>Color threshold sweep</h2><p class="muted">Flag counts and judgments from the earlier visual sample. The sample helped set the thresholds and is not an independent accuracy test. Unreviewed flags are unknown.</p>
<div id="sweep"></div><h3>Color rule settings</h3><div id="rules"></div></section>
<section><h2>Screening evidence and history</h2><div id="evidence"></div><details><summary>All flag combinations</summary><div id="combos"></div></details>
<details><summary>Historical merge comparison</summary><div id="merge"></div></details></section>
<section><h2>Discoloration source leads</h2><p class="muted">Public metadata and local overlap checks. Candidate totals do not establish new unique images or usable boxes.</p><div id="candidates"></div></section>
</main><script>
const D=__DATA__;
const el=id=>document.getElementById(id), pretty=s=>s.replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
const num=n=>Number(n).toLocaleString("en-US");
function table(id,heads,rows){
 const box=el(id);box.replaceChildren();const t=document.createElement("table"),h=t.createTHead().insertRow();
 heads.forEach(v=>{const c=document.createElement("th");c.textContent=v;h.append(c)});
 const body=t.createTBody();rows.forEach(row=>{const r=body.insertRow();row.forEach(v=>{const c=r.insertCell();if(v instanceof Node)c.append(v);else c.textContent=v})});box.append(t);
}
function opts(id,values){values.forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=pretty(v);el(id).append(o)})}
function bars(id,items){const b=el(id);b.replaceChildren();const max=Math.max(1,...items.map(x=>x[1]));
 items.forEach(([name,n])=>{const r=document.createElement("div");r.className="row";
 const a=document.createElement("span");a.textContent=name;const tr=document.createElement("div");tr.className="track";
 const f=document.createElement("div");f.className="fill";f.style.width=(100*n/max)+"%";tr.append(f);
 const v=document.createElement("span");v.textContent=num(n);r.append(a,tr,v);b.append(r)})}
function flags(){const s=D.stages[el("view").value];el("scope").textContent=num(s.records)+" images; "+num(s.any_flag)+" have at least one flag.";
 bars("flags",D.flag_order.map(f=>[pretty(f),s.flags[f].records]))}
function sources(){const s=D.stages[el("sourceView").value];table("sources",["Primary source","Images"],Object.entries(s.primary_source_records).sort((a,b)=>b[1]-a[1]).map(([k,v])=>[k,num(v)]));
 table("sourceClasses",["Annotation source / class","Photo groups"],Object.entries(s.annotation_source_class_groups).map(([k,v])=>[k,num(v)]))}
function quality(){const f=D.stages.parent.flags[el("flagView").value],s=D.stages.parent;
 table("flagClasses",["Class","Flagged images","Images with class"],D.classes.map(c=>[pretty(c),num(f.class_records[c]),num(s.class_records[c])]));
 table("flagSources",["Primary source","Flagged images","Source images"],Object.entries(s.primary_source_records).map(([k,v])=>[k,num(f.primary_source_records[k]||0),num(v)]))}
opts("view",D.stage_order);opts("sourceView",D.stage_order);opts("flagView",D.flag_order);
el("view").onchange=flags;el("sourceView").onchange=sources;el("flagView").onchange=quality;flags();sources();quality();
opts("metricView",Object.keys(D.distributions));
function histogramView(){const bins=D.distributions[el("metricView").value],max=Math.max(1,...bins.map(b=>b.count));
 const h=el("hist");h.replaceChildren();bins.forEach(b=>{const bar=document.createElement("div");bar.className="bin";
 bar.style.height=(100*b.count/max)+"%";bar.title=b.lower+" to "+(b.upper===null?"above":b.upper)+" | "+num(b.count);h.append(bar)});
 table("bins",["From (inclusive)","To (exclusive)","Images"],bins.map(b=>[b.lower,b.upper===null?"and above":b.upper,num(b.count)]))}
el("metricView").onchange=histogramView;histogramView();
table("sweep",["Method","Flagged","Reviewed fried","Reviewed clear","Reviewed unclear","Unreviewed flagged","Reviewed fried retained"],
 Object.entries(D.color_comparison).sort((a,b)=>b[1].flagged-a[1].flagged).map(([k,v])=>[
 pretty(k),num(v.flagged),num((v.viewed_flagged||{}).fried||0),num((v.viewed_flagged||{}).clear||0),
 num((v.viewed_flagged||{}).unclear||0),num(v.unviewed_flagged||0),num((v.viewed_unflagged||{}).fried||0)]));
table("rules",["Setting","Value"],[...Object.entries(D.color_rules.rules).map(([k,v])=>[pretty(k),v]),
 ["Global forest rank cutoff",D.color_rules.forest_rank_cutoff],["Forest trees",D.color_rules.forest_trees],["Forest seed",D.color_rules.forest_seed]]);
table("overlap",["Flag",...D.flag_order.map(pretty)],D.flag_order.map(a=>[pretty(a),...D.flag_order.map(b=>num(D.flag_overlap[a][b]))]));
table("classes",["Class",...D.stage_order.map(pretty)],D.classes.map(c=>[pretty(c),...D.stage_order.map(s=>num(D.stages[s].class_groups[c]))]));
table("pixels",["Feature","P01","P10","P50","P90","P99"],Object.entries(D.pixel_percentiles).map(([k,v])=>[pretty(k),v.p01,v.p10,v.p50,v.p90,v.p99]));
const evidence=[["Qwen matched",D.health.qwen_matched],...Object.entries(D.health.qwen_status).map(([k,v])=>["Qwen "+k,v]),
 ["Annotated boxes",D.health.boxes],...Object.entries(D.health.box_flag_events).map(([k,v])=>["Box events: "+k,v]),
 ...Object.entries(D.color_rule_records).map(([k,v])=>["Color rule: "+k,v])];
table("evidence",["Measure","Count"],evidence.map(([k,v])=>[k,num(v)]));
table("combos",["Exact flags","Images"],D.flag_combinations.map(x=>[x.flags.map(pretty).join(", ")||"None",num(x.records)]));
table("merge",["Class","Before groups","After groups"],D.classes.map(c=>[pretty(c),num(D.merge_history.before[c]||0),num(D.merge_history.after[c]||0)]));
table("candidates",["Source","Reported images","Annotation","License","Status","Overlap assessment"],D.discoloration.candidates.map(c=>{
 const a=document.createElement("a");a.href=c.url;a.textContent=c.name;a.target="_blank";a.rel="noopener";
 return [a,c.reported_images===null?"Unknown":num(c.reported_images),c.annotation,c.license,c.status,c.overlap]}));
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--color", type=Path, default=COLOR)
    parser.add_argument("--health", type=Path, default=HEALTH)
    parser.add_argument("--color-audit", type=Path, default=COLOR_AUDIT)
    parser.add_argument("--forest", type=Path, default=FOREST)
    parser.add_argument("--padding", type=Path, default=PADDING)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "dental_quality_dashboard_v2")
    parser.add_argument("--history", type=Path, default=RESULTS / "dental_quality_history.jsonl")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory to preserve previous runs")
    run_id = args.output.name
    if args.history.exists() and any(r["run_id"] == run_id for r in read_rows(args.history)):
        raise ValueError("Run ID already exists in history")
    data = build_stats(args.parent, args.color, args.health, args.padding, args.results, args.color_audit, args.forest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=run_id + "-", dir=args.output.parent) as tmp:
        stage = Path(tmp) / run_id
        stage.mkdir()
        encoded = json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True)
        (stage / "stats.json").write_text(encoded + "\n", encoding="utf8")
        render_overview(data, stage / "overview.png")
        safe = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
        (stage / "index.html").write_text(HTML.replace("__DATA__", safe), encoding="utf8")
        manifest = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "script_sha256": digest(Path(__file__)), "inputs": data["input_hashes"],
                    "outputs": {p.name: digest(p) for p in sorted(stage.iterdir())},
                    "records": data["stages"]["parent"]["records"],
                    "groups": data["stages"]["parent"]["groups"]}
        (stage / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf8")
        os.replace(stage, args.output)
    with args.history.open("a", encoding="utf8") as stream:
        stream.write(json.dumps({"run_id": run_id, "created_utc": manifest["created_utc"],
                                 "manifest_sha256": digest(args.output / "run.json"),
                                 "records": manifest["records"], "groups": manifest["groups"],
                                 "stage_records": {s: data["stages"][s]["records"] for s in STAGES},
                                 "flag_records": {f: data["stages"]["parent"]["flags"][f]["records"] for f in FLAGS},
                                 "class_groups": data["stages"]["family_preferred"]["class_groups"]},
                                sort_keys=True) + "\n")
    print("Wrote", args.output, "and appended", args.history)


if __name__ == "__main__":
    main()
