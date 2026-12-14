"""Turn identify_bench.py and pick_bench.py reports into a short Markdown summary (for a CI job summary).

    python tools/bench/accuracy_summary.py identify-summary.json picks-summary.json
    python tools/bench/accuracy_summary.py --models models.json
"""

import json
import sys
from pathlib import Path


def pct(x):
    return f'{100 * x:.0f}%'


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def models_table(report):
    out = ['## Search model comparison on ESC-50 (no listening)', '',
           f"{report['clips']} clips, {report['classes']} classes, text \"the sound of <class>\".", '',
           '| Model | Zero-shot top 1 | Top 5 | Search precision at 10 | Seconds per clip |', '|---|---|---|---|---|']
    for name, r in report['models'].items():
        if 'error' in r:
            out.append(f"| {name} | could not load: {r['error'][:80]} | | | |")
        else:
            out.append(f"| {name} | {pct(r['zero_shot_top1'])} | {pct(r['zero_shot_top5'])} | "
                       f"{pct(r['search_precision_at_10'])} | {r['seconds_per_clip']} |")
    return '\n'.join(out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--models':
        report = load(sys.argv[2])
        print(models_table(report) if report else 'Model comparison did not finish.')
        return
    identify = load(sys.argv[1]) if len(sys.argv) > 1 else None
    picks = load(sys.argv[2]) if len(sys.argv) > 2 else None
    out = ['## Accuracy on ESC-50 (real models, no listening)', '']
    if identify:
        out += [f"**Identify**: {identify['scored_files']} files scored, "
                f"{len(identify['classes_without_ucs_match'])} classes have no UCS category. "
                f"CLAP zero-shot over the class names: {pct(identify['clap_zero_shot_over_classes'])} "
                '(published LAION CLAP: about 90%; far lower means the wrong models loaded).', '',
                '| Reading | Top 1 | Top 3 | Right family |', '|---|---|---|---|']
        for key, name in (('combined', 'Combined verdict'), ('audio_only', 'Audio only'), ('labels_only', 'Labels only')):
            s = identify[key]
            out.append(f"| {name} | {pct(s['top1'])} | {pct(s['top3'])} | {pct(s['family'])} |")
        out += ['', '| Confidence said | Files | Right first guess | Right family |', '|---|---|---|---|']
        for level, s in identify['by_confidence'].items():
            out.append(f"| {level} | {s['files']} | {pct(s['top1'])} | {pct(s['family'])} |")
        out.append('')
    else:
        out += ['Identify score did not finish.', '']
    if picks:
        out += [f"**Automatic picks**: {picks['briefs']} briefs (class names), {picks['picks']} picks. "
                f"Checked picks right: {pct(picks['picks_right'])}; plain search's first results right: "
                f"{pct(picks['plain_search_right'])}. Briefs fully ready without a person: {picks['briefs_ready']}. "
                f"{picks['seconds_per_brief']} s per brief.", '',
                '| Confidence said | Picks | Right |', '|---|---|---|']
        for level, s in picks['by_confidence'].items():
            out.append(f"| {level} | {s['picks']} | {pct(s['right'])} |")
    else:
        out.append('Pick score did not finish.')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
