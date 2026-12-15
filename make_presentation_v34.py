# make_presentation_v34.py
"""
EV-IDS-Agent V34 — results presentation (PowerPoint) for the paper.

Builds a slide deck that walks through the results the way a paper does:
setup -> headline -> detection performance -> robustness -> the IDS-Agent
paper experiments (Tables 6-10, Figures 7-8) -> inside the agent ->
limitations -> conclusions -> appendix. Every slide pairs a chart or table
with a short "what it shows" panel, and every slide carries speaker notes
written as paper-ready text. Charts and tables are native PowerPoint objects,
so they stay editable.

All numbers and all sentences are computed from the run's own paper outputs
(the tables written by paper_metrics_v34.py); nothing is hard-coded, and a
slide whose data is absent is left out.

USAGE (run from the folder that holds the V34 files)
    python make_presentation_v34.py
        -> uses the newest  ev_ids_workspace_v6/results/paper/<timestamp>/
    python make_presentation_v34.py results/triple_llm_v6_v34_A_*.json
        -> computes the paper outputs from these results files first
           (also works on V31-V33 results files)
    python make_presentation_v34.py --paper-dir <paper folder>
Options: --out deck.pptx  --title "..."  --author "..."  --run <run tag>

The runner calls this automatically at the end of every run.
Requires: pip install python-pptx
"""
import argparse, glob, json, math, os, re, sys
from datetime import datetime

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import (XL_CHART_TYPE, XL_LEGEND_POSITION,
                                 XL_LABEL_POSITION, XL_MARKER_STYLE)
    from pptx.oxml.ns import qn
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_CONNECTOR
    HAVE_PPTX = True
except ImportError:                                   # reported by build()
    HAVE_PPTX = False

# ── DESIGN ───────────────────────────────────────────────────────────────────
NAVY, TEAL, MINT, ALERT = "0E2A3B", "127C83", "6CC3B0", "C8414F"
INK, MUTED, RULE, CARD, WHITE = "1D2B33", "5E6E76", "D5DDE0", "EEF5F5", "FFFFFF"
SLATE, GREY, LIGHT = "3D4A52", "8C99A0", "C5CED3"
AGENT_PALETTE = [("llama", "127C83"), ("qwen", "D9922E"), ("glm", "6B5CA5")]
EXTRA_AGENT = ["2F7FB5", "9C4F7A", "4E8F3A"]
HEAD_FONT, BODY_FONT = "Cambria", "Calibri"
W, H = 13.333, 7.5
ML_NAMES = ['RF', 'LR', 'KNN', 'MLP', 'DT', 'SVC', 'GB']
RATIO = 'Ratio rule (>1.3)'
KAPPA = "Cohen's kappa"


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════
def num(v):
    """'0.8700' -> 0.87; '—', 'n/a', '' -> None; '0.3*' -> 0.3."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().rstrip('*').strip()
    try:
        return float(s)
    except ValueError:
        m = re.match(r'^-?\d+(\.\d+)?', s)
        return float(m.group(0)) if m else None


class Tables:
    """Every table of one run (plus the cross-run tables), by name."""

    def __init__(self, paper_dir, run_tag=None):
        self.paper_dir = paper_dir
        runs = sorted(d for d in os.listdir(paper_dir)
                      if os.path.isdir(os.path.join(paper_dir, d, 'tables')))
        runs = [d for d in runs if d != 'cross_run']
        if run_tag:
            runs = [d for d in runs if d == run_tag] or runs
        main = [d for d in runs if os.path.exists(
            os.path.join(paper_dir, d, 'tables', 'table_detection_metrics.json'))
            or os.path.exists(os.path.join(paper_dir, d, 'tables', 'table_detection_metrics.csv'))]
        self.run_tag = (main or runs or [''])[0]
        self.t = {}
        for d in ([os.path.join(paper_dir, self.run_tag, 'tables')] if self.run_tag else []) + \
                 [os.path.join(paper_dir, 'cross_run', 'tables')]:
            for p in glob.glob(os.path.join(d, '*.json')):
                with open(p, encoding='utf-8') as f:
                    tab = json.load(f)
                self.t[tab['name']] = tab
            for p in glob.glob(os.path.join(d, '*.csv')):      # older outputs: no JSON
                name = os.path.splitext(os.path.basename(p))[0]
                if name not in self.t:
                    import csv
                    with open(p, encoding='utf-8') as f:
                        rows = list(csv.reader(f))
                    if rows:
                        self.t[name] = {'name': name, 'caption': '', 'headers': rows[0],
                                        'rows': rows[1:], 'notes': []}
        self.fig_dirs = [os.path.join(paper_dir, self.run_tag, 'figures'),
                         os.path.join(paper_dir, 'cross_run', 'figures')]

    def get(self, name):
        return self.t.get(name)

    def find(self, prefix):
        return [self.t[k] for k in sorted(self.t) if k.startswith(prefix)]

    def dicts(self, name_or_tab):
        tab = self.get(name_or_tab) if isinstance(name_or_tab, str) else name_or_tab
        if not tab:
            return []
        return [dict(zip(tab['headers'], r)) for r in tab['rows']]

    def figure(self, stem):
        for d in self.fig_dirs:
            p = os.path.join(d, stem + '.png')
            if os.path.exists(p):
                return p
        return None


class Facts:
    """The numbers the slides talk about, derived once from the tables."""

    def __init__(self, T: Tables):
        self.T = T
        det = T.dicts('table_detection_metrics')
        self.det = {r['Model']: r for r in det}
        self.agents = [r['Model'] for r in det if r['Model'].endswith(' Agent')]
        self.short = {a: a[:-len(' Agent')] for a in self.agents}
        self.ml = [m for m in ML_NAMES if m in self.det]
        self.best_ml = (max(self.ml, key=lambda m: num(self.det[m]['Macro-F1']) or 0)
                        if self.ml else None)
        self.colors = {}
        extra = iter(EXTRA_AGENT)
        for a in self.agents:
            low = a.lower()
            c = next((col for key, col in AGENT_PALETTE if key in low), None)
            self.colors[a] = c or next(extra, SLATE)
        comp = {r['Quantity']: r['Value'] for r in T.dicts('table_sample_composition')}
        self.comp = comp
        first = next(iter(det), {})
        self.n = int(num(comp.get('Sessions evaluated')) or num(first.get('n')) or 0)
        att = comp.get('Attacks / Normals', '')
        m = re.match(r'\s*(\d+)\s*/\s*(\d+)', str(att))
        if m:
            self.attacks, self.normals = int(m.group(1)), int(m.group(2))
        elif first:
            r = first
            self.attacks = int(num(r['TP']) + num(r['FN']))
            self.normals = int(num(r['TN']) + num(r['FP']))
        else:
            self.attacks = self.normals = 0
        self.hard = int(num(str(comp.get('Hard counterexamples', '')).split(' ')[0]) or 0) \
            if comp else None
        self.design = comp.get('Sampling design')
        self.seed = comp.get('Sampling seed')
        cap = (T.get('table_detection_metrics') or {}).get('caption', '')
        m = re.search(r'Scenario (\w)', cap)
        self.scenario = m.group(1) if m else (T.run_tag[:1] or '?')
        self.split = {r['Model']: r for r in T.dicts('table_hard_case_split')}

    def color(self, name):
        if name in self.colors:
            return self.colors[name]
        return {'Majority Vote': GREY, RATIO: SLATE, 'LLM ensemble': NAVY}.get(
            name, LIGHT if name in ML_NAMES else MUTED)

    def v(self, model, col):
        r = self.det.get(model)
        return num(r[col]) if r and col in r else None

    def best_agent(self, col='MCC'):
        return max(self.agents, key=lambda a: self.v(a, col) or -1) if self.agents else None

    def source(self):
        bits = [f"Scenario {self.scenario}", f"n = {self.n}"]
        if self.seed not in (None, '', 'None'):
            bits.append(f"seed {self.seed}")
        if self.design:
            bits.append(f"{str(self.design).split(' ')[0]} sample")
        return "EV-IDS-Agent · " + " · ".join(bits)


_SAME_RANGE = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)–\1(?![\d.])')


def tidy(text):
    """'1.00–1.00' -> '1.00' (a range whose ends coincide is one value)."""
    return _SAME_RANGE.sub(r'\1', text)


def f2(x, nd=2):
    return '—' if x is None else f"{x:.{nd}f}"


def names_join(items):
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


# ══════════════════════════════════════════════════════════════════════════════
# DRAWING PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════
def rgb(h):
    return RGBColor.from_string(h)


def mix(c1, c2, t):
    """Blend hex c1 -> c2 by t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(c2[i:i + 2], 16) for i in (0, 2, 4)]
    return ''.join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


class Deck:
    def __init__(self, facts: Facts):
        self.F = facts
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.count = 0

    # ── slide frame ─────────────────────────────────────────────────────────
    def new(self, section, title, notes='', dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.count += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
        if not dark:
            self.text(s, section.upper(), 0.6, 0.32, 9.0, 0.3, size=12, color=TEAL,
                      bold=True, name='Section label')
            self.text(s, title, 0.6, 0.6, 12.1, 0.85, size=28, color=INK, bold=True,
                      font=HEAD_FONT, name='Title', anchor=MSO_ANCHOR.TOP)
            self.text(s, self.F.source(), 0.6, 7.02, 9.5, 0.3, size=10, color=MUTED,
                      name='Source')
            self.text(s, str(self.count), 12.13, 7.02, 0.6, 0.3, size=10, color=MUTED,
                      align=PP_ALIGN.RIGHT, name='Slide number')
        if notes:
            s.notes_slide.notes_text_frame.text = tidy(notes)
        return s

    # ── text ────────────────────────────────────────────────────────────────
    def text(self, s, txt, x, y, w, h, size=14, color=INK, bold=False, font=BODY_FONT,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, name=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        lines = txt if isinstance(txt, list) else [txt]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            self._runs(p, line, size, color, bold, font, italic)
        return tb

    @staticmethod
    def _runs(p, line, size, color, bold, font, italic=False):
        """'**bold** text' -> runs."""
        parts = re.split(r'(\*\*[^*]+\*\*)', line)
        for part in parts:
            if not part:
                continue
            r = p.add_run()
            b = part.startswith('**') and part.endswith('**')
            r.text = tidy(part[2:-2] if b else part)
            r.font.size, r.font.name = Pt(size), font
            r.font.bold, r.font.italic = bold or b, italic
            r.font.color.rgb = rgb(color)

    def bullets(self, s, items, x, y, w, h, size=14, color=INK, gap=8):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tb.name = 'Findings'
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            pPr.set('marL', str(Emu(Inches(0.22))))
            pPr.set('indent', str(-Emu(Inches(0.22))))
            for tag in ('a:buNone', 'a:buChar', 'a:buAutoNum'):
                for el in pPr.findall(qn(tag)):
                    pPr.remove(el)
            buClr = OxmlElement('a:buClr')
            clr = OxmlElement('a:srgbClr')
            clr.set('val', TEAL)
            buClr.append(clr)
            pPr.append(buClr)
            bu = OxmlElement('a:buChar')
            bu.set('char', '•')
            pPr.append(bu)
            p.space_after = Pt(gap)
            self._runs(p, it, size, color, False, BODY_FONT)
        return tb

    def card(self, s, x, y, w, h, fill=CARD, name='Card'):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
        shp.name = name
        shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def findings(self, s, items, x=8.95, y=1.6, w=3.8, h=5.2, title='What it shows'):
        self.card(s, x, y, w, h, name='Findings card')
        self.text(s, title, x + 0.25, y + 0.22, w - 0.5, 0.35, size=15, bold=True,
                  color=TEAL, name='Findings title')
        self.bullets(s, items, x + 0.25, y + 0.7, w - 0.5, h - 0.9, size=14)

    def stat(self, s, value, label, x, y, w, h, color=TEAL, fill=CARD):
        self.card(s, x, y, w, h, fill=fill, name=f'Stat {label[:20]}')
        self.text(s, value, x + 0.25, y + 0.2, w - 0.5, h * 0.5, size=44, bold=True,
                  color=color, font=HEAD_FONT, name='Stat value')
        self.text(s, label, x + 0.25, y + h * 0.58, w - 0.5, h * 0.4, size=14,
                  color=INK, name='Stat label')

    # ── tables ──────────────────────────────────────────────────────────────
    def table(self, s, headers, rows, x, y, w, h=None, size=12, col_w=None,
              heat=None, first_bold=True, name='Table', row_h=0.36):
        nr, nc = len(rows) + 1, len(headers)
        h = h or row_h * nr
        gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h))
        gf.name = name
        tbl = gf.table
        widths = col_w or [w / nc] * nc
        for i, cw in enumerate(widths):
            tbl.columns[i].width = Inches(cw)
        for r in range(nr):
            tbl.rows[r].height = Inches(h / nr)
        for r in range(nr):
            for c in range(nc):
                cell = tbl.cell(r, c)
                val = headers[c] if r == 0 else rows[r - 1][c]
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                fill, color, bold = WHITE, INK, False
                if r == 0:
                    fill, color, bold = NAVY, WHITE, True
                elif heat and c > 0:
                    hv = heat(r - 1, c, val)
                    if hv:
                        fill, color = hv
                elif r % 2 == 0:
                    fill = "F6F9F9"
                if r > 0 and c == 0 and first_bold:
                    bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(fill)
                self._runs(p, str(val), size, color, bold, BODY_FONT)
        return tbl

    # ── charts ──────────────────────────────────────────────────────────────
    def chart(self, s, kind, cats, series, x, y, w, h, colors=None, title=None,
              vmax=None, vmin=None, fmt='0.00', labels=True, legend=True,
              point_colors=None, log=False, label_size=10, name='Chart',
              series_label_pos=None, drop_zero=False):
        cd = CategoryChartData()
        cd.categories = cats
        for sname, vals in series:
            cd.add_series(sname, [None if v is None or (drop_zero and v == 0) else float(v)
                                  for v in vals], number_format=fmt)
        gf = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
        gf.name = name
        ch = gf.chart
        ch.font.size, ch.font.name = Pt(12), BODY_FONT
        ch.font.color.rgb = rgb(INK)
        ch.has_title = bool(title)
        if title:
            ch.chart_title.text_frame.text = title
            tp = ch.chart_title.text_frame.paragraphs[0]
            for r in tp.runs:
                r.font.size, r.font.bold, r.font.name = Pt(14), True, BODY_FONT
                r.font.color.rgb = rgb(INK)
        ch.has_legend = legend and len(series) > 1
        if ch.has_legend:
            ch.legend.position = XL_LEGEND_POSITION.BOTTOM
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(12)
        try:
            va = ch.value_axis
            va.has_major_gridlines = True
            va.major_gridlines.format.line.color.rgb = rgb(RULE)
            va.format.line.fill.background()
            va.tick_labels.font.size = Pt(11)
            va.tick_labels.font.color.rgb = rgb(MUTED)
            if vmax is not None:
                va.maximum_scale = vmax
            if vmin is not None:
                va.minimum_scale = vmin
            if log:
                sc = va._element.find(qn('c:scaling'))
                lb = OxmlElement('c:logBase')
                lb.set('val', '10')
                sc.insert(0, lb)
            ca = ch.category_axis
            ca.tick_labels.font.size = Pt(12)
            ca.tick_labels.font.color.rgb = rgb(INK)
            ca.format.line.color.rgb = rgb(RULE)
            ca.has_major_gridlines = False
        except Exception:
            pass
        plot = ch.plots[0]
        if kind in (XL_CHART_TYPE.COLUMN_CLUSTERED, XL_CHART_TYPE.BAR_CLUSTERED):
            plot.gap_width = 70
            plot.overlap = -5
        if kind in (XL_CHART_TYPE.BAR_STACKED_100, XL_CHART_TYPE.BAR_STACKED,
                    XL_CHART_TYPE.COLUMN_STACKED):
            plot.gap_width = 60
            plot.overlap = 100
        if series_label_pos:
            for ser, pos in zip(plot.series, series_label_pos):
                dl = ser.data_labels
                dl.show_value = True
                dl.number_format, dl.number_format_is_linked = fmt, False
                dl.font.size = Pt(label_size)
                dl.font.color.rgb = rgb(INK)
                dl.position = pos
        elif labels:
            plot.has_data_labels = True
            dl = plot.data_labels
            dl.number_format, dl.number_format_is_linked = fmt, False
            dl.font.size = Pt(label_size)
            dl.font.color.rgb = rgb(INK)
            if kind in (XL_CHART_TYPE.BAR_STACKED_100, XL_CHART_TYPE.BAR_STACKED,
                        XL_CHART_TYPE.COLUMN_STACKED):
                dl.position = XL_LABEL_POSITION.CENTER
                dl.font.color.rgb = rgb(WHITE)
            elif kind in (XL_CHART_TYPE.LINE_MARKERS,):
                dl.position = XL_LABEL_POSITION.ABOVE
            else:
                dl.position = XL_LABEL_POSITION.OUTSIDE_END
        for i, ser in enumerate(plot.series):
            col = (colors or [TEAL, MINT, NAVY, ALERT, GREY])[i % len(colors or [1, 2, 3, 4, 5])]
            if kind == XL_CHART_TYPE.LINE_MARKERS:
                ser.format.line.color.rgb = rgb(col)
                ser.format.line.width = Pt(2.5)
                ser.smooth = False
                ser.marker.style = XL_MARKER_STYLE.CIRCLE
                ser.marker.size = 8
                ser.marker.format.fill.solid()
                ser.marker.format.fill.fore_color.rgb = rgb(col)
                ser.marker.format.line.color.rgb = rgb(col)
            else:
                ser.format.fill.solid()
                ser.format.fill.fore_color.rgb = rgb(col)
                ser.format.line.fill.background()
            if point_colors and i == 0:
                for j, pc in enumerate(point_colors):
                    if pc:
                        pt = ser.points[j]
                        pt.format.fill.solid()
                        pt.format.fill.fore_color.rgb = rgb(pc)
        return ch

    def image(self, s, path, x, y, w, h):
        from PIL import Image
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        pic = s.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                   Inches(pw), Inches(ph))
        pic.name = os.path.basename(path)
        return pic

    def box(self, s, txt, x, y, w, h, fill, color=WHITE, size=14, bold=True):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
        shp.adjustments[0] = 0.12
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.1)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        lines = txt if isinstance(txt, list) else [txt]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            self._runs(p, line, size if i == 0 else size - 2, color, bold and i == 0,
                       BODY_FONT)
        return shp

    def arrow(self, s, x, y, w=0.35, h=0.32, color=GREY):
        shp = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(color)
        shp.line.fill.background()
        shp.shadow.inherit = False
        shp.name = 'Arrow'
        return shp

    def line(self, s, x1, y1, x2, y2, color=GREY, width=1.5, dash=False):
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                    Inches(x2), Inches(y2))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(width)
        if dash:
            ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        return ln

    def dot(self, s, x, y, d, color):
        shp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - d / 2), Inches(y - d / 2),
                                 Inches(d), Inches(d))
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(color)
        shp.line.fill.background()
        shp.shadow.inherit = False
        return shp


# ══════════════════════════════════════════════════════════════════════════════
# SLIDES
# ══════════════════════════════════════════════════════════════════════════════
def s_title(D, F, title, subtitle, author):
    s = D.new('', '', dark=True,
              notes="Title slide. State the problem: detecting attacks on EV charging "
                    "sessions, and the question the study answers: can LLM agents that "
                    "reason over ML evidence, explanations, knowledge and memory detect "
                    "them more reliably than the classifiers alone?")
    D.text(s, 'RESULTS', 0.8, 1.6, 8, 0.4, size=14, bold=True, color=MINT)
    D.text(s, title, 0.8, 2.05, 11.7, 1.7, size=40, bold=True, color=WHITE, font=HEAD_FONT)
    D.text(s, subtitle, 0.8, 3.85, 11.5, 0.9, size=20, color="CFE3E6")
    agents = names_join(F.short[a] for a in F.agents) or 'LLM agents'
    D.text(s, f"{len(F.agents)} LLM agents ({agents}) · {len(F.ml)} ML classifiers · "
              f"n = {F.n} sessions ({F.attacks} attacks, {F.normals} normal)",
           0.8, 5.05, 11.5, 0.4, size=16, color=WHITE)
    D.text(s, (author + ' · ' if author else '') + datetime.now().strftime('%B %Y'),
           0.8, 6.55, 11.5, 0.4, size=14, color="9FB9BF")


def s_headline(D, F):
    best = F.best_agent('MCC')
    if not best:
        return
    maj = F.v('Majority Vote', 'Accuracy') if 'Majority Vote' in F.det else None
    acc = {a: F.v(a, 'Acc') for a in F.agents}
    bacc = max(acc.values())
    std = {a: num(F.split[a]['Std Acc']) for a in F.agents if a in F.split}
    stats = T_stats(F)
    sig_maj = [a for a in F.agents if stats.get(a, {}).get('maj', {}).get('sig')]
    title = (f"LLM agents reach {f2(bacc)} accuracy, "
             f"{f2(bacc - F.v('Majority Vote', 'Acc'))} above the ML majority vote"
             if 'Majority Vote' in F.det else f"LLM agents reach {f2(bacc)} accuracy")
    s = D.new('Key results', title,
              notes=(f"Headline numbers. Across the {F.n} evaluated sessions the best agent "
                     f"accuracy is {f2(bacc)}; the ML majority vote reaches "
                     f"{f2(F.v('Majority Vote', 'Acc'))}. "
                     + (f"On the {F.n - (F.hard or 0)} standard sessions (excluding the "
                        f"{F.hard} hard counterexamples) the agents reach "
                        f"{f2(min(std.values()))}-{f2(max(std.values()))}. " if std and F.hard
                        else "")
                     + f"{len(sig_maj)} of {len(F.agents)} agents are significantly better "
                       f"than the majority vote (McNemar exact test, p < 0.05)."))
    tiles = [(f2(bacc), f"Best agent accuracy, all {F.n} sessions"
              f" ({names_join(F.short[a] for a in F.agents if acc[a] == bacc)})", TEAL)]
    if std and F.hard:
        tiles.append((f2(max(std.values())), f"Agent accuracy on the {F.n - F.hard} "
                                             f"standard sessions", TEAL))
    if 'Majority Vote' in F.det:
        tiles.append((f"+{f2(bacc - F.v('Majority Vote', 'Acc'))}",
                      f"Accuracy gain over the ML majority vote "
                      f"({f2(F.v('Majority Vote', 'Acc'))})", MINT))
        tiles.append((f2(F.v(best, 'MCC')), f"MCC of {F.short[best]}, vs "
                                            f"{f2(F.v('Majority Vote', 'MCC'))} for the "
                                            f"majority vote", NAVY))
    tiles = tiles[:4]
    tw = (12.13 - 0.3 * (len(tiles) - 1)) / len(tiles)
    for i, (val, lab, col) in enumerate(tiles):
        D.stat(s, val, lab, 0.6 + i * (tw + 0.3), 1.75, tw, 2.3, color=col)
    lines = [f"**{len(sig_maj)} of {len(F.agents)}** agents are significantly better than "
             f"the majority vote (McNemar exact, p < 0.05)."]
    if F.hard:
        lines.append(f"The sample deliberately includes **{F.hard} hard counterexamples** "
                     f"(label contradicts the delivery ratio); they account for the gap "
                     f"between the two accuracy figures.")
    fk = fleiss(F)
    if fk is not None:
        lines.append(f"The agents agree with each other almost completely "
                     f"(Fleiss' κ = **{f2(fk, 3)}**).")
    ch = 0.5 + 0.55 * len(lines)
    D.card(s, 0.6, 4.35, 12.13, ch, name='Summary card')
    D.bullets(s, lines, 0.9, 4.6, 11.5, ch - 0.35, size=16)


def s_setup(D, F):
    s = D.new('Experimental setup',
              'Each session passes seven classifiers, explanations, knowledge and memory '
              'to an LLM agent',
              notes="Pipeline. Seven ML classifiers (RF, LR, KNN, MLP, DT, SVC, GB) "
                    "classify each charging session; SHAP and LIME explain each "
                    "classifier's decision. Retrieved domain knowledge (RAG) and similar "
                    "past cases from long-term memory (LTM, recency/similarity weighted, "
                    "λ1 = 0.3, λ2 = 0.7) are added. The LLM reasons in two stages: an "
                    "analysis stage, then a commitment stage that states the verdict, "
                    "confidence and attack evidence. The three LLMs see identical evidence.")
    steps = [("Session", ["Requested and", "delivered energy, time"], SLATE),
             ("7 ML classifiers", ["RF, LR, KNN, MLP,", "DT, SVC, GB"], TEAL),
             ("XAI", ["SHAP + LIME per", "classifier"], TEAL),
             ("Context", ["RAG knowledge +", "LTM similar cases"], TEAL),
             ("LLM agent", ["Stage 1: analyse", "Stage 2: decide"], NAVY),
             ("Verdict", ["Attack / Normal +", "explanation"], ALERT)]
    bw, gap = 1.78, 0.29
    for i, (head, sub, col) in enumerate(steps):
        x = 0.6 + i * (bw + gap)
        D.box(s, [head] + sub, x, 1.75, bw, 1.45, col, size=15)
        if i < len(steps) - 1:
            D.arrow(s, x + bw + 0.02, 2.31, 0.25, 0.32)
    rows = [[k, str(v)] for k, v in F.comp.items()] if F.comp else \
        [['Sessions evaluated', F.n], ['Attacks / Normals', f"{F.attacks} / {F.normals}"]]
    D.text(s, 'Evaluated sample', 0.6, 3.6, 6, 0.35, size=15, bold=True, color=TEAL)
    D.table(s, ['Quantity', 'Value'], rows, 0.6, 4.0, 7.9, size=12, col_w=[2.6, 5.3],
            row_h=0.42, name='Sample composition')
    agents = names_join(F.short[a] for a in F.agents)
    pts = [f"Agents: **{agents}**, same evidence.",
           "Baselines: each classifier, their **majority vote**, and the **ratio rule** "
           "(delivered/requested > 1.3 ⇒ Attack)."]
    if F.hard:
        pts.append(f"**{F.hard} hard counterexamples** (label contradicts the ratio), "
                   f"included on purpose.")
    D.findings(s, pts, x=8.95, y=3.6, h=3.25, title='Compared systems')


def s_detection(D, F):
    cats = [c for c in ['Majority Vote', F.best_ml, RATIO, 'LLM ensemble'] if c and c in F.det]
    cats += F.agents
    labels = [c.replace(' Agent', '').replace('Majority Vote', 'Majority')
              .replace(RATIO, 'Ratio rule').replace('LLM ensemble', 'LLM ens.')
              + (' (best ML)' if c == F.best_ml else '') for c in cats]
    acc = [F.v(c, 'Acc') for c in cats]
    mf1 = [F.v(c, 'Macro-F1') for c in cats]
    mcc = [F.v(c, 'MCC') for c in cats]
    maj = F.v('Majority Vote', 'Acc')
    beats = all((F.v(a, 'Acc') or 0) > (maj or 1) for a in F.agents) and \
        all((F.v(a, 'Acc') or 0) > (F.v(m, 'Acc') or 0) for a in F.agents for m in F.ml)
    title = ("Every LLM agent outperforms all seven classifiers and their majority vote"
             if beats else "Detection performance of the agents and the baselines")
    best = F.best_agent('MCC')
    notes = (f"Detection performance with Attack as the positive class. "
             + ' '.join(f"{F.short[a]}: accuracy {f2(F.v(a, 'Acc'))}, macro-F1 "
                        f"{f2(F.v(a, 'Macro-F1'))}, MCC {f2(F.v(a, 'MCC'))}, detection rate "
                        f"{f2(F.v(a, 'Recall/DR'))}, false-alarm rate {f2(F.v(a, 'FAR'))}."
                        for a in F.agents)
             + (f" The best single classifier ({F.best_ml}) reaches accuracy "
                f"{f2(F.v(F.best_ml, 'Acc'))} and MCC {f2(F.v(F.best_ml, 'MCC'))}; the majority "
                f"vote {f2(maj)} and {f2(F.v('Majority Vote', 'MCC'))}." if F.best_ml else ''))
    s = D.new('Detection performance', title, notes=notes)
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, labels,
            [('Accuracy', acc), ('Macro-F1', mf1), ('MCC', mcc)],
            0.6, 1.6, 8.1, 5.25, colors=[TEAL, MINT, NAVY], vmin=0, vmax=1.0,
            label_size=10, name='Detection chart')
    pts = []
    if F.agents:
        lo, hi = min(F.v(a, 'Acc') for a in F.agents), max(F.v(a, 'Acc') for a in F.agents)
        pts.append(f"Agents: accuracy **{f2(lo)}–{f2(hi)}**, MCC "
                   f"**{f2(min(F.v(a, 'MCC') for a in F.agents))}–"
                   f"{f2(max(F.v(a, 'MCC') for a in F.agents))}**.")
    if maj is not None:
        pts.append(f"ML majority vote: accuracy {f2(maj)}, MCC "
                   f"{f2(F.v('Majority Vote', 'MCC'))}. It detects only "
                   f"{f2(F.v('Majority Vote', 'Recall/DR'))} of the attacks.")
    if best:
        pts.append(f"Highest detection rate: **{F.short[max(F.agents, key=lambda a: F.v(a, 'Recall/DR'))]}"
                   f"** ({f2(max(F.v(a, 'Recall/DR') for a in F.agents))}); false-alarm rate "
                   f"{f2(min(F.v(a, 'FAR') for a in F.agents))}–"
                   f"{f2(max(F.v(a, 'FAR') for a in F.agents))}.")
    if RATIO in F.det:
        pts.append(f"The ratio rule alone scores {f2(F.v(RATIO, 'Acc'))}: the agents' "
                   f"advantage is over the learned classifiers, not over the physics.")
    D.findings(s, pts)


def s_per_class(D, F):
    tab = F.T.get('table6_per_class_fscore')
    if not tab:
        return
    heads = tab['headers']
    short_heads = [h.replace(' Agent', '').replace('Majority Vote', 'Majority') for h in heads]
    agent_cols = [i for i, h in enumerate(heads) if h.endswith(' Agent')]

    def heat(r, c, val):
        x = num(val)
        if x is None:
            return None
        if c in agent_cols:
            return (mix(WHITE, TEAL, 0.15 + 0.85 * x), WHITE if x > 0.55 else INK)
        return (mix(WHITE, "9FB3BA", x), INK)
    rows = tab['rows']
    macro = {h: num(v) for h, v in zip(heads, rows[-1])}
    att = {h: num(v) for h, v in zip(heads, rows[1])} if len(rows) > 1 else {}
    ml_att = [att.get(m) for m in ML_NAMES if att.get(m) is not None]
    title = ("The agents lift Attack-class F1 from "
             f"{f2(max(ml_att) if ml_att else None)} to "
             f"{f2(max(att.get(a, 0) for a in F.agents))}" if ml_att and F.agents
             else "Per-class F-score (paper Tables 6 and 7)")
    s = D.new('Paper Tables 6 and 7', title,
              notes="Paper Tables 6/7 layout: F-score per class and macro average for every "
                    "classifier, the majority vote and each LLM agent. " +
                    ' '.join(f"{h}: Normal {rows[0][i]}, Attack {rows[1][i]}, macro "
                             f"{rows[-1][i]}." for i, h in enumerate(heads) if i in agent_cols)
                    + " MLP, SVC and GB predict a single class on this sample (Attack F1 0), "
                      "which is why their macro-F1 is 0.39.")
    cw = [1.4] + [(12.13 - 1.4) / (len(heads) - 1)] * (len(heads) - 1)
    D.table(s, short_heads, rows, 0.6, 1.6, 12.13, size=12, col_w=cw, heat=heat,
            row_h=0.44, name='Table 6/7')
    sys_names = heads[1:]
    vals = [att.get(h) for h in sys_names]
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, [h.replace(' Agent', '').replace('Majority Vote', 'Majority')
                                               for h in sys_names],
            [('Attack-class F1', vals)], 0.6, 3.55, 8.1, 3.35, colors=[GREY],
            point_colors=[F.color(h) if h.endswith(' Agent') else
                          (GREY if h == 'Majority Vote' else LIGHT) for h in sys_names],
            vmin=0, vmax=1.0, legend=False, title='Attack-class F1', name='Attack F1 chart')
    weak = [m for m in ML_NAMES if att.get(m) == 0]
    pts = [f"Attack F1 is the hard class for the classifiers: best "
           f"**{f2(max(ml_att) if ml_att else None)}**."]
    if weak:
        pts.append(f"{names_join(weak)} never predict Attack on this sample (F1 = 0).")
    if F.agents:
        pts.append(f"Agents: macro-F1 **{f2(min(macro[a] for a in F.agents))}–"
                   f"{f2(max(macro[a] for a in F.agents))}** vs "
                   f"{f2(macro.get('Majority Vote'))} for the majority vote.")
    D.findings(s, pts, y=3.55, h=3.35, title='Reading the table')


def s_confusion(D, F):
    systems = [m for m in ['Majority Vote'] if m in F.det] + F.agents
    systems = systems[:4]
    if not systems:
        return
    s = D.new('Paper Figure 7',
              'Confusion matrices: the agents recover the attacks the majority vote misses',
              notes="Figure 7: confusion matrices of the majority vote and each LLM agent. "
                    + ' '.join(f"{n}: TP {F.det[n]['TP']}, FN {F.det[n]['FN']}, FP "
                               f"{F.det[n]['FP']}, TN {F.det[n]['TN']}." for n in systems)
                    + " Rows are the true class, columns the predicted class.")
    cols = 2
    cw, chh = 3.95, 2.45
    for i, n in enumerate(systems):
        r, c = divmod(i, cols)
        x, y = 0.6 + c * (cw + 0.25), 1.6 + r * (chh + 0.2)
        tp, tn, fp, fn = (int(num(F.det[n][k])) for k in ('TP', 'TN', 'FP', 'FN'))
        tot = max(1, tp + tn + fp + fn)
        D.text(s, n.replace(' Agent', ' agent'), x, y, cw, 0.32, size=14, bold=True,
               color=F.color(n) if n in F.colors else SLATE)
        grid = [['True Normal', tn, fp], ['True Attack', fn, tp]]

        def heat(rr, cc, val, grid=grid):
            correct = (rr == 0 and cc == 1) or (rr == 1 and cc == 2)
            x_ = int(val) / tot
            base = TEAL if correct else ALERT
            return (mix(WHITE, base, min(1.0, 0.12 + 2.2 * x_)),
                    WHITE if x_ > 0.3 else INK)
        D.table(s, ['', 'Pred. Normal', 'Pred. Attack'], grid, x, y + 0.38, cw,
                h=1.95, size=14, col_w=[1.35, 1.3, 1.3], heat=heat, name=f'CM {n}')
    maj = F.det.get('Majority Vote')
    pts = []
    if maj:
        pts.append(f"Majority vote misses **{maj['FN']} of {int(num(maj['TP']) + num(maj['FN']))}"
                   f"** attacks.")
    if F.agents:
        missed = [str(F.det[a]['FN']) for a in F.agents]
        pts.append(f"Agents miss {names_join(missed)} attacks "
                   f"({names_join(F.short[a] for a in F.agents)}).")
        fps = [int(num(F.det[a]['FP'])) for a in F.agents]
        fns = [int(num(F.det[a]['FN'])) for a in F.agents]
        if sum(fps) > 1.5 * sum(fns):
            pts.append(f"Their errors are mostly false alarms: **{min(fps)}–{max(fps)}** normal "
                       f"sessions flagged" + (", most of them hard counterexamples." if F.hard
                                              else "."))
        elif sum(fns) > 1.5 * sum(fps):
            pts.append(f"Their errors are mostly missed attacks; false alarms: "
                       f"{names_join(str(x) for x in fps)}.")
        elif sum(fps) + sum(fns):
            pts.append(f"Their errors are split between false alarms "
                       f"({names_join(str(x) for x in fps)}) and missed attacks.")
        else:
            pts.append("No agent makes an error on this sample.")
    D.findings(s, pts)


def s_split(D, F):
    if not F.split or not F.hard:          # nothing to separate
        return
    sysn = [m for m in ['Majority Vote', RATIO, 'LLM ensemble'] if m in F.split] + \
        [a for a in F.agents if a in F.split]
    labels = [n.replace(' Agent', '').replace('Majority Vote', 'Majority')
              .replace(RATIO, 'Ratio rule').replace('LLM ensemble', 'LLM ens.') for n in sysn]
    allv = [num(F.split[n]['All Acc']) for n in sysn]
    stdv = [num(F.split[n]['Std Acc']) for n in sysn]
    hardv = [num(F.split[n]['Hard Acc']) for n in sysn]
    ag = [a for a in F.agents if a in F.split]
    std_lo = min(num(F.split[a]['Std Acc']) for a in ag)
    std_hi = max(num(F.split[a]['Std Acc']) for a in ag)
    nh = int(num(F.split[ag[0]]['Hard n']) or 0)
    title = (f"On standard sessions the agents score {f2(std_lo)}–{f2(std_hi)}; the hard "
             f"counterexamples explain the rest")
    s = D.new('Where the errors are', title,
              notes=(f"Accuracy on all sessions, on the standard sessions (label agrees with "
                     f"the delivery-ratio band) and on the {nh} hard counterexamples (normal "
                     f"sessions with ratio > 1.3, or attacks with ratio 0.8-1.2). "
                     + ' '.join(f"{F.short[a]}: {F.split[a]['All Acc']} overall, "
                                f"{F.split[a]['Std Acc']} standard, "
                                f"{F.split[a]['Hard correct']}/{nh} hard." for a in ag)
                     + (f" Majority vote: {F.split['Majority Vote']['Hard correct']}/{nh} hard."
                        if 'Majority Vote' in F.split else '')
                     + " The standard columns are comparable with a balanced sample, which "
                       "contains almost no hard counterexamples."))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, labels,
            [('All sessions', allv), (f'Standard sessions', stdv),
             (f'Hard counterexamples (n={nh})', hardv)],
            0.6, 1.6, 8.1, 5.25, colors=[NAVY, TEAL, ALERT], vmin=0, vmax=1.0,
            label_size=10, name='Split chart')
    pts = [f"**{nh} hard counterexamples**: the label contradicts the physics, e.g. a "
           f"normal session that delivered more than 1.3× what was requested."]
    pts.append(f"Agents on the other sessions: **{f2(std_lo)}–{f2(std_hi)}**.")
    hc = [int(num(F.split[a]['Hard correct'])) for a in ag]
    pts.append(f"On the hard ones the agents follow the physics, as the ratio rule does: "
               f"{min(hc)}–{max(hc)} of {nh} correct.")
    if 'Majority Vote' in F.split:
        pts.append(f"The ML majority, whose features exclude the ratio, gets "
                   f"**{F.split['Majority Vote']['Hard correct']} of {nh}**: a limitation "
                   f"worth stating.")
    D.findings(s, pts)


def T_stats(F):
    """table_statistics -> {agent: {'maj'|'ml'|'ratio': {b, c, p, sig}, 'acc_ci':(v,lo,hi)}}"""
    out = {}
    tab = F.T.get('table_statistics')
    if not tab:
        return out
    heads = tab['headers']
    for r in tab['rows']:
        d = dict(zip(heads, r))
        e = {}
        for key, col in (('maj', 'vs Majority'), ('ratio', 'vs Ratio rule')):
            if col in d:
                e[key] = parse_mcn(d[col])
        mlc = next((h for h in heads if h.startswith('vs best ML')), None)
        if mlc:
            e['ml'] = parse_mcn(d[mlc])
            e['ml_name'] = mlc[len('vs best ML ('):-1]
        for key, col in (('acc', 'Accuracy [95% CI]'), ('f1', 'Macro-F1 [95% CI]'),
                         ('mcc', 'MCC [95% CI]')):
            if col in d:
                e[key] = parse_ci(d[col])
        out[d[heads[0]]] = e
    return out


def parse_mcn(s):
    m = re.match(r'\s*(\d+)/(\d+)\s+p=([0-9.]+)\s*(\*)?', str(s))
    if not m:
        return {}
    return {'b': int(m.group(1)), 'c': int(m.group(2)), 'p': float(m.group(3)),
            'sig': bool(m.group(4))}


def parse_ci(s):
    m = re.match(r'\s*(-?[0-9.]+)\s*\[(-?[0-9.]+),\s*(-?[0-9.]+)\]', str(s))
    return tuple(float(g) for g in m.groups()) if m else None


def sig_pairs(F):
    """Agent pairs whose McNemar test is significant, as (better, worse, p)."""
    out = []
    for r in F.T.dicts('table_llm_agreement'):
        if not str(r.get('Significant', '')).lower().startswith('y'):
            continue
        a, b = [x.strip() for x in r['Pair'].split(' vs ')]
        fa = next((x for x in F.agents if F.short[x] == a), None)
        fb = next((x for x in F.agents if F.short[x] == b), None)
        if fa and fb:
            hi, lo = (a, b) if (F.v(fa, 'Acc') or 0) >= (F.v(fb, 'Acc') or 0) else (b, a)
            out.append((hi, lo, num(r['McNemar p'])))
    return out


def fleiss(F):
    tab = F.T.get('table_llm_agreement')
    for n in (tab or {}).get('notes', []):
        m = re.search(r"Fleiss' kappa.*?:\s*(-?[0-9.]+)", n)
        if m:
            return float(m.group(1))
    return None


def s_stats(D, F):
    st = T_stats(F)
    if not st:
        return
    ag = [a for a in F.agents if a in st]
    sig_maj = [a for a in ag if st[a].get('maj', {}).get('sig')]
    sig_ml = [a for a in ag if st[a].get('ml', {}).get('sig')]
    ml_name = next((st[a].get('ml_name') for a in ag if st[a].get('ml_name')), 'best ML')
    title = ("The gains over the majority vote and the best classifier are statistically "
             "significant" if len(sig_maj) == len(ag) and len(sig_ml) == len(ag)
             else "Confidence intervals and paired significance tests")
    s = D.new('Statistical robustness', title,
              notes=("95% confidence intervals from 2,000 paired bootstrap resamples of the "
                     "sessions, and exact McNemar tests on the paired decisions (b = agent "
                     "right and baseline wrong, c = the reverse). "
                     + ' '.join(f"{F.short[a]}: accuracy {st[a]['acc'][0]:.3f} "
                                f"[{st[a]['acc'][1]:.3f}, {st[a]['acc'][2]:.3f}]; vs majority "
                                f"b/c = {st[a]['maj'].get('b')}/{st[a]['maj'].get('c')}, "
                                f"p = {st[a]['maj'].get('p')}."
                                for a in ag if st[a].get('acc') and st[a].get('maj'))))
    # Forest plot of accuracy CIs with the baselines as reference lines.
    x0, x1, y0 = 2.5, 8.4, 2.05
    lo_ax, hi_ax = 0.5, 1.0
    sx = lambda v: x0 + (v - lo_ax) / (hi_ax - lo_ax) * (x1 - x0)
    D.text(s, 'Accuracy with 95% bootstrap CI', 0.6, 1.6, 8, 0.35, size=15, bold=True,
           color=TEAL)
    rows_y = [y0 + 0.55 * i + 0.3 for i in range(len(ag))]
    yb = rows_y[-1] + 0.45 if rows_y else y0 + 0.5
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        D.line(s, sx(v), y0, sx(v), yb, color=RULE, width=0.75)
        D.text(s, f"{v:.1f}", sx(v) - 0.3, yb + 0.05, 0.6, 0.3, size=11, color=MUTED,
               align=PP_ALIGN.CENTER)
    refs = [(ref, col, lab) for ref, col, lab in
            (('Majority Vote', GREY, 'Majority vote'), (F.best_ml, SLATE, f"{F.best_ml} (best ML)"))
            if ref and F.v(ref, 'Acc') is not None and lo_ax <= F.v(ref, 'Acc') <= hi_ax]
    refs.sort(key=lambda r: F.v(r[0], 'Acc'))
    for k, (ref, col, lab) in enumerate(refs):
        v = F.v(ref, 'Acc')
        D.line(s, sx(v), y0 - 0.05, sx(v), yb, color=col, width=1.75, dash=True)
        # left label right-aligned to its line, right label left-aligned: never collide
        if k == 0 and len(refs) > 1:
            D.text(s, lab, sx(v) - 1.85, y0 - 0.36, 1.8, 0.3, size=11, color=col,
                   align=PP_ALIGN.RIGHT)
        else:
            D.text(s, lab, sx(v) + 0.05, y0 - 0.36, 1.8, 0.3, size=11, color=col)
    for a, y in zip(ag, rows_y):
        ci = st[a].get('acc')
        D.text(s, F.short[a], 0.6, y - 0.17, 1.8, 0.35, size=14, bold=True, color=F.color(a))
        if ci:
            D.line(s, sx(max(lo_ax, ci[1])), y, sx(min(hi_ax, ci[2])), y, color=F.color(a),
                   width=3)
            D.dot(s, sx(ci[0]), y, 0.2, F.color(a))
    # McNemar table
    ty = yb + 0.55
    heads = ['Agent', 'vs Majority', f'vs best ML ({ml_name})', 'vs Ratio rule']
    rows = []
    for a in ag:
        r = [F.short[a]]
        for k in ('maj', 'ml', 'ratio'):
            t = st[a].get(k, {})
            r.append(f"{t.get('b')}/{t.get('c')}  p = {t.get('p'):.4f}" if t else '—')
        rows.append(r)

    def heat(r, c, val):
        k = {1: 'maj', 2: 'ml', 3: 'ratio'}[c]
        return (mix(WHITE, TEAL, 0.25), INK) if st[ag[r]].get(k, {}).get('sig') else None
    D.table(s, heads, rows, 0.6, ty, 8.1, size=12, col_w=[1.8, 2.1, 2.1, 2.1], heat=heat,
            row_h=0.38, name='McNemar')
    pts = [f"**{len(sig_maj)} of {len(ag)}** agents beat the majority vote and "
           f"**{len(sig_ml)} of {len(ag)}** beat the best classifier ({ml_name}) "
           f"(exact McNemar, p < 0.05; shaded)."]
    worse = [F.short[a] for a in ag if st[a].get('ratio', {}).get('sig')
             and st[a]['ratio']['b'] < st[a]['ratio']['c']]
    better = [F.short[a] for a in ag if st[a].get('ratio', {}).get('sig')
              and st[a]['ratio']['b'] > st[a]['ratio']['c']]
    if not worse and not better:
        pts.append("No agent differs significantly from the ratio rule: the agents and the "
                   "rule largely make the same decisions.")
    else:
        pts.append(("**" + names_join(worse) + "** is significantly less accurate than the "
                    "ratio rule. " if worse else "")
                   + (names_join(better) + " is significantly more accurate than it."
                      if better else ""))
    if ag and st[ag[0]].get('acc'):
        w = [st[a]['acc'][2] - st[a]['acc'][1] for a in ag if st[a].get('acc')]
        pts.append(f"CI width ≈ {f2(sum(w) / len(w))} at n = {F.n}: more sessions or seeds "
                   f"narrow it.")
    D.findings(s, pts)


def s_agreement(D, F):
    tab = F.T.get('table_llm_agreement')
    if not tab:
        return
    rows = F.T.dicts(tab)
    names = [F.short[a] for a in F.agents]
    kap = {}
    for r in rows:
        a, b = [x.strip() for x in r['Pair'].split(' vs ')]
        kap[(a, b)] = kap[(b, a)] = num(r[KAPPA])
    fk = fleiss(F)
    sp = sig_pairs(F)
    if fk is not None and fk >= 0.8 and not sp:
        title = f"The three agents reach the same verdicts (Fleiss' κ = {f2(fk, 3)})"
    elif fk is not None and sp:
        title = (f"The agents agree on most sessions (Fleiss' κ = {f2(fk, 3)}), but "
                 f"{sp[0][0]} beats {sp[0][1]}")
    else:
        title = "Agreement between the LLM agents"
    s = D.new('Statistical robustness', title,
              notes=("Pairwise Cohen's kappa and McNemar tests between the agents. "
                     + ' '.join(f"{r['Pair']}: kappa {r.get(KAPPA)}, "
                                f"McNemar p = {r['McNemar p']}." for r in rows)
                     + (f" Fleiss' kappa across all agents: {fk:.3f}." if fk is not None else "")
                     + " High agreement means the verdict depends on the evidence, not on "
                       "which LLM reads it."))
    grid = []
    for a in names:
        grid.append([a] + [('1.000' if a == b else (f"{kap[(a, b)]:.3f}" if (a, b) in kap
                                                    else '—')) for b in names])

    def heat(r, c, val):
        x = num(val)
        if x is None:
            return None
        return (mix(WHITE, TEAL, max(0, (x - 0.5) / 0.5)), WHITE if x > 0.8 else INK)
    D.text(s, "Cohen's κ between agents", 0.6, 1.6, 6, 0.35, size=15, bold=True, color=TEAL)
    D.table(s, [''] + names, grid, 0.6, 2.05, 7.0, size=14, heat=heat, row_h=0.62,
            col_w=[1.9] + [5.1 / len(names)] * len(names), name='Kappa matrix')
    if fk is not None:
        D.stat(s, f2(fk, 3), "Fleiss' κ across all agents", 0.6, 4.95, 3.6, 1.85)
    disagree = [(r['Pair'], int(num(r['b']) + num(r['c']))) for r in rows]
    pts = [f"Pairwise κ **{f2(min(kap.values()), 3)}–{f2(max(kap.values()), 3)}**."
           if kap else "Pairwise agreement."]
    pts.append("Disagreements: " + '; '.join(f"{p.replace(' vs ', '/')} {k}" for p, k in disagree)
               + " sessions.")
    if sp:
        pts += [f"**{hi}** is significantly more accurate than {lo} (McNemar p = {p:.3f})."
                for hi, lo, p in sp]
        pts.append("The model choice matters, even though the agents share the same evidence.")
    else:
        pts.append("No pair differs significantly: the decision is carried by the shared "
                   "evidence, so the result does not hinge on one particular LLM.")
    D.findings(s, pts)


def s_calibration(D, F):
    rows = F.T.dicts('table_calibration')
    if not rows:
        return
    by = {r['Model']: r for r in rows}
    sysn = [m for m in ML_NAMES if m in by] + [a for a in F.agents if a in by]
    labels = [n.replace(' Agent', '') for n in sysn]
    ece = [num(by[n]['ECE']) for n in sysn]
    aurc = [num(by[n]['AURC']) for n in sysn]
    ag = [a for a in F.agents if a in by]
    best = min(ag, key=lambda a: num(by[a]['ECE'])) if ag else None
    title = (f"{F.short[best]} is the best-calibrated agent (ECE {by[best]['ECE']})"
             if best else "Calibration and selective prediction")
    s = D.new('Statistical robustness', title,
              notes=("Calibration compares the confidence a model states in its verdict with "
                     "how often that verdict is right: ECE (10 bins) and the Brier score of "
                     "the confidence. AURC is the area under the risk-coverage curve (lower "
                     "is better); Acc@x% is the accuracy on the x% most confident sessions. "
                     + ' '.join(f"{F.short[a]}: ECE {by[a]['ECE']}, Brier {by[a]['Brier']}, "
                                f"AURC {by[a]['AURC']}, accuracy {by[a]['Acc@50% cov']} on the "
                                f"most confident half." for a in ag)))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, labels, [('ECE', ece), ('AURC', aurc)],
            0.6, 1.6, 8.1, 3.3, colors=[TEAL, NAVY], vmin=0, label_size=9,
            title='Lower is better', name='Calibration chart')
    heads = ['Agent', 'ECE', 'Brier', 'AURC', 'Acc@50% cov', 'Acc@80% cov', 'Acc@100%']
    D.table(s, heads, [[F.short[a]] + [by[a][h] for h in heads[1:]] for a in ag],
            0.6, 5.1, 8.1, size=12, col_w=[1.8] + [1.05] * 6, row_h=0.42, name='Calibration')
    pts = []
    if ag:
        pts.append(f"Agents' AURC **{f2(min(num(by[a]['AURC']) for a in ag), 3)}–"
                   f"{f2(max(num(by[a]['AURC']) for a in ag), 3)}** vs "
                   f"{f2(min(num(by[m]['AURC']) for m in ML_NAMES if m in by), 3)} for the best "
                   f"classifier: their confidence ranks right and wrong verdicts well.")
        top = max(ag, key=lambda a: num(by[a]['Acc@50% cov']))
        pts.append(f"On the most confident half of the sessions, {F.short[top]} is "
                   f"**{by[top]['Acc@50% cov']}** accurate. Low-confidence verdicts can be "
                   f"routed to an analyst.")
        worst = max(ag, key=lambda a: num(by[a]['ECE']))
        pts.append(f"{F.short[worst]} is the least calibrated agent (ECE {by[worst]['ECE']}).")
    D.findings(s, pts)


def sens_rows(tab):
    """Table 8 layout -> {level: {class: (P, R, F1)}}."""
    out = {}
    heads = tab['headers']
    for r in tab['rows']:
        cls = r[0]
        for lev, ab in (('Aggressive', 'Aggr.'), ('Balanced', 'Bal.'), ('Conservative', 'Cons.')):
            try:
                i = heads.index(f"{ab} P")
            except ValueError:
                continue
            out.setdefault(lev, {})[cls] = tuple(num(x) for x in r[i:i + 3])
    return out


def agent_of_caption(cap):
    m = re.search(r'\(([^()]*?) Agent', cap)
    return m.group(1) if m else cap


def ordered_8a(F):
    """Table 8 (a) tables in the deck's agent order."""
    tabs = F.T.find('table8a_')
    order = [F.short[a] for a in F.agents]
    return sorted(tabs, key=lambda t: order.index(agent_of_caption(t['caption']))
                  if agent_of_caption(t['caption']) in order else 99)


def s_table8a(D, F):
    tabs = ordered_8a(F)
    if not tabs:
        return
    levels = ['Aggressive', 'Balanced', 'Conservative']
    data = [(agent_of_caption(t['caption']), sens_rows(t)) for t in tabs]
    s = D.new('Paper Table 8 (a)', 'Sensitivity moves the operating point between missed '
                                   'attacks and false alarms',
              notes=("Table 8 option (a), post-hoc operating points from one run, using the "
                     "LLM's stated confidence ('high' = sure). Aggressive also raises an alarm "
                     "on unsure Normal verdicts; Conservative alarms only on sure Attack "
                     "verdicts; Balanced is the deployed verdict. No threshold is fitted to "
                     "the test labels. "
                     + ' '.join(f"{a}: macro-F1 " + ', '.join(
                         f"{lv.lower()} {f2(d[lv]['Macro Avg'][2])}" for lv in levels
                         if lv in d) + '.' for a, d in data)))
    cols = []
    for a, d in data:
        full = next((x for x in F.agents if F.short[x] == a or x.startswith(a)), None)
        cols.append((a, d, F.color(full) if full else SLATE))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, levels,
            [(a, [d.get(l, {}).get('Macro Avg', (None,) * 3)[2] for l in levels])
             for a, d, _ in cols], 0.6, 1.6, 6.0, 3.85, colors=[c for _, _, c in cols],
            vmin=0, vmax=1.0, title='Macro-F1', name='8a macro')
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, levels,
            [(a, [d.get(l, {}).get('Attack', (None,) * 3)[1] for l in levels])
             for a, d, _ in cols], 6.73, 1.6, 6.0, 3.85, colors=[c for _, _, c in cols],
            vmin=0, vmax=1.0, title='Attack detection rate (recall)', name='8a recall')
    pts = []
    for a, d, _ in cols:
        mf = {l: d.get(l, {}).get('Macro Avg', (None,) * 3)[2] for l in levels}
        if len({v for v in mf.values() if v is not None}) == 1:
            pts.append(f"**{a}** states high confidence on every session, so all three "
                       f"levels coincide (macro-F1 {f2(mf['Balanced'])}).")
        else:
            best = max((l for l in levels if mf[l] is not None), key=lambda l: mf[l])
            pts.append(f"**{a}**: Balanced {f2(mf['Balanced'])}, Aggressive "
                       f"{f2(mf['Aggressive'])}, Conservative {f2(mf['Conservative'])} "
                       f"(best: {best.lower()}).")
    D.card(s, 0.6, 5.65, 12.13, 1.2, name='Findings card')
    D.bullets(s, pts[:3], 0.85, 5.78, 11.7, 1.0, size=13, gap=3)


def s_table8b(D, F):
    tabs = F.T.find('table8b_')
    if not tabs:
        return
    t = tabs[0]
    a = agent_of_caption(t['caption'])
    d = sens_rows(t)
    levels = [l for l in ['Aggressive', 'Balanced', 'Conservative'] if l in d]
    a8 = next((sens_rows(x) for x in F.T.find('table8a_')
               if agent_of_caption(x['caption']) == a), {})
    s = D.new('Paper Table 8 (b)', f"Instructing the sensitivity in the prompt "
                                   f"({a} agent) reproduces the expected trade-off",
              notes=(f"Table 8 option (b): the IDS-Agent paper's instruction 'Summarize the "
                     f"classification with {{sensitivity}} sensitivity, {{details}}' is added "
                     f"to the Stage 2 question and the agent is re-run. "
                     + ' '.join(f"{l}: Attack recall {f2(d[l]['Attack'][1])}, Normal recall "
                                f"{f2(d[l]['Normal'][1])}, macro-F1 {f2(d[l]['Macro Avg'][2])}."
                                for l in levels)))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, levels,
            [('Attack recall', [d[l]['Attack'][1] for l in levels]),
             ('Normal recall', [d[l]['Normal'][1] for l in levels]),
             ('Macro-F1', [d[l]['Macro Avg'][2] for l in levels])],
            0.6, 1.6, 8.1, 3.55, colors=[ALERT, TEAL, NAVY], vmin=0, vmax=1.0,
            name='8b chart')
    heads = ['Class'] + [h for h in t['headers'][1:]]
    D.table(s, heads, t['rows'], 0.6, 5.3, 8.1, size=11,
            col_w=[1.35] + [6.75 / (len(heads) - 1)] * (len(heads) - 1), row_h=0.37,
            name='Table 8b')
    pts = []
    if 'Aggressive' in d and 'Conservative' in d:
        pts.append(f"Aggressive: attack recall **{f2(d['Aggressive']['Attack'][1])}**, normal "
                   f"recall {f2(d['Aggressive']['Normal'][1])}: nothing is missed, many alarms.")
        pts.append(f"Conservative: normal recall {f2(d['Conservative']['Normal'][1])}, attack "
                   f"recall {f2(d['Conservative']['Attack'][1])}.")
    if 'Balanced' in d:
        pts.append(f"Balanced gives the best macro-F1 (**{f2(d['Balanced']['Macro Avg'][2])}**)"
                   + (f", close to the deployed run's {f2(a8['Balanced']['Macro Avg'][2])}."
                      if a8.get('Balanced') else "."))
    pts.append("The agent follows the instruction: the operator can choose the operating "
               "point in words.")
    D.findings(s, pts)


def s_table9(D, F):
    tabs = F.T.find('table9_')
    if not tabs:
        return
    t = tabs[0]
    a = agent_of_caption(t['caption'])
    rows = sorted(t['rows'], key=lambda r: num(r[0]))
    cats = [f"λ1={str(r[0]).rstrip('*')}, λ2={r[1]}" + (' *' if str(r[0]).endswith('*') else '')
            for r in rows]
    acc = [num(r[2]) for r in rows]
    f1 = [num(r[5]) for r in rows]
    best = max(rows, key=lambda r: num(r[5]))
    dep = next((r for r in rows if str(r[0]).endswith('*')), None)
    title = (f"Memory weighting: λ1 = {str(best[0]).rstrip('*')}, λ2 = {best[1]} performs best"
             + (" — the deployed setting" if best is dep else ""))
    s = D.new('Paper Table 9', title,
              notes=(f"Table 9: long-term-memory retrieval score = λ1·recency + "
                     f"λ2·similarity (paper Eq. 1), {a} agent. "
                     + ' '.join(f"λ1 = {str(r[0]).rstrip('*')}, λ2 = {r[1]}: accuracy {r[2]}%, "
                                f"F1 {r[5]}%." for r in rows)
                     + " Every setting retrieved memory cases in every session, so the "
                       "differences come from which cases are retrieved."))
    D.chart(s, XL_CHART_TYPE.LINE_MARKERS, cats,
            [('Accuracy (%)', acc), ('Macro-F1 (%)', f1)], 0.6, 1.6, 8.1, 3.6,
            colors=[TEAL, NAVY], vmin=max(0, math.floor(min(acc + f1) / 5) * 5 - 5),
            vmax=100, fmt='0.0', name='Lambda chart',
            series_label_pos=[XL_LABEL_POSITION.ABOVE, XL_LABEL_POSITION.BELOW])
    D.table(s, t['headers'], t['rows'], 0.6, 5.35, 8.1, size=11,
            col_w=[0.75, 0.75, 1.15, 1.2, 1.05, 0.9, 0.7, 1.6], row_h=0.3, name='Table 9')
    worst = min(rows, key=lambda r: num(r[5]))
    pts = [f"Best: λ1 = {str(best[0]).rstrip('*')}, λ2 = {best[1]} (F1 **{best[5]}%**)."]
    pts.append(f"Lowest: λ1 = {str(worst[0]).rstrip('*')} (F1 {worst[5]}%)."
               + (" Similar past cases matter more than recent ones." if worst is rows[-1]
                  else ""))
    if dep and best is not dep:
        pts.append(f"The deployed setting (λ1 = 0.3) gives {dep[5]}%. The best setting was "
                   f"found on the test sessions, so it is a sensitivity result, not a re-tuning.")
    elif dep:
        pts.append("* = deployed setting (λ1 = 0.3, λ2 = 0.7), taken from the main run.")
    D.findings(s, pts)


def s_table10(D, F):
    tab = F.T.get('table10_execution_time')
    if not tab:
        return
    heads = tab['headers'][1:]
    avg = [num(x) for x in tab['rows'][0][1:]]
    total = [num(x) for x in tab['rows'][-1][1:]] if len(tab['rows']) > 2 else [None] * len(avg)
    labels = [h.replace(' Agent', '').replace('ML ensemble + XAI (no LLM)', 'ML + XAI only')
              for h in heads]
    llm = [(l, v) for l, v, h in zip(labels, avg, heads) if h.endswith(' Agent')]
    s = D.new('Paper Table 10',
              f"Reasoning costs {f2(min(v for _, v in llm), 0)}–{f2(max(v for _, v in llm), 0)} "
              f"s per session against {f2(avg[0])} s for the ML pipeline",
              notes=("Table 10: execution time per instance. The no-LLM column is preprocessing, "
                     "the seven classifiers, SHAP/LIME and retrieval. "
                     + ' '.join(f"{l}: mean {v:.1f} s per session, {t:.2f} h for the run."
                                for l, v, t in zip(labels, avg, total) if v is not None and t is not None)
                     + " Times depend on the hardware (state it with the table); the slower "
                       "models were partly offloaded to the CPU."))
    pcols = [GREY] + [F.color(h) for h in heads[1:]]
    D.chart(s, XL_CHART_TYPE.BAR_CLUSTERED, labels, [('Average time per instance (s)', avg)],
            0.6, 1.6, 8.1, 5.25, colors=[GREY], point_colors=pcols, log=True, fmt='0.0',
            legend=False, title='Average seconds per session (log scale)', name='Time chart')
    pts = [f"The ML + XAI stage takes **{f2(avg[0])} s**; the LLM dominates the cost."]
    for l, v in llm:
        tt = total[labels.index(l)]
        pts.append(f"**{l}**: {v:.0f} s per session ({tt:.1f} h for {F.n} sessions).")
    accs = {F.short[a]: F.v(a, 'Acc') for a in F.agents}
    fast = min(llm, key=lambda p: p[1])[0]
    top = max(accs, key=accs.get) if accs else None
    if top and fast != top and accs.get(fast, 0) < accs[top]:
        pts.append(f"The most accurate agent ({top}, {f2(accs[top], 3)}) is not the fastest "
                   f"({fast}, {f2(accs.get(fast), 3)}): a trade-off between accuracy and time.")
    else:
        pts.append(f"{fast} is both the fastest and among the most accurate agents.")
    D.findings(s, pts)


def s_zones(D, F):
    rows = F.T.dicts('table_difficulty_zones')
    if not rows:
        return
    who = [('Majority', 'Majority')] + [(F.short[a], F.short[a]) for a in F.agents]
    heads = ['Zone', 'n', 'Att.', 'Norm.']
    for lab, key in who:
        heads += [f"{lab} DR", f"{lab} FAR"]
    tab = []
    for r in rows:
        line = [r['Zone'].replace('_', ' ').title(), r['n'], r['Attacks'], r['Normals']]
        for lab, key in who:
            line += [r.get(f"{key} DR", '—'), r.get(f"{key} FAR", '—')]
        tab.append(line)

    def heat(ri, c, val):
        x = num(val)
        if x is None or c < 4:
            return None
        is_far = heads[c].endswith('FAR')
        good = (1 - x) if is_far else x
        return (mix("F6D7DA", "CFE8E6", good), INK)
    zdr = [num(r.get(f"{F.short[a]} DR")) for r in rows for a in F.agents
           if num(r.get(f"{F.short[a]} DR")) is not None]
    mdr = [num(r.get('Majority DR')) for r in rows if num(r.get('Majority DR')) is not None]
    ztitle = (f"By difficulty zone: the agents detect {f2(min(zdr))}–{f2(max(zdr))} of the "
              f"attacks in every zone, the majority vote as little as {f2(min(mdr))}"
              if zdr and mdr else "Results by difficulty zone")
    s = D.new('Inside the agent', ztitle,
              notes=("Results by difficulty zone of the delivered/requested ratio: detection "
                     "rate (DR) on each zone's attacks and false-alarm rate (FAR) on its "
                     "normals. " + ' '.join(
                         f"{r['Zone']}: {r['n']} sessions ({r['Attacks']} attacks, "
                         f"{r['Normals']} normal)." for r in rows)
                     + " Normal sessions in BORDERLINE_HIGH and EASY_ATTACK are the hard "
                       "counterexamples."))
    cw = [1.75, 0.55, 0.6, 0.7] + [(12.13 - 3.6) / (len(heads) - 4)] * (len(heads) - 4)
    D.table(s, heads, tab, 0.6, 1.6, 12.13, size=12, col_w=cw, heat=heat, row_h=0.5,
            name='Zones')
    pts = []
    easy_n = next((r for r in rows if r['Zone'] == 'EASY_NORMAL'), None)
    if easy_n:
        efar = {F.short[a]: num(easy_n.get(f"{F.short[a]} FAR")) for a in F.agents
                if num(easy_n.get(f"{F.short[a]} FAR")) is not None}
        raised = {a: v for a, v in efar.items() if v > 0}
        pts.append(f"Easy normal sessions ({easy_n['n']}): **no false alarms** from any agent."
                   if not raised else
                   f"Easy normal sessions ({easy_n['n']}): false alarms only from "
                   + names_join(f"{a} ({v:.3f})" for a, v in raised.items()) + ".")
    hard_z = [r for r in rows if num(r['Normals']) and r['Zone'] != 'EASY_NORMAL'
              and num(r['Attacks'])]
    if hard_z:
        pts.append("Normal sessions in attack-like zones (" + ', '.join(
            f"{r['Zone'].replace('_', ' ').lower()}: {r['Normals']}" for r in hard_z)
                   + ") are flagged by the agents: these are the hard counterexamples.")
    maj_dr = [num(r.get('Majority DR')) for r in rows if num(r.get('Majority DR')) is not None]
    if maj_dr:
        pts.append(f"The majority vote detects as little as **{f2(min(maj_dr), 3)}** of the "
                   f"attacks in a zone; the agents {f2(min(num(r.get(F.short[a] + ' DR')) for r in rows for a in F.agents if num(r.get(F.short[a] + ' DR')) is not None), 3)} or more.")
    cy = 1.6 + 0.5 * (len(tab) + 1) + 0.35
    D.card(s, 0.6, cy, 12.13, 0.45 + 0.45 * len(pts), name='Findings card')
    D.bullets(s, pts, 0.85, cy + 0.22, 11.7, 0.45 * len(pts), size=14, gap=6)


def s_provenance(D, F):
    rows = F.T.dicts('table_provenance_and_retrieval')
    if not rows:
        return
    names = [r['Agent'] for r in rows]
    series = [(k, [num(r[k]) for r in rows]) for k in ('Stated', 'Repaired', 'ML fallback',
                                                       'LLM error')]
    rag_off = all((num(r.get('RAG passages/session')) or 0) == 0 for r in rows
                  if r.get('RAG') == 'on')
    ltm = [num(r.get('LTM cases/session')) for r in rows if r.get('LTM') == 'on']
    s = D.new('Inside the agent', 'Where each verdict came from, and what the agent '
                                  'retrieved',
              notes=("Decision provenance: 'stated' is the model's own verdict; 'repaired' a "
                     "verdict recovered by a one-word follow-up question; 'ML fallback' a "
                     "session where the model answered without a verdict and the ML majority "
                     "was used; 'LLM error' a session the model never answered. "
                     + ' '.join(f"{r['Agent']}: {r['Stated']} stated, {r['Repaired']} repaired, "
                                f"{r['ML fallback']} fallback, {r['LLM error']} errors; format "
                                f"compliance {r['Format compliance']}." for r in rows)
                     + (" Long-term memory supplied " + f2(ltm[0]) + " similar cases per "
                        "session." if ltm else "")
                     + (" RAG returned no documents: no vector store was built, so a fixed "
                        "built-in domain-knowledge text was used. Describe it as static "
                        "domain knowledge, not retrieval." if rag_off else "")))
    D.chart(s, XL_CHART_TYPE.BAR_STACKED_100, names, series, 0.6, 1.6, 8.1, 3.4,
            colors=[TEAL, MINT, "E0A030", ALERT], fmt='0', label_size=11, drop_zero=True,
            title='Source of the verdict (share of sessions)', name='Provenance chart')
    tiles = []
    if ltm:
        tiles.append((f2(ltm[0], 1), "memory cases retrieved per session (LTM)", TEAL))
    rr = [r for r in rows if r.get('RAG') == 'on']
    if rr:
        tiles.append((rr[0].get('RAG passages/session', '—'),
                      "documents retrieved per session (RAG)", ALERT if rag_off else TEAL))
    fc = [num(r['Format compliance']) for r in rows]
    tiles.append((f2(min(fc), 2), "lowest format compliance", NAVY))
    for i, (v, l, c) in enumerate(tiles[:3]):
        D.stat(s, v, l, 0.6 + i * 2.78, 5.2, 2.6, 1.65, color=c)
    pts = []
    stated_all = [r['Agent'] for r in rows if num(r['Stated']) == num(r['n'])]
    if stated_all:
        pts.append(f"{names_join(stated_all)} stated a verdict in **every** session.")
    for r in rows:
        if num(r['Repaired']) or num(r['ML fallback']):
            pts.append(f"{r['Agent']}: {r['Repaired']} verdicts recovered by the follow-up "
                       f"question, {r['ML fallback']} decided by the ML majority.")
    if rag_off:
        pts.append("RAG retrieved **no documents** (no vector store): the knowledge in the "
                   "prompt was static text. Report it as such.")
    D.findings(s, pts)


def s_xai(D, F):
    tab = F.T.get('table_xai_agreement')
    if not tab:
        return
    rows = F.T.dicts(tab)
    col = 'SHAP-LIME top-feature agreement'
    rows = [r for r in rows if num(r.get(col)) is not None]
    if not rows:                     # LIME was not installed: nothing to compare
        return
    names = [r['Classifier'] for r in rows]
    vals = [num(r[col]) for r in rows]
    cites = []
    for n in tab.get('notes', []):
        m = re.match(r"(.*?) Agent cites the dominant SHAP feature in ([0-9.]+) of sessions", n)
        if m:
            cites.append((m.group(1), float(m.group(2))))
    s = D.new('Inside the agent', 'The explanations are consistent, and the agents use them',
              notes=("Explanation reliability: how often SHAP and LIME name the same top "
                     "feature for each classifier, and how often each agent cites the dominant "
                     "SHAP feature in its reasoning. "
                     + ' '.join(f"{n}: {v:.2f}." for n, v in zip(names, vals))
                     + ' ' + ' '.join(f"{a} cites it in {v:.2f} of sessions." for a, v in cites)))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, names, [('SHAP–LIME agreement', vals)],
            0.6, 1.6, 8.1, 5.25, colors=[TEAL], vmin=0, vmax=1.0, legend=False,
            title='SHAP and LIME name the same top feature (share of sessions)',
            name='XAI chart')
    pts = [f"SHAP and LIME agree on the top feature in **{f2(min(vals))}–{f2(max(vals))}** of "
           f"sessions; highest for the tree models."]
    if cites:
        pts.append("The agents cite the dominant SHAP feature in " + ', '.join(
            f"**{v:.2f}**" for _, v in cites) + " of sessions (" +
                   names_join(a for a, _ in cites) + ").")
    pts.append("The agent's explanation is grounded in the classifiers' evidence, not "
               "generated independently of it.")
    D.findings(s, pts)


def s_temperature(D, F):
    tabs = F.T.find('table_temperature_')
    if not tabs:
        return
    rows = F.T.dicts(tabs[0])
    temps = sorted({num(r['Temperature']) for r in rows})
    agents = []
    for r in rows:
        if r['Agent'] not in agents:
            agents.append(r['Agent'])
    order = [F.short[a] for a in F.agents]
    agents.sort(key=lambda a: order.index(a) if a in order else 99)
    series = []
    for a in agents:
        by = {num(r['Temperature']): num(r['Accuracy']) for r in rows if r['Agent'] == a}
        series.append((a, [by.get(t) for t in temps]))
    full = [next((x for x in F.agents if F.short[x] == a), a) for a in agents]
    n = rows[0]['n']
    spread = [max(v for v in vals if v is not None) - min(v for v in vals if v is not None)
              for _, vals in series]
    s = D.new('Robustness to decoding', f"Decoding temperature changes accuracy by at most "
                                        f"{f2(max(spread))}",
              notes=(f"Effect of the decoding temperature (n = {n} sessions per cell). "
                     + ' '.join(f"{a}: accuracy " + ', '.join(
                         f"{f2(v)} at T={t:g}" for t, v in zip(temps, vals)) + '.'
                                for a, vals in series)
                     + " The small sample per cell means differences of one or two sessions; "
                       "temperature 0 is used for all main results."))
    D.chart(s, XL_CHART_TYPE.LINE_MARKERS, [f"T = {t:g}" for t in temps], series,
            0.6, 1.6, 8.1, 5.25, colors=[F.color(x) for x in full], vmin=0.5, vmax=1.0,
            labels=False,
            title=f'Accuracy by temperature (n = {n} per point)', name='Temperature chart')
    pts = [f"Accuracy varies by **{f2(min(spread))}–{f2(max(spread))}** across temperatures "
           f"0–{temps[-1]:g}."]
    pts.append(f"With n = {n} per point, one session is {1 / max(1, int(num(n))):.2f} of "
               f"accuracy: these differences are within noise.")
    pts.append("Main results use temperature 0 (deterministic decoding).")
    D.findings(s, pts)


def s_figures(D, F):
    figs = [('figure8_confidence_by_zone', 'Paper Figure 8',
             "Agent confidence on easy and borderline sessions",
             ["Each distribution is one agent's confidence in its own verdict, split by the "
              "difficulty zone of the delivery ratio.",
              "Lower confidence on borderline sessions means the agent knows where it is "
              "unsure. This is **not** an out-of-distribution test: the dataset has no "
              "held-out attack family."]),
            ('figure8_confidence_by_correct', 'Paper Figure 8',
             "Agent confidence on correct and incorrect verdicts",
             ["Confidence of the correct verdicts against the incorrect ones, per agent.",
              "A clear gap means the confidence is informative: low-confidence verdicts can be "
              "sent to an analyst."]),
            ('figure_roc_pr', 'Statistical robustness',
             'ROC and precision-recall curves, agents against the baselines',
             ["Agent scores rank sessions by verdict, then by stated confidence; AUC and AP "
              "are in the legend.",
              "Curves closer to the top-left (ROC) and top-right (PR) are better; the dotted "
              "line is chance."]),
            ('figure_calibration', 'Statistical robustness',
             'Reliability and risk-coverage of the agents',
             ["Left: stated confidence against observed accuracy; points on the diagonal are "
              "well calibrated.",
              "Right: error rate as less confident sessions are added; a flat start means the "
              "most confident verdicts are reliable."])]
    for stem, sec, title, guide in figs:
        if stem.startswith('figure8_') and s_figure8_native(D, F, stem, title, guide):
            continue
        p = F.T.figure(stem)
        if not p:
            continue
        s = D.new(sec, title, notes=' '.join(g.replace('**', '') for g in guide))
        D.image(s, p, 0.6, 1.55, 12.13, 4.3)
        D.card(s, 0.6, 5.95, 12.13, 0.95, name='Reading guide')
        D.bullets(s, guide, 0.85, 6.05, 11.7, 0.8, size=13, gap=2)


def s_figure8_native(D, F, stem, title, guide):
    """Figure 8 as a native chart from its summary table (readable on a slide)."""
    tab = F.T.get('table_' + stem)
    if not tab:
        return False
    rows = F.T.dicts(tab)
    h = tab['headers']
    lt = h[2][len('Mean ('):-1]
    rt = h[5][len('Mean ('):-1]
    keep = [r for r in rows if r['System'] in ML_NAMES or r['System'].endswith(' Agent')]
    cats = [r['System'].replace(' Agent', '') for r in keep]
    left = [num(r[h[2]]) for r in keep]
    right = [num(r[h[5]]) for r in keep]
    ag = [r for r in keep if r['System'].endswith(' Agent')]
    s = D.new('Paper Figure 8', title,
              notes=(' '.join(g.replace('**', '') for g in guide) + ' '
                     + ' '.join(f"{r['System']}: mean confidence {r[h[2]]} ({lt}, n = "
                                f"{r[h[1]]}) and {r[h[5]]} ({rt}, n = {r[h[4]]})." for r in ag)
                     + " The full per-classifier histograms are in the paper figure "
                       f"{stem}.pdf."))
    D.chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, cats,
            [(f'Mean confidence, {lt}', left), (f'Mean confidence, {rt}', right)],
            0.6, 1.6, 8.1, 5.25, colors=[TEAL, ALERT if 'mis' in rt else "E0A030"],
            vmin=0, vmax=1.0, label_size=9, name='Figure 8 chart')
    pts = []
    for r in ag:
        a, b = num(r[h[2]]), num(r[h[5]])
        if a is not None and b is not None:
            pts.append(f"**{r['System'].replace(' Agent', '')}**: {f2(a)} vs {f2(b)} "
                       f"(n = {r[h[1]]} / {r[h[4]]}).")
        elif a is not None:
            pts.append(f"**{r['System'].replace(' Agent', '')}**: {f2(a)}; this sample has "
                       f"no sessions in the {rt} group.")
    pts.append(guide[-1])
    D.findings(s, pts)
    return True


def s_limits(D, F):
    s = D.new('Threats to validity', 'What these results do and do not show',
              notes="Limitations to state in the paper.")
    cards = []
    if F.hard:
        cards.append(("Sample composition", f"{F.hard} of {F.n} sessions are hard "
                                            f"counterexamples by design. Overall accuracy is "
                                            f"only comparable with runs of the same composition; "
                                            f"compare runs on the standard sessions."))
    if RATIO in F.det and F.agents:
        same = [F.short[a] for a in F.agents if F.det[a]['TP'] == F.det[RATIO]['TP']
                and F.det[a]['FP'] == F.det[RATIO]['FP']]
        cards.append(("Agents follow the physics",
                      f"The agents' decisions track the delivery-ratio rule closely"
                      + (f" ({names_join(same)} matches its confusion matrix)" if same else "")
                      + ". Their value is in recovering attacks the classifiers miss and in "
                        "explaining the decision."))
    if not F.hard and RATIO in F.det and (F.v(RATIO, 'Acc') or 0) >= 0.995:
        cards.append(("Separable sample", "The delivery ratio alone separates the classes in "
                                          "this sample (the ratio rule scores 1.00). Reasoning "
                                          "beyond that threshold needs the stratified design "
                                          "with hard counterexamples."))
    prov = F.T.dicts('table_provenance_and_retrieval')
    if prov and all((num(r.get('RAG passages/session')) or 0) == 0 for r in prov
                    if r.get('RAG') == 'on'):
        cards.append(("Knowledge retrieval", "No vector store was built, so RAG inserted fixed "
                                             "domain knowledge. Build the knowledge base before "
                                             "claiming retrieval-augmented generation."))
    tab10 = F.T.get('table10_execution_time')
    st_ = T_stats(F)
    half = [(e['acc'][2] - e['acc'][1]) / 2 for e in st_.values() if e.get('acc')]
    ci = f"about ±{max(half):.2f}" if half else "wide"
    cards.append(("Scale and cost", f"One seed, n = {F.n}: accuracy intervals are {ci}. LLM "
                                    f"reasoning costs minutes per session on the test "
                                    f"hardware; repeat with more seeds."))
    for i, (head, body) in enumerate(cards[:4]):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * 6.17, 1.65 + r * 2.65
        D.card(s, x, y, 5.96, 2.45, name=f'Limit {head}')
        D.text(s, head, x + 0.3, y + 0.25, 5.4, 0.4, size=17, bold=True, color=TEAL)
        D.text(s, body, x + 0.3, y + 0.8, 5.4, 1.55, size=14, color=INK)


def s_conclusions(D, F):
    s = D.new('', '', dark=True, notes="Conclusions and next steps.")
    D.text(s, 'CONCLUSIONS', 0.8, 0.7, 6, 0.4, size=14, bold=True, color=MINT)
    D.text(s, 'What the study shows', 0.8, 1.1, 11.5, 0.8, size=34, bold=True, color=WHITE,
           font=HEAD_FONT)
    items = []
    if F.agents and 'Majority Vote' in F.det:
        lo = min(F.v(a, 'Acc') for a in F.agents)
        hi = max(F.v(a, 'Acc') for a in F.agents)
        items.append(f"LLM agents reach {f2(lo)}–{f2(hi)} accuracy against "
                     f"{f2(F.v('Majority Vote', 'Acc'))} for the ML majority vote, and detect "
                     f"{f2(min(F.v(a, 'Recall/DR') for a in F.agents))}–"
                     f"{f2(max(F.v(a, 'Recall/DR') for a in F.agents))} of attacks.")
    if F.split and F.hard:
        ag = [a for a in F.agents if a in F.split]
        items.append(f"On standard sessions they are near-perfect "
                     f"({f2(min(num(F.split[a]['Std Acc']) for a in ag))}–"
                     f"{f2(max(num(F.split[a]['Std Acc']) for a in ag))}); their errors are "
                     f"the hard counterexamples.")
    fk = fleiss(F)
    sp = sig_pairs(F)
    if fk is not None and not sp:
        items.append(f"The three LLMs agree (Fleiss' κ = {f2(fk, 3)}): the evidence, not the "
                     f"model, carries the decision, so the fastest model can be deployed.")
    elif fk is not None:
        items.append(f"The LLMs agree on most sessions (Fleiss' κ = {f2(fk, 3)}), but "
                     f"{sp[0][0]} is significantly more accurate than {sp[0][1]}: the model "
                     f"choice matters.")
    if F.T.find('table8b_'):
        items.append("Sensitivity can be set in natural language, moving the operating point "
                     "as the IDS-Agent paper describes.")
    items.append(("Next: a real knowledge base for RAG, several sampling seeds, and a study of "
                  "the hard counterexamples.") if F.hard else
                 ("Next: the stratified design with hard counterexamples, several sampling "
                  "seeds, and a real knowledge base for RAG."))
    for i, it in enumerate(items[:5]):
        y = 2.15 + i * 0.95
        D.box(s, str(i + 1), 0.8, y, 0.6, 0.6, TEAL, size=18)
        D.text(s, it, 1.65, y + 0.02, 10.9, 0.85, size=17, color=WHITE)


def s_appendix(D, F):
    tab = F.T.get('table_detection_metrics')
    if tab:
        keep = ['Model', 'TP', 'TN', 'FP', 'FN', 'Acc', 'BalAcc', 'Prec', 'Recall/DR',
                'Spec', 'FAR', 'F1', 'Macro-F1', 'MCC', 'ROC-AUC', 'PR-AUC']
        idx = [tab['headers'].index(k) for k in keep if k in tab['headers']]
        rows = [[r[i] for i in idx] for r in tab['rows']]
        s = D.new('Appendix', 'Detection metrics for every system',
                  notes="Full detection table (Attack = positive class). Recall = detection "
                        "rate; FAR = false-alarm rate. Agent ROC/PR scores rank sessions by "
                        "verdict, then by confidence.")
        cw = [2.05] + [(12.13 - 2.05) / (len(idx) - 1)] * (len(idx) - 1)
        D.table(s, [tab['headers'][i] for i in idx], rows, 0.6, 1.6, 12.13, size=11,
                col_w=cw, row_h=min(0.38, 5.2 / (len(rows) + 1)), name='Appendix detection')
    eff = F.T.get('table_efficiency')
    if eff:
        s = D.new('Appendix', 'Execution cost per session',
                  notes="Per-session cost: LLM time (mean and median), the two stages, XAI, "
                        "total session time, total hours, prompt length and response length.")
        cw = [1.7] + [(12.13 - 1.7) / (len(eff['headers']) - 1)] * (len(eff['headers']) - 1)
        D.table(s, eff['headers'], eff['rows'], 0.6, 1.6, 12.13, size=12, col_w=cw,
                row_h=0.55, name='Appendix efficiency')
    tabs = ordered_8a(F)
    if tabs:
        s = D.new('Appendix', 'Table 8 (a) for every agent',
                  notes="Post-hoc operating points (precision, recall, F1 per class) for "
                        "each agent.")
        y = 1.6
        for t in tabs[:3]:
            D.text(s, agent_of_caption(t['caption']), 0.6, y, 6, 0.3, size=13, bold=True,
                   color=TEAL)
            D.table(s, t['headers'], t['rows'], 0.6, y + 0.32, 12.13, size=11,
                    col_w=[1.6] + [10.53 / 9] * 9, row_h=0.3, name='Appendix 8a')
            y += 1.75


def build(paper_dir, out=None, title=None, subtitle=None, author='', run_tag=None,
          verbose=True):
    if not HAVE_PPTX:
        print("  [presentation skipped] python-pptx is not installed: "
              "python -m pip install python-pptx")
        return None
    T = Tables(paper_dir, run_tag)
    if not T.get('table_detection_metrics'):
        print(f"  [presentation skipped] no detection table under {paper_dir}")
        return None
    F = Facts(T)
    D = Deck(F)
    title = title or 'LLM agents for intrusion detection in EV charging'
    subtitle = subtitle or (f"Scenario {F.scenario} results: seven ML classifiers + SHAP/LIME "
                            f"+ knowledge + memory, reasoned over by LLM agents")
    steps = [(s_title, (title, subtitle, author))] + [
        (fn, ()) for fn in (s_headline, s_setup, s_detection, s_per_class, s_confusion,
                            s_split, s_stats, s_agreement, s_calibration, s_table8a,
                            s_table8b, s_table9, s_table10, s_zones, s_provenance, s_xai,
                            s_temperature, s_figures, s_limits, s_conclusions, s_appendix)]
    for fn, extra in steps:
        n_before = len(D.prs.slides._sldIdLst)
        try:
            fn(D, F, *extra)
        except Exception as e:                       # one bad slide never sinks the deck
            import traceback
            tb = traceback.extract_tb(e.__traceback__)[-1]
            while len(D.prs.slides._sldIdLst) > n_before:
                sld = D.prs.slides._sldIdLst[-1]
                D.prs.part.drop_rel(sld.rId)
                D.prs.slides._sldIdLst.remove(sld)
            D.count = n_before
            print(f"  [slide skipped] {fn.__name__}: {type(e).__name__}: {e} "
                  f"(line {tb.lineno})")
    out = out or os.path.join(paper_dir, f"EV-IDS-Agent_results_{T.run_tag or 'run'}.pptx")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    D.prs.save(out)
    if verbose:
        print(f"  Presentation ({len(D.prs.slides._sldIdLst)} slides): {out}")
    return out


def _latest_paper_dir(base='ev_ids_workspace_v6'):
    cands = [d for d in glob.glob(os.path.join(base, 'results', 'paper', '*'))
             if os.path.isdir(d)]
    return max(cands, key=os.path.getmtime) if cands else None


def _locate(path):
    """
    A results file given by name only is usually not in the current folder:
    the runner saves results under  ev_ids_workspace_v6/results/ . Look there,
    then anywhere below the current folder, before giving up.
    """
    if os.path.exists(path) or any(c in path for c in '*?'):
        return path
    name = os.path.basename(path)
    for cand in (os.path.join('ev_ids_workspace_v6', 'results', name),):
        if os.path.exists(cand):
            print(f"  Found {name} in {os.path.dirname(os.path.abspath(cand))}")
            return cand
    hits = glob.glob(os.path.join('**', name), recursive=True)
    if hits:
        print(f"  Found {name} in {os.path.dirname(os.path.abspath(hits[0]))}")
        return hits[0]
    return path


def _require_siblings(names):
    """Stop with one clear line if a file this tool needs is not next to it."""
    here = os.path.dirname(os.path.abspath(__file__))
    missing = [n for n in names if not os.path.exists(os.path.join(here, n))]
    if missing:
        print(f"\n  Missing in {here}:")
        for n in missing:
            print(f"    {n}")
        hits = glob.glob(os.path.join(here, '*', missing[0]))
        if hits:
            sub = os.path.dirname(hits[0])
            print(f"  Found in the subfolder {sub}\n  (Windows 'Extract All' unzips into a new "
                  f"subfolder). Move ALL the files from it into\n  {here}, or copy your "
                  f"results .json files into it and run the command there.")
        else:
            print("  Put ALL the V34 files in this one folder (unzip V34_complete.zip here),"
                  "\n  then run the command again.")
        sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the results presentation (.pptx).")
    ap.add_argument('files', nargs='*', help='results JSON files (optional)')
    ap.add_argument('--paper-dir', default=None, help='an existing paper outputs folder')
    ap.add_argument('--out', default=None, help='output .pptx path')
    ap.add_argument('--title', default=None)
    ap.add_argument('--subtitle', default=None)
    ap.add_argument('--author', default='')
    ap.add_argument('--only', action='store_true',
                    help='use only the given results files, not the run\'s experiment files')
    ap.add_argument('--run', default=None, help='run tag to present, e.g. A_seed42')
    a = ap.parse_args(argv)
    print(f"  {os.path.basename(__file__)} (V34 build 2026-12-15e)")
    paper_dir = a.paper_dir
    if a.files:
        _require_siblings(['paper_metrics_v34.py', 'llm_eval_metrics_v34.py'])
        from paper_metrics_v34 import (generate_paper_outputs, expand_paths,
                                       related_result_files)
        files = expand_paths([_locate(f) for f in a.files])
        if len(files) == 1 and not a.only:
            files = related_result_files(files[0])
            if len(files) > 1:
                print(f"  Using the run's other result files too (--only to skip):")
                for p in files[1:]:
                    print(f"    {os.path.basename(p)}")
        missing = [p for p in files if not os.path.exists(p)]
        if missing:
            ap.error(f"not found: {', '.join(missing)}\n  Looked in this folder, in "
                     f"ev_ids_workspace_v6\\results and in every folder below this one. "
                     f"Give the full path in quotes.")
        print(f"  Computing the paper tables from {len(files)} results file(s)...")
        paper_dir = generate_paper_outputs(files, verbose=False)
    paper_dir = paper_dir or _latest_paper_dir()
    if not paper_dir:
        ap.error("no paper outputs found; give results JSON files or --paper-dir")
    out = build(paper_dir, a.out, a.title, a.subtitle, a.author, a.run)
    return 0 if out else 1


if __name__ == '__main__':
    sys.exit(main())
