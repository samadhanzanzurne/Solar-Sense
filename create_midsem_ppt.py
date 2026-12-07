from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION


OUT = Path('SolarSense_Mid_Sem_Progress_Presentation.pptx')
HERO = Path('solarsense/src/assets/hero.png')

# Dark solar-dashboard palette
NAVY = RGBColor(8, 20, 36)
DEEP = RGBColor(12, 31, 51)
SLATE = RGBColor(29, 52, 72)
WHITE = RGBColor(245, 249, 252)
MUTED = RGBColor(180, 198, 211)
SUN = RGBColor(255, 190, 54)
GOLD = RGBColor(242, 151, 39)
CYAN = RGBColor(67, 199, 232)
GREEN = RGBColor(84, 199, 123)
RED = RGBColor(240, 112, 112)


def color(fill, rgb):
    fill.solid(); fill.fore_color.rgb = rgb


def background(slide):
    color(slide.background.fill, NAVY)
    # Accent horizon
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(7.18), Inches(13.333), Inches(0.32))
    color(shape.fill, SUN); shape.line.fill.background()


def textbox(slide, x, y, w, h, text, size=18, colour=WHITE, bold=False, align=PP_ALIGN.LEFT, font='Aptos'):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    p = tf.paragraphs[0]; p.text = text; p.alignment = align
    p.font.name = font; p.font.size = Pt(size); p.font.bold = bold; p.font.color.rgb = colour
    return box


def title(slide, heading, subheading=None):
    textbox(slide, 0.68, 0.38, 12, 0.46, heading, 28, WHITE, True)
    if subheading:
        textbox(slide, 0.7, 0.91, 11.8, 0.32, subheading, 12, MUTED)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.25), Inches(1.15), Inches(0.055))
    color(line.fill, SUN); line.line.fill.background()


def pill(slide, x, y, w, label, fill=SLATE, txt=WHITE):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.38))
    color(s.fill, fill); s.line.fill.background()
    tf = s.text_frame; tf.clear(); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.text = label; p.alignment = PP_ALIGN.CENTER
    p.font.name = 'Aptos'; p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = txt


def card(slide, x, y, w, h, heading, body, accent=CYAN):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    color(s.fill, DEEP); s.line.color.rgb = SLATE
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.085), Inches(h))
    color(bar.fill, accent); bar.line.fill.background()
    textbox(slide, x+0.25, y+0.18, w-0.42, 0.32, heading, 15, WHITE, True)
    textbox(slide, x+0.25, y+0.58, w-0.42, h-0.68, body, 12, MUTED)


def add_bullets(slide, x, y, w, h, items, size=16):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item; p.level = 0; p.font.name = 'Aptos'; p.font.size = Pt(size); p.font.color.rgb = WHITE
        p.space_after = Pt(12); p.bullet = True
    return box


def new_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); background(slide); return slide


prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)

# 1 Title
s = new_slide(prs)
textbox(s, 0.75, 1.05, 7.1, 1.15, 'SolarSense', 42, WHITE, True)
textbox(s, 0.78, 2.22, 7.3, 0.75, 'Transfer-Learning Based Generation Forecasting\nand Carbon Impact Analytics', 22, MUTED)
pill(s, 0.8, 3.27, 1.6, 'MID-SEM REVIEW', SUN, NAVY)
textbox(s, 0.8, 4.05, 6.4, 0.75, 'Group No. 08  |  CSE (Data Science)\nGuide: Prof. Ashvini Nawadkar', 16, WHITE)
textbox(s, 0.8, 5.24, 6.6, 0.45, '24 September 2026', 14, MUTED)
if HERO.exists():
    s.shapes.add_picture(str(HERO), Inches(8.0), Inches(0.75), width=Inches(4.8), height=Inches(5.9))

# 2 Problem and objectives
s = new_slide(prs); title(s, 'The problem we are solving', 'Reliable forecasting for solar plants with limited local history')
card(s, 0.7, 1.65, 3.9, 3.9, 'Why it matters', 'New and small solar installations do not have enough historical generation data to train a dependable model from scratch. Weather variation, missing records, and mismatched time intervals make the challenge harder.', SUN)
card(s, 4.75, 1.65, 3.9, 3.9, 'Our approach', 'Learn general solar-generation patterns from public data, then adapt the model to the target plant through transfer learning.', CYAN)
card(s, 8.8, 1.65, 3.8, 3.9, 'What users receive', 'Forecasts, expected-vs-actual comparison, under-performance alerts, and carbon-impact analytics in one dashboard.', GREEN)
textbox(s, 0.75, 6.15, 11.7, 0.42, 'Objective: build an end-to-end, interpretable decision-support workflow for data-scarce solar installations.', 16, WHITE, True, PP_ALIGN.CENTER)

# 3 Architecture
s = new_slide(prs); title(s, 'Implemented system architecture', 'A complete path from raw solar data to decision-ready analytics')
layers = [
    ('1. Data preparation', 'Plant generation + public solar data + PVGIS weather\nCleaning • time alignment • quality checks • solar/time features', CYAN),
    ('2. Transfer learning', 'Pre-train LSTM on public data\nFine-tune on target plant • retain local LSTM and persistence baselines', SUN),
    ('3. Analytics & dashboard', 'Evaluation exports + JSON API\nForecast • seasonal view • comparison • alerts • carbon summary', GREEN),
]
for i, (h, b, c) in enumerate(layers):
    x = 0.7 + i*4.18
    card(s, x, 1.8, 3.55, 3.6, h, b, c)
    if i < 2:
        arrow = s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x+3.62), Inches(3.13), Inches(0.42), Inches(0.8))
        color(arrow.fill, MUTED); arrow.line.fill.background()
textbox(s, 0.8, 5.92, 11.6, 0.55, 'Technology stack: Python • Pandas / NumPy • PyTorch LSTM • scikit-learn • PVGIS / pvlib • React + Vite', 16, MUTED, False, PP_ALIGN.CENTER)

# 4 Completed progress
s = new_slide(prs); title(s, 'Mid-semester progress achieved', 'Core pipeline, comparative models, and user-facing dashboard are implemented')
items = [
    ('Data pipeline', 'Target plant, public generation, and weather data loaded, cleaned, aligned, and quality-checked.', CYAN),
    ('Feature engineering', 'Time, weather, and solar-position features prepared for consistent model inputs.', GREEN),
    ('Forecasting workflow', 'Pre-training, fine-tuning, local baseline LSTM, persistence baseline, and evaluation scripts completed.', SUN),
    ('Product layer', 'Forecast, seasonal, comparison, carbon, and alert outputs connected to the React dashboard.', GOLD),
]
for i, (h,b,c) in enumerate(items):
    card(s, 0.75 + (i%2)*6.15, 1.65 + (i//2)*2.25, 5.65, 1.75, h, b, c)
pill(s, 4.7, 6.33, 3.9, 'END-TO-END MVP COMPLETE', GREEN, NAVY)

# 5 Evidence & outputs
s = new_slide(prs); title(s, 'Evidence from the current implementation', 'Evaluation reports and impact analytics are already produced by the pipeline')
chart_data = CategoryChartData(); chart_data.categories = ['Persistence', 'Local LSTM', 'Fine-tuned LSTM', 'Zero-shot LSTM']; chart_data.add_series('RMSE (kWh)', (1.71, 4.29, 6.41, 41.57))
chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.65), Inches(1.65), Inches(6.15), Inches(4.45), chart_data).chart
chart.has_legend = False; chart.value_axis.has_major_gridlines = True; chart.value_axis.maximum_scale = 45; chart.value_axis.minimum_scale = 0
chart.category_axis.tick_labels.font.size = Pt(11); chart.value_axis.tick_labels.font.size = Pt(10)
chart.series[0].format.fill.solid(); chart.series[0].format.fill.fore_color.rgb = SUN
textbox(s, 0.95, 5.8, 5.5, 0.3, 'Current test-set RMSE (lower is better)', 12, MUTED, False, PP_ALIGN.CENTER)
card(s, 7.35, 1.75, 4.9, 1.15, '126.48 tCO₂ avoided', 'Cumulative 2023 carbon-impact output', GREEN)
card(s, 7.35, 3.15, 4.9, 1.15, '₹94,861 indicative value', 'Calculated with the configurable carbon-value assumption', SUN)
card(s, 7.35, 4.55, 4.9, 1.15, 'Key learning', 'The persistence benchmark is currently strongest. More local adaptation and validation are the priority—not overstating transfer-learning performance.', RED)

# 6 Next steps
s = new_slide(prs); title(s, 'Next steps toward final review', 'Focus: improve local adaptation, verify robustness, and prepare final demonstration')
steps = [
    ('01', 'Improve fine-tuning', 'Tune sequence length, learning rate, features, and training split to reduce local forecasting error.'),
    ('02', 'Strengthen validation', 'Evaluate on additional time periods / installations and analyse under-performance cases.'),
    ('03', 'Refine dashboard', 'Polish alerts, explain forecast confidence, and prepare the live end-to-end demonstration.'),
]
for i,(num,h,b) in enumerate(steps):
    x=0.82+i*4.18
    circ=s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(1.75), Inches(0.72), Inches(0.72)); color(circ.fill, SUN); circ.line.fill.background()
    textbox(s, x, 1.92, 0.72, 0.25, num, 13, NAVY, True, PP_ALIGN.CENTER)
    card(s, x, 2.72, 3.56, 2.48, h, b, [CYAN,GREEN,SUN][i])
textbox(s, 1.0, 6.02, 11.2, 0.52, 'Mid-semester status: data → models → API → dashboard are in place; next phase focuses on measurable accuracy gains and robust validation.', 16, WHITE, True, PP_ALIGN.CENTER)
textbox(s, 0.9, 6.72, 11.5, 0.25, 'Thank you', 14, MUTED, False, PP_ALIGN.CENTER)

prs.save(OUT)
print(OUT.resolve())
