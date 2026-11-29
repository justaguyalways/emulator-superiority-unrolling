"""Build the concise six-page report from the completed correction studies."""
from pathlib import Path
import io,os
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"]="stix"
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"reports/Emulator_Correction_Experiments.pdf"
fontdir=Path(matplotlib.get_data_path())/"fonts/ttf"
for name,file in [("Body","DejaVuSans.ttf"),("Body-Bold","DejaVuSans-Bold.ttf"),
                  ("Body-Italic","DejaVuSans-Oblique.ttf"),("Body-BoldItalic","DejaVuSans-BoldOblique.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
pdfmetrics.registerFontFamily("Body",normal="Body",bold="Body-Bold",italic="Body-Italic",boldItalic="Body-BoldItalic")
INK=colors.HexColor("#193348")
BLUE=colors.HexColor("#285E86")
MUTED=colors.HexColor("#536776")
LIGHT=colors.HexColor("#EEF3F7")
styles={
"body":ParagraphStyle("body",fontName="Body",fontSize=10.2,leading=13.5,textColor=INK,spaceAfter=6.0),
"small":ParagraphStyle("small",fontName="Body",fontSize=8.2,leading=11.2,textColor=MUTED,spaceAfter=5),
"title":ParagraphStyle("title",fontName="Body-Bold",fontSize=20,leading=24,textColor=INK,spaceAfter=10),
"subtitle":ParagraphStyle("subtitle",fontName="Body",fontSize=11,leading=15,textColor=BLUE,spaceAfter=12),
"h":ParagraphStyle("h",fontName="Body-Bold",fontSize=11.2,leading=15,textColor=BLUE,spaceBefore=5,spaceAfter=5),
"cell":ParagraphStyle("cell",fontName="Body",fontSize=9.1,leading=12.4,textColor=INK),
"thead":ParagraphStyle("thead",fontName="Body-Bold",fontSize=9.1,leading=12.4,textColor=colors.white),
}
pages=[]
page=[]
def p(text,style="body"):
    page.append(Paragraph(text,styles[style]))
def h(text):
    p(text,"h")
def eq(text):
    buff=io.BytesIO()
    math_to_image("$"+text+"$",buff,prop=FontProperties(size=12.5),dpi=300,format="png",color="#193348")
    buff.seek(0)
    im=PILImage.open(buff)
    w,h=im.size
    width=w*72/300
    height=h*72/300
    scale=min(1,499/width)
    img=Image(buff,width=width*scale,height=height*scale)
    img.hAlign="LEFT"
    page.extend([Spacer(1,3),img,Spacer(1,8)])
def table(headers,rows,widths):
    vals=[[Paragraph(str(s),styles["thead"]) for s in headers]]
    vals += [[Paragraph(str(s),styles["cell"]) for s in row] for row in rows]
    t=Table(vals,colWidths=widths,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),BLUE),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT]),
        ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#CCD8E1")),
    ]))
    page.extend([t,Spacer(1,8)])
def evidence(folder):
    p("Evidence · results/"+folder+"/results.csv and audit.json. Full prediction and validation records are retained in that folder.","small")
def finish():
    global page
    pages.append(page)
    page=[]
# PAGE 1
p("Learning beyond a coarse solver","title")
p("Five follow-up experiments · CMU 10-749 · 29 November 2026","subtitle")
p("We ask whether a learned predictor can be more accurate than its training solver while taking less time per prediction. Burgers experiments show a large benefit from equation-based joint fine-tuning. The direct 2D transfer gives a much smaller improvement.")
h("Read the symbols")
table(["Symbol","Meaning"],[
("x","Current field sampled on a grid. In Burgers it is a wave profile; in 2D it is vorticity."),
("S(x), y*","S is the cheap solver, also called the teacher. y* is the accurate numerical next-step reference."),
("E<sub>θ</sub>(x)","The emulator. θ denotes its trainable weights."),
("C<sub>φ</sub>(x,z)","A learned adjustment to a candidate prediction z. φ denotes correction weights."),
("D, H, M","Number of grid values, number of forecast steps, and number of test inputs."),
], [105,394])
h("One error definition, two scoring conventions")
eq(r"e(a,b)=\sqrt{\frac{1}{D}\sum_{i=1}^{D}(a_i-b_i)^2},\qquad R_H(A)=\frac{\sum_{j=1}^{M}\sum_{n=1}^{H}e(A_j^n,y_j^{*,n})}{\sum_{j=1}^{M}\sum_{n=1}^{H}e(S_j^n,y_j^{*,n})}")
p("Here i labels grid values, j labels test inputs, n labels future steps, and A is the method being scored. Aⱼⁿ is its forecast for input j after n steps. R below 1 favors A. For example, R = 0.2 means 80% less error than the teacher. Burgers uses this RMSE directly. The 2D primary score uses e(a,b)/RMS(b) before summing, where RMS(b) = √[(Σᵢ bᵢ²)/D]. This measures relative vorticity error.")
h("The discrete Burgers equation used throughout")
eq(r"\mathcal{R}_{B,i}(y;x)=y_i-x_i+a_i(y)(y_i-y_{i-1})+b_i(y)(y_i-y_{i+1})")
eq(r"a_i(y)=0.1+4\max(y_i+y_{i-1},0),\qquad b_i(y)=0.1+4\max(-y_i-y_{i+1},0)")
p("The reference satisfies ℛ<sub>B</sub>(y*;x) = 0 on 60 periodic grid points. Indices wrap around. The coefficients include time and grid scaling. The original emulator is a UNet, a U-shaped network combining features at several spatial scales. One Picard iteration freezes a and b at x and solves the resulting linear equations. The reference repeats this process to convergence.")
p("<b>Reading the results.</b> A 20-step forecast repeatedly uses each method's own output as its next input. Learned results are medians across three initialization seeds unless stated otherwise. Each experiment has its own fresh test set, so compare methods within its table. Fine references are used for evaluation. Training and checkpoint selection use rough states and equation mismatch.","small")
finish()

# PAGE 2
p("1. Recognize a win before seeing the answer","title")
p("Frozen Burgers models · equation-based certificate · zero training","subtitle")
h("Intuition")
p("Suppose we can narrow down where the correct next wave could be. If the emulator is closer than the teacher for every remaining possibility, we can safely accept it. A certificate is this check of a particular prediction.")
h("How the equation creates a box around the answer")
eq(r"y_i^*=\frac{x_i+a_i(y^*)y_{i-1}^*+b_i(y^*)y_{i+1}^*}{1+a_i(y^*)+b_i(y^*)}")
p("Because a and b are nonnegative, each value is a weighted average of its old value and its two new neighbors. Every solution therefore lies between the smallest and largest values of x. Repeatedly applying this relation narrows an interval [L<sub>i</sub>, U<sub>i</sub>] for each unknown value. The check uses 64 passes. Integer rounding expands the bounds so that possible solutions stay inside them.")
h("The acceptance rule")
eq(r"\Delta(y)=\|s-y\|_2^2-\|m-y\|_2^2=\sum_i(s_i-m_i)(s_i+m_i-2y_i)")
eq(r"\min_{L_i\leq y_i\leq U_i}\Delta(y)>0\quad\Longrightarrow\quad e(m,y^*)<e(s,y^*)")
p("Here s = S(x), m = E<sub>θ</sub>(x), and ‖v‖<sub>2</sub><super>2</super> means the sum of squared entries of v. The minimum is easy to bound because Δ is linear in each unknown y<sub>i</sub>. If its lower bound is positive, accept m. Otherwise return s. The guarantee applies to accepted one-step predictions for the stated discrete equation.")
h("Setup and outcome")
p("We evaluated 12 saved UNets spanning four training recipes and three seeds on 100 fresh waves. An initial check based on how much each solver iteration shrinks errors accepted zero cases. The interval test above recognized all 541 genuine wins among 1,200 model-wave comparisons, with zero wrong acceptances. An earlier 100-wave set confirmed 553 of 554 wins, also with zero wrong acceptances.")
table(["Method on fresh waves","R₁","Single-wave time"],[
("Teacher","1.0000","0.57 ms"),
("Frozen models, averaged","1.0008","0.21 ms¹"),
("Certified choice","0.9983","4.08 ms¹"),
("Two Picard iterations","0.4767","0.90 ms"),
],[279,75,145])
p("¹ Timing uses one representative UNet. Error averages retain all 12 models. The test waves are shared across models.","small")
p("<b>Meaning.</b> We could recognize wins, but choosing between these fixed predictions reduced average error by only 0.17%. Even perfect hindsight selection had the same benefit on the fresh set. Producing better candidate predictions became the next goal.")
p("Evidence · results/burgers_frozen_certificate/one_step_pairs.csv and audit.json.","small")
finish()

# PAGE 3
p("2. Teach a network to correct the solver","title")
p("Burgers · learned improvement using the known equation","subtitle")
h("Intuition mapped to the loss")
p("Start with the teacher's next wave and learn an adjustment that makes it agree better with the Burgers equation. Equation mismatch can be computed from a prediction and its starting wave, so training can proceed using rough-solver states.")
eq(r"s=S(x),\qquad \widehat y=s+C_\phi(x,s),\qquad \mathcal{L}(\phi)=\frac{1}{MD}\sum_{j=1}^{M}\sum_{i=1}^{D}\mathcal{R}_{B,i}(\widehat y_j;x_j)^2")
p("The hat marks a learned prediction. During training, M denotes the number of inputs in the current minibatch. Squaring the residual penalizes disagreements at every grid point. Small mismatch is an optimization target. Accuracy against y* is measured separately.")
h("Relevant setup")
p("A 6,433-weight correction network uses four periodic five-point convolution layers, with three hidden layers of width 24 and tanh activations. Its inputs are x, s, s − x and ℛ<sub>B</sub>(s;x). Its output is 0.1 times the final network field. A zero output layer initializes the full predictor at the teacher. Convolutions combine nearby grid values, and tanh supplies a smooth nonlinear response.")
p("The 500 rough training waves supply 20 steps each, giving 10,000 starting states. Another 100 rough waves supply 2,000 validation states. Later states expose the model to steeper waves. Each of three seeds gets 8,000 Adam updates, batch size 64, peak learning rate 0.001 and warmup/cosine decay. Minimum validation residual selects the checkpoint. Adam uses loss gradients, which measure how changing weights changes the mismatch.")
h("Fresh test results")
p("One-step tests use 200 new waves. The first 100 also provide independent 20-step forecasts.")
table(["Method","R₁","R₂₀","Step time"],[
("Teacher","1.0000","1.0000","0.59 ms"),
("Two Picard iterations","0.4706","0.7444","0.87 ms"),
("Four Picard iterations","0.2162","0.4397","1.37 ms"),
("<b>Teacher + correction</b>","<b>0.1614</b>","<b>0.0747</b>","<b>0.72 ms</b>"),
],[238,77,77,107])
p("Across seeds, R₁ ranges from 0.1226 to 0.1634 and R₂₀ from 0.0712 to 0.0906. Each model wins on 197–198 of 200 one-step inputs and on 99 of 100 forecasts.")
p("<b>Meaning.</b> Equation-based correction achieved about 84% lower one-step error and 93% lower forecast error at the median seed. It beat extra solver iterations in average accuracy. Its inference still includes the teacher computation. Adding the certificate raises a representative step to 3.85 ms.")
evidence("burgers_correction")
finish()

# PAGE 4
p("3. Correct the emulator and keep prediction fast","title")
p("Burgers · frozen base emulator · solver-free time stepping","subtitle")
h("Intuition mapped to the pipeline")
p("Apply the same correction idea to the emulator's output. The rough solver supplies offline training states. At prediction time, the emulator produces the first guess and the small network adjusts it.")
eq(r"z=E_{\theta_0}(x),\qquad \widehat y=z+C_\phi(x,z),\qquad \min_\phi\;\frac{1}{MD}\sum_{j,i}\mathcal{R}_{B,i}(\widehat y_j;x_j)^2")
p("The subscript θ₀ means that the original emulator weights are fixed. Only φ is trained. The correction sees x, z, z − x and ℛ<sub>B</sub>(z;x). Evaluating this last feature is a local equation stencil. It requires no numerical time-stepper call, and its cost is included in the timings.")
h("Relevant setup")
p("We use the three original one-step UNets, each with 27,193 weights, and the same 6,433-weight correction architecture. The offline training states, validation states, optimizer and 8,000-update correction budget match Experiment 2. Checkpoint selection again uses validation equation mismatch.")
p("Testing uses another fresh set of 200 waves, with 20-step forecasts on the first 100. Both networks are compiled together. All timing comparisons use synchronized, warmed CPU calls.")
table(["Method","R₁","R₂₀","Step time"],[
("Teacher","1.0000","1.0000","0.55 ms"),
("Two Picard iterations","0.4690","0.7482","0.82 ms"),
("Frozen UNet","1.0011","1.6017","0.26 ms"),
("<b>UNet + learned correction</b>","<b>0.2957</b>","<b>0.2940</b>","<b>0.30 ms</b>"),
],[238,77,77,107])
h("What the measurements say")
p("The corrected models have 65–72% lower one-step error and 70–82% lower 20-step error than the teacher across seeds. Each wins on 192–197 of 200 one-step inputs and on 91–97 of 100 forecasts. The median R values above summarize the three separate models.")
p("<b>Single-wave speed.</b> A full corrected prediction takes about 0.30 ms versus 0.55 ms for the teacher, approximately 1.8 times faster. A compiled 20-step forecast is about 1.76 times faster.")
p("<b>Batch limitation.</b> At 64 simultaneous waves, the two-network implementation takes about 1.5 times the teacher's runtime. The speed advantage depends on workload. Certificates were checked offline and are excluded from the fast prediction path.")
p("<b>Meaning.</b> We obtained a faster and more accurate predictor for single-wave use. The remaining question was whether the fixed emulator was limiting the correction network.")
evidence("burgers_emulator_correction")
finish()

# PAGE 5
p("4. Let the emulator and correction learn together","title")
p("Burgers · joint fine-tuning with matched training controls","subtitle")
h("Intuition mapped to joint optimization")
p("A fixed emulator makes the correction adapt to its mistakes. Joint training allows the emulator to change its prediction and the correction to change its response, with both receiving feedback from the same final equation mismatch.")
eq(r"\widehat y=E_\theta(x)+C_\phi(x,E_\theta(x)),\qquad \min_{\theta,\phi}\;\mathcal{L}(\theta,\phi)")
p("Here ℒ is the squared Burgers residual loss from Experiment 2, now differentiated through both networks. The inference architecture is the same as in Experiment 3.")
h("The comparison that isolates joint training")
p("Joint and correction-only continuation start from identical pairs already given 8,000 correction updates. Each receives 8,000 more updates. The emulator-only control starts from the same original UNet and gets 16,000 equation-based updates. Each main arm therefore has 16,000 cumulative equation-based updates. All inherit the same earlier teacher-imitation pretraining.")
p("There are three paired seeds. Batch size remains 64. During continuation, peak learning rates are 0.0001 for emulator weights and 0.0003 for correction weights. Validation residual selects checkpoints. Matching update counts leaves differences in parameter count, schedules and training compute.")
h("Fresh test results")
p("A new 200-wave test set supplies one-step scores. Its first 100 waves supply 20-step forecasts.")
table(["Method","R₁","R₂₀","Step time"],[
("Teacher","1.0000","1.0000","0.56 ms"),
("Previous pair, 8k updates","0.3062","0.2778","0.32 ms"),
("Correction only, 16k total","0.2651","0.2308","0.30 ms"),
("Emulator only, 16k total","0.1069","0.1105","0.21 ms"),
("<b>Joint pair, 16k total</b>","<b>0.0383</b>","<b>0.0466</b>","<b>0.30 ms</b>"),
],[238,77,77,107])
p("Every joint seed beats both matched-budget alternatives on both scores. Compared with emulator-only training, joint training reduces one-step error by 63–66% and forecast error by 54–62% in the paired seeds. Each joint model beats the teacher on 197–198 of 200 inputs and on 96–99 of 100 forecasts.")
p("<b>Meaning.</b> The median joint model has about 96% lower one-step error and 95% lower forecast error than the teacher, while single-wave prediction is about 1.9 times faster. At batch size 64, the pair remains about 1.5 times slower. This demonstrates a benefit from joint fine-tuning within the tested setup. Publication novelty remains open.")
evidence("burgers_joint")
finish()

# PAGE 6
p("5. Transfer the idea to 2D forced flow","title")
p("Navier-Stokes vorticity · direct equation-based adaptation","subtitle")
h("The physical equation and the training residual")
eq(r"\mathcal{F}(\omega)=P[-\mathbf{v}\cdot\nabla\omega+0.01\Delta\omega-0.1\omega-4\cos(4r_2)],\qquad \partial_t\omega=\mathcal{F}(\omega)")
p("ω is vorticity, the local spinning motion. The periodic domain is [0, 2π]² with coordinates (r₁,r₂). The velocity is v = (∂ψ/∂r₂, −∂ψ/∂r₁), where Δψ = ω. ∇ denotes the spatial gradient and Δ the sum of second derivatives. P removes the mean and retains Fourier modes with |k₁|, |k₂| ≤ 9 on the 32 × 32 grid.")
eq(r"m=P\!\left[\frac{x+y}{2}+\frac{h}{8}(\mathcal{F}(x)-\mathcal{F}(y))\right],\qquad \mathcal{R}_2(y;x)=y-x-\frac{h}{6}[\mathcal{F}(x)+4\mathcal{F}(m)+\mathcal{F}(y)]")
p("Here x and y are endpoint vorticity fields, h = 0.2, and m estimates the midpoint field. This fourth-order Hermite-Simpson formula checks agreement over the whole step. Training minimizes the mean of (ℛ₂/σ)², where σ is a fixed training-set RMS. Its time approximation differs from the teacher's integration method and was checked on pilot flows.")
h("Relevant setup")
p("A Fourier neural operator (FNO) mixes global Fourier features. The three existing FNOs use width 16, four blocks and ten spectral modes. A 953-weight correction has two width-eight tanh hidden layers and three-by-three periodic kernels. Its inputs are x, the FNO guess, their difference and the forcing, all scaled by σ. There are 1,024 rough training states and 256 validation states. Each main arm gets 4,000 cumulative equation-based updates, batch size four, with the same peak learning rates as Experiment 4.")
p("The test uses 32 fresh flows over 20 steps. A 96 × 96 reference is checked against 128 × 128 on all primary flows. Refinement changes the result by only 0.073% of the teacher-reference gap. Scores compare the common resolved band. Velocity scores apply the same relative error to v.")
table(["Method","Primary R₂₀","Velocity R₂₀"],[
("Rough 32-grid solver","1.0000","1.0000"),
("Original FNO","1.1531","1.2348"),
("FNO only, 4k updates","1.1454","1.2265"),
("Joint pair, 4k total","1.1447","1.2267"),
("48-grid numerical solver","0.1226","0.1208"),
],[279,110,110])
p("<b>Meaning.</b> Joint training improves the original FNO by 0.73%, but its error remains 14.47% above the teacher. FNO-only training wins in two of three seeds. Joint inference is 2.48 times slower per single-flow step. The first-eight-flow 100-step scores also worsen after joint adaptation.")
p("The 48-grid control points to spatial resolution as the main tested limitation. The new loss enforces the coarse spatial equation. This bounded transfer study uses one training dataset and one correction architecture. Its result limits the tested recipe's generality.")
p("Teacher uses 10 second-order time substeps. Reference and refinement use 20 and 40 fourth-order substeps, respectively. Fine runs start from the same interpolated coarse inputs.","small")
evidence("turbulence_joint")
finish()

# Build with measured page contents, preventing silent overflow.
W,H=595.2756,841.8898
MARGIN=48
usable=H-48-44
for number,flows in enumerate(pages,1):
    total=0
    for flow in flows:
        _,height=flow.wrap(W-2*MARGIN,usable)
        total+=height+flow.getSpaceBefore()+flow.getSpaceAfter()
    print("Page",number,"estimated height",round(total,1),"available",round(usable,1))

def decorate(c,doc):
    c.saveState()
    c.setFillColor(MUTED)
    c.setFont("Body",8)
    c.drawString(48,H-26,"AI FOR SCIENTIFIC COMPUTING  /  EMULATOR CORRECTION")
    c.setStrokeColor(colors.HexColor("#CCD8E1"))
    c.line(48,34,W-48,34)
    c.setFont("Body",7.8)
    c.drawString(48,21,"CPU measurements · discrete numerical references · separate fresh tests")
    c.drawRightString(W-48,21,f"{doc.page} / 6")
    c.restoreState()
story=[]
for i,flows in enumerate(pages):
    if i:
        story.append(PageBreak())
    story.extend(flows)
doc=SimpleDocTemplate(str(DEST),pagesize=(W,H),leftMargin=48,rightMargin=48,
    topMargin=48,bottomMargin=44,title="Emulator correction experiments",
    author="CMU 10-749 project",subject="Intuition, mathematical definitions, methods and results for five experiments")
doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
print(DEST)
