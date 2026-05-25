"""
Professional PDF report generator using ReportLab.
Produces A4 clinical-style reports for skin analysis results.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, Image as RLImage)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from io import BytesIO
import requests, tempfile, os, json, base64
from datetime import datetime
import httpx

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

async def get_gemini_analysis(image_bytes: bytes, cnn_context: str) -> str:
    if not GEMINI_API_KEY or not image_bytes:
        return "Visual analysis unavailable due to missing image or API key."
    try:
        encoded_image = base64.b64encode(image_bytes).decode('utf-8')
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": f"You are a medical AI assistant. Analyze this skin scan. CNN predicted: {cnn_context}. Describe the visual characteristics concisely."},
                    {"inline_data": {"mime_type": "image/jpeg", "data": encoded_image}}
                ]
            }]
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"Gemini analysis failed: {str(e)}"

async def get_groq_synthesis(gemini_text: str, cnn_results: dict) -> str:
    if not GROQ_API_KEY:
        return "Synthesis unavailable due to missing API key."
    try:
        url = "https://api.x.ai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        prompt = f"CNN Results: {json.dumps(cnn_results)}\n\nVisual Analysis: {gemini_text}"
        payload = {
            "model": "grok-beta",
            "messages": [
                {"role": "system", "content": "You are a Chief Dermatologist. Synthesize the findings into a clear, professional clinical report summary (1 paragraph). DO NOT use markdown, bold, or asterisks. Write plain text."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Synthesis failed: {str(e)}"

RISK_COLORS = {
    'LOW':    colors.HexColor('#22c55e'),
    'MEDIUM': colors.HexColor('#eab308'),
    'HIGH':   colors.HexColor('#f97316'),
    'URGENT': colors.HexColor('#ef4444'),
    'UNKNOWN': colors.HexColor('#94a3b8'),
}

async def generate_pdf_report(analysis_result: dict, patient_name: str = "Anonymous", image_url: str = None) -> bytes:
    # ── AI Synthesis ──
    image_bytes = None
    if image_url:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.get(image_url)
                if res.status_code == 200:
                    image_bytes = res.content
        except:
            pass

    primary_pred_obj = analysis_result.get('primary_prediction', {})
    primary_disease = primary_pred_obj.get('disease') or primary_pred_obj.get('class_name', 'Unknown')
    primary_prob = primary_pred_obj.get('probability', 0)
    cnn_context = f"{primary_disease} ({primary_prob*100:.1f}%)"
    gemini_text = await get_gemini_analysis(image_bytes, cnn_context)
    ai_summary = await get_groq_synthesis(gemini_text, analysis_result)
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []

    # ── Header ─────────────────────────────────────────────────────────
    title_style = ParagraphStyle('title', parent=styles['Title'],
                                  fontSize=20, textColor=colors.HexColor('#1B2838'),
                                  spaceAfter=4)
    story.append(Paragraph("DermAI Skin Analysis Report", title_style))

    meta_style = ParagraphStyle('meta', parent=styles['Normal'],
                                 fontSize=9, textColor=colors.gray)
    report_id = analysis_result.get('analysis_id') or analysis_result.get('id', 'N/A')
    story.append(Paragraph(
        f"Report Date: {datetime.now().strftime('%B %d, %Y %H:%M')} | "
        f"Analysis ID: {report_id} | "
        f"Patient: {patient_name}", meta_style))
    story.append(HRFlowable(width='100%', thickness=1, color=colors.HexColor('#e2e8f0')))
    story.append(Spacer(1, 0.4*cm))

    # ── Primary Prediction Box ─────────────────────────────────────────
    primary = analysis_result.get('primary_prediction', {})
    risk_level = primary.get('risk_level') or primary.get('risk_category', 'UNKNOWN')
    risk_color = RISK_COLORS.get(risk_level, RISK_COLORS['UNKNOWN'])
    disease = primary.get('disease') or primary.get('class_name', 'Unknown')
    confidence = primary.get('probability', 0)

    pred_data = [[
        Paragraph(f"<b>{disease}</b>", ParagraphStyle('d', fontSize=16, textColor=colors.HexColor('#1B2838'))),
        Paragraph(f"<b>{risk_level}</b>",
                  ParagraphStyle('r', fontSize=12, textColor=colors.white, backColor=risk_color,
                                  alignment=TA_CENTER)),
        Paragraph(f"<b>{confidence*100:.1f}%</b> confidence",
                  ParagraphStyle('c', fontSize=12, textColor=colors.HexColor('#475569')))
    ]]
    pred_table = Table(pred_data, colWidths=[9*cm, 3*cm, 5*cm])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
        ('BOX', (0,0), (-1,-1), 2, risk_color),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('PADDING', (0,0), (-1,-1), 8),
        ('BACKGROUND', (1,0), (1,0), risk_color),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.3*cm))

    # ── Disclaimer ─────────────────────────────────────────────────────
    disclaimer_style = ParagraphStyle('disc', parent=styles['Normal'],
                                       fontSize=8, textColor=colors.HexColor('#92400e'),
                                       backColor=colors.HexColor('#fef3c7'),
                                       borderColor=colors.HexColor('#f59e0b'),
                                       borderWidth=1, borderPadding=6)
    story.append(Paragraph(
        "⚠️ IMPORTANT: This report is generated by an AI research tool and is NOT a medical "
        "diagnosis. Always consult a qualified dermatologist before making any medical decisions.",
        disclaimer_style))
    story.append(Spacer(1, 0.4*cm))

    # ── Top Predictions Table ──────────────────────────────────────────
    story.append(Paragraph("<b>Top Predictions</b>", styles['Heading2']))
    pred_rows = [['Rank', 'Condition', 'Probability', 'Risk Level']]
    for i, p in enumerate(analysis_result.get('top_predictions', [])[:5], 1):
        p_risk = p.get('risk_level') or p.get('risk_category', 'UNKNOWN')
        rc = RISK_COLORS.get(p_risk, colors.gray)
        pred_rows.append([
            str(i),
            p.get('disease') or p.get('class_name', 'Unknown'),
            f"{p.get('probability',0)*100:.1f}%",
            Paragraph(f"<b>{p_risk}</b>",
                      ParagraphStyle('rl', fontSize=9, textColor=colors.white,
                                      backColor=rc, alignment=TA_CENTER))
        ])
    t = Table(pred_rows, colWidths=[1.5*cm, 8*cm, 3.5*cm, 4*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1B2838')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.4*cm))

    # ── Uncertainty Section ────────────────────────────────────────────
    unc = analysis_result.get('uncertainty', {})
    if unc:
        story.append(Paragraph("<b>Confidence & Uncertainty</b>", styles['Heading2']))
        tier = unc.get('confidence_tier', 'UNKNOWN')
        tier_msgs = {
            'LOW': 'Model is highly confident in this result.',
            'MEDIUM': 'Moderate confidence — consider multiple possibilities.',
            'HIGH': 'Lower confidence — consult a dermatologist for confirmation.',
            'ABSTAIN': 'Model is uncertain. Professional evaluation strongly recommended.'
        }
        story.append(Paragraph(f"Confidence tier: <b>{tier}</b> — {tier_msgs.get(tier,'')}",
                                styles['Normal']))
        story.append(Spacer(1, 0.3*cm))

    # ── Heatmap Section ────────────────────────────────────────────────
    heatmap_url = analysis_result.get('heatmap_url','')
    if heatmap_url:
        story.append(Paragraph("<b>AI Attention Heatmap</b>", styles['Heading2']))
        story.append(Paragraph(
            "The highlighted regions below show areas that most influenced the AI's prediction.",
            styles['Normal']))
        story.append(Spacer(1, 0.2*cm))
        try:
            resp = requests.get(heatmap_url, timeout=5)
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp.write(resp.content); tmp_path = tmp.name
            story.append(RLImage(tmp_path, width=8*cm, height=8*cm))
            os.unlink(tmp_path)
        except Exception:
            story.append(Paragraph("Heatmap not available for this analysis.", styles['Normal']))
        story.append(Spacer(1, 0.4*cm))

    # ── AI Synthesis Section ───────────────────────────────────────────
    story.append(Paragraph("<b>AI Clinical Synthesis</b>", styles['Heading2']))
    story.append(Paragraph(
        "The following summary was synthesized by combining visual analysis with the ensemble CNN predictions.",
        styles['Normal']))
    story.append(Spacer(1, 0.2*cm))
    
    summary_style = ParagraphStyle('ai_summary', parent=styles['Normal'],
                                   fontSize=10, textColor=colors.HexColor('#1e293b'),
                                   leading=14, backColor=colors.HexColor('#f1f5f9'),
                                   borderPadding=10, borderWidth=1, borderColor=colors.HexColor('#cbd5e1'))
    story.append(Paragraph(ai_summary, summary_style))
    story.append(Spacer(1, 0.4*cm))

    # ── Next Steps ─────────────────────────────────────────────────────
    story.append(Paragraph("<b>Recommended Next Steps</b>", styles['Heading2']))
    next_steps = {
        'URGENT': ['⛔ Seek immediate medical attention — same day if possible',
                   'Contact a dermatologist or visit an emergency clinic',
                   'Do not delay — early treatment significantly improves outcomes'],
        'HIGH':   ['📅 Schedule a dermatologist appointment within 1–2 weeks',
                   'Photograph the area weekly to monitor any changes',
                   'Avoid self-treatment until diagnosed by a professional'],
        'MEDIUM': ['🗓 See a dermatologist within 4–6 weeks',
                   'Monitor for size, color, or texture changes',
                   'Use broad-spectrum SPF 50+ sunscreen daily'],
        'LOW':    ['✅ Continue routine annual skin check-ups',
                   'Monitor for any changes in size, shape, or color',
                   'Use sun protection and perform monthly self-examinations'],
    }.get(risk_level, ['Consult a dermatologist for professional evaluation'])

    for step in next_steps:
        story.append(Paragraph(f"• {step}", styles['Normal']))
    story.append(Spacer(1, 0.4*cm))

    # ── Footer disclaimer ──────────────────────────────────────────────
    footer_style = ParagraphStyle('footer', parent=styles['Normal'],
                                   fontSize=7, textColor=colors.gray, alignment=TA_CENTER)
    story.append(HRFlowable(width='100%', thickness=0.5, color=colors.HexColor('#e2e8f0')))
    story.append(Paragraph(
        "DermAI — Research tool only. NOT for clinical use. Not a substitute for professional "
        f"medical advice. Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Model v{analysis_result.get('model_version','1.0')}", footer_style))

    doc.build(story)
    return buffer.getvalue()


class ReportGenerator:
    """Thin wrapper around generate_pdf_report for dependency injection."""

    async def generate(self, analysis_result: dict, patient_name: str = "Anonymous", image_url: str = None) -> bytes:
        return await generate_pdf_report(analysis_result, patient_name, image_url)


class ReportStorage:
    """Handles saving generated PDF reports to disk."""

    def __init__(self, report_dir: str = "outputs/reports"):
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)

    def save(self, analysis_id: str, pdf_bytes: bytes) -> str:
        path = os.path.join(self.report_dir, f"dermai_report_{analysis_id}.pdf")
        with open(path, "wb") as f:
            f.write(pdf_bytes)
        return path

    def exists(self, analysis_id: str) -> bool:
        path = os.path.join(self.report_dir, f"dermai_report_{analysis_id}.pdf")
        return os.path.exists(path)

    def get_path(self, analysis_id: str) -> str | None:
        path = os.path.join(self.report_dir, f"dermai_report_{analysis_id}.pdf")
        return path if os.path.exists(path) else None
