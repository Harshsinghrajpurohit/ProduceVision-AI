import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from config import PDF_PRIMARY_COLOR, PDF_ACCENT_COLOR, PDF_SUCCESS_COLOR, PDF_DANGER_COLOR

def generate_pdf_report(pred_data, output_path, base_dir):
    """
    Generates a professional PDF Quality Assessment Report for a prediction.
    
    Args:
        pred_data (dict): Prediction data dictionary containing:
            - id, timestamp, fruit_name, quality, confidence, prediction_time,
              resolution, image_size, recommendation, image_path, probabilities
        output_path (str): Absolute file path to save the generated PDF.
        base_dir (str): Base project directory path to locate the local image files.
    """
    # Create letter page layout document
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=colors.HexColor(PDF_PRIMARY_COLOR),
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=10,
        textColor=colors.HexColor('#64748b'),
        spaceAfter=15
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=colors.HexColor(PDF_ACCENT_COLOR),
        spaceBefore=10,
        spaceAfter=8
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        textColor=colors.HexColor('#1e293b'),
        leading=14
    )
    
    bold_body_style = ParagraphStyle(
        'BoldBodyCustom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    recommendation_title_style = ParagraphStyle(
        'RecTitle',
        parent=bold_body_style,
        fontSize=11,
        textColor=colors.white
    )
    
    recommendation_body_style = ParagraphStyle(
        'RecBody',
        parent=body_style,
        fontSize=10,
        textColor=colors.white,
        leading=13
    )

    story = []

    # 1. Header Section
    story.append(Paragraph("FruitVision AI Assessment Report", title_style))
    story.append(Paragraph(f"Platform Assessment ID: FVA-{pred_data['id']}  |  Generated on: {pred_data['timestamp']}", subtitle_style))
    story.append(Spacer(1, 0.1 * inch))

    # 2. Main Layout (We use a Table to align image on left, metadata on right)
    # Get absolute path to the uploaded image file
    # pred_data['image_path'] is relative (e.g., 'uploads/filename.jpg')
    img_abs_path = os.path.join(base_dir, 'static', pred_data['image_path'])
    
    # Fallback to check if image exists
    img_widget = None
    if os.path.exists(img_abs_path):
        try:
            # Load image, scale to fit 2.2 inches width nicely while keeping aspect ratio
            img_widget = Image(img_abs_path, width=2.2*inch, height=2.2*inch)
            img_widget.hAlign = 'CENTER'
        except Exception as e:
            print(f"[-] Could not load image in PDF: {e}")
            
    if not img_widget:
        # Placeholder text if image cannot be loaded
        img_widget = Paragraph("[Image unavailable in PDF report]", body_style)

    # Metadata Table Elements
    conf_pct = float(pred_data['confidence']) * 100 if float(pred_data['confidence']) <= 1.0 else float(pred_data['confidence'])
    
    meta_table_data = [
        [Paragraph("Fruit Type:", bold_body_style), Paragraph(pred_data['fruit_name'], body_style)],
        [Paragraph("Quality Assessment:", bold_body_style), Paragraph(pred_data['quality'], body_style)],
        [Paragraph("Confidence Score:", bold_body_style), Paragraph(f"{conf_pct:.2f}%", bold_body_style)],
        [Paragraph("Inference Duration:", bold_body_style), Paragraph(f"{pred_data['prediction_time']:.4f} seconds", body_style)],
        [Paragraph("Camera Resolution:", bold_body_style), Paragraph(pred_data['resolution'], body_style)],
        [Paragraph("Source File Size:", bold_body_style), Paragraph(pred_data['image_size'], body_style)]
    ]
    
    meta_table = Table(meta_table_data, colWidths=[1.5*inch, 2.0*inch])
    meta_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('LINEBELOW', (0,0), (-1,-2), 0.5, colors.HexColor('#e2e8f0')),
    ]))

    # Wrap Image and Metadata in a 2-Column Table
    layout_data = [[img_widget, meta_table]]
    layout_table = Table(layout_data, colWidths=[2.8*inch, 3.8*inch])
    layout_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING', (1,0), (1,0), 10),
    ]))
    
    story.append(layout_table)
    story.append(Spacer(1, 0.25 * inch))

    # 3. Recommendation Box (Color-coded callout)
    is_fresh = pred_data['quality'].lower() == 'fresh'
    bg_color = colors.HexColor(PDF_SUCCESS_COLOR) if is_fresh else colors.HexColor(PDF_DANGER_COLOR)
    
    rec_box_data = [
        [Paragraph("<b>Produce Safety Recommendation</b>", recommendation_title_style)],
        [Paragraph(pred_data['recommendation'], recommendation_body_style)]
    ]
    
    rec_table = Table(rec_box_data, colWidths=[6.6*inch])
    rec_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('LEFTPADDING', (0,0), (-1,-1), 15),
        ('RIGHTPADDING', (0,0), (-1,-1), 15),
        ('BOX', (0,0), (-1,-1), 1, bg_color),
    ]))
    
    story.append(rec_table)
    story.append(Spacer(1, 0.25 * inch))

    # 4. Probability Distribution Table
    story.append(Paragraph("Class Probability Distribution", section_heading))
    
    prob_headers = [Paragraph("<b>Target Quality Class</b>", bold_body_style), 
                    Paragraph("<b>Estimated Probability</b>", bold_body_style)]
    
    prob_table_data = [prob_headers]
    
    # Parse probabilities if stored as dict/string
    probs = pred_data.get('probabilities', {})
    if isinstance(probs, dict):
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        for class_lbl, val in sorted_probs:
            p_val = float(val) * 100 if float(val) <= 1.0 else float(val)
            class_title = class_lbl.replace('_', ' ').title()
            prob_table_data.append([
                Paragraph(class_title, body_style),
                Paragraph(f"{p_val:.2f}%", body_style)
            ])
            
    prob_table = Table(prob_table_data, colWidths=[3.3*inch, 3.3*inch])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#f1f5f9')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
    ]))
    
    story.append(KeepTogether([prob_table]))
    
    # Build Document
    doc.build(story)
    print(f"[+] PDF report compiled successfully at: {output_path}")
