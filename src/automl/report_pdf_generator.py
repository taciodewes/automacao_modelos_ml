"""
PDF Report Module
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import plotly.io as pio
from borb.pdf import (
    PDF,
    Document,
    FlexibleColumnWidthTable,
    HexColor,
    Image,
    LayoutElement,
    Page,
    Paragraph,
    Shape,
    SingleColumnLayout,
    Standard14Fonts,
)


class PDFReportGenerator:
    """Generates a PDF report with performance summary and charts."""

    def __init__(self, logger, output_dir: str = "data/output"):
        self.logger = logger
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Create PDF document
        self.pdf = Document()
        self.page = Page()
        self.pdf.append_page(self.page)
        self.layout = SingleColumnLayout(self.page)

    def generate_pdf(
        self,
        results: dict,
        chart=None,
        filename: str = "model_report.pdf",
        title: str = "Machine Learning Models Report",
    ):
        """Generates the PDF report."""
        path = self.output_dir / filename
        self.logger.info(f"Generating comparative PDF: {path}")
        try:
            # Title
            self.layout.append_layout_element(
                Paragraph(
                    title,
                    font=Standard14Fonts.get("Helvetica-Bold"),
                    font_color=HexColor("#2B3A67"),
                    font_size=16,
                    horizontal_alignment=LayoutElement.HorizontalAlignment.MIDDLE,
                    margin_bottom=32,
                    margin_top=0,
                    text_alignment=LayoutElement.TextAlignment.CENTERED,
                    vertical_alignment=LayoutElement.VerticalAlignment.TOP,
                )
            )

            # Separator
            self.layout.append_layout_element(
                Shape(
                    coordinates=[(0.0, 0.0), (477.0, 0.0)],
                    stroke_color=HexColor("#D0D0D0"),
                    fill_color=HexColor("#D0D0D0"),
                    line_width=0.1,
                    margin_bottom=32,
                )
            )

            # Summary table
            num_rows = len(results) + 1
            pdf_table = FlexibleColumnWidthTable(
                number_of_columns=6, number_of_rows=num_rows
            )
            pdf_table.append_layout_element(
                Paragraph("Model", font_color=HexColor("#333333"))
            )
            pdf_table.append_layout_element(
                Paragraph("Accuracy", font_color=HexColor("#333333"))
            )
            pdf_table.append_layout_element(
                Paragraph("F1", font_color=HexColor("#333333"))
            )
            pdf_table.append_layout_element(
                Paragraph("Precision", font_color=HexColor("#333333"))
            )
            pdf_table.append_layout_element(
                Paragraph("Recall", font_color=HexColor("#333333"))
            )
            pdf_table.append_layout_element(
                Paragraph("ROC-AUC", font_color=HexColor("#333333"))
            )

            for model_name, item in results.items():
                pdf_table.append_layout_element(
                    Paragraph(
                        model_name,
                        font_color=HexColor("#333333"),
                    )
                )

                value = float(item.get("accuracy", 0))
                value_f = f"{value:.2f}"
                pdf_table.append_layout_element(
                    Paragraph(
                        value_f,
                        font_color=HexColor("#333333"),
                        horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                        text_alignment=LayoutElement.TextAlignment.RIGHT,
                    )
                )

                value = float(item.get("f1", 0))
                value_f = f"{value:.3f}"
                pdf_table.append_layout_element(
                    Paragraph(
                        value_f,
                        font_color=HexColor("#333333"),
                        horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                        text_alignment=LayoutElement.TextAlignment.RIGHT,
                    )
                )

                value = float(item.get("precision", 0))
                value_f = f"{value:.3f}"
                pdf_table.append_layout_element(
                    Paragraph(
                        value_f,
                        font_color=HexColor("#333333"),
                        horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                        text_alignment=LayoutElement.TextAlignment.RIGHT,
                    )
                )

                value = float(item.get("recall", 0))
                value_f = f"{value:.3f}"
                pdf_table.append_layout_element(
                    Paragraph(
                        value_f,
                        font_color=HexColor("#333333"),
                        horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                        text_alignment=LayoutElement.TextAlignment.RIGHT,
                    )
                )

                roc = item.get("roc_auc")
                roc_f = f"{roc:.3f}" if roc else "N/A"
                pdf_table.append_layout_element(
                    Paragraph(
                        roc_f,
                        font_color=HexColor("#333333"),
                        horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                        text_alignment=LayoutElement.TextAlignment.RIGHT,
                    )
                )

            self.layout.append_layout_element(pdf_table)

            # Subtitle
            self.layout.append_layout_element(
                Paragraph(
                    "Comparative performance and metrics analysis",
                    font=Standard14Fonts.get("Helvetica-Bold"),
                    font_color=HexColor("#3F5AA9"),
                    font_size=14,
                    margin_top=32,
                    margin_bottom=16,
                    horizontal_alignment=LayoutElement.HorizontalAlignment.MIDDLE,
                    text_alignment=LayoutElement.TextAlignment.CENTERED,
                )
            )

            # Chart
            if chart is not None:
                img_bytes = pio.to_image(chart, format="png", width=420, height=280)
                self.layout.append_layout_element(
                    Image(
                        img_bytes,
                        horizontal_alignment=LayoutElement.HorizontalAlignment.MIDDLE,
                    )
                )

            # Separator
            self.layout.append_layout_element(
                Shape(
                    coordinates=[(0.0, 0.0), (477.0, 0.0)],
                    stroke_color=HexColor("#D0D0D0"),
                    fill_color=HexColor("#D0D0D0"),
                    line_width=0.1,
                )
            )

            # Date and time
            self.layout.append_layout_element(
                Paragraph(
                    f"Generated on: {datetime.now():%d/%m/%Y %H:%M}",
                    font=Standard14Fonts.get("Helvetica"),
                    font_color=HexColor("#666666"),
                    font_size=8,
                    horizontal_alignment=LayoutElement.HorizontalAlignment.RIGHT,
                    margin_top=20,
                    text_alignment=LayoutElement.TextAlignment.RIGHT,
                    vertical_alignment=LayoutElement.VerticalAlignment.BOTTOM,
                )
            )

            # Save PDF
            PDF.write(what=self.pdf, where_to=path)
            return str(path)
        except Exception as e:
            self.logger.error(f"Failed to generate PDF: {e}")
            raise
